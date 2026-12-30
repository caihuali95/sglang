"""Reproducible recurrent-state canary CUDA-event microbenchmark.

Replays realistic per-rank state descriptor distributions (KDA 40 entries,
ShortConv 288 entries, GDN 64 entries, and a small 4-entry control) across
batch sizes 1, 4, 8, 16, and 32. Measures verify, seal, combined verify+seal,
and the asynchronous ``verify_before_forward`` + ``seal_after_forward`` wrapper
with CUDA events on the active stream, reporting medians, p95 tails, effective
bandwidth (GB/s), scratch bytes, and host dispatch time. Validates bit-for-bit
parity against ``state_ref.py`` outside the timed loop.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from array import array
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence

import torch

from sglang.kernels.ops.kv_canary.state import (
    StateEntryDescriptor,
    compute_state_entry_meta_hash,
    compute_state_prefix_tag,
    launch_state_canary_seal_kernel,
    launch_state_canary_verify_kernel,
)
from sglang.kernels.ops.kv_canary.state_ref import (
    launch_state_canary_seal_torch_reference,
    launch_state_canary_verify_torch_reference,
)
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.state import ViolationLog
from sglang.srt.kv_canary.state_canary import (
    STATE_ROLE_MAMBA_SLOT,
    StateCanaryManager,
    StateEntryMeta,
    StateShardLayout,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="weekly", runner_config="1-gpu-large")


@dataclass(frozen=True)
class StateBenchScenario:
    name: str
    entry_specs: tuple[tuple[str, int, bool], ...]  # (role, item_bytes, unaligned)
    batch_sizes: tuple[int, ...] = (1, 4, 8, 16, 32)


def build_default_scenarios() -> tuple[StateBenchScenario, ...]:
    return (
        StateBenchScenario(
            name="KDA_40e_TP4",
            entry_specs=(
                *(("conv", 32768, False) for _ in range(20)),
                *(("ssm", 524288, False) for _ in range(20)),
            ),
        ),
        StateBenchScenario(
            name="ShortConv_288e_TP2",
            entry_specs=tuple(("conv", 12288, False) for _ in range(288)),
        ),
        StateBenchScenario(
            name="GDN_64e_TP4",
            entry_specs=(
                *(("conv", 16384, False) for _ in range(32)),
                *(("ssm", 131072, False) for _ in range(32)),
            ),
            batch_sizes=(1, 4, 8, 16),
        ),
        StateBenchScenario(
            name="Small_Control_4e",
            entry_specs=(
                ("conv", 1024, False),
                ("conv", 1025, True),
                ("ssm", 16384, False),
                ("ssm", 65536, False),
            ),
        ),
    )


def _make_entries(
    specs: Sequence[tuple[str, int, bool]],
    *,
    num_slots: int,
    device: torch.device,
    seed: int = 2026,
) -> list[StateEntryDescriptor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    entries: list[StateEntryDescriptor] = []
    for idx, (role, nbytes, unaligned) in enumerate(specs):
        if unaligned:
            stride = nbytes + 5
            flat = torch.randint(
                0, 256, (num_slots * stride + 3,), generator=gen, dtype=torch.uint8
            ).to(device)
            t = flat[3 : 3 + num_slots * stride].as_strided(
                (num_slots, nbytes), (stride, 1)
            )
        else:
            t = torch.randint(
                0, 256, (num_slots, nbytes), generator=gen, dtype=torch.uint8
            ).to(device)
        entries.append(
            StateEntryDescriptor(
                role=role,
                stream_idx=idx,
                layer_id=idx,
                tensor=t,
                slice_axis=0,
                conv_shard_groups=None,
                meta_hash=compute_state_entry_meta_hash(
                    role=role,
                    stream_idx=idx,
                    layer_id=idx,
                    shape_per_slot=(nbytes,),
                    dtype_str="torch.uint8",
                    slice_axis=0,
                    conv_shard_groups=None,
                ),
            )
        )
    return entries


def _time_cuda_events(
    fn, *, warmups: int = 20, iters: int = 100
) -> tuple[float, float, float]:
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    gpu_ms: list[float] = []
    host_ms: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        ev0.record()
        fn()
        ev1.record()
        host_ms.append((time.perf_counter() - t0) * 1000.0)
        ev1.synchronize()
        gpu_ms.append(ev0.elapsed_time(ev1))
    gpu_ms.sort()
    host_ms.sort()
    p95_idx = int(0.95 * (len(gpu_ms) - 1))
    return (
        round(statistics.median(gpu_ms), 4),
        round(gpu_ms[p95_idx], 4),
        round(statistics.median(host_ms), 4),
    )


def _check_reference_parity(
    mgr: StateCanaryManager,
    *,
    slots: torch.Tensor,
    tags: torch.Tensor,
) -> None:
    rec_ref = torch.zeros_like(mgr.records)
    launch_state_canary_seal_torch_reference(
        records=rec_ref,
        slots=slots,
        expected_prefix_tags=tags,
        entry_tensors=mgr._entry_table.tensors,
        entry_meta_hashes=mgr._entry_table.meta_hashes_host,
        shard_layout_hash=mgr.shard_layout_hash,
    )
    mgr.records.zero_()
    mgr.seal_slots(slots, tags, source="forward_working")
    torch.cuda.synchronize()
    if not torch.equal(mgr.records, rec_ref):
        raise AssertionError("kv-canary bench_state: CUDA seal diverged from state_ref")
    out_fail_ref = torch.zeros(int(slots.numel()), dtype=torch.int64, device=mgr.device)
    out_st = torch.zeros_like(out_fail_ref)
    out_sd = torch.zeros_like(out_fail_ref)
    out_ad = torch.zeros_like(out_fail_ref)
    launch_state_canary_verify_torch_reference(
        records=rec_ref,
        slots=slots,
        expected_prefix_tags=tags,
        entry_tensors=mgr._entry_table.tensors,
        entry_meta_hashes=mgr._entry_table.meta_hashes_host,
        shard_layout_hash=mgr.shard_layout_hash,
        out_fail_bits=out_fail_ref,
        out_stored_tags=out_st,
        out_stored_digests=out_sd,
        out_actual_digests=out_ad,
    )
    if int(out_fail_ref.abs().sum().item()) != 0:
        raise AssertionError("kv-canary bench_state: state_ref verify reported failure")


def run_state_benchmarks(
    *,
    scenarios: Sequence[StateBenchScenario] | None = None,
    warmups: int = 20,
    iters: int = 100,
    device: torch.device | None = None,
    verify_parity: bool = True,
) -> dict:
    dev = device or torch.device("cuda:0")
    scens = tuple(scenarios) if scenarios is not None else build_default_scenarios()
    out: dict = {
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
        "warmups": warmups,
        "iters": iters,
        "scenarios": {},
    }
    for scen in scens:
        max_slots = max(scen.batch_sizes) + 4
        entries = _make_entries(scen.entry_specs, num_slots=max_slots, device=dev)
        bytes_per_slot = sum(nbytes for _, nbytes, _ in scen.entry_specs)
        layout = StateShardLayout(
            role=STATE_ROLE_MAMBA_SLOT,
            attn_tp_size=1,
            attn_tp_rank=0,
            pp_size=1,
            pp_rank=0,
            entries=tuple(
                StateEntryMeta(
                    role=e.role,
                    stream_idx=e.stream_idx,
                    layer_id=e.layer_id,
                    shape_per_slot=tuple(int(d) for d in e.tensor.shape[1:]),
                    dtype_str=str(e.tensor.dtype),
                    slice_axis=0,
                    conv_shard_groups=None,
                )
                for e in entries
            ),
        )
        recs = torch.zeros((max_slots, 2), dtype=torch.int64, device=dev)
        vlog = ViolationLog.allocate(ring_capacity=64, device=dev)
        vc = torch.zeros(1, dtype=torch.int64, device=dev)
        kc = torch.zeros(1, dtype=torch.int64, device=dev)
        mgr = StateCanaryManager(
            records=recs,
            entries=entries,
            shard_layout=layout,
            mode=CanaryMode.RAISE,
            violation_log=vlog,
            verified_counter=vc,
            kernel_run_counter=kc,
        )
        mgr.mark_init_finished()

        if verify_parity:
            p_slots = torch.tensor([1, 2], dtype=torch.int64, device=dev)
            p_tags = torch.tensor(
                [
                    compute_state_prefix_tag(
                        chain_hash=101, seq_len=32, domain_hash=7, role_hash=9
                    ),
                    compute_state_prefix_tag(
                        chain_hash=202, seq_len=64, domain_hash=7, role_hash=9
                    ),
                ],
                dtype=torch.int64,
                device=dev,
            )
            _check_reference_parity(mgr, slots=p_slots, tags=p_tags)

        by_bs: dict = {}
        mapping = torch.arange(0, max_slots, dtype=torch.int64, device=dev)
        req_pool = SimpleNamespace(
            req_to_token=torch.zeros((max_slots, 128), dtype=torch.int32, device=dev),
            get_mamba_indices=lambda idx: mapping[idx],
        )
        for bs in scen.batch_sizes:
            slots = torch.arange(1, bs + 1, dtype=torch.int64, device=dev)
            tags = torch.tensor(
                [
                    compute_state_prefix_tag(
                        chain_hash=1000 + i, seq_len=64, domain_hash=3, role_hash=9
                    )
                    for i in range(bs)
                ],
                dtype=torch.int64,
                device=dev,
            )
            mgr.seal_slots(slots, tags, source="forward_working")
            torch.cuda.synchronize()

            escr = mgr._get_entry_scratch(bs, sync=False)
            seal_kw = dict(
                records=recs,
                slots=slots,
                expected_prefix_tags=tags,
                entry_table=mgr._entry_table,
                shard_layout_hash=mgr.shard_layout_hash,
                sealed_counter=mgr._sealed_counter,
                entry_digests_scratch=escr,
            )
            ver_kw = dict(
                records=recs,
                slots=slots,
                expected_prefix_tags=tags,
                entry_table=mgr._entry_table,
                shard_layout_hash=mgr.shard_layout_hash,
                violation_ring=vlog.violation_ring,
                violation_write_index=vlog.violation_write_index,
                verified_counter=vc,
                kernel_run_counter=kc,
                **(
                    {"async_outcomes_row": mgr._async_outcomes[0]}
                    if hasattr(mgr, "_async_outcomes")
                    else {}
                ),
                entry_digests_scratch=escr,
            )
            s_med, s_p95, _ = _time_cuda_events(
                lambda: launch_state_canary_seal_kernel(**seal_kw),
                warmups=warmups,
                iters=iters,
            )
            v_med, v_p95, _ = _time_cuda_events(
                lambda: launch_state_canary_verify_kernel(**ver_kw),
                warmups=warmups,
                iters=iters,
            )
            c_med, c_p95, _ = _time_cuda_events(
                lambda: (
                    launch_state_canary_verify_kernel(**ver_kw),
                    launch_state_canary_seal_kernel(**seal_kw),
                ),
                warmups=warmups,
                iters=iters,
            )

            reqs = [
                SimpleNamespace(
                    rid=f"r{i}",
                    origin_input_ids=array("q", [10 + i] * 64),
                    output_ids=[99],
                    lora_id=None,
                    extra_key=None,
                    _user_cache_salt=None,
                    bidir_prefix_len=-1,
                    mm_cache_proof=None,
                    media_prefix_identity=(),
                    multimodal_inputs=None,
                    input_embeds=None,
                    canary_prefix=None,
                )
                for i in range(bs)
            ]
            sched_batch = SimpleNamespace(
                reqs=reqs,
                forward_mode=ForwardMode.DECODE,
                seq_lens_cpu=torch.full((bs,), 65, dtype=torch.int64),
                prefix_lens=None,
                mamba_track_mask=None,
                decode_tracking=None,
            )
            binfo = mgr.build_batch_info(sched_batch)
            binfo_steady = type(binfo)(
                batch_size=bs,
                domain_hashes_cpu=binfo.domain_hashes_cpu,
                unverifiable_mask_cpu=binfo.unverifiable_mask_cpu,
                pre_tags_cpu=binfo.post_tags_cpu,
                post_tags_cpu=binfo.post_tags_cpu,
                track_tags_cpu=None,
                has_unverifiable=False,
                has_missing_pre=False,
                has_missing_post=False,
                all_missing_post=False,
                has_missing_track=False,
            )
            fb = SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                batch_size=bs,
                req_pool_indices=slots,
                seq_lens=torch.full((bs,), 65, dtype=torch.int64, device=dev),
                out_cache_loc=slots,
                extend_prefix_lens=None,
                mamba_track_mask=None,
                mamba_track_indices=None,
                state_canary_batch_info=binfo_steady,
            )
            mgr.seal_slots(
                slots, binfo_steady.post_tags_cpu.to(dev), source="forward_working"
            )
            torch.cuda.synchronize()
            if hasattr(mgr, "_async_outcomes"):
                mgr._async_outcomes.zero_()
            sub_before = mgr.submitted_verifies_by_source["decode_pre_forward"]
            w_med, w_p95, w_host = _time_cuda_events(
                lambda: (
                    mgr.verify_before_forward(fb, req_to_token_pool=req_pool),
                    mgr.seal_after_forward(fb, req_to_token_pool=req_pool),
                ),
                warmups=max(5, warmups // 2),
                iters=max(20, iters // 2),
            )
            torch.cuda.synchronize()
            sub_delta = (
                mgr.submitted_verifies_by_source["decode_pre_forward"] - sub_before
            )
            if hasattr(mgr, "_async_outcomes"):
                ao = mgr._async_outcomes.cpu().sum(dim=0).tolist()
                if ao != [sub_delta, 0, 0]:
                    raise AssertionError(
                        f"kv-canary bench_state async outcomes mismatch: {ao} vs {sub_delta}"
                    )

            total_bytes_2x = 2 * bs * bytes_per_slot
            eff_gb_s = (
                round((total_bytes_2x / 1e9) / (c_med / 1e3), 1) if c_med > 0 else 0.0
            )
            by_bs[str(bs)] = {
                "seal_med_ms": s_med,
                "seal_p95_ms": s_p95,
                "verify_med_ms": v_med,
                "verify_p95_ms": v_p95,
                "combined_med_ms": c_med,
                "combined_p95_ms": c_p95,
                "eff_gb_s": eff_gb_s,
                "wrapper_med_ms": w_med,
                "wrapper_p95_ms": w_p95,
                "wrapper_host_ms": w_host,
                "digest_scratch_bytes": mgr.digest_scratch_bytes(),
                "raw_launches": 4,
            }

        out["scenarios"][scen.name] = {
            "num_entries": len(scen.entry_specs),
            "bytes_per_slot": bytes_per_slot,
            "by_bs": by_bs,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="KV-canary recurrent-state benchmark")
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()
    res = run_state_benchmarks(warmups=args.warmups, iters=args.iters)
    text = json.dumps(res, indent=2)
    print(text)
    if args.json_out:
        with open(args.json_out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
