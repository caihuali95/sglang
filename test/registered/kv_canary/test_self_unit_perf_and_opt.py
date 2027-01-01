"""Unit tests for KV canary benchmark repair, fused candidate gather,
async non-overlap prefix observation, and detection-preserving draft
verify striding."""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS

import torch

from sglang.kernels.ops.kv_canary.consts import (
    CANARY_FIELD_PREV_HASH,
    RealKvHashMode,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES
from sglang.kernels.ops.kv_canary.plan.offsets_kernel import (
    gather_fixed_candidate_hashes,
    gather_ragged_candidate_hashes,
)
from sglang.srt.environ import envs
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.prefix import ExpectedPrefix, PrefixChecker, PrefixStep
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.runner.injected_draft import InjectedDraftCanary
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.runner_test_base import make_perturb_config, make_prefix_req
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_manager(
    *,
    device: torch.device,
    mode: CanaryMode = CanaryMode.RAISE,
    hash_mode: RealKvHashMode = RealKvHashMode.PARTIAL,
    is_draft: bool = False,
    draft_verify_stride: int = 1,
    num_slots: int = 64,
    num_bands: int = 1,
    k_cache: torch.Tensor | None = None,
) -> tuple[CanaryManager, torch.Tensor, NS]:
    from sglang.kernels.ops.kv_canary.verify import RealKvSource

    if k_cache is None:
        k_cache = torch.zeros((num_slots, 2, 16), dtype=torch.bfloat16, device=device)
    row_bytes = int(k_cache.shape[1] * k_cache.shape[2] * k_cache.element_size())
    src = RealKvSource(
        tensor=k_cache.view(torch.uint8).view(num_slots, row_bytes),
        page_size=1,
        token_stride_bytes=row_bytes,
        read_bytes_per_segment=row_bytes,
        num_segments=1,
        segment_stride_bytes=0,
    )
    bands = tuple(
        CanaryBand(
            kind=PoolKind.FULL if i == 0 else PoolKind.SWA,
            labels=torch.zeros(
                (num_slots, LABEL_BYTES), dtype=torch.uint8, device=device
            ),
            real_kv_sources=(src,),
            kv_token_id_vs_position_offset=0,
            sub_pool="full" if i == 0 else "swa",
        )
        for i in range(num_bands)
    )
    req_pool = NS(
        size=16,
        row_width=64,
        req_to_token=torch.zeros((16, 64), dtype=torch.int32, device=device),
    )
    mgr = CanaryManager(
        config=CanaryConfig(
            mode=mode,
            ring_capacity=32,
            sweep_interval=0,
            real_kv_hash_mode=hash_mode,
            enable_write_input_assert=False,
            enable_verify_token_assert=False,
            stats_print_every_n_steps=0,
            draft_verify_stride=draft_verify_stride,
        ),
        perturb_config=make_perturb_config(),
        bands=bands,
        device=device,
        req_to_token_pool=req_pool,
        launch_capacities=CanaryLaunchCapacities(
            per_forward_verify_capacity=256,
            per_forward_write_req_capacity=16,
            per_forward_write_entry_capacity=256,
        ),
        is_eagle_draft_decode=is_draft,
        runner_label="draft" if is_draft else "target",
    )
    mgr.mark_init_finished()
    return mgr, k_cache, req_pool


class TestFusedCandidateGatherAndPrefixAsync(CustomTestCase):
    def test_fused_fixed_and_ragged_gather_parity_flat_padded_singleton_and_gapped_paged(
        self,
    ):
        device = _device()
        for layout_name in (
            "flat",
            "padded_2d_rows",
            "padded_3d_singleton_pages",
            "gapped_paged",
        ):
            with self.subTest(layout=layout_name):
                if layout_name == "flat":
                    num_slots = 64
                    labels = torch.zeros(
                        (num_slots, LABEL_BYTES), dtype=torch.uint8, device=device
                    )
                    rows_i64 = labels.view(torch.int64).view(num_slots, 4)
                    for s in range(num_slots):
                        rows_i64[s, CANARY_FIELD_PREV_HASH] = 10_000 + s * 7
                elif layout_name == "padded_2d_rows":
                    # 2-D padded rows (40 bytes per row, 8-byte nonzero padding): page_size == 1,
                    # page_stride_i64 == 5 != token_stride_i64 == 4.
                    num_slots = 16
                    backing = torch.full(
                        (num_slots, LABEL_BYTES + 8),
                        0x7F,
                        dtype=torch.uint8,
                        device=device,
                    )
                    labels = backing[:, :LABEL_BYTES]
                    rows_i64 = labels.view(torch.int64)
                    rows_i64.zero_()
                    for s in range(num_slots):
                        rows_i64[s, CANARY_FIELD_PREV_HASH] = 30_000 + s * 17
                elif layout_name == "padded_3d_singleton_pages":
                    # 3-D singleton pages (16 pages x 1 token, 16-byte nonzero page gap).
                    num_slots = 16
                    backing = torch.full(
                        (num_slots, LABEL_BYTES + 16),
                        0x5A,
                        dtype=torch.uint8,
                        device=device,
                    )
                    labels = backing[:, :LABEL_BYTES].view(num_slots, 1, LABEL_BYTES)
                    rows_i64 = labels.view(torch.int64)
                    rows_i64.zero_()
                    for s in range(num_slots):
                        rows_i64[s, 0, CANARY_FIELD_PREV_HASH] = 40_000 + s * 19
                else:
                    # Gapped paged view: 8 pages x 4 tokens with 64-byte nonzero gap between pages.
                    num_slots = 32
                    backing = torch.full(
                        (8, 4 * LABEL_BYTES + 64),
                        0x3C,
                        dtype=torch.uint8,
                        device=device,
                    )
                    labels = backing[:, : 4 * LABEL_BYTES].view(8, 4, LABEL_BYTES)
                    rows_i64 = labels.view(torch.int64)
                    rows_i64.zero_()
                    for p in range(8):
                        for o in range(4):
                            s = p * 4 + o
                            rows_i64[p, o, CANARY_FIELD_PREV_HASH] = 20_000 + s * 13

                def _oracle_hash(slot_idx: int) -> int:
                    if layout_name == "flat":
                        return 10_000 + slot_idx * 7
                    if layout_name == "padded_2d_rows":
                        return 30_000 + slot_idx * 17
                    if layout_name == "padded_3d_singleton_pages":
                        return 40_000 + slot_idx * 19
                    return 20_000 + slot_idx * 13

                lanes = 5
                for width in (1, 4, 8, 16):
                    # Include negative and OOB row IDs to verify clamp parity.
                    write_rows = torch.tensor(
                        [
                            ((i * 5 - 2) % (num_slots + 4)) - 2
                            for i in range(lanes * width)
                        ],
                        dtype=torch.int64,
                        device=device,
                    )
                    obs = torch.tensor(
                        [[100 + lane, 9000 + lane] for lane in range(lanes)],
                        dtype=torch.int64,
                        device=device,
                    )
                    out = torch.full(
                        (lanes, width + 2), -1, dtype=torch.int64, device=device
                    )
                    gather_fixed_candidate_hashes(
                        labels=labels,
                        write_rows=write_rows,
                        observations=obs,
                        out=out,
                        lanes=lanes,
                        width=width,
                    )
                    expected = torch.zeros((lanes, width + 2), dtype=torch.int64)
                    expected[:, 0] = obs[:, 0].cpu()
                    expected[:, -1] = obs[:, 1].cpu()
                    wr_cpu = write_rows.cpu().clamp(0, num_slots - 1)
                    for lane in range(lanes):
                        for j in range(width):
                            s = int(wr_cpu[lane * width + j].item())
                            expected[lane, 1 + j] = _oracle_hash(s)
                    torch.testing.assert_close(out.cpu(), expected)

                ragged_rows = torch.tensor(
                    [-1, 0, 1, 3, 5, 7, num_slots - 1, 999],
                    dtype=torch.int64,
                    device=device,
                )
                ragged_out = torch.empty(8, dtype=torch.int64, device=device)
                gather_ragged_candidate_hashes(
                    labels=labels,
                    write_rows=ragged_rows,
                    out=ragged_out,
                    num_tokens=8,
                )
                exp_ragged = torch.tensor(
                    [
                        _oracle_hash(max(0, min(num_slots - 1, s)))
                        for s in ragged_rows.cpu().tolist()
                    ],
                    dtype=torch.int64,
                )
                torch.testing.assert_close(ragged_out.cpu(), exp_ragged)

    def test_non_overlap_async_prefix_observation_lands_on_cpu_without_double_copy(
        self,
    ):
        device = _device()
        mgr, _, _ = _make_manager(device=device, num_bands=2)
        ws = mgr._workspace
        prompts = [[1, 2, 3], [10, 20]]
        for lane, prompt in enumerate(prompts):
            h = ExpectedPrefix().through(prompt, [], len(prompt))
            for band in range(2):
                ws.observations[band, lane, 0] = len(prompt)
                ws.observations[band, lane, 1] = to_signed_int64(h)
        mgr._outer_step_counter = 1

        checker = PrefixChecker(mgr, (0, 0))
        checker._pending_lanes = 2
        step = PrefixStep(
            iteration=1,
            generation=0,
            ends=(3, 2),
            retractions=(0, 0),
            speculative=False,
        )
        result = NS()
        checker.on_result_ready(NS(prefix_step=step), result, async_copy=True)
        obs = result.prefix_observation
        self.assertIsNotNone(obs)
        # Immediately on CPU pinned buffer (no blocking .tolist() transfer in consume).
        self.assertEqual(obs.pairs.device.type, "cpu")
        if device.type == "cuda":
            self.assertIsNotNone(obs.copy_done)

        # Overwrite GPU observations immediately before consume to verify copy isolation.
        ws.observations.fill_(-999)
        reqs = [make_prefix_req(f"r{i}", p) for i, p in enumerate(prompts)]
        checker.consume(
            NS(prefix_step=step, launched_reqs=reqs),
            NS(prefix_observation=obs, accept_lens_cpu=None),
        )
        self.assertIsNone(obs.copy_done)
        self.assertEqual(checker.counters[0]["matched"], 2)
        self.assertEqual(checker.counters[1]["matched"], 2)
        self.assertEqual(checker.counters[0]["mismatched"], 0)


class TestDraftVerifyStride(CustomTestCase):
    def test_default_stride_catches_inter_step_draft_mutation_and_opt_in_stride_skips_between(
        self,
    ):
        device = _device()
        for stride in (1, 3):
            with self.subTest(stride=stride):
                mgr, k_cache, req_pool = _make_manager(
                    device=device,
                    mode=CanaryMode.RAISE,
                    hash_mode=RealKvHashMode.PARTIAL,
                    is_draft=True,
                    draft_verify_stride=stride,
                )
                injected = InjectedDraftCanary(draft_manager=mgr)
                req_pool.req_to_token[1, :4] = torch.tensor(
                    [1, 2, 3, 4], dtype=torch.int32, device=device
                )
                k_cache[1:5].fill_(1.0)
                injected.commit_prefill_rows(
                    req_pool_indices=torch.tensor(
                        [1], dtype=torch.int64, device=device
                    ),
                    prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
                    extend_lens=torch.tensor([4], dtype=torch.int64, device=device),
                    input_ids=torch.tensor(
                        [11, 12, 13, 14], dtype=torch.int64, device=device
                    ),
                    positions=torch.tensor(
                        [0, 1, 2, 3], dtype=torch.int64, device=device
                    ),
                    cache_loc=torch.tensor(
                        [1, 2, 3, 4], dtype=torch.int64, device=device
                    ),
                )

                req_idx = torch.tensor([1], dtype=torch.int64, device=device)
                pref = torch.tensor([4], dtype=torch.int64, device=device)

                def verify():
                    injected.verify_cached_prefix(
                        req_pool_indices=req_idx, prefix_lens=pref
                    )
                    injected.manager.drain()

                verify()
                k_cache[2].view(torch.uint8)[0] ^= 0x01
                for _ in range(stride - 1):
                    verify()
                with self.assertRaises(RuntimeError):
                    verify()

    def test_draft_verify_stride_rejects_nonpositive_value(self):
        from unittest import mock

        obs = NS(
            kv_canary="raise", kv_canary_real_data="none", kv_canary_sweep_interval=0
        )
        with (
            mock.patch(
                "sglang.srt.kv_canary.config.get_observability", return_value=obs
            ),
            envs.SGLANG_KV_CANARY_DRAFT_VERIFY_STRIDE.override(0),
            self.assertRaises(ValueError),
        ):
            CanaryConfig.from_env()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for benchmark smoke")
class TestRepairedVerifyAndWriteBenchmarks(CustomTestCase):
    def test_bench_verify_and_bench_write_clean_zero_violations(self):
        import importlib.util
        from pathlib import Path

        from sglang.test.kernels.kv_canary.bench_cases import BenchCase

        root = Path(__file__).resolve().parents[3]
        bench_dir = root / "test/registered/kernels/benchmark/kv_canary"

        def _load(name: str):
            spec = importlib.util.spec_from_file_location(
                name, bench_dir / f"{name}.py"
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        bv = _load("bench_verify")
        bw = _load("bench_write")
        device = torch.device("cuda")
        case = BenchCase(
            scenario="unit_smoke",
            bs=4,
            prefix_len=16,
            mode="decode",
            extend_len=4,
            pool_kind="full",
            real_kv_kind="small_1src",
            hash_mode="partial",
        )
        # Compact HEAD, compact TAIL, and explicit sweep verify all pass with 0 violations.
        for is_tail in (False, True):
            res = bv._build_compact_verify_inputs(case, device=device)
            ctx = bv._build_context(
                canary_buf=res[0],
                violation_ring=res[2],
                violation_write_index=res[3],
                slot_run_counter=res[4],
                kernel_run_counter=res[5],
                enable_chain_position_assert=res[6],
                real_kv_sources=res[7] if is_tail else (),
                kernel_kind=(
                    bv.CanaryLaunchTag.TAIL_FULL
                    if is_tail
                    else bv.CanaryLaunchTag.HEAD_FULL
                ),
                hash_mode=bv.consts.RealKvHashMode.PARTIAL,
            )
            bv._verify_clean_once(context=ctx, plan=res[1], check_fingerprint=is_tail)

        exp = bv._build_explicit_verify_inputs(case, device=device)
        exp_ctx = bv._build_context(
            canary_buf=exp[0],
            violation_ring=exp[2],
            violation_write_index=exp[3],
            slot_run_counter=exp[4],
            kernel_run_counter=exp[5],
            enable_chain_position_assert=exp[6],
            real_kv_sources=exp[7],
            kernel_kind=bv.CanaryLaunchTag.SWEEP_FULL,
            hash_mode=bv.consts.RealKvHashMode.PARTIAL,
        )
        bv._verify_clean_once(context=exp_ctx, plan=exp[1], check_fingerprint=True)

        # Write benchmark covers HEAD stamp (seal=False) and TAIL seal (seal=True) cleanly.
        inputs = bw._build_write_inputs(case, device=device)
        head_ctx = bw._build_context(
            inputs=inputs,
            kernel_kind=bw.CanaryLaunchTag.HEAD_FULL,
            hash_mode=bw.consts.RealKvHashMode.PARTIAL,
            include_real_kv=False,
        )
        tail_ctx = bw._build_context(
            inputs=inputs,
            kernel_kind=bw.CanaryLaunchTag.TAIL_FULL,
            hash_mode=bw.consts.RealKvHashMode.PARTIAL,
            include_real_kv=True,
        )
        bw._prepare_and_verify_clean(
            inputs=inputs, head_context=head_ctx, tail_context=tail_ctx, seal=False
        )
        bw._prepare_and_verify_clean(
            inputs=inputs, head_context=head_ctx, tail_context=tail_ctx, seal=True
        )
        # No SWEEP or STATE_VERIFY tags appear in serving write tags.
        self.assertTrue(
            all(
                tag.canary_pass in (bw.CanaryPass.HEAD, bw.CanaryPass.TAIL)
                for tag in bw._SERVING_WRITE_TAGS
            )
        )


class TestHotPathOptimizations(CustomTestCase):
    def test_expected_prefix_rolling_history_avoids_rewind_thrashing(self) -> None:
        from array import array

        prompt = array("q", [100 + i for i in range(128)])
        outputs = [9001, 9002, 9003, 9004]
        cursor = ExpectedPrefix()
        # Advance step-by-step across overlap alternation (seq_len vs seq_len-1/2).
        ref_128 = ExpectedPrefix().through(prompt, outputs, 128)
        ref_129 = ExpectedPrefix().through(prompt, outputs, 129)
        ref_130 = ExpectedPrefix().through(prompt, outputs, 130)
        ref_131 = ExpectedPrefix().through(prompt, outputs, 131)

        self.assertEqual(cursor.through(prompt, outputs, 128), ref_128)
        self.assertEqual(cursor.through(prompt, outputs, 129), ref_129)
        # Step back by 1 must hit rolling window without resetting cursor.length!
        self.assertEqual(cursor.through(prompt, outputs, 128), ref_128)
        self.assertEqual(cursor.length, 129)
        self.assertEqual(cursor.through(prompt, outputs, 130), ref_130)
        self.assertEqual(cursor.through(prompt, outputs, 131), ref_131)
        self.assertEqual(cursor.through(prompt, outputs, 129), ref_129)
        self.assertEqual(cursor.through(prompt, outputs, 130), ref_130)
        self.assertEqual(cursor.length, 131)
        # Rewind beyond rolling window still recomputes exact digest.
        ref_64 = ExpectedPrefix().through(prompt, outputs, 64)
        self.assertEqual(cursor.through(prompt, outputs, 64), ref_64)
        self.assertEqual(cursor.length, 64)

    def test_delayed_device_host_handler_nonblocking_reuses_pinned_pool(self) -> None:
        from sglang.srt.kv_canary.runner.future_tensor import DelayedDeviceHostHandler

        device = _device()
        d2h_stream = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda"
            else torch.Stream(device="cpu")
        )
        handler = DelayedDeviceHostHandler(d2h_stream=d2h_stream)
        src = torch.tensor([7], dtype=torch.int64, device=device)
        seen: list[int] = []
        due = [True]

        def compute():
            return {"v": src} if due[0] else None

        def post(data):
            seen.append(int(data["v"].item()))

        handler.step(
            compute_on_device=compute, postprocess_on_host=post, blocking=False
        )
        first_buf_ptr = handler._host_pool["v"].data_ptr()
        due[0] = False
        handler.step(
            compute_on_device=compute, postprocess_on_host=post, blocking=False
        )
        handler.drain(post)
        self.assertEqual(seen, [7])

        src.fill_(42)
        due[0] = True
        handler.step(
            compute_on_device=compute, postprocess_on_host=post, blocking=False
        )
        # Reuses exact same pre-allocated pinned host buffer (zero cudaHostAlloc).
        self.assertEqual(handler._host_pool["v"].data_ptr(), first_buf_ptr)
        handler.drain(post)
        self.assertEqual(seen, [7, 42])

    def test_in_graph_decode_state_canary_capture_replay_and_fault_detection(
        self,
    ) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA graph capture requires CUDA")
        from types import SimpleNamespace as NS

        from sglang.kernels.ops.kv_canary.consts import (
            CANARY_FIELDS_PER_SLOT,
            VIOLATION_FIELDS,
            canary_chain_extend_hash,
            canary_chain_initial_hash,
            to_signed_int64,
        )
        from sglang.kernels.ops.kv_canary.label_rows import (
            LABEL_BYTES as CANARY_SLOT_BYTES,
        )
        from sglang.kernels.ops.kv_canary.state import (
            StateEntryDescriptor,
            compute_state_entry_meta_hash,
        )
        from sglang.srt.kv_canary.config import CanaryMode
        from sglang.srt.kv_canary.state import ViolationLog
        from sglang.srt.kv_canary.state_canary import (
            STATE_ROLE_MAMBA_SLOT,
            StateCanaryManager,
            build_state_shard_layout,
            compute_sharing_domain_hash,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        device = torch.device("cuda")
        num_slots = 16
        records = torch.zeros((num_slots, 2), dtype=torch.int64, device=device)
        conv = torch.randn((num_slots, 4, 16), dtype=torch.bfloat16, device=device)
        ssm = torch.randn((num_slots, 8, 16), dtype=torch.float32, device=device)
        entries = (
            StateEntryDescriptor(
                role="conv",
                stream_idx=0,
                layer_id=0,
                tensor=conv,
                slice_axis=0,
                conv_shard_groups=None,
                meta_hash=compute_state_entry_meta_hash(
                    role="conv",
                    stream_idx=0,
                    layer_id=0,
                    shape_per_slot=(4, 16),
                    dtype_str=str(conv.dtype),
                    slice_axis=0,
                    conv_shard_groups=None,
                ),
            ),
            StateEntryDescriptor(
                role="ssm",
                stream_idx=0,
                layer_id=0,
                tensor=ssm,
                slice_axis=0,
                conv_shard_groups=None,
                meta_hash=compute_state_entry_meta_hash(
                    role="ssm",
                    stream_idx=0,
                    layer_id=0,
                    shape_per_slot=(8, 16),
                    dtype_str=str(ssm.dtype),
                    slice_axis=0,
                    conv_shard_groups=None,
                ),
            ),
        )
        v_ring = torch.zeros((16, VIOLATION_FIELDS), dtype=torch.int64, device=device)
        v_idx = torch.zeros((1,), dtype=torch.int32, device=device)
        v_cnt = torch.zeros((1,), dtype=torch.int64, device=device)
        k_cnt = torch.zeros((1,), dtype=torch.int64, device=device)
        mgr = StateCanaryManager(
            records=records,
            entries=entries,
            shard_layout=build_state_shard_layout(
                entries,
                role=STATE_ROLE_MAMBA_SLOT,
                attn_tp_size=1,
                attn_tp_rank=0,
                pp_size=1,
                pp_rank=0,
            ),
            mode=CanaryMode.RAISE,
            violation_log=ViolationLog(
                violation_ring=v_ring, violation_write_index=v_idx
            ),
            verified_counter=v_cnt,
            kernel_run_counter=k_cnt,
        )
        owner, _, pool = _make_manager(device=device)
        owner.attach_state_canary(mgr)

        # Build static KV label rows + req_to_token + req_to_mamba buffers.
        labels = torch.zeros((64, CANARY_SLOT_BYTES), dtype=torch.uint8, device=device)
        labels_i64 = labels.view(torch.int64).view(64, CANARY_FIELDS_PER_SLOT)
        req_to_token = torch.zeros((16, 16), dtype=torch.int32, device=device)
        req_to_mamba = torch.zeros((16,), dtype=torch.int32, device=device)
        req_to_mamba[1] = 3
        req_to_mamba[2] = 5
        pool.size = 15
        pool.req_to_token = req_to_token
        pool.req_index_to_mamba_index_mapping = req_to_mamba

        # Static graph buffers for bs=4 (2 live reqs + 2 padding rows).
        g_rpi = torch.tensor([1, 2, 0, 0], dtype=torch.int32, device=device)
        g_sl = torch.tensor([2, 2, 0, 0], dtype=torch.int32, device=device)
        g_out_loc = torch.tensor([11, 21, 0, 0], dtype=torch.int64, device=device)
        g_ids = torch.tensor([102, 203, 0, 0], dtype=torch.int64, device=device)
        g_pos = torch.tensor([1, 1, 0, 0], dtype=torch.int64, device=device)
        fb = NS(
            batch_size=4,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=g_rpi,
            seq_lens=g_sl,
            out_cache_loc=g_out_loc,
            input_ids=g_ids,
            positions=g_pos,
        )

        # Warmup before capture (enable_flag=0 -> strict no-op, JIT compiles).
        mgr.prepare_graph_decode_in_graph(
            fb, req_to_token_pool=pool, full_band_labels=labels
        )
        mgr.verify_graph_decode_in_graph(4)
        mgr.seal_graph_decode_in_graph(4, full_band_labels=labels)
        torch.cuda.synchronize()
        self.assertEqual(int(v_idx.item()), 0)
        self.assertEqual(mgr.device_verified_count, 0)
        self.assertEqual(mgr.device_sealed_count, 0)

        # Capture inside a real CUDA graph while enable_flag is still 0.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mgr.prepare_graph_decode_in_graph(
                fb, req_to_token_pool=pool, full_band_labels=labels
            )
            owner._active_capture_decode_state_bs = 4
            with owner._graph_state_check(seal=False):
                torch.cuda._sleep(10000)
            # Simulated in-graph state update on slot 3 & 5.
            conv[3].add_(0.25)
            conv[5].add_(0.5)
            with owner._graph_state_check(seal=True):
                torch.cuda._sleep(10000)
        owner._active_capture_decode_state_bs = 0
        self.assertTrue(owner.graph_decode_state_captured)
        self.assertTrue(mgr._graph_buffers_frozen)

        # Seed labels at pos=0 (slots 10, 20) and pos=1 (slots 11, 21), and pre-seal
        # slots 3 (default domain) and 5 (LoRA domain) at boundary_len=1.
        h0 = canary_chain_initial_hash()
        h1_a = canary_chain_extend_hash(h0, 101, 0)
        h1_b = canary_chain_extend_hash(h0, 202, 0)
        labels_i64[10] = torch.tensor(
            [101, 0, to_signed_int64(h0), 0], dtype=torch.int64, device=device
        )
        labels_i64[11] = torch.tensor(
            [102, 1, to_signed_int64(h1_a), 0], dtype=torch.int64, device=device
        )
        labels_i64[20] = torch.tensor(
            [202, 0, to_signed_int64(h0), 0], dtype=torch.int64, device=device
        )
        labels_i64[21] = torch.tensor(
            [203, 1, to_signed_int64(h1_b), 0], dtype=torch.int64, device=device
        )
        req_to_token[1, 0] = 10
        req_to_token[1, 1] = 11
        req_to_token[2, 0] = 20
        req_to_token[2, 1] = 21

        lora_dom = compute_sharing_domain_hash(lora_id="adapter_x")
        req_a = NS(
            rid="rA",
            origin_input_ids=[101],
            output_ids=[102],
            canary_prefix=None,
            kv=NS(req_pool_idx=1),
        )
        req_b = NS(
            rid="rB",
            origin_input_ids=[202],
            output_ids=[203],
            lora_id="adapter_x",
            canary_prefix=None,
            kv=NS(req_pool_idx=2),
        )
        mgr.seal_req_at_boundary(req_a, slot=3, boundary_len=1, source="prefill")
        mgr.seal_req_at_boundary(req_b, slot=5, boundary_len=1, source="prefill")

        # Flip enable_flag=1 via mark_init_finished() and replay step 1 (seq_len=2).
        from unittest.mock import patch

        flag_ptr = mgr._enable_graph_state_canary.data_ptr()
        with owner.suspend_checks_for_graph_capture():
            self.assertEqual(int(mgr._enable_graph_state_canary.item()), 0)
        self.assertEqual(int(mgr._enable_graph_state_canary.item()), 0)
        owner.mark_init_finished()
        owner._graph_decode_state_captured = True
        self.assertIsNone(owner.decode_graph_capture_refusal(max_bs=4, width=1))
        for obj, attr, short in (
            (mgr, "_stage_cap", 3),
            (mgr, "_async_entry_scratch", mgr._async_entry_scratch[:1]),
            (mgr, "_req_domain_table", mgr._req_domain_table[:15]),
            (mgr, "_req_unverif_table", mgr._req_unverif_table[:15]),
            (mgr, "_host_req_domains", mgr._host_req_domains[:15]),
            (mgr, "_host_req_unverifs", mgr._host_req_unverifs[:15]),
            (pool, "req_index_to_mamba_index_mapping", req_to_mamba[:15]),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, short):
                self.assertIsNotNone(
                    owner.decode_graph_capture_refusal(max_bs=4, width=1)
                )
                self.assertTrue(owner.graph_decode_state_captured)
        with patch.object(owner, "drain", side_effect=RuntimeError("drain")):
            with (
                self.assertRaisesRegex(RuntimeError, "drain"),
                owner.suspend_checks_for_graph_capture(),
            ):
                self.fail("drain must precede teardown")
        self.assertTrue(owner.graph_decode_state_captured)

        # A missed bucket in one generation must not disable its replacement.
        with owner.suspend_checks_for_graph_capture():
            owner._graph_decode_state_missed_any = True
        intact = records.clone()
        with owner.suspend_checks_for_graph_capture():
            self.assertFalse(owner._graph_decode_state_missed_any)
            self.assertEqual(int(mgr._enable_graph_state_canary.item()), 0)

            # Warm up with real, seeded slots, not just padding.
            def checks(n):
                fb.batch_size = n
                mgr.prepare_graph_decode_in_graph(
                    fb, req_to_token_pool=pool, full_band_labels=labels
                )
                mgr.verify_graph_decode_in_graph(n)
                mgr.seal_graph_decode_in_graph(n, full_band_labels=labels)

            for n in (2, 4):
                checks(n)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                checks(4)
        self.assertEqual(flag_ptr, mgr._enable_graph_state_canary.data_ptr())
        self.assertEqual(int(mgr._enable_graph_state_canary.item()), 1)
        self.assertTrue(torch.equal(records, intact))
        self.assertEqual(int(v_idx.item()), 0)
        self.assertEqual(mgr.device_verified_count, 0)
        self.assertEqual(mgr.device_sealed_count, 2)
        from sglang.srt.mem_cache.decode_tracking import (
            DecodeBoundaries,
            DecodeTracking,
        )

        sched_batch = NS(
            reqs=[req_a, req_b],
            forward_mode=ForwardMode.DECODE,
            seq_lens_cpu=torch.tensor([2, 2], dtype=torch.int64),
            mamba_track_mask=torch.zeros(2, dtype=torch.bool, device=device),
            decode_tracking=None,
        )
        self.assertIsNone(mgr.build_batch_info(sched_batch).has_any_track)
        for mask, expected in [
            ((False,), None),
            ((False, True), True),
            ((False, False), False),
        ]:
            sched_batch.decode_tracking = DecodeTracking(
                (0, 0), DecodeBoundaries(mask, steps=(1, 1), lazy=True)
            )
            fb.state_canary_batch_info = mgr.build_batch_info(sched_batch)
            self.assertIs(fb.state_canary_batch_info.has_any_track, expected)
        mgr.prepare_before_graph_decode_replay(
            fb, req_to_token_pool=pool, full_band_labels=labels
        )
        self.assertIn(2, mgr._non_default_req_slots)
        self.assertEqual(int(mgr._req_domain_table[2].item()), lora_dom)
        graph.replay()
        mgr.complete_after_graph_decode_replay(fb, full_band_labels=labels)
        torch.cuda.synchronize()
        self.assertEqual(int(v_idx.item()), 0)
        self.assertEqual(mgr.device_verified_count, 2)
        # Neither disabled warmup nor padding is a submitted check.
        self.assertEqual(mgr.async_outcomes.sum(dim=0).tolist(), [2, 0, 0])
        # 2 initial seals + 2 in-graph seals = 4.
        self.assertEqual(mgr.device_sealed_count, 4)

        # Now corrupt live conv bytes on slot 3 and replay step 2 -> MUST detect!
        labels_i64[12] = torch.tensor(
            [103, 2, to_signed_int64(canary_chain_extend_hash(h1_a, 102, 1)), 0],
            dtype=torch.int64,
            device=device,
        )
        labels_i64[22] = torch.tensor(
            [204, 2, to_signed_int64(canary_chain_extend_hash(h1_b, 203, 1)), 0],
            dtype=torch.int64,
            device=device,
        )
        req_to_token[1, 2] = 12
        req_to_token[2, 2] = 22
        g_sl.copy_(torch.tensor([3, 3, 0, 0], dtype=torch.int32, device=device))
        g_out_loc.copy_(torch.tensor([12, 22, 0, 0], dtype=torch.int64, device=device))
        g_ids.copy_(torch.tensor([103, 204, 0, 0], dtype=torch.int64, device=device))
        g_pos.copy_(torch.tensor([2, 2, 0, 0], dtype=torch.int64, device=device))
        # Shrink the live batch, migrate the working state and leave the
        # old slot corrupted. Only the remapped live slot should be checked.
        req_to_mamba[1] = 7
        g_rpi[1] = 0
        # A real request without verifiable evidence still counts as skipped.
        g_rpi[2] = 4
        mgr._req_unverif_table[4] = 1
        for table in (records, conv, ssm):
            table[7].copy_(table[3])
        conv[3, 0, 0] += 7.0
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(int(v_idx.item()), 0)
        self.assertEqual(mgr.device_verified_count, 3)
        self.assertEqual(mgr.async_outcomes.sum(dim=0).tolist(), [3, 0, 1])
        self.assertEqual(mgr.device_sealed_count, 5)
        records[7].copy_(records[3])
        conv[7, 0, 0] += 7.0  # corrupt the newly selected slot
        graph.replay()
        torch.cuda.synchronize()
        self.assertGreater(int(v_idx.item()), 0)

        with (
            self.assertRaisesRegex(RuntimeError, "capture failed"),
            owner.suspend_checks_for_graph_capture(),
        ):
            owner._graph_decode_state_captured = True
            owner._active_capture_decode_state_bs = 4
            raise RuntimeError("capture failed")
        self.assertFalse(owner.graph_decode_state_captured)
        self.assertEqual(owner._active_capture_decode_state_bs, 0)
        self.assertEqual(flag_ptr, mgr._enable_graph_state_canary.data_ptr())
        self.assertEqual(int(mgr._enable_graph_state_canary.item()), 1)

    def test_chunked_4way_ilp_state_digest_matches_reference_bit_for_bit(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from sglang.kernels.ops.kv_canary.state import (
            StateEntryDescriptor,
            StateEntryDeviceTable,
            compute_state_entry_meta_hash,
            launch_state_canary_seal_kernel,
            launch_state_canary_verify_kernel,
        )
        from sglang.kernels.ops.kv_canary.state_ref import (
            launch_state_canary_seal_torch_reference,
        )

        device = torch.device("cuda")
        # Exercise small (<32KiB), exact multi-chunk (128KiB), and odd unaligned tail (70003B).
        shapes = [(6, 515), (6, 131072), (6, 70003)]
        entries = []
        for idx, shp in enumerate(shapes):
            t = torch.randint(0, 255, shp, dtype=torch.uint8, device=device)
            entries.append(
                StateEntryDescriptor(
                    role="ssm" if idx > 0 else "conv",
                    stream_idx=0,
                    layer_id=idx,
                    tensor=t,
                    slice_axis=0,
                    conv_shard_groups=None,
                    meta_hash=compute_state_entry_meta_hash(
                        role="ssm" if idx > 0 else "conv",
                        stream_idx=0,
                        layer_id=idx,
                        shape_per_slot=shp[1:],
                        dtype_str=str(t.dtype),
                        slice_axis=0,
                        conv_shard_groups=None,
                    ),
                )
            )
        table = StateEntryDeviceTable.from_entries(entries, device=device)
        # 1 + ceil(131072/chunk) + ceil(70003/chunk) digest chunks across the 3 logical entries.
        from sglang.kernels.ops.kv_canary.state_ref import STATE_DIGEST_CHUNK_BYTES

        expected_chunks = sum(
            max(1, (shp[1] + STATE_DIGEST_CHUNK_BYTES - 1) // STATE_DIGEST_CHUNK_BYTES)
            for shp in shapes
        )
        self.assertEqual(table.num_digest_chunks, expected_chunks)
        slots = torch.tensor([1, 2, 4], dtype=torch.int64, device=device)
        tags = torch.tensor([11111, 22222, 44444], dtype=torch.int64, device=device)
        rec_cuda = torch.zeros((6, 2), dtype=torch.int64, device=device)
        rec_ref = torch.zeros((6, 2), dtype=torch.int64, device=device)
        launch_state_canary_seal_kernel(
            records=rec_cuda,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table,
            shard_layout_hash=0x987654321ABCDEF,
        )
        launch_state_canary_seal_torch_reference(
            records=rec_ref,
            slots=slots,
            expected_prefix_tags=tags,
            entry_tensors=table.tensors,
            entry_meta_hashes=table.meta_hashes_host,
            shard_layout_hash=0x987654321ABCDEF,
        )
        self.assertTrue(torch.equal(rec_cuda, rec_ref))
        # Flip last tail byte of odd 70003B entry in slot 4 -> MUST catch!
        entries[2].tensor[4, -1] ^= 1
        out_fail = torch.zeros((3,), dtype=torch.int64, device=device)
        launch_state_canary_verify_kernel(
            records=rec_cuda,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table,
            shard_layout_hash=0x987654321ABCDEF,
            out_fail_bits=out_fail,
        )
        self.assertEqual(out_fail[0].item(), 0)
        self.assertEqual(out_fail[1].item(), 0)
        self.assertNotEqual(out_fail[2].item(), 0)

    def test_fused_multicta_state_verify_seal_high_chunks_and_self_reset(self) -> None:
        """Verify last-CTA atomic completion fused verify/seal across >128 chunks
        (multi-tile __ldcg fold), inactive/missing/OOB slots, repeated replays
        with self-resetting slot_done counters, and inline label tag derivation."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from sglang.kernels.ops.kv_canary.consts import (
            CANARY_FIELDS_PER_SLOT,
            STATE_TAG_MISSING_EVIDENCE,
            VIOLATION_FIELDS,
            canary_chain_initial_hash,
            to_signed_int64,
        )
        from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES
        from sglang.kernels.ops.kv_canary.state import (
            StateEntryDescriptor,
            StateEntryDeviceTable,
            compute_role_hash,
            compute_state_entry_meta_hash,
            launch_state_canary_derive_tags_from_labels_kernel,
            launch_state_canary_seal_kernel,
            launch_state_canary_verify_kernel,
        )
        from sglang.kernels.ops.kv_canary.state_ref import (
            STATE_DIGEST_CHUNK_BYTES,
            launch_state_canary_seal_torch_reference,
        )

        device = torch.device("cuda")
        # 5 tensors of 40 chunks each = 200 chunks (exercises multi-tile fold > 128).
        entries = []
        for idx in range(5):
            t = torch.randint(
                0,
                255,
                (6, 40 * STATE_DIGEST_CHUNK_BYTES),
                dtype=torch.uint8,
                device=device,
            )
            entries.append(
                StateEntryDescriptor(
                    role="ssm",
                    stream_idx=0,
                    layer_id=idx,
                    tensor=t,
                    slice_axis=0,
                    conv_shard_groups=None,
                    meta_hash=compute_state_entry_meta_hash(
                        role="ssm",
                        stream_idx=0,
                        layer_id=idx,
                        shape_per_slot=(40 * STATE_DIGEST_CHUNK_BYTES,),
                        dtype_str=str(t.dtype),
                        slice_axis=0,
                        conv_shard_groups=None,
                    ),
                )
            )
        table = StateEntryDeviceTable.from_entries(entries, device=device)
        self.assertEqual(table.num_digest_chunks, 200)

        slots = torch.tensor([1, 2, 0, 3, 99], dtype=torch.int64, device=device)
        tags = torch.tensor(
            [1111, 2222, 0, STATE_TAG_MISSING_EVIDENCE, 5555],
            dtype=torch.int64,
            device=device,
        )
        slot_done = torch.zeros((5,), dtype=torch.int32, device=device)
        rec_fused = torch.zeros((6, 2), dtype=torch.int64, device=device)
        rec_ref = torch.zeros((6, 2), dtype=torch.int64, device=device)
        vring = torch.zeros((16, VIOLATION_FIELDS), dtype=torch.int64, device=device)
        vidx = torch.zeros((1,), dtype=torch.int32, device=device)
        krun = torch.zeros((1,), dtype=torch.int64, device=device)
        aout = torch.zeros((3,), dtype=torch.int64, device=device)

        launch_state_canary_seal_kernel(
            records=rec_fused,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table,
            shard_layout_hash=0x123456789ABCDEF,
            violation_ring=vring,
            violation_write_index=vidx,
            slot_done=slot_done,
        )
        # slot_done MUST self-reset to 0 after every replay!
        self.assertEqual(slot_done.cpu().tolist(), [0, 0, 0, 0, 0])
        self.assertEqual(int(vidx.item()), 2)  # slot 3 missing + slot 99 OOB

        launch_state_canary_seal_torch_reference(
            records=rec_ref,
            slots=slots[:2],
            expected_prefix_tags=tags[:2],
            entry_tensors=table.tensors,
            entry_meta_hashes=table.meta_hashes_host,
            shard_layout_hash=0x123456789ABCDEF,
        )
        self.assertTrue(torch.equal(rec_fused[:3], rec_ref[:3]))

        # Repeated fused verify calls (verify self-resetting slot_done + exact async counts).
        for rep in range(3):
            out_fail = torch.full((5,), -1, dtype=torch.int64, device=device)
            launch_state_canary_verify_kernel(
                records=rec_fused,
                slots=slots,
                expected_prefix_tags=tags,
                entry_table=table,
                shard_layout_hash=0x123456789ABCDEF,
                out_fail_bits=out_fail,
                kernel_run_counter=krun,
                async_outcomes_row=aout,
                slot_done=slot_done,
            )
            self.assertEqual(slot_done.cpu().tolist(), [0, 0, 0, 0, 0])
            self.assertEqual(out_fail[:3].cpu().tolist(), [0, 0, 0])
            self.assertNotEqual(int(out_fail[3].item()), 0)
            self.assertNotEqual(int(out_fail[4].item()), 0)
            self.assertEqual(int(krun.item()), rep + 1)
        # 3 reps x (2 verified, 2 failed, 1 skipped).
        self.assertEqual(aout.cpu().tolist(), [6, 6, 3])

        labels = torch.zeros((8, LABEL_BYTES), dtype=torch.uint8, device=device)
        labels_i64 = labels.view(torch.int64).view(8, CANARY_FIELDS_PER_SLOT)
        h0 = canary_chain_initial_hash()
        labels_i64[4, 0] = 77
        labels_i64[4, 1] = 0
        labels_i64[4, 2] = to_signed_int64(h0)
        out_tags = torch.zeros((2,), dtype=torch.int64, device=device)
        rec_inline = torch.zeros((6, 2), dtype=torch.int64, device=device)
        launch_state_canary_derive_tags_from_labels_kernel(
            canary_buf=labels,
            kv_slots=torch.tensor([4, 4], dtype=torch.int64, device=device),
            seq_lens=torch.tensor([1, 1], dtype=torch.int64, device=device),
            domain_hashes=torch.tensor([123, 456], dtype=torch.int64, device=device),
            active_mask=torch.tensor([1, 0], dtype=torch.uint8, device=device),
            enable_flag=torch.tensor([1], dtype=torch.int32, device=device),
            role_hash=compute_role_hash("mamba_slot"),
            out_tags=out_tags,
        )
        launch_state_canary_seal_kernel(
            expected_prefix_tags=out_tags,
            records=rec_inline,
            slots=torch.tensor([1, 2], dtype=torch.int64, device=device),
            entry_table=table,
            shard_layout_hash=0x123456789ABCDEF,
            slot_done=slot_done[:2],
        )
        self.assertEqual(slot_done[:2].cpu().tolist(), [0, 0])
        self.assertNotEqual(int(out_tags[0].item()), 0)
        self.assertEqual(int(out_tags[1].item()), 0)
        self.assertEqual(int(rec_inline[1, 0].item()), int(out_tags[0].item()))
        self.assertEqual(int(rec_inline[2, 0].item()), 0)
        # Verify inline-sealed slot 1 passes cleanly and detects 1-byte flip!
        out_fail_1 = torch.zeros((1,), dtype=torch.int64, device=device)
        launch_state_canary_verify_kernel(
            records=rec_inline,
            slots=torch.tensor([1], dtype=torch.int64, device=device),
            expected_prefix_tags=out_tags[:1],
            entry_table=table,
            shard_layout_hash=0x123456789ABCDEF,
            out_fail_bits=out_fail_1,
            slot_done=slot_done[:1],
        )
        self.assertEqual(int(out_fail_1[0].item()), 0)
        entries[4].tensor[1, -1] ^= 1
        launch_state_canary_verify_kernel(
            records=rec_inline,
            slots=torch.tensor([1], dtype=torch.int64, device=device),
            expected_prefix_tags=out_tags[:1],
            entry_table=table,
            shard_layout_hash=0x123456789ABCDEF,
            out_fail_bits=out_fail_1,
            slot_done=slot_done[:1],
        )
        self.assertNotEqual(int(out_fail_1[0].item()), 0)

    def test_expected_prefix_fast_path_matches_python_for_list_tuple_and_outputs(
        self,
    ) -> None:
        from array import array

        import numpy as np

        from sglang.kernels.ops.kv_canary.consts import (
            canary_chain_extend_hash,
            canary_chain_initial_hash,
        )

        prompt_list = [1000 + i * 7 for i in range(512)]
        outputs_list = [50000 + i * 13 for i in range(96)]

        # Pure-Python ground truth.
        ref = canary_chain_initial_hash()
        all_toks = prompt_list + outputs_list
        for pos, tok in enumerate(all_toks):
            ref = canary_chain_extend_hash(ref, tok, pos)

        for seq_obj in (
            prompt_list,
            tuple(prompt_list),
            array("q", prompt_list),
            np.asarray(prompt_list, dtype=np.int64),
            torch.tensor(prompt_list, dtype=torch.int64),
        ):
            ep = ExpectedPrefix()
            got_mid = ep.through(seq_obj, outputs_list, 256)
            got_end = ep.through(seq_obj, outputs_list, len(all_toks))
            self.assertEqual(got_end, ref)
            self.assertEqual(ep.length, len(all_toks))
            # Check rolling history hit for pre-extend point (256 -> 512).
            ref_mid = canary_chain_initial_hash()
            for pos in range(256):
                ref_mid = canary_chain_extend_hash(ref_mid, prompt_list[pos], pos)
            self.assertEqual(got_mid, ref_mid)

        # Out-of-range int64 cleanly falls back to Python loop without crashing.
        huge = [1 << 63] * 40
        ep_huge = ExpectedPrefix()
        got_huge = ep_huge.through(huge, [], 40)
        ref_huge = canary_chain_initial_hash()
        for pos, tok in enumerate(huge):
            ref_huge = canary_chain_extend_hash(ref_huge, tok, pos)
        self.assertEqual(got_huge, ref_huge)


if __name__ == "__main__":
    unittest.main()
