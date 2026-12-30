"""Unit tests for KV canary benchmark repair, fused candidate gather,
async non-overlap prefix observation, and detection-preserving draft
verify striding."""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS

import torch

from sglang.kernels.ops.kv_canary.consts import (
    CANARY_FIELD_PREV_HASH,
)
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES
from sglang.kernels.ops.kv_canary.plan.offsets_kernel import (
    gather_fixed_candidate_hashes,
    gather_ragged_candidate_hashes,
)
from sglang.srt.environ import envs
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


class TestDraftVerifyStride(CustomTestCase):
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


if __name__ == "__main__":
    unittest.main()
