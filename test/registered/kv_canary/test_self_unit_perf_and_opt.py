"""Unit tests for KV canary optimizations and benchmark parity."""

from __future__ import annotations

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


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
        self.assertTrue(
            all(
                tag.canary_pass in (bw.CanaryPass.HEAD, bw.CanaryPass.TAIL)
                for tag in bw._SERVING_WRITE_TAGS
            )
        )


if __name__ == "__main__":
    unittest.main()
