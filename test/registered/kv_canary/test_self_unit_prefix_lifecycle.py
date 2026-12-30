"""Standalone prefix-checker overlapping lifecycle tests (no PD admission imports)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS

import torch

from sglang.kernels.ops.kv_canary.consts import (
    CANARY_FIELD_PREV_HASH,
    RealKvHashMode,
    canary_chain_extend_hash,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.metrics import CanaryMetricsSink
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.prefix import ExpectedPrefix, PrefixChecker
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.runner_test_base import make_prefix_req
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_band(*, device: torch.device, kind: PoolKind, sub_pool: str) -> CanaryBand:
    labels = torch.zeros((64, LABEL_BYTES), dtype=torch.uint8, device=device)
    return CanaryBand(
        kind=kind,
        labels=labels,
        real_kv_sources=(),
        kv_token_id_vs_position_offset=0,
        sub_pool=sub_pool,
    )


class TestOverlappingPrefixLifecycle(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA stream")
    def test_overlapping_two_step_two_band_prefix_lifecycle_truncation_and_mismatch_controls(
        self,
    ):
        """Exercise launch -> delayed result 1 -> overlapping step 2 -> CPU commit
        truncation, zero-retention stop, retraction, selected vs discarded hash
        corruption, and clean idle drain across two bands."""
        device = _device()
        full_band = _make_band(device=device, kind=PoolKind.FULL, sub_pool="full")
        swa_band = _make_band(device=device, kind=PoolKind.SWA, sub_pool="swa")
        req_pool = NS(
            size=8,
            row_width=32,
            req_to_token=torch.zeros((8, 32), dtype=torch.int32, device=device),
        )
        mgr = CanaryManager(
            config=CanaryConfig(
                mode=CanaryMode.RAISE,
                ring_capacity=16,
                sweep_interval=0,
                real_kv_hash_mode=RealKvHashMode.NONE,
                enable_write_input_assert=False,
                enable_verify_token_assert=False,
                stats_print_every_n_steps=0,
            ),
            perturb_config=PerturbConfig(
                req_to_token_prob=0.0,
                real_kv_used_prob=0.0,
                real_kv_unused_cache_prob=0.0,
                real_kv_post_forward_prob=0.0,
                target_group_kind=None,
                warmup_steps=0,
            ),
            bands=(full_band, swa_band),
            device=device,
            req_to_token_pool=req_pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=128,
                per_forward_write_req_capacity=8,
                per_forward_write_entry_capacity=128,
            ),
        )
        sink = CanaryMetricsSink()
        checker = PrefixChecker(mgr, (0, 0), metrics_sink=sink)

        r0 = make_prefix_req("r0", [1, 2], outputs=[3])
        r1 = make_prefix_req("r1", [10, 20], outputs=[21])
        r2 = make_prefix_req("r2", [30, 40], outputs=[41])
        batch1 = NS(
            launched_reqs=[r0, r1, r2],
            forward_mode=NS(
                is_prebuilt=lambda: False, is_idle=lambda: False, is_decode=lambda: True
            ),
            spec_algorithm=NS(is_none=lambda: False),
            forward_iter=1,
            seq_lens_cpu=None,
        )
        step1 = checker.launch(batch1)
        self.assertIsNotNone(step1)
        self.assertEqual(checker._pending_lanes, 3)

        width = 3
        blocks1 = [[3, 4, 5], [21, 22, 23], [41, 42, 43]]
        prompts1 = [[1, 2], [10, 20], [30, 40]]
        for band_i, band in enumerate((full_band, swa_band)):
            l64 = band.labels.view(torch.int64).view(-1, 4)
            slots = []
            nxt = 1 + band_i * 16
            for lane in range(3):
                h = ExpectedPrefix().through(prompts1[lane], [], len(prompts1[lane]))
                for j, tok in enumerate(blocks1[lane]):
                    s = nxt
                    nxt += 1
                    slots.append(s)
                    l64[s, CANARY_FIELD_PREV_HASH] = to_signed_int64(h)
                    h = canary_chain_extend_hash(h, tok, len(prompts1[lane]) + j)
                mgr._workspace.observations[band_i, lane, 0] = (
                    len(prompts1[lane]) + width
                )
                mgr._workspace.observations[band_i, lane, 1] = to_signed_int64(h)
            mgr._workspace.write_rows[band_i][: 3 * width].copy_(
                torch.tensor(slots, dtype=torch.int64, device=device)
            )
        mgr._candidate_width = width
        mgr._outer_step_counter = 1
        result = NS()
        checker.on_result_ready(NS(prefix_step=step1), result, async_copy=True)
        obs1 = result.prefix_observation
        self.assertIsNotNone(obs1)

        r3 = make_prefix_req("r3", [50, 51, 52], outputs=[53])
        batch2 = NS(
            launched_reqs=[r3],
            forward_mode=NS(
                is_prebuilt=lambda: False, is_idle=lambda: False, is_decode=lambda: True
            ),
            spec_algorithm=NS(is_none=lambda: True),
            forward_iter=2,
            seq_lens_cpu=torch.tensor([3], dtype=torch.int64),
        )
        step2 = checker.launch(batch2)
        self.assertEqual(checker._pending_lanes, 4)

        h3 = ExpectedPrefix().through([50, 51, 52], [], 3)
        for band_i in range(2):
            mgr._workspace.observations[band_i, 0, 0] = 3
            mgr._workspace.observations[band_i, 0, 1] = to_signed_int64(h3)
        mgr._candidate_width = 0
        mgr._outer_step_counter = 2
        result = NS()
        checker.on_result_ready(NS(prefix_step=step2), result, async_copy=True)
        obs2 = result.prefix_observation

        step1.output_starts = (1, 1, 1)
        r0.output_ids = [3, 4, 99]
        r1.output_ids = [21]
        r1.finished_len = 1
        r2.finished_reason = FINISH_ABORT("cancelled")

        obs1.wait_copy_done()
        obs1.pairs[0, 0, 4] ^= 0x123456
        checker.consume(
            NS(prefix_step=step1, launched_reqs=[r0, r1, r2]),
            NS(prefix_observation=obs1, accept_lens_cpu=[3, 2, 1]),
        )
        checker.consume(
            NS(prefix_step=step2, launched_reqs=[r3]),
            NS(prefix_observation=obs2, accept_lens_cpu=None),
        )
        self.assertEqual(checker._pending_lanes, 0)
        checker.drain()
        for b in range(2):
            self.assertEqual(checker.counters[b]["matched"], 3)
            self.assertEqual(checker.counters[b]["cancelled"], 1)
            self.assertEqual(checker.counters[b]["mismatched"], 0)

        for kind in ("selected_hash", "wrong_len"):
            with self.subTest(control=kind):
                r_bad = make_prefix_req(f"bad-{kind}", [70, 71], outputs=[72])
                b_bad = NS(
                    launched_reqs=[r_bad],
                    forward_mode=NS(
                        is_prebuilt=lambda: False,
                        is_idle=lambda: False,
                        is_decode=lambda: True,
                    ),
                    spec_algorithm=NS(is_none=lambda: True),
                    forward_iter=3,
                    seq_lens_cpu=torch.tensor([2], dtype=torch.int64),
                )
                s_bad = checker.launch(b_bad)
                hb = ExpectedPrefix().through([70, 71], [], 2)
                for band_i in range(2):
                    mgr._workspace.observations[band_i, 0, 0] = (
                        3 if kind == "wrong_len" else 2
                    )
                    mgr._workspace.observations[band_i, 0, 1] = to_signed_int64(
                        hb ^ (0x1 if kind == "selected_hash" else 0)
                    )
                mgr._outer_step_counter += 1
                result = NS()
                checker.on_result_ready(NS(prefix_step=s_bad), result, async_copy=True)
                o_bad = result.prefix_observation
                with self.assertRaises(RuntimeError):
                    checker.consume(
                        NS(prefix_step=s_bad, launched_reqs=[r_bad]),
                        NS(prefix_observation=o_bad, accept_lens_cpu=None),
                    )


if __name__ == "__main__":
    unittest.main()
