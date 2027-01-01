"""Preserve label ownership for same-kind bands."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
)
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.srt.kv_canary import endpoint as endpoint_module
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    DEFAULT_DEVICE,
    add_unified_child,
    make_forward_batch,
    make_req_to_token_pool,
    make_unified_radix_cache,
)
from sglang.test.kv_canary.runner_test_base import make_config, make_perturb_config
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="extra-a", runner_config="1-gpu-small")


class TestTwoWindowBandDispatch(CustomTestCase):
    def setUp(self) -> None:
        self.device = DEFAULT_DEVICE

    def test_two_swa_bands_dispatch_strictly_by_band_index(self) -> None:
        """Two same-kind SWA bands must never cross-launch during HEAD, TAIL,
        SWEEP, or fake-transfer prompt stamping."""
        band_a = CanaryBand(
            kind=PoolKind.SWA,
            labels=torch.zeros(
                16, CANARY_SLOT_BYTES, dtype=torch.uint8, device=self.device
            ),
            real_kv_sources=(),
            kv_token_id_vs_position_offset=0,
            sub_pool="swa_short",
            swa_index_lut=torch.arange(16, dtype=torch.int64, device=self.device),
        )
        band_b = CanaryBand(
            kind=PoolKind.SWA,
            labels=torch.zeros(
                16, CANARY_SLOT_BYTES, dtype=torch.uint8, device=self.device
            ),
            real_kv_sources=(),
            kv_token_id_vs_position_offset=0,
            sub_pool="swa_long",
            swa_index_lut=torch.arange(16, dtype=torch.int64, device=self.device),
        )
        req_pool = make_req_to_token_pool(device=self.device, max_reqs=4, max_seq_len=8)

        class _TwoSwaBackend:
            def physical_rows(self, batch, *, sub_pool="full"):
                ids = req_pool.req_to_token.index_select(
                    0, batch.req_pool_indices.long()
                )
                return PhysicalRows.table(ids, 1, batch.out_cache_loc)

        manager = CanaryManager(
            backend_provider=_TwoSwaBackend,
            config=make_config(sweep_interval=1),
            perturb_config=make_perturb_config(),
            bands=(band_a, band_b),
            device=self.device,
            req_to_token_pool=req_pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=16,
                per_forward_write_req_capacity=2,
                per_forward_write_entry_capacity=8,
            ),
            swa_window_size=4,
        )

        verify_calls: list[tuple[CanaryLaunchTag, int]] = []
        write_calls: list[tuple[CanaryLaunchTag, int]] = []

        def record_verify(**kwargs):
            ctx = kwargs["context"]
            verify_calls.append((ctx.kernel_kind, ctx.canary_buf.data_ptr()))

        def record_write(**kwargs):
            ctx = kwargs["context"]
            write_calls.append((ctx.kernel_kind, ctx.canary_buf.data_ptr()))

        ptr_a = band_a.labels.data_ptr()
        ptr_b = band_b.labels.data_ptr()
        self.assertNotEqual(ptr_a, ptr_b)

        with (
            patch.object(endpoint_module, "launch_canary_verify_kernel", record_verify),
            patch.object(endpoint_module, "launch_canary_write_kernel", record_write),
        ):
            fb = make_forward_batch(self.device, bs=1, seq_lens_list=(1,))
            with manager.with_ops_outside_graph(
                single_forward_indices=[0], maybe_inaccurate_forward_batch=fb
            ):
                with manager.with_active_single_forward_manager(0):
                    pre = manager.pre_ops_maybe_inside_graph(fb)
                    manager.post_ops_maybe_inside_graph(fb, pre)

            self.assertEqual(
                verify_calls,
                [
                    (CanaryLaunchTag.HEAD_SWA, ptr_a),
                    (CanaryLaunchTag.HEAD_SWA, ptr_b),
                    (CanaryLaunchTag.TAIL_SWA, ptr_a),
                    (CanaryLaunchTag.TAIL_SWA, ptr_b),
                ],
            )
            self.assertEqual(
                write_calls,
                [
                    (CanaryLaunchTag.HEAD_SWA, ptr_a),
                    (CanaryLaunchTag.HEAD_SWA, ptr_b),
                    (CanaryLaunchTag.TAIL_SWA, ptr_a),
                    (CanaryLaunchTag.TAIL_SWA, ptr_b),
                ],
            )

            # Sweep also dispatches strictly one sweep endpoint per band.
            verify_calls.clear()
            cache = make_unified_radix_cache((ComponentType.FULL, ComponentType.SWA))
            cache.req_to_token_pool = req_pool
            add_unified_child(cache, [1, 2], swa_value=[1, 2], device=self.device)
            manager.attach_radix_cache(cache)
            manager._sweep_orchestrator.maybe_run_sweep()
            self.assertEqual(
                verify_calls,
                [
                    (CanaryLaunchTag.SWEEP_SWA, ptr_a),
                    (CanaryLaunchTag.SWEEP_SWA, ptr_b),
                ],
            )

            # Fake-transfer prompt stamping writes each band's own endpoints once.
            write_calls.clear()
            slots = torch.tensor([1, 2, 3], dtype=torch.int64, device=self.device)
            manager.stamp_prompt_rows(
                input_ids=[10, 11, 12],
                first_output_id=13,
                slots=slots,
                committed_prefix=0,
                retained_from={},
            )
            self.assertEqual(
                write_calls,
                [
                    (CanaryLaunchTag.HEAD_SWA, ptr_a),
                    (CanaryLaunchTag.TAIL_SWA, ptr_a),
                    (CanaryLaunchTag.HEAD_SWA, ptr_b),
                    (CanaryLaunchTag.TAIL_SWA, ptr_b),
                ],
            )


if __name__ == "__main__":
    unittest.main()
