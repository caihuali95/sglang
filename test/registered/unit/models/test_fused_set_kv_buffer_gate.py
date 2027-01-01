"""Fused RoPE + KV store: the attention layer skips its own store only when
RoPE wrote K/V."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

import torch

from sglang.srt.layers import radix_attention
from sglang.srt.layers.attention import fused_set_kv_buffer
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_P16 = dict(page_size=16, full_tokens=64 * 16, swa_tokens=64 * 16)


def _unified_pool(**geometry):
    setup_allocator_context()
    return build_unified_bundle(UnifiedGeometry(**geometry, **_P16)).token_to_kv_pool


_DIM = 4


def _cuda_gate(pool) -> bool:
    with (
        patch.object(fused_set_kv_buffer, "_is_hip", False),
        patch.object(fused_set_kv_buffer, "_is_cuda", True),
        patch.object(
            fused_set_kv_buffer,
            "get_parallel",
            return_value=SimpleNamespace(dcp_enabled=False),
        ),
        patch.object(fused_set_kv_buffer, "get_token_to_kv_pool", return_value=pool),
        patch.object(fused_set_kv_buffer, "is_cp_active", return_value=False),
    ):
        return fused_set_kv_buffer.enable_fused_set_kv_buffer(
            SimpleNamespace(dcp_kv_mask=None)
        )


class TestCudaFusedStoreGate(CustomTestCase):
    def test_cuda_writes_fused_only_where_a_token_is_one_row(self):
        """Regression: the CUDA store viewed a static HND pool's
        [pages, heads, page_size, dim] buffer as one row per page, while the
        write ids are token slots. Unified token-major rows stay fused."""
        pools = {
            layout: MHATokenToKVPool(
                size=28,
                page_size=4,
                dtype=torch.bfloat16,
                head_num=2,
                head_dim=8,
                layer_num=1,
                device="cpu",
                enable_memory_saver=False,
                enable_alt_stream=False,
                kv_cache_layout=layout,
            )
            for layout in ("nhd", "hnd")
        }
        pools["unified"] = _unified_pool(
            chain="mamba",
            full_layer_ids=(0,),
            state_layer_ids=(1,),
            kv_cache_dtype=torch.bfloat16,
        )
        for name, fused in (("nhd", True), ("hnd", False), ("unified", True)):
            with self.subTest(pool=name):
                self.assertEqual(pools[name].layer_router.flat_token_rows, fused)
                self.assertEqual(_cuda_gate(pools[name]), fused)


def _hip_gate(pool, dcp_kv_mask=None) -> bool:
    with (
        patch.object(fused_set_kv_buffer, "_is_hip", True),
        patch.object(fused_set_kv_buffer, "_is_cuda", False),
        patch.object(
            fused_set_kv_buffer,
            "get_parallel",
            return_value=SimpleNamespace(dcp_enabled=False),
        ),
        patch.object(fused_set_kv_buffer, "get_token_to_kv_pool", return_value=pool),
    ):
        return fused_set_kv_buffer.enable_fused_set_kv_buffer(
            SimpleNamespace(dcp_kv_mask=dcp_kv_mask)
        )


class TestPagedOnlyRows(CustomTestCase):
    def test_a_layout_without_flat_rows_stores_through_the_pool(self):
        """The fused store writes a row at its slot in the flat buffer, which a
        layout whose rows are a region of each page does not have."""
        for paged_kv_only in (False, True):
            pool = SimpleNamespace(dtype=torch.bfloat16)
            pool.layer_router = KVLayerRouter.from_layer_maps(
                pool,
                [
                    (
                        IdSpaceKind.FULL,
                        SimpleNamespace(paged_kv_only=paged_kv_only),
                        {0: 0},
                    )
                ],
            )
            with self.subTest(paged_kv_only=paged_kv_only):
                self.assertEqual(pool.layer_router.paged_kv_only, paged_kv_only)
                self.assertEqual(pool.layer_router.flat_token_rows, not paged_kv_only)
                self.assertEqual(_cuda_gate(pool), not paged_kv_only)
                self.assertEqual(_hip_gate(pool), not paged_kv_only)


class TestRadixAttentionRopeStore(CustomTestCase):
    def _forward(self, positions, can_fuse, enabled):
        rope = MagicMock(
            side_effect=lambda pos, q, k, fused_set_kv_buffer_arg=None: (q, k)
        )
        rope.can_fuse_kv_store.return_value = can_fuse
        layer = radix_attention.RadixAttention(1, _DIM, 1.0, 1, 0, rotary_emb=rope)
        backend = MagicMock()
        q = k = v = torch.zeros(2, _DIM)
        with (
            patch.object(radix_attention, "get_attn_backend", return_value=backend),
            patch.object(
                radix_attention, "padded_extend_real_tokens", return_value=None
            ),
            patch.object(
                fused_set_kv_buffer, "enable_fused_set_kv_buffer", return_value=enabled
            ),
            patch.object(
                fused_set_kv_buffer,
                "create_fused_set_kv_buffer_arg",
                return_value=sentinel.fused_arg,
            ),
        ):
            layer(q, k, v, SimpleNamespace(), positions=positions)
        save_kv_cache = backend.forward.call_args.args[5]
        rope_arg = (
            rope.call_args.kwargs.get("fused_set_kv_buffer_arg")
            if rope.called
            else None
        )
        return rope.called, rope_arg, save_kv_cache

    def test_backend_skips_its_store_only_when_rope_writes_kv(self):
        positions = torch.arange(2)
        cases = [
            ((positions, True, True), (True, sentinel.fused_arg, False)),
            ((positions, False, True), (True, None, True)),
            ((positions, True, False), (True, None, True)),
            ((None, True, True), (False, None, True)),
        ]
        for args, expected in cases:
            with self.subTest(
                can_fuse=args[1], enabled=args[2], rope=args[0] is not None
            ):
                self.assertEqual(self._forward(*args), expected)


if __name__ == "__main__":
    unittest.main()
