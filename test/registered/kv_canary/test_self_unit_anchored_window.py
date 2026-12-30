"""Check the oldest cached row read by a bidirectional FA4 draft block."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.kernels.ops.kv_canary.consts import (
    VIOLATION_FIELD_FAIL_REASON_BITS,
    VIOLATION_FIELD_KERNEL_KIND,
    VIOLATION_FIELD_SLOT_IDX,
    FailReason,
    RealKvHashMode,
)
from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
    RealKvSource,
)
from sglang.srt.kv_canary.api import effective_swa_window_size
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.gate import _runner_physical_row_refusals
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.layers.attention import flashattention_backend as flash_mod
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionBackend,
    FlashAttentionMetadata,
    anchored_window_prefix_len,
    anchored_window_start,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.fixtures import bind_iteration, make_req_to_token_pool
from sglang.test.kv_canary.runner_test_base import make_config, make_perturb_config
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=8, stage="extra-a", runner_config="1-gpu-small")


class _WindowBackend(FlashAttentionBackend):
    """Run the FA window policy and forward methods with test-owned KV pages."""

    def __init__(
        self,
        *,
        fa_impl_ver=4,
        use_mla=False,
        mxfp8_via_bf16=False,
        is_prefill_aware_swa=False,
        local_attn_builder=None,
        fa_skip_kv_cache=False,
    ):
        self.fa_impl_ver = fa_impl_ver
        self.use_mla = use_mla
        self.mxfp8_via_bf16 = mxfp8_via_bf16
        self.is_prefill_aware_swa = is_prefill_aware_swa
        self.local_attn_builder = local_attn_builder
        self.fa_skip_kv_cache = fa_skip_kv_cache


class _WrapperBackend(AttentionBackend):
    def __init__(self, children):
        self._children = list(children)

    def physical_rows(self, batch, *, sub_pool=IdSpaceKind.FULL):
        return self._children[0].physical_rows(batch, sub_pool=sub_pool)

    def window_capacity_children(self):
        return self._children


class _AnchoredDummyModel(nn.Module):
    def __init__(self, *, window_size: int, anchored: bool) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.window_anchor_at_start = anchored
        self.attn.sliding_window_size = window_size


class TestAnchoredWindowPolicyAndMath(CustomTestCase):
    def test_effective_swa_window_size_matches_anchored_bound_helper(self) -> None:
        normal_model = _AnchoredDummyModel(window_size=7, anchored=False)
        anchored_model = _AnchoredDummyModel(window_size=7, anchored=True)
        self.assertEqual(effective_swa_window_size(normal_model, 7), 7)
        self.assertEqual(
            effective_swa_window_size(anchored_model, 7),
            anchored_window_prefix_len(7),
        )
        self.assertEqual(effective_swa_window_size(anchored_model, 7), 8)
        starts = anchored_window_start(
            torch.tensor([16, 10, 5], dtype=torch.int32),
            torch.tensor([4, 4, 4], dtype=torch.int32),
            7,
        )
        # prefix_lens = [12, 6, 1]; start = max(0, prefix - 8) = [4, 0, 0]
        self.assertEqual(starts.tolist(), [4, 0, 0])

    def test_anchored_window_checks_each_draft_backend(self):
        fa4 = _WindowBackend()
        runner = SimpleNamespace(
            canary_manager=SimpleNamespace(_bands=[]),
            attn_backend=_WrapperBackend([fa4, fa4]),
            model=_AnchoredDummyModel(window_size=7, anchored=True),
            is_draft_worker=True,
            draft_attn_backend=SimpleNamespace(attn_backends=[fa4]),
        )
        self.assertEqual(_runner_physical_row_refusals(runner), [])
        runner.attn_backend.resolve = lambda mode: (
            fa4
            if mode.is_extend() and not mode.is_draft_extend_v2()
            else _WindowBackend(fa_impl_ver=3)
        )
        self.assertTrue(
            any(
                "DRAFT_EXTEND_V2" in msg and "requires FA4" in msg
                for msg in _runner_physical_row_refusals(runner)
            )
        )
        del runner.attn_backend.resolve
        for bad, message in (
            (_WindowBackend(fa_impl_ver=3), "requires FA4"),
            (_WindowBackend(use_mla=True), "unsupported on MLA"),
            (_WindowBackend(mxfp8_via_bf16=True), "mxfp8_via_bf16"),
            (_WindowBackend(is_prefill_aware_swa=True), "prefill-aware"),
            (_WindowBackend(local_attn_builder=True), "chunked local"),
            (_WindowBackend(fa_skip_kv_cache=True), "bypassing"),
            (_WrapperBackend([]), "requires FA4 MHA"),
        ):
            with self.subTest(expected=message):
                runner.draft_attn_backend.attn_backends = [
                    fa4,
                    _WrapperBackend([fa4, bad]),
                ]
                reasons = _runner_physical_row_refusals(runner)
                self.assertTrue(
                    any(
                        "draft step 1 child 1" in reason and message in reason
                        for reason in reasons
                    ),
                    reasons,
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for canary kernels")
    def test_anchored_window_boundary_with_fa4_and_nonidentity_paged_swa(
        self,
    ) -> None:
        """For a 12-token prefix and window_left=7, FA4 and the canary
        must agree on positions 3 (excluded, slot 23) and 4 (included, slot 36)."""
        device = torch.device("cuda")
        page_size = 4
        num_pages = 24
        num_slots = num_pages * page_size
        kv_heads, heads, head_dim = 2, 2, 64
        model = _AnchoredDummyModel(window_size=7, anchored=True)
        eff_window = effective_swa_window_size(model, 7)
        self.assertEqual(eff_window, 8)

        # Allocate paged [pages, page_size, kv_heads, head_dim] bfloat16 K/V cache
        # shared directly by both FlashAttentionBackend (FA4) and CanaryBand.
        torch.manual_seed(13)
        k_cache = torch.zeros(
            (num_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        v_cache = torch.zeros_like(k_cache)
        token_stride_bytes = kv_heads * head_dim * k_cache.element_size()
        swa_source = RealKvSource(
            tensor=k_cache.view(torch.uint8).view(
                num_pages, page_size * token_stride_bytes
            ),
            page_size=page_size,
            token_stride_bytes=token_stride_bytes,
            read_bytes_per_segment=token_stride_bytes,
        )
        swa_band = CanaryBand(
            kind=PoolKind.SWA,
            labels=torch.zeros(
                num_slots, CANARY_SLOT_BYTES, dtype=torch.uint8, device=device
            ),
            real_kv_sources=(swa_source,),
            kv_token_id_vs_position_offset=0,
            first_slot=page_size,
            swa_index_lut=torch.arange(num_slots, dtype=torch.int64, device=device),
            sub_pool=IdSpaceKind.SLIDING_WINDOW,
        )
        req_pool = make_req_to_token_pool(device=device, max_reqs=4, max_seq_len=32)

        # Real FlashAttentionBackend configured for FA4 MHA with non-identity SWA pages:
        # logical pages [0, 1, 2, 3] map to physical SWA pages [5, 9, 13, 17].
        phys_pages = [5, 9, 13, 17]
        swa_page_table = torch.tensor([phys_pages], dtype=torch.int32, device=device)
        full_page_table = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=device)

        backend = _WindowBackend()
        backend.device_capability = torch.cuda.get_device_capability()
        backend._anchor_window_cache = {}
        backend._anchor_first_layer = {}
        backend.page_size = page_size
        backend.num_splits = 1
        backend.decode_num_splits = 1
        backend.topk = 1
        backend.kv_cache_is_mxfp8 = False
        backend.use_sliding_window_kv_pool = True
        backend._decode_uses_static_max_seqlen_k = False
        backend.full_cg_prefill_metadata = None
        backend.prepare_paged_mha_query = lambda q, qr, kr, *_a, **_kw: (
            q,
            qr,
            kr,
            None,
            None,
        )
        backend._mxfp8_sf_kwargs = lambda *_a: {}
        backend.get_paged_mha_kv_cache = lambda _layer: (k_cache, v_cache)

        run_real_fa4 = backend.device_capability[0] >= 9
        if run_real_fa4:
            from sglang.kernels.ops.attention import flash_attention_v4 as fa4

            backend.flash_attn_with_kvcache = fa4.flash_attn_with_kvcache

        layer = SimpleNamespace(
            layer_id=0,
            window_anchor_at_start=True,
            sliding_window_size=7,
            num_splits=1,
            pack_gqa=False,
            out_dtype=torch.float32,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER_BIDIRECTIONAL,
            tp_q_head_num=heads,
            tp_k_head_num=kv_heads,
            tp_v_head_num=kv_heads,
            head_dim=head_dim,
            v_head_dim=head_dim,
            scaling=head_dim**-0.5,
            logit_cap=0,
        )

        manager = CanaryManager(
            backend_provider=lambda: backend,
            config=make_config(
                mode=CanaryMode.LOG,
                real_kv_hash_mode=RealKvHashMode.ALL,
                enable_verify_token_assert=False,
            ),
            perturb_config=make_perturb_config(),
            bands=(swa_band,),
            device=device,
            req_to_token_pool=req_pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=128,
                per_forward_write_req_capacity=2,
                per_forward_write_entry_capacity=32,
            ),
            swa_window_size=eff_window,
        )
        manager.mark_init_finished()
        log = manager._device_state.violation_log
        prefix_len = 12
        query = torch.randn((2, heads, head_dim), dtype=torch.bfloat16, device=device)
        slots = (swa_page_table[0].long() * page_size)[:, None] + torch.arange(
            page_size, device=device
        )
        slots = slots.flatten()[: prefix_len + 2]
        req_pool.req_to_token[1, : slots.numel()] = slots
        keys = torch.randn(
            (slots.numel(), kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        values = torch.randn_like(keys)
        k_rows = k_cache.flatten(0, 1)
        v_rows = v_cache.flatten(0, 1)

        def run(prefix, count):
            end = prefix + count
            stores = slots[prefix:end]

            def ints(*values):
                return torch.tensor(values, dtype=torch.int32, device=device)

            backend.forward_metadata = FlashAttentionMetadata(
                cache_seqlens_int32=ints(end),
                max_seq_len_q=count,
                max_seq_len_k=num_slots,
                cu_seqlens_q=ints(0, count),
                cu_seqlens_k=ints(0, end),
                page_table=full_page_table,
                swa_page_table=swa_page_table,
                swa_out_cache_loc=stores,
            )
            positions = torch.arange(prefix, end, device=device)
            batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                batch_size=1,
                spec_info=None,
                req_pool_indices=ints(1).long(),
                seq_lens=ints(end),
                extend_prefix_lens=ints(prefix),
                extend_seq_lens=ints(count),
                extend_num_tokens=count,
                global_num_token_non_padded_cpu=count,
                input_ids=positions + 100,
                positions=positions,
                out_cache_loc=stores,
            )
            bind_iteration(batch, req_pool.req_to_token)
            out = None
            with (
                manager.with_ops_outside_graph(
                    single_forward_indices=[0], maybe_inaccurate_forward_batch=batch
                ),
                manager.with_active_single_forward_manager(0),
            ):
                pre = manager.pre_ops_maybe_inside_graph(batch)
                k_rows[stores] = keys[prefix:end]
                v_rows[stores] = values[prefix:end]
                if prefix and run_real_fa4:
                    with patch.object(flash_mod, "is_cp_active", return_value=False):
                        out = backend.forward_extend(
                            query, None, None, layer, batch, save_kv_cache=False
                        )
                manager.post_ops_maybe_inside_graph(batch, pre)
            manager.drain()
            return out

        run(0, prefix_len)
        clean = run(prefix_len, 2)
        self.assertEqual(log.violation_write_index.item(), 0)
        # The boundary falls between different physical pages.
        excluded = int(slots[3].item())
        k_rows[excluded].add_(5.0)
        outside = run(prefix_len, 2)
        self.assertEqual(log.violation_write_index.item(), 0)
        if run_real_fa4:
            self.assertTrue(torch.equal(clean, outside))

        k_rows[excluded].copy_(keys[3])
        included = int(slots[4].item())
        k_rows[included].add_(5.0)
        inside = run(prefix_len, 2)
        records = log.violation_ring[: log.violation_write_index.item()].tolist()
        self.assertTrue(
            any(
                r[VIOLATION_FIELD_SLOT_IDX] == included
                and r[VIOLATION_FIELD_KERNEL_KIND] == CanaryLaunchTag.TAIL_SWA
                and r[VIOLATION_FIELD_FAIL_REASON_BITS]
                & FailReason.VERIFY_REAL_KV_HASH_MISMATCH
                for r in records
            ),
            records,
        )
        if run_real_fa4:
            self.assertFalse(torch.equal(clean, inside))


if __name__ == "__main__":
    unittest.main()
