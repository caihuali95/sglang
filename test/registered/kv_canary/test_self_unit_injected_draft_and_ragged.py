"""Tests for shared DFLASH & DSPARK injected-draft identity/byte verification,
async compact ragged verify gather, folded vs non-folded verify commit,
and staged admission."""

from __future__ import annotations

import unittest
from array import array
from types import SimpleNamespace as NS

import torch

from sglang.kernels.ops.kv_canary.consts import (
    CANARY_FIELD_PREV_HASH,
    CANARY_FIELD_TOKEN,
    UNBOUND_ROW,
    RealKvHashMode,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES
from sglang.kernels.ops.kv_canary.verify import RealKvSource
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.pd_labels import (
    label_state_entries,
    with_draft_labels,
)
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.plan_input import PlanInput
from sglang.srt.kv_canary.prefix import (
    ExpectedPrefix,
    PrefixChecker,
    PrefixStep,
)
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.runner.injected_draft import (
    InjectedDraftCanary,
    _resolve_band_write_rows,
)
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _test_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_draft_canary(
    *,
    device: torch.device,
    num_slots: int = 128,
    verify_capacity: int = 256,
    num_reqs: int = 8,
    row_width: int = 32,
    mode: CanaryMode = CanaryMode.RAISE,
    real_kv_hash_mode: RealKvHashMode = RealKvHashMode.ALL,
    swa_window_size: int = 0,
    with_swa_band: bool = False,
):
    k_cache = torch.zeros((num_slots, 32), dtype=torch.uint8, device=device)
    full_source = (
        (
            RealKvSource(
                tensor=k_cache,
                page_size=1,
                token_stride_bytes=32,
                read_bytes_per_segment=32,
                num_segments=1,
                segment_stride_bytes=32,
            ),
        )
        if real_kv_hash_mode is not RealKvHashMode.NONE
        else ()
    )
    full_band = CanaryBand(
        kind=PoolKind.FULL,
        labels=torch.zeros((num_slots, LABEL_BYTES), dtype=torch.uint8, device=device),
        real_kv_sources=full_source,
        kv_token_id_vs_position_offset=0,
        sub_pool="full",
    )
    bands: list[CanaryBand] = [full_band]
    swa_k_cache = None
    swa_lut = None
    if with_swa_band:
        swa_k_cache = torch.zeros((num_slots, 32), dtype=torch.uint8, device=device)
        swa_lut = torch.arange(num_slots, dtype=torch.int64, device=device)
        swa_source = (
            (
                RealKvSource(
                    tensor=swa_k_cache,
                    page_size=1,
                    token_stride_bytes=32,
                    read_bytes_per_segment=32,
                    num_segments=1,
                    segment_stride_bytes=32,
                ),
            )
            if real_kv_hash_mode is not RealKvHashMode.NONE
            else ()
        )
        bands.append(
            CanaryBand(
                kind=PoolKind.SWA,
                labels=torch.zeros(
                    (num_slots, LABEL_BYTES), dtype=torch.uint8, device=device
                ),
                real_kv_sources=swa_source,
                kv_token_id_vs_position_offset=0,
                sub_pool="swa",
                swa_index_lut=swa_lut,
            )
        )

    req_to_token = torch.zeros((num_reqs, row_width), dtype=torch.int32, device=device)
    req_pool = NS(size=num_reqs - 1, row_width=row_width, req_to_token=req_to_token)
    config = CanaryConfig(
        mode=mode,
        ring_capacity=32,
        sweep_interval=0,
        real_kv_hash_mode=real_kv_hash_mode,
        enable_write_input_assert=False,
        enable_verify_token_assert=False,
        stats_print_every_n_steps=0,
    )
    perturb = PerturbConfig(
        req_to_token_prob=0.0,
        real_kv_used_prob=0.0,
        real_kv_unused_cache_prob=0.0,
        real_kv_post_forward_prob=0.0,
        target_group_kind=None,
        warmup_steps=0,
    )
    mgr = CanaryManager(
        config=config,
        perturb_config=perturb,
        bands=tuple(bands),
        device=device,
        req_to_token_pool=req_pool,
        launch_capacities=CanaryLaunchCapacities(
            per_forward_verify_capacity=verify_capacity,
            per_forward_write_req_capacity=num_reqs,
            per_forward_write_entry_capacity=256,
        ),
        swa_window_size=swa_window_size,
        is_eagle_draft_decode=True,
        runner_label="draft",
    )
    mgr.mark_init_finished()
    injected = InjectedDraftCanary(draft_manager=mgr)
    mgr.attach_injected_draft(injected)
    return mgr, injected, k_cache, swa_k_cache, req_pool


def _make_req(
    *,
    rid: str,
    prompt: list[int],
    outputs: list[int] | None = None,
    finished_len: int | None = None,
    is_retracted: bool = False,
    retraction_count: int = 0,
):
    return NS(
        rid=rid,
        origin_input_ids=array("q", prompt),
        output_ids=list(outputs or ()),
        finished_len=finished_len,
        is_retracted=is_retracted,
        retraction_count=retraction_count,
        finished_reason=None,
        input_embeds=None,
        lora_id=None,
        extra_key=None,
        _user_cache_salt=None,
        bidir_prefix_len=-1,
        mm_cache_proof=None,
        media_prefix_identity=(),
        multimodal_inputs=None,
        canary_prefix=None,
    )


class TestTier1FixedColocatedInjectedDraft(CustomTestCase):
    def test_repeated_graph_preparation_skips_injected_draft_snapshots(self):
        mgr, *_ = _make_draft_canary(device=_test_device())
        batch = NS(batch_size=1)
        with mgr.with_active_single_forward_manager(0):
            for _ in range(2):  # Warmup and capture share the same manager.
                mgr.snapshot(batch)
                mgr.resolve(batch)

    def test_nonfinal_chunks_accepted_commits_exclude_transient_and_catch_draft_only_fault(
        self,
    ):
        """Fixed-width colocated DFLASH and DSPARK.
        - Enforces offset=0 (no EAGLE +1 shift).
        - Nonfinal prefill chunks chain cleanly into subsequent chunks.
        - Accepted decode commits exclude transient query rows [commit_len, block_size).
        - Draft-only KV byte corruption is caught on proposal forward BEFORE
          proposals are verified/rejected (even when all proposals are rejected)."""
        device = _test_device()
        mgr, injected, k_cache, _, req_pool = _make_draft_canary(device=device)

        # Populate req 1 with slots [1..12] and req 2 with slots [21..32].
        req_pool.req_to_token[1, :12] = torch.arange(
            1, 13, dtype=torch.int32, device=device
        )
        req_pool.req_to_token[2, :12] = torch.arange(
            21, 33, dtype=torch.int32, device=device
        )

        # Fill deterministic draft KV bytes for chunk 1 ([0..4)) and chunk 2 ([4..6)).
        gen = torch.Generator(device="cpu").manual_seed(11)
        k_cache[1:13].copy_(
            torch.randint(1, 255, (12, 32), generator=gen, dtype=torch.uint8)
        )
        k_cache[21:33].copy_(
            torch.randint(1, 255, (12, 32), generator=gen, dtype=torch.uint8)
        )

        # Prefill chunk 1 (nonfinal): req 1 tokens [100..103] at positions [0..3],
        # req 2 tokens [200..203] at positions [0..3].
        injected.commit_prefill_rows(
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([0, 0], dtype=torch.int64, device=device),
            extend_lens=torch.tensor([4, 4], dtype=torch.int64, device=device),
            input_ids=torch.tensor(
                [100, 101, 102, 103, 200, 201, 202, 203],
                dtype=torch.int64,
                device=device,
            ),
            positions=torch.tensor(
                [0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int64, device=device
            ),
            cache_loc=torch.tensor(
                [1, 2, 3, 4, 21, 22, 23, 24], dtype=torch.int64, device=device
            ),
        )
        # Prefill chunk 2 (final): req 1 tokens [104, 105] at [4, 5], req 2 [204, 205] at [4, 5].
        injected.commit_prefill_rows(
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([4, 4], dtype=torch.int64, device=device),
            extend_lens=torch.tensor([2, 2], dtype=torch.int64, device=device),
            input_ids=torch.tensor(
                [104, 105, 204, 205], dtype=torch.int64, device=device
            ),
            positions=torch.tensor([4, 5, 4, 5], dtype=torch.int64, device=device),
            cache_loc=torch.tensor([5, 6, 25, 26], dtype=torch.int64, device=device),
        )

        from sglang.srt.kv_canary.metrics import CanaryMetricsSink

        sink = CanaryMetricsSink()
        mgr.attach_metrics_sink(sink)
        mgr.drain()

        # Non-identity order and a padded request must cover exactly 12 slots.
        injected.verify_cached_prefix(
            req_pool_indices=torch.tensor([2, 0, 1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([6, 0, 6], dtype=torch.int64, device=device),
        )
        from sglang.test.kv_canary.runner_test_base import slot_counts

        self.assertEqual(slot_counts(mgr)[0], 12)
        mgr.drain()
        self.assertEqual(
            sum(
                n
                for (_, kind), n in sink.snapshot()["tokens"].items()
                if kind == "verify"
            ),
            12,
        )

        # Decode commit with block_size=4:
        # req 1 commits 3 tokens (anchor + 2 accepted proposals); slot 10 is transient.
        # req 2 commits 1 token (anchor only = 0 accepted proposals); slots 28..30 are transient.
        stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        injected.commit_decode_rows(
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([6, 6], dtype=torch.int64, device=device),
            commit_lens=torch.tensor([3, 1], dtype=torch.int64, device=device),
            verify_ids_2d=torch.tensor(
                [[106, 107, 108, 999], [206, 888, 889, 890]],
                dtype=torch.int64,
                device=device,
            ),
            positions_2d=torch.tensor(
                [[6, 7, 8, 9], [6, 7, 8, 9]], dtype=torch.int64, device=device
            ),
            cache_loc_2d=torch.tensor(
                [[7, 8, 9, 10], [27, 28, 29, 30]], dtype=torch.int64, device=device
            ),
            producing_stream=stream,
        )
        if stream is not None:
            torch.cuda.current_stream(device).wait_stream(stream)

        mgr.drain()
        self.assertEqual(
            sum(
                n
                for (_, kind), n in sink.snapshot()["tokens"].items()
                if kind == "write"
            ),
            slot_counts(mgr)[1],
        )

        # Transient query rows (slot 10 and slots 28..30) were NOT stamped.
        labels_i64 = mgr._bands[0].labels.view(torch.int64).view(-1, 4)
        self.assertEqual(int(labels_i64[10, CANARY_FIELD_TOKEN].item()), 0)
        self.assertEqual(int(labels_i64[28, CANARY_FIELD_TOKEN].item()), 0)
        self.assertEqual(int(labels_i64[29, CANARY_FIELD_TOKEN].item()), 0)
        # Committed rows hold unshifted logical tokens (offset 0).
        self.assertEqual(int(labels_i64[7, CANARY_FIELD_TOKEN].item()), 106)
        self.assertEqual(int(labels_i64[9, CANARY_FIELD_TOKEN].item()), 108)
        self.assertEqual(int(labels_i64[27, CANARY_FIELD_TOKEN].item()), 206)

        # Next proposal forward checks [9, 7] cleanly.
        injected.verify_cached_prefix(
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([9, 7], dtype=torch.int64, device=device),
        )
        injected.manager.drain()

        # Corrupt 1 byte in draft-only K cache (slot 8, target KV untouched).
        # Caught immediately on proposal forward even if every proposal would be rejected.
        k_cache[8, 17] ^= 0x01
        with self.assertRaisesRegex(RuntimeError, "verify_real_kv_hash"):
            injected.verify_cached_prefix(
                req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device=device),
                prefix_lens=torch.tensor([9, 7], dtype=torch.int64, device=device),
            )
            injected.manager.drain()

    def test_terminal_hash_catches_single_row_last_token_and_whole_prefix_swap(self):
        """Terminal-hash check closes the final committed row boundary:
        - P=1 single-row token flip
        - last-token flip on P=3
        - equal-length self-consistent whole-prefix swap ([901,902,903] + valid KV)"""
        device = _test_device()

        # 1) P=1 single-row token bit-flip caught via delayed step + drain().
        mgr_p1, inj_p1, k_p1, _, req_p1 = _make_draft_canary(device=device)
        req_p1.req_to_token[1, 0] = 5
        k_p1[5].fill_(13)
        inj_p1.commit_prefill_rows(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
            extend_lens=torch.tensor([1], dtype=torch.int64, device=device),
            input_ids=torch.tensor([101], dtype=torch.int64, device=device),
            positions=torch.tensor([0], dtype=torch.int64, device=device),
            cache_loc=torch.tensor([5], dtype=torch.int64, device=device),
        )
        target, _, _, _, target_pool = _make_draft_canary(device=device)
        target_pool.req_to_token[1, 0] = 3
        target._bands[0].labels[3].copy_(mgr_p1._bands[0].labels[5])
        inj_p1.attach_target_manager(target)
        # Clean check passes via delayed path.
        inj_p1.verify_cached_prefix(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([1], dtype=torch.int64, device=device),
        )
        mgr_p1.drain()
        # Flip the single token (101 -> 999) in draft labels (KV bytes valid).
        labels_p1 = mgr_p1._bands[0].labels.view(torch.int64).view(-1, 4)
        labels_p1[5, CANARY_FIELD_TOKEN] = 999
        inj_p1.verify_cached_prefix(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([1], dtype=torch.int64, device=device),
        )
        with self.assertRaisesRegex(RuntimeError, "verify_chain_hash"):
            mgr_p1.drain()

        # 2) Last-token flip & equal-length whole-prefix swap caught via attached target_manager.
        for fault_kind in ("last_token_flip", "whole_prefix_swap"):
            with self.subTest(fault_kind=fault_kind):
                t_mgr, t_inj, t_k, _, t_req = _make_draft_canary(device=device)
                d_mgr, d_inj, d_k, _, d_req = _make_draft_canary(device=device)
                d_inj.attach_target_manager(t_mgr)

                t_req.req_to_token[1, :3] = torch.tensor(
                    [10, 11, 12], dtype=torch.int32, device=device
                )
                d_req.req_to_token[1, :3] = torch.tensor(
                    [20, 21, 22], dtype=torch.int32, device=device
                )
                t_k[10:13].fill_(3)
                d_k[20:23].fill_(7)

                # Target holds canonical [101, 102, 103].
                t_inj.commit_prefill_rows(
                    req_pool_indices=torch.tensor(
                        [1], dtype=torch.int64, device=device
                    ),
                    prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
                    extend_lens=torch.tensor([3], dtype=torch.int64, device=device),
                    input_ids=torch.tensor(
                        [101, 102, 103], dtype=torch.int64, device=device
                    ),
                    positions=torch.tensor([0, 1, 2], dtype=torch.int64, device=device),
                    cache_loc=torch.tensor(
                        [10, 11, 12], dtype=torch.int64, device=device
                    ),
                )
                if fault_kind == "last_token_flip":
                    d_inj.commit_prefill_rows(
                        req_pool_indices=torch.tensor(
                            [1], dtype=torch.int64, device=device
                        ),
                        prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
                        extend_lens=torch.tensor([3], dtype=torch.int64, device=device),
                        input_ids=torch.tensor(
                            [101, 102, 103], dtype=torch.int64, device=device
                        ),
                        positions=torch.tensor(
                            [0, 1, 2], dtype=torch.int64, device=device
                        ),
                        cache_loc=torch.tensor(
                            [20, 21, 22], dtype=torch.int64, device=device
                        ),
                    )
                    # Clean verify passes before fault.
                    d_inj.verify_cached_prefix(
                        req_pool_indices=torch.tensor(
                            [1], dtype=torch.int64, device=device
                        ),
                        prefix_lens=torch.tensor([3], dtype=torch.int64, device=device),
                    )
                    d_inj.manager.drain()
                    # Flip only the terminal token at row 2 (slot 22).
                    d_labels = d_mgr._bands[0].labels.view(torch.int64).view(-1, 4)
                    d_labels[22, CANARY_FIELD_TOKEN] = 777
                else:
                    # Draft holds a completely self-consistent equal-length swap [901, 902, 903].
                    d_inj.commit_prefill_rows(
                        req_pool_indices=torch.tensor(
                            [1], dtype=torch.int64, device=device
                        ),
                        prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
                        extend_lens=torch.tensor([3], dtype=torch.int64, device=device),
                        input_ids=torch.tensor(
                            [901, 902, 903], dtype=torch.int64, device=device
                        ),
                        positions=torch.tensor(
                            [0, 1, 2], dtype=torch.int64, device=device
                        ),
                        cache_loc=torch.tensor(
                            [20, 21, 22], dtype=torch.int64, device=device
                        ),
                    )

                with self.assertRaisesRegex(RuntimeError, "verify_chain_hash"):
                    d_inj.verify_cached_prefix(
                        req_pool_indices=torch.tensor(
                            [1], dtype=torch.int64, device=device
                        ),
                        prefix_lens=torch.tensor([3], dtype=torch.int64, device=device),
                    )
                    d_inj.manager.drain()

    def test_draft_rows_distinguish_skipped_slots_from_invalid_ids(self):
        device = _test_device()
        mgr, injected, _, _, pool = _make_draft_canary(
            device=device, num_slots=4, with_swa_band=True
        )
        slots = torch.tensor([1, 2, 0, -1, 4, 9999], device=device)
        pool.req_to_token[1, : len(slots)] = slots
        window = mgr._bands[1]
        window.swa_index_lut[2] = 0  # Evicted, so the chain can re-anchor.
        seeds = injected.resolve_seed_slots(
            req_pool_indices=torch.ones_like(slots),
            prefix_lens=torch.arange(1, len(slots) + 1, device=device),
            req_to_token_pool=pool,
        )
        expected = [1, 2, -1, -1, UNBOUND_ROW, UNBOUND_ROW]
        self.assertEqual(seeds[0].tolist(), expected)
        self.assertEqual(seeds[1].tolist(), [1, -1, *expected[2:]])
        explicit = _resolve_band_write_rows(
            band=window, cache_loc=torch.ones_like(slots), swa_cache_loc=slots
        )
        self.assertEqual(explicit.tolist(), expected)

    def test_precomputed_seeds_immune_to_post_resolve_table_rewrite(self):
        """Pre-resolved seed slots stay immune when scheduler overwrites
        req_to_token after shared_read_done and before side-stream decode commit."""
        device = _test_device()
        mgr, injected, k_cache, _, req_pool = _make_draft_canary(device=device)

        req_pool.req_to_token[1, :4] = torch.tensor(
            [1, 2, 3, 4], dtype=torch.int32, device=device
        )
        k_cache[1:10].fill_(5)
        injected.commit_prefill_rows(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
            extend_lens=torch.tensor([4], dtype=torch.int64, device=device),
            input_ids=torch.tensor([10, 11, 12, 13], dtype=torch.int64, device=device),
            positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device),
            cache_loc=torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device),
        )

        # Resolve seeds BEFORE shared_read_done.
        seeds = injected.resolve_seed_slots(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([4], dtype=torch.int64, device=device),
            req_to_token_pool=req_pool,
        )
        self.assertEqual(int(seeds[0][0].item()), 4)

        # Simulate scheduler reusing req_to_token[1, 3] -> slot 99 on a competing
        # stream while aux_stream commits decode rows [5, 6] using precomputed_seeds.
        aux_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        if aux_stream is not None:
            rewrite_done = torch.cuda.Event()
            req_pool.req_to_token[1, 3] = 99
            rewrite_done.record(torch.cuda.current_stream(device))
            aux_stream.wait_event(rewrite_done)
        else:
            req_pool.req_to_token[1, 3] = 99

        injected.commit_decode_rows(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([4], dtype=torch.int64, device=device),
            commit_lens=torch.tensor([2], dtype=torch.int64, device=device),
            verify_ids_2d=torch.tensor(
                [[14, 15, 999]], dtype=torch.int64, device=device
            ),
            positions_2d=torch.tensor([[4, 5, 6]], dtype=torch.int64, device=device),
            cache_loc_2d=torch.tensor([[5, 6, 7]], dtype=torch.int64, device=device),
            producing_stream=aux_stream,
            precomputed_seeds=seeds,
        )
        if aux_stream is not None:
            torch.cuda.current_stream(device).wait_stream(aux_stream)

        # Restore table row to [1..6] and verify the chain links cleanly from slot 4 -> 5 -> 6!
        req_pool.req_to_token[1, :6] = torch.tensor(
            [1, 2, 3, 4, 5, 6], dtype=torch.int32, device=device
        )
        injected.verify_cached_prefix(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([6], dtype=torch.int64, device=device),
        )
        injected.manager.drain()
        # Slot 99 (the overwritten table entry) was never touched.
        labels_i64 = mgr._bands[0].labels.view(torch.int64).view(-1, 4)
        self.assertEqual(int(labels_i64[99, CANARY_FIELD_TOKEN].item()), 0)

    def test_side_stream_seed_lifetime_survives_caller_drop_and_allocator_churn(self):
        """Overlap route: precomputed_seeds allocated on the forward stream must
        stay valid on producing_stream (record_stream) even after the caller drops
        its reference and churns same-sized allocations on the forward stream."""
        device = _test_device()
        mgr, injected, k_cache, _, req_pool = _make_draft_canary(device=device)
        req_pool.req_to_token[1, :4] = torch.tensor(
            [1, 2, 3, 4], dtype=torch.int32, device=device
        )
        k_cache[1:10].fill_(6)
        injected.commit_prefill_rows(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
            extend_lens=torch.tensor([4], dtype=torch.int64, device=device),
            input_ids=torch.tensor([20, 21, 22, 23], dtype=torch.int64, device=device),
            positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device),
            cache_loc=torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device),
        )
        seeds = injected.resolve_seed_slots(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([4], dtype=torch.int64, device=device),
            req_to_token_pool=req_pool,
        )
        aux_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        if aux_stream is not None:
            # Delay aux_stream behind a real GPU sleep so the forward stream
            # drops seeds and churns same-sized blocks BEFORE aux_stream reads seeds!
            with torch.cuda.stream(aux_stream):
                torch.cuda._sleep(50_000_000)
        injected.commit_decode_rows(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([4], dtype=torch.int64, device=device),
            commit_lens=torch.tensor([2], dtype=torch.int64, device=device),
            verify_ids_2d=torch.tensor(
                [[24, 25, 999]], dtype=torch.int64, device=device
            ),
            positions_2d=torch.tensor([[4, 5, 6]], dtype=torch.int64, device=device),
            cache_loc_2d=torch.tensor([[5, 6, 7]], dtype=torch.int64, device=device),
            producing_stream=aux_stream,
            precomputed_seeds=seeds,
        )
        # Drop caller reference immediately and churn same-sized int64 buffers
        # on the forward stream filled with poison slot IDs.
        del seeds
        churn = [
            torch.full((1,), 999999, dtype=torch.int64, device=device)
            for _ in range(64)
        ]
        del churn
        if aux_stream is not None:
            torch.cuda.current_stream(device).wait_stream(aux_stream)
        req_pool.req_to_token[1, :6] = torch.tensor(
            [1, 2, 3, 4, 5, 6], dtype=torch.int32, device=device
        )
        injected.verify_cached_prefix(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([6], dtype=torch.int64, device=device),
        )
        injected.manager.drain()

    def test_verify_enable_skip_surfaces_through_delayed_drain(self):
        """Over-capacity (0) and malformed (-1) injected-draft verify_enable
        statuses (including all-nonpositive malformed lengths & OOB req IDs)
        surface through step_injected_draft() and final drain()."""
        device = _test_device()
        mgr, injected, k_cache, _, req_pool = _make_draft_canary(
            device=device, num_reqs=2, verify_capacity=2
        )
        req_pool.req_to_token[1, :6] = torch.arange(
            1, 7, dtype=torch.int32, device=device
        )
        k_cache[1:7].fill_(11)
        injected.commit_prefill_rows(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
            extend_lens=torch.tensor([6], dtype=torch.int64, device=device),
            input_ids=torch.tensor(
                [1, 2, 3, 4, 5, 6], dtype=torch.int64, device=device
            ),
            positions=torch.tensor(
                [0, 1, 2, 3, 4, 5], dtype=torch.int64, device=device
            ),
            cache_loc=torch.tensor(
                [1, 2, 3, 4, 5, 6], dtype=torch.int64, device=device
            ),
        )
        sfm = mgr._single_forward_managers[0]
        seen_enables: list[int] = []
        orig_observe = sfm.observe_previous_enable

        def _spy(val: int) -> None:
            seen_enables.append(val)
            orig_observe(val)

        sfm.observe_previous_enable = _spy

        # Step 1: valid check (prefix=2 <= capacity=2) -> enable == 1.
        injected.verify_cached_prefix(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([2], dtype=torch.int64, device=device),
        )
        # Step 2: overflow check (prefix=6 > capacity=2) -> enable == 0.
        injected.verify_cached_prefix(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([6], dtype=torch.int64, device=device),
        )
        # Step 3: valid all-empty control (prefix=0, valid req=1) -> enable == 1.
        injected.verify_cached_prefix(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
        )
        # Step 4: malformed negative length (prefix=-1) -> enable == -1.
        injected.verify_cached_prefix(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([-1], dtype=torch.int64, device=device),
        )
        # Step 5: zero-length OOB req ID (req=2 on 2-row table) -> enable == -1.
        injected.verify_cached_prefix(
            req_pool_indices=torch.tensor([2], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
        )
        # Step 6: final drain must surface step 5's enable == -1!
        mgr.drain()
        self.assertEqual(seen_enables, [1, 0, 1, -1, -1])

        # Positive-length OOB req ID in resolve_seed_slots must return -1 cleanly
        # without raising IndexError.
        oob_seeds = injected.resolve_seed_slots(
            req_pool_indices=torch.tensor([2], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([4], dtype=torch.int64, device=device),
            req_to_token_pool=req_pool,
        )
        self.assertEqual(oob_seeds[0].tolist(), [-1])


class TestTier2AsyncRaggedGatherAndPrefixSelection(CustomTestCase):
    def _build_target_manager_and_fill_ragged_step(
        self,
        *,
        device: torch.device,
        verify_lens: list[int],
        req_prompts: list[list[int]],
        req_committed_outputs: list[list[int]],
        verify_blocks: list[list[int]],
    ):
        num_slots = 128
        bands = (
            CanaryBand(
                kind=PoolKind.FULL,
                labels=torch.zeros(
                    (num_slots, LABEL_BYTES), dtype=torch.uint8, device=device
                ),
                real_kv_sources=(),
                kv_token_id_vs_position_offset=0,
                sub_pool="full",
            ),
        )
        req_pool = NS(
            size=16,
            row_width=32,
            req_to_token=torch.zeros((16, 32), dtype=torch.int32, device=device),
        )
        config = CanaryConfig(
            mode=CanaryMode.RAISE,
            ring_capacity=16,
            sweep_interval=0,
            real_kv_hash_mode=RealKvHashMode.NONE,
            enable_write_input_assert=False,
            enable_verify_token_assert=False,
            stats_print_every_n_steps=0,
        )
        perturb = PerturbConfig(
            req_to_token_prob=0.0,
            real_kv_used_prob=0.0,
            real_kv_unused_cache_prob=0.0,
            real_kv_post_forward_prob=0.0,
            target_group_kind=None,
            warmup_steps=0,
        )
        mgr = CanaryManager(
            config=config,
            perturb_config=perturb,
            bands=bands,
            device=device,
            req_to_token_pool=req_pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=256,
                per_forward_write_req_capacity=16,
                per_forward_write_entry_capacity=256,
            ),
        )
        self._simulate_ragged_verify(
            mgr=mgr,
            device=device,
            verify_lens=verify_lens,
            req_prompts=req_prompts,
            req_committed_outputs=req_committed_outputs,
            verify_blocks=verify_blocks,
        )
        return mgr

    def _simulate_ragged_verify(
        self,
        *,
        mgr: CanaryManager,
        device: torch.device,
        verify_lens: list[int],
        req_prompts: list[list[int]],
        req_committed_outputs: list[list[int]],
        verify_blocks: list[list[int]],
    ) -> list[int]:
        """Populate workspace write_offsets, write_rows, observations, and
        band.labels exactly as a packed compact ragged TARGET_VERIFY forward
        does on GPU. Returns the list of written physical slot IDs."""
        ws = mgr._workspace
        labels_i64 = mgr._bands[0].labels.view(torch.int64).view(-1, 4)
        bs = len(verify_lens)
        offsets = [0]
        for w in verify_lens:
            offsets.append(offsets[-1] + w)
        total_packed = offsets[-1]
        ws.write_plans[0].write_offsets[: bs + 1].copy_(
            torch.tensor(offsets, dtype=torch.int64, device=device)
        )

        written_slots: list[int] = []
        next_slot = 10
        for lane in range(bs):
            prefix_tokens = req_prompts[lane] + req_committed_outputs[lane]
            pref_len = len(prefix_tokens)
            h = ExpectedPrefix().through(
                req_prompts[lane], req_committed_outputs[lane], pref_len
            )
            assert h is not None
            block = verify_blocks[lane]
            assert len(block) == verify_lens[lane]
            for j, tok in enumerate(block):
                pos = pref_len + j
                slot = next_slot
                next_slot += 1
                written_slots.append(slot)
                labels_i64[slot, CANARY_FIELD_TOKEN] = tok
                labels_i64[slot, 1] = pos
                labels_i64[slot, CANARY_FIELD_PREV_HASH] = to_signed_int64(h)
                h = ExpectedPrefix().through(
                    prefix_tokens + block[: j + 1], [], pos + 1
                )
            ws.observations[0, lane, 0] = pref_len + verify_lens[lane]
            ws.observations[0, lane, 1] = to_signed_int64(h)

        if total_packed > 0:
            ws.write_rows[0][:total_packed].copy_(
                torch.tensor(written_slots, dtype=torch.int64, device=device)
            )
        mgr._candidate_width = 0
        mgr._candidate_ragged_tokens = total_packed
        mgr._outer_step_counter += 1
        return written_slots

    def test_plan_input_uses_device_only_ragged_verify_lens(self):
        device = _test_device()
        ws = ForwardWorkspace.allocate(
            num_bands=1,
            verify_capacity=64,
            write_req_capacity=8,
            write_entry_capacity=64,
            device=device,
        )
        verify_lens = torch.tensor([3, 1, 4], dtype=torch.int32, device=device)
        fb = NS(
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=torch.tensor([1, 2, 3], dtype=torch.int64, device=device),
            seq_lens=torch.tensor([10, 20, 30], dtype=torch.int64, device=device),
            input_ids=torch.arange(8, dtype=torch.int64, device=device),
            positions=torch.arange(8, dtype=torch.int64, device=device),
            out_cache_loc=torch.arange(1, 9, dtype=torch.int64, device=device),
            spec_info=NS(
                draft_token_num=4,
                ragged_verify_layout=NS(verify_lens=verify_lens),
            ),
        )
        plan = PlanInput.snapshot(fb, ws)
        self.assertEqual(plan.extend_seq_lens[:3].cpu().tolist(), [3, 1, 4])
        self.assertEqual(plan.input_ids.numel(), 8)

    def test_ragged_3_1_4_overwrite_reuse_next_layout_and_edge_cases(self):
        """Packed ragged verification preserves each request's live rows.
        - Packed [3, 1, 4] captures 8 rows (NEVER 3*4=12).
        - Immediate overwrite of rejected slots + replay of different layout
          [2, 5, 1] does not corrupt the captured snapshot.
        - Delayed CPU select distinguishes 0 accepted proposals (accepted=1)
          from 0 committed inputs (mid-block stop, accepted=0), idle lanes
          (width=0), cancellation, and stale generation."""
        device = _test_device()
        prompts = [[1, 2], [10, 20], [30, 40]]
        # Step 1 prior outputs (anchor token is outputs[-1] which was not yet in KV).
        outputs_before = [[3], [21], [41]]
        verify_blocks_1 = [[3, 4, 5], [21], [41, 42, 43, 44]]

        mgr = self._build_target_manager_and_fill_ragged_step(
            device=device,
            verify_lens=[3, 1, 4],
            req_prompts=prompts,
            req_committed_outputs=[[], [], []],
            verify_blocks=verify_blocks_1,
        )
        checker = PrefixChecker(mgr, (0, 0))
        reqs = [
            _make_req(rid="r0", prompt=prompts[0], outputs=outputs_before[0]),
            _make_req(rid="r1", prompt=prompts[1], outputs=outputs_before[1]),
            _make_req(rid="r2", prompt=prompts[2], outputs=outputs_before[2]),
        ]
        step1 = PrefixStep(
            iteration=1,
            generation=0,
            ends=(-1, -1, -1),
            retractions=(0, 0, 0),
            speculative=True,
            output_starts=(1, 1, 1),
        )
        checker._pending_lanes = 3
        result = NS()
        checker.on_result_ready(NS(prefix_step=step1), result, async_copy=False)
        obs1 = result.prefix_observation
        self.assertIsNotNone(obs1)
        # Strictly 8 packed rows for [3, 1, 4], NEVER 3 * 4 = 12.
        self.assertEqual(tuple(obs1.candidate_hashes.shape), (1, 8))
        self.assertEqual(obs1.candidate_offsets.cpu().tolist(), [0, 3, 4, 8])

        # Immediately clobber ALL live labels AND replay a completely different
        # ragged layout [2, 5, 1] before CPU consumes obs1!
        mgr._bands[0].labels.fill_(0x5A)
        self._simulate_ragged_verify(
            mgr=mgr,
            device=device,
            verify_lens=[2, 5, 1],
            req_prompts=[[7, 8], [9, 10], [11, 12]],
            req_committed_outputs=[[], [], []],
            verify_blocks=[[70, 71], [90, 91, 92, 93, 94], [110]],
        )

        # Stale generation returns None.
        self.assertIsNone(mgr.prefix_result(before=0, lanes=3))

        # Delayed CPU consume of obs1:
        # lane 0 (width=3): accepted=2 (anchor + 1 draft proposal) + bonus 99.
        # lane 1 (width=1): accepted=1 (0 accepted proposals, anchor only) + bonus 88.
        # lane 2 (width=4): mid-block stop -> 0 committed inputs (finished_len == start == 1).
        reqs[0].output_ids = [3, 4, 99]
        reqs[1].output_ids = [21, 88]
        reqs[2].output_ids = [41]
        reqs[2].finished_len = 1

        obs1.map_device_tensors(lambda t: t.cpu())
        checker.consume(
            NS(prefix_step=step1, launched_reqs=reqs),
            NS(prefix_observation=obs1, accept_lens_cpu=[2, 1, 2]),
        )
        self.assertEqual(checker.counters[0]["matched"], 3)
        self.assertEqual(checker.counters[0]["mismatched"], 0)

        # Idle lane (width=0) + cancelled lane in ragged batch [2, 0, 1].
        step2 = PrefixStep(
            iteration=2,
            generation=mgr.prefix_generation,
            ends=(-1, -1, -1),
            retractions=(0, 0, 0),
            speculative=True,
            output_starts=(1, 1, 1),
        )
        self._simulate_ragged_verify(
            mgr=mgr,
            device=device,
            verify_lens=[2, 0, 1],
            req_prompts=[[1, 2], [10, 20], [30, 40]],
            req_committed_outputs=[[], [], []],
            verify_blocks=[[3, 4], [], [41]],
        )
        checker._pending_lanes = 3
        result = NS()
        checker.on_result_ready(NS(prefix_step=step2), result, async_copy=False)
        obs2 = result.prefix_observation
        self.assertEqual(tuple(obs2.candidate_hashes.shape), (1, 3))
        reqs2 = [
            _make_req(rid="a0", prompt=[1, 2], outputs=[3, 4, 5]),
            _make_req(rid="a1-idle", prompt=[10, 20], outputs=[21]),
            _make_req(
                rid="a2-cancel",
                prompt=[30, 40],
                outputs=[41, 42],
                is_retracted=True,
            ),
        ]
        obs2.map_device_tensors(lambda t: t.cpu())
        checker.consume(
            NS(prefix_step=step2, launched_reqs=reqs2),
            NS(prefix_observation=obs2, accept_lens_cpu=[2, 0, 1]),
        )
        self.assertEqual(checker.counters[0]["matched"], 5)
        self.assertEqual(checker.counters[0]["cancelled"], 1)

    def test_post_ops_ragged_sizing_uses_total_live_or_graph_bucket_with_async_copy(
        self,
    ):
        """Production sizing in _post_ops_outside_graph:
        - Uses exact total_verify_tokens (8 -> (1, 8)) when known on host, even
          inside a 16-token graph bucket.
        - Falls back to bounded positions.shape[0] (16 -> (1, 16)) on device-only
          layouts (zero host sync), with offsets [0, 3, 4, 8] selecting strictly
          the 8 live rows through async_copy=True across overwrite + [2, 5, 1] replay."""
        device = _test_device()
        prompts = [[1, 2], [10, 20], [30, 40]]
        blocks = [[3, 4, 5], [21], [41, 42, 43, 44]]
        for case, total_live, expected_cols in (
            ("host_known_exact", 8, 8),
            ("device_only_graph_bucket", None, 16),
        ):
            with self.subTest(case=case):
                mgr = self._build_target_manager_and_fill_ragged_step(
                    device=device,
                    verify_lens=[3, 1, 4],
                    req_prompts=prompts,
                    req_committed_outputs=[[], [], []],
                    verify_blocks=blocks,
                )
                # Drive real _post_ops_outside_graph sizing with a 16-token positions tensor.
                mgr._outer_step_counter = 0
                fb = NS(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    positions=torch.arange(16, dtype=torch.int64, device=device),
                    spec_info=NS(
                        draft_token_num=4,
                        ragged_verify_layout=NS(
                            verify_lens=torch.tensor(
                                [3, 1, 4], dtype=torch.int32, device=device
                            ),
                            total_verify_tokens=total_live,
                            graph_num_tokens=16,
                        ),
                    ),
                )
                mgr._post_ops_outside_graph(
                    single_forward_indices=(), maybe_inaccurate_forward_batch=fb
                )
                self.assertEqual(mgr._candidate_ragged_tokens, expected_cols)

                checker = PrefixChecker(mgr, (0, 0))
                step1 = PrefixStep(
                    iteration=1,
                    generation=0,
                    ends=(-1, -1, -1),
                    retractions=(0, 0, 0),
                    speculative=True,
                    output_starts=(1, 1, 1),
                )
                checker._pending_lanes = 3
                result = NS()
                checker.on_result_ready(NS(prefix_step=step1), result, async_copy=True)
                obs1 = result.prefix_observation
                self.assertIsNotNone(obs1)
                self.assertEqual(tuple(obs1.candidate_hashes.shape), (1, expected_cols))

                # Immediately overwrite labels and replay [2, 5, 1] before consuming obs1.
                mgr._bands[0].labels.fill_(0x5A)
                self._simulate_ragged_verify(
                    mgr=mgr,
                    device=device,
                    verify_lens=[2, 5, 1],
                    req_prompts=[[7, 8], [9, 10], [11, 12]],
                    req_committed_outputs=[[], [], []],
                    verify_blocks=[[70, 71], [90, 91, 92, 93, 94], [110]],
                )
                reqs = [
                    _make_req(rid="r0", prompt=prompts[0], outputs=[3, 4, 99]),
                    _make_req(rid="r1", prompt=prompts[1], outputs=[21, 88]),
                    _make_req(
                        rid="r2", prompt=prompts[2], outputs=[41], finished_len=1
                    ),
                ]
                checker.consume(
                    NS(prefix_step=step1, launched_reqs=reqs),
                    NS(prefix_observation=obs1, accept_lens_cpu=[2, 1, 2]),
                )
                self.assertEqual(obs1.candidate_offsets.tolist(), [0, 3, 4, 8])
                self.assertEqual(checker.counters[0]["matched"], 3)
                self.assertEqual(checker.counters[0]["mismatched"], 0)

    def test_ragged_cuda_graph_full_bs_leftover_does_not_inflate_canary_writes(self):
        """When live.bs == cap_layout.bs and sum(verify_lens) < graph_num_tokens,
        PadVerifyLayout absorbs leftover bucket tokens into cap_layout.verify_lens[-1]
        for attention consumers while staging un-inflated lengths in
        cap_layout.live_verify_lens. KV canary must read live_verify_lens so
        leftover out_cache_loc=0 tail slots never trigger write_row_unbound."""
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

        device = _test_device()
        cap_layout = RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=[4] * 4, device=device, grid=[16]
        ).with_live_verify_lens()
        runner = NS(captured_req_width=8, _captured_ragged_layouts={16: cap_layout})

        # Case 1: full batch (live.bs == cap_layout.bs == 4) with 3 leftover tokens.
        live_full = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.tensor([3, 4, 3, 3], dtype=torch.int32, device=device),
            graph_num_tokens=16,
        )
        DecodeCudaGraphRunner._stage_ragged_verify_layout(runner, live_full, 16)
        # Attention sees the bucket-padded length (3 + 3 = 6 on last row), while
        # live_verify_lens preserves exact live lengths [3, 4, 3, 3].
        self.assertEqual(cap_layout.verify_lens.cpu().tolist(), [3, 4, 3, 6])
        self.assertEqual(cap_layout.live_verify_lens.cpu().tolist(), [3, 4, 3, 3])

        ws = ForwardWorkspace.allocate(
            num_bands=1,
            verify_capacity=64,
            write_req_capacity=8,
            write_entry_capacity=64,
            device=device,
        )
        out_cache_loc = torch.cat(
            [
                torch.arange(10, 23, dtype=torch.int64, device=device),
                torch.zeros(3, dtype=torch.int64, device=device),
            ]
        )
        positions = torch.cat(
            [
                torch.arange(13, dtype=torch.int64, device=device),
                torch.zeros(3, dtype=torch.int64, device=device),
            ]
        )
        input_ids = torch.cat(
            [
                torch.arange(100, 113, dtype=torch.int64, device=device),
                torch.zeros(3, dtype=torch.int64, device=device),
            ]
        )
        fb = NS(
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=torch.tensor(
                [1, 2, 3, 4], dtype=torch.int64, device=device
            ),
            seq_lens=torch.tensor([0, 0, 0, 0], dtype=torch.int64, device=device),
            input_ids=input_ids,
            positions=positions,
            out_cache_loc=out_cache_loc,
            spec_info=NS(draft_token_num=8, ragged_verify_layout=cap_layout),
        )
        plan = PlanInput.snapshot(fb, ws)
        self.assertEqual(plan.extend_seq_lens[:4].cpu().tolist(), [3, 4, 3, 3])

        # Case 2: partial batch (live.bs = 2 < cap_layout.bs = 4) zeros padded slots.
        live_partial = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.tensor([5, 2], dtype=torch.int32, device=device),
            graph_num_tokens=16,
        )
        DecodeCudaGraphRunner._stage_ragged_verify_layout(runner, live_partial, 16)
        self.assertEqual(cap_layout.live_verify_lens.cpu().tolist(), [5, 2, 0, 0])


class TestFoldedDraftCommit(CustomTestCase):
    def test_folded_vs_non_folded_verify_commit(self):
        """Folded and explicit slot commits protect the same retained window."""
        device = _test_device()
        for commit_mode in ("folded", "non_folded"):
            with self.subTest(commit_mode=commit_mode):
                mgr, injected, k_cache, swa_k_cache, req_pool = _make_draft_canary(
                    device=device,
                    with_swa_band=True,
                    swa_window_size=4,
                )
                req_pool.req_to_token[1, :8] = torch.arange(
                    1, 9, dtype=torch.int32, device=device
                )
                k_cache[1:9].fill_(7)
                swa_k_cache[1:9].fill_(9)

                # Prefill commit.
                injected.commit_prefill_rows(
                    req_pool_indices=torch.tensor(
                        [1], dtype=torch.int64, device=device
                    ),
                    prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
                    extend_lens=torch.tensor([4], dtype=torch.int64, device=device),
                    input_ids=torch.tensor(
                        [1, 2, 3, 4], dtype=torch.int64, device=device
                    ),
                    positions=torch.tensor(
                        [0, 1, 2, 3], dtype=torch.int64, device=device
                    ),
                    cache_loc=torch.tensor(
                        [1, 2, 3, 4], dtype=torch.int64, device=device
                    ),
                    swa_cache_loc=torch.tensor(
                        [1, 2, 3, 4], dtype=torch.int64, device=device
                    ),
                )

                # Verify commit (folded passes full locs and translates SWA via LUT;
                # non_folded passes explicit swa_cache_loc_2d).
                injected.commit_decode_rows(
                    req_pool_indices=torch.tensor(
                        [1], dtype=torch.int64, device=device
                    ),
                    prefix_lens=torch.tensor([4], dtype=torch.int64, device=device),
                    commit_lens=torch.tensor([2], dtype=torch.int64, device=device),
                    verify_ids_2d=torch.tensor(
                        [[5, 6, 99, 100]], dtype=torch.int64, device=device
                    ),
                    positions_2d=torch.tensor(
                        [[4, 5, 6, 7]], dtype=torch.int64, device=device
                    ),
                    cache_loc_2d=torch.tensor(
                        [[5, 6, 7, 8]], dtype=torch.int64, device=device
                    ),
                    swa_cache_loc_2d=(
                        None
                        if commit_mode == "folded"
                        else torch.tensor(
                            [[5, 6, 7, 8]], dtype=torch.int64, device=device
                        )
                    ),
                )

                def verify():
                    injected.verify_cached_prefix(
                        req_pool_indices=torch.tensor(
                            [1], dtype=torch.int64, device=device
                        ),
                        prefix_lens=torch.tensor([6], dtype=torch.int64, device=device),
                    )
                    mgr.drain()

                # The window retains slots 3..6. Slot 2 is already out of view.
                swa_k_cache[2, 0] ^= 1
                verify()
                swa_k_cache[3, 0] ^= 1
                with self.assertRaisesRegex(RuntimeError, "canary"):
                    verify()


class TestStaticPdDraftLabels(CustomTestCase):
    def test_single_full_band_static_pd_draft_labels(self):
        device = _test_device()
        key = "kv_canary.v3.partial.k"
        target_band = CanaryBand(
            kind=PoolKind.FULL,
            labels=torch.zeros((16, LABEL_BYTES), dtype=torch.uint8, device=device),
            real_kv_sources=(),
            kv_token_id_vs_position_offset=0,
        )
        draft_band = CanaryBand(
            kind=PoolKind.FULL,
            labels=torch.zeros((16, LABEL_BYTES), dtype=torch.uint8, device=device),
            real_kv_sources=(),
            kv_token_id_vs_position_offset=0,
        )
        merged = with_draft_labels(
            label_state_entries(
                (target_band,), page_size=4, hash_mode=RealKvHashMode.PARTIAL
            ),
            label_state_entries(
                (draft_band,), page_size=4, hash_mode=RealKvHashMode.PARTIAL
            ),
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].state_type, StateType.KV_CANARY)
        self.assertEqual(merged[0].wire_key, f"{key}+draft")


class TestTerminalHashCpuCudaParity(CustomTestCase):
    def test_terminal_hash_kernel_matches_torch_reference_on_cpu_and_cuda(self):
        from sglang.kernels.ops.kv_canary.consts import (
            CANARY_FIELD_POSITION,
            VIOLATION_FIELDS,
        )
        from sglang.kernels.ops.kv_canary.verify import (
            CanaryLaunchTag,
            launch_canary_verify_terminal_hashes_kernel,
        )

        # Build identical draft & target labels on CPU (exercises torch reference)
        # and on CUDA (exercises JIT CUDA kernel), with 1 clean lane, 1 hash mismatch,
        # 1 position mismatch, 1 unbound slot, and 1 inactive lane.
        def _run(dev: torch.device):
            draft = torch.zeros((16, LABEL_BYTES), dtype=torch.uint8, device=dev)
            target = torch.zeros((16, LABEL_BYTES), dtype=torch.uint8, device=dev)
            d64 = draft.view(torch.int64).view(-1, 4)
            t64 = target.view(torch.int64).view(-1, 4)
            # Lane 0 (slot 2 / 3): identical -> clean
            d64[2, CANARY_FIELD_TOKEN] = 42
            d64[2, CANARY_FIELD_POSITION] = 5
            d64[2, CANARY_FIELD_PREV_HASH] = 12345
            t64[3] = d64[2]
            # Lane 1 (slot 4 / 5): token mismatch -> hash mismatch
            d64[4, CANARY_FIELD_TOKEN] = 99
            d64[4, CANARY_FIELD_POSITION] = 6
            d64[4, CANARY_FIELD_PREV_HASH] = 54321
            t64[5, CANARY_FIELD_TOKEN] = 100
            t64[5, CANARY_FIELD_POSITION] = 6
            t64[5, CANARY_FIELD_PREV_HASH] = 54321
            # Lane 2 (slot 6 / 7): position mismatch + hash mismatch
            d64[6, CANARY_FIELD_TOKEN] = 77
            d64[6, CANARY_FIELD_POSITION] = 99
            d64[6, CANARY_FIELD_PREV_HASH] = 111
            t64[7, CANARY_FIELD_TOKEN] = 77
            t64[7, CANARY_FIELD_POSITION] = 7
            t64[7, CANARY_FIELD_PREV_HASH] = 111

            ring = torch.zeros((8, VIOLATION_FIELDS), dtype=torch.int64, device=dev)
            widx = torch.zeros((1,), dtype=torch.int32, device=dev)
            cnt = torch.zeros((1,), dtype=torch.int64, device=dev)
            launch_canary_verify_terminal_hashes_kernel(
                draft_canary_buf=draft,
                draft_last_slots=torch.tensor(
                    [2, 4, 6, 0, 2], dtype=torch.int64, device=dev
                ),
                positions=torch.tensor([5, 6, 7, 8, 5], dtype=torch.int64, device=dev),
                active_mask=torch.tensor(
                    [1, 1, 1, 1, 0], dtype=torch.uint8, device=dev
                ),
                kernel_kind=CanaryLaunchTag.TAIL_FULL,
                violation_ring=ring,
                violation_write_index=widx,
                slot_run_counter=cnt,
                target_canary_buf=target,
                target_last_slots=torch.tensor(
                    [3, 5, 7, 3, 3], dtype=torch.int64, device=dev
                ),
            )
            if dev.type == "cuda":
                torch.cuda.synchronize()
            n_viol = int(widx.item())
            rows = sorted(ring[:n_viol].cpu().tolist())
            return n_viol, int(cnt.item()), rows

        cpu_res = _run(torch.device("cpu"))
        self.assertEqual(cpu_res[0], 3)
        self.assertEqual(cpu_res[1], 3)
        if torch.cuda.is_available():
            cuda_res = _run(torch.device("cuda"))
            self.assertEqual(cuda_res, cpu_res)


class TestDraftOnlyPerturbationAndZeroAcceptFirstRead(CustomTestCase):
    def test_draft_post_commit_perturbation_mutates_draft_only_leaving_target_clean(
        self,
    ):
        from sglang.srt.kv_canary.pd_admission import evaluate_pd_canary_admission

        device = _test_device()
        t_mgr, _t_inj, t_k, _, t_pool = _make_draft_canary(
            device=device, mode=CanaryMode.ABORT, real_kv_hash_mode=RealKvHashMode.ALL
        )
        d_mgr, d_inj, d_k, _, d_pool = _make_draft_canary(
            device=device, mode=CanaryMode.ABORT, real_kv_hash_mode=RealKvHashMode.ALL
        )
        # Enable runner-scoped test-only draft post-commit hook on draft ONLY.
        d_mgr._perturb_manager._config = PerturbConfig(
            req_to_token_prob=0.0,
            real_kv_used_prob=0.0,
            real_kv_unused_cache_prob=0.0,
            real_kv_post_forward_prob=0.0,
            target_group_kind=None,
            warmup_steps=0,
            draft_post_commit_prob=1.0,
            draft_pre_verify_prob=0.0,
            draft_rank=-1,
        )

        prompt = [11, 22, 33, 44]
        slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
        t_pool.req_to_token[1, :4] = slots.to(torch.int32)
        d_pool.req_to_token[1, :4] = slots.to(torch.int32)
        t_k[slots] = 0x5A
        d_k[slots] = 0x3C
        target_before = t_k.clone()

        # Commit clean target via helper, then commit draft (which flips 1 draft byte post-seal).
        _t_inj.commit_prefill_rows(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
            extend_lens=torch.tensor([4], dtype=torch.int64, device=device),
            input_ids=torch.tensor(prompt, dtype=torch.int64, device=device),
            positions=torch.arange(4, dtype=torch.int64, device=device),
            cache_loc=slots,
            req_to_token_pool=t_pool,
        )
        d_inj.commit_prefill_rows(
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
            extend_lens=torch.tensor([4], dtype=torch.int64, device=device),
            input_ids=torch.tensor(prompt, dtype=torch.int64, device=device),
            positions=torch.arange(4, dtype=torch.int64, device=device),
            cache_loc=slots,
            req_to_token_pool=d_pool,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()

        self.assertTrue(torch.equal(t_k, target_before))
        self.assertEqual(len(d_inj.last_draft_perturb_events), 1)
        self.assertEqual(
            d_inj.last_draft_perturb_events[0]["stage"], "draft_post_commit"
        )
        self.assertEqual(d_inj.last_draft_perturb_events[0]["slot"], 1)

        req = NS(
            rid="draft-transit-1",
            bootstrap_room=7,
            origin_input_ids=array("q", prompt),
            output_ids=[],
            input_embeds=None,
            canary_prefix=None,
            kv=NS(
                req_pool_idx=1,
                cache_protected_len=0,
                evicted_seqlens={},
                holds_mamba=False,
                mamba_pool_idx=torch.tensor(0, dtype=torch.int64, device=device),
            ),
        )
        # Target alone passes cleanly; combined target + draft rejects with draft-specific message.
        ev_target_only = evaluate_pd_canary_admission(
            reqs=[req], canary_manager=t_mgr, req_to_token_pool=t_pool
        )
        self.assertEqual(ev_target_only.fail, [0])

        ev_both = evaluate_pd_canary_admission(
            reqs=[req],
            canary_manager=t_mgr,
            req_to_token_pool=t_pool,
            draft_canary_manager=d_mgr,
        )
        self.assertEqual(ev_both.fail, [1])
        self.assertTrue(ev_both.messages[0].startswith("draft "))

    def test_draft_pre_verify_perturbation_zero_accept_first_read_abort_and_raise(self):
        device = _test_device()
        for mode in (CanaryMode.ABORT, CanaryMode.RAISE):
            with self.subTest(mode=mode.name):
                d_mgr, d_inj, d_k, _, d_pool = _make_draft_canary(
                    device=device, mode=mode, real_kv_hash_mode=RealKvHashMode.ALL
                )
                prompt = [5, 6, 7, 8]
                slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
                d_pool.req_to_token[1, :4] = slots.to(torch.int32)
                d_k[slots] = 0x2B
                d_inj.commit_prefill_rows(
                    req_pool_indices=torch.tensor(
                        [1], dtype=torch.int64, device=device
                    ),
                    prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
                    extend_lens=torch.tensor([4], dtype=torch.int64, device=device),
                    input_ids=torch.tensor(prompt, dtype=torch.int64, device=device),
                    positions=torch.arange(4, dtype=torch.int64, device=device),
                    cache_loc=slots,
                    req_to_token_pool=d_pool,
                )
                # Enable post-admission pre-first-read mutation on draft only.
                d_mgr._perturb_manager._config = PerturbConfig(
                    req_to_token_prob=0.0,
                    real_kv_used_prob=0.0,
                    real_kv_unused_cache_prob=0.0,
                    real_kv_post_forward_prob=0.0,
                    target_group_kind=None,
                    warmup_steps=0,
                    draft_post_commit_prob=0.0,
                    draft_pre_verify_prob=1.0,
                    draft_rank=-1,
                )
                # Zero-accepted-token proposal cycle: decode_commit_calls stays 0.
                self.assertEqual(d_inj.decode_commit_calls, 0)
                if mode is CanaryMode.RAISE:
                    with self.assertRaises(RuntimeError):
                        d_inj.verify_cached_prefix(
                            req_pool_indices=torch.tensor(
                                [1], dtype=torch.int64, device=device
                            ),
                            prefix_lens=torch.tensor(
                                [4], dtype=torch.int64, device=device
                            ),
                            req_to_token_pool=d_pool,
                        )
                        d_inj.manager.drain()
                else:
                    d_inj.verify_cached_prefix(
                        req_pool_indices=torch.tensor(
                            [1], dtype=torch.int64, device=device
                        ),
                        prefix_lens=torch.tensor([4], dtype=torch.int64, device=device),
                        req_to_token_pool=d_pool,
                    )
                    d_inj.manager.drain()
                    self.assertGreaterEqual(
                        int(
                            d_mgr._device_state.violation_log.violation_write_index.item()
                        ),
                        1,
                    )
                    self.assertEqual(
                        d_inj.last_draft_perturb_events[-1]["stage"], "draft_pre_verify"
                    )
                    self.assertEqual(d_inj.last_draft_perturb_events[-1]["slot"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=3)
