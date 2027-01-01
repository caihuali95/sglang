"""Unit tests for PD admission-boundary abort, 4-column dual-run reduction,
bounded-label Prometheus telemetry, mixed active/inactive state telemetry,
overlapping prefix checker lifecycle, and cached-read coverage assertions."""

from __future__ import annotations

import unittest
from array import array
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.kernels.ops.kv_canary.consts import (
    CANARY_FIELD_POSITION,
    CANARY_FIELD_PREV_HASH,
    CANARY_FIELD_REAL_KV_HASH,
    CANARY_FIELD_TOKEN,
    STATE_TAG_MISSING_EVIDENCE,
    RealKvHashMode,
    canary_chain_extend_hash,
    canary_chain_initial_hash,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES
from sglang.kernels.ops.kv_canary.state import (
    StateEntryDescriptor,
    compute_state_entry_meta_hash,
)
from sglang.kernels.ops.kv_canary.verify import RealKvSource
from sglang.kernels.ops.kv_canary.verify_ref import (
    _compute_real_kv_hash_scalar,
    materialize_real_kv_sources,
)
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.metrics import CanaryMetricsSink
from sglang.srt.kv_canary.pd_admission import (
    AdmissionEvalResult,
    RetainedSpan,
    evaluate_pd_canary_admission,
    reduce_and_decide_dual_run,
    resolve_retained_spans,
    verify_band_at_admission,
)
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.prefix import ExpectedPrefix, PrefixChecker
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.state_canary import (
    STATE_ROLE_MAMBA_SLOT,
    StateCanaryManager,
    build_state_shard_layout,
)
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mock_model.utils import assert_cached_reads_verified_in_log
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _stamp_chain(
    *,
    labels: torch.Tensor,
    slots: list[int],
    tokens: list[int],
    sources: tuple[RealKvSource, ...] = (),
    hash_mode: RealKvHashMode = RealKvHashMode.PARTIAL,
    start_pos: int = 0,
    start_prev_hash: int | None = None,
) -> int:
    rows = labels.view(torch.int64).reshape(-1, 4)
    h = canary_chain_initial_hash() if start_prev_hash is None else int(start_prev_hash)
    host_sources = (
        materialize_real_kv_sources(
            real_kv_sources=sources,
            real_kv_hash_mode=hash_mode,
            slot_indices=slots,
            work_device=torch.device("cpu"),
        )
        if hash_mode is not RealKvHashMode.NONE and sources
        else ()
    )
    for idx, (slot, tok) in enumerate(zip(slots, tokens, strict=True)):
        pos = start_pos + idx
        rows[slot, CANARY_FIELD_TOKEN] = int(tok)
        rows[slot, CANARY_FIELD_POSITION] = int(pos)
        rows[slot, CANARY_FIELD_PREV_HASH] = to_signed_int64(h)
        if host_sources:
            fp = _compute_real_kv_hash_scalar(slot_idx=slot, host_sources=host_sources)
            rows[slot, CANARY_FIELD_REAL_KV_HASH] = to_signed_int64(fp)
        else:
            rows[slot, CANARY_FIELD_REAL_KV_HASH] = 0
        h = canary_chain_extend_hash(h, int(tok), pos)
    return h


def _make_req(
    rid: str,
    prompt: list[int],
    *,
    outputs: list[int] | None = None,
    req_pool_idx: int = 1,
    cache_protected_len: int = 0,
    evicted_seqlens: dict[str, int] | None = None,
    holds_mamba: bool = False,
    mamba_pool_idx: int = 0,
    input_embeds=None,
    finished_len=None,
    is_retracted: bool = False,
    retraction_count: int = 0,
    finished_reason=None,
    bootstrap_room: int = 101,
):
    device = _device()
    return NS(
        rid=rid,
        bootstrap_room=bootstrap_room,
        origin_input_ids=array("q", prompt),
        output_ids=list(outputs or []),
        finished_len=finished_len,
        is_retracted=is_retracted,
        retraction_count=retraction_count,
        finished_reason=finished_reason,
        input_embeds=input_embeds,
        lora_id=None,
        extra_key=None,
        _user_cache_salt=None,
        bidir_prefix_len=-1,
        mm_cache_proof=None,
        media_prefix_identity=(),
        multimodal_inputs=None,
        canary_prefix=None,
        return_logprob=False,
        kv=NS(
            req_pool_idx=req_pool_idx,
            cache_protected_len=cache_protected_len,
            get_evicted_seqlen=lambda pool: (evicted_seqlens or {}).get(pool, 0),
            holds_mamba=holds_mamba,
            mamba_pool_idx=torch.tensor(
                mamba_pool_idx, dtype=torch.int64, device=device
            ),
        ),
    )


def _make_band(
    *,
    device: torch.device,
    kind: PoolKind = PoolKind.FULL,
    sub_pool: str = "full",
    num_slots: int = 64,
    hash_mode: RealKvHashMode = RealKvHashMode.PARTIAL,
):
    k_cache = torch.arange(num_slots * 32, dtype=torch.bfloat16, device=device).view(
        num_slots, 2, 16
    )
    row_bytes = int(k_cache.shape[1] * k_cache.shape[2] * k_cache.element_size())
    src = RealKvSource(
        tensor=k_cache.view(torch.uint8).view(num_slots, row_bytes),
        page_size=1,
        token_stride_bytes=row_bytes,
        read_bytes_per_segment=row_bytes,
        num_segments=1,
        segment_stride_bytes=0,
    )
    labels = torch.zeros((num_slots, LABEL_BYTES), dtype=torch.uint8, device=device)
    band = CanaryBand(
        kind=kind,
        labels=labels,
        real_kv_sources=(src,) if hash_mode is not RealKvHashMode.NONE else (),
        kv_token_id_vs_position_offset=0,
        sub_pool=sub_pool,
    )
    return band, k_cache


def _make_state_mgr(
    device: torch.device,
    *,
    mode: CanaryMode = CanaryMode.ABORT,
    violation_log=None,
    verified_counter=None,
):
    conv = torch.ones((8, 4, 8), dtype=torch.bfloat16, device=device)
    entry = StateEntryDescriptor(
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
            shape_per_slot=(4, 8),
            dtype_str=str(conv.dtype),
            slice_axis=0,
            conv_shard_groups=None,
        ),
    )
    layout = build_state_shard_layout(
        (entry,),
        role=STATE_ROLE_MAMBA_SLOT,
        attn_tp_size=1,
        attn_tp_rank=0,
        pp_size=1,
        pp_rank=0,
    )
    records = torch.zeros((8, 2), dtype=torch.int64, device=device)
    return StateCanaryManager(
        records=records,
        entries=(entry,),
        shard_layout=layout,
        mode=mode,
        violation_log=violation_log,
        verified_counter=verified_counter,
    ), conv


class TestPDAdmissionSpanAndVerification(CustomTestCase):
    def test_terminal_staging_reuses_storage_for_state_tags(self):
        from sglang.srt.kv_canary.pd_admission import _AdmissionWorkspace

        ws = _AdmissionWorkspace(_device())
        with self.assertRaisesRegex(ValueError, "equal length"):
            ws.stage_term_inputs([1], [])
        for n in (65, 1):
            positions = list(range(n))
            hashes = [-i - 1 for i in positions]
            h, pos = ws.stage_term_inputs(hashes, positions)
            self.assertEqual(h.tolist(), hashes)
            self.assertEqual(pos.tolist(), positions)
            tags, unused = ws.stage_term_inputs([42])
            self.assertEqual(tags.tolist(), [42])
            self.assertEqual(unused.numel(), 0)

    def test_resolve_retained_spans_covers_suffix_cropped_swa_sink_tail_and_zero_new_rows(
        self,
    ):
        device = _device()
        full_band, _ = _make_band(device=device, kind=PoolKind.FULL, sub_pool="full")
        swa_band, _ = _make_band(device=device, kind=PoolKind.SWA, sub_pool="swa")

        # Full prompt.
        self.assertEqual(
            resolve_retained_spans(seq_len=10, cache_protected_len=0, band=full_band),
            [RetainedSpan(start=0, end=10, prev_pos=None)],
        )
        # 1-row suffix after decode radix hit.
        self.assertEqual(
            resolve_retained_spans(seq_len=10, cache_protected_len=9, band=full_band),
            [RetainedSpan(start=9, end=10, prev_pos=8)],
        )
        # 0-new-row full hit still checks terminal boundary row.
        self.assertEqual(
            resolve_retained_spans(seq_len=10, cache_protected_len=10, band=full_band),
            [RetainedSpan(start=9, end=10, prev_pos=None)],
        )
        # Cropped SWA window start (window=4 on seq_len=10 -> tail [6, 10)).
        self.assertEqual(
            resolve_retained_spans(
                seq_len=10,
                cache_protected_len=0,
                band=swa_band,
                swa_window_size=4,
            ),
            [RetainedSpan(start=6, end=10, prev_pos=None)],
        )
        # Disjoint sink + tail (sink=2, evicted=6, seq_len=10 -> [0, 2) + [6, 10)).
        self.assertEqual(
            resolve_retained_spans(
                seq_len=10,
                cache_protected_len=0,
                band=swa_band,
                swa_window_size=4,
                evicted_seqlen=6,
                sink_tokens=2,
            ),
            [
                RetainedSpan(start=0, end=2, prev_pos=None),
                RetainedSpan(start=6, end=10, prev_pos=None),
            ],
        )
        # Touching/overlapping sink + tail (sink=4, evicted=4, seq_len=10 -> merged [0, 10)).
        self.assertEqual(
            resolve_retained_spans(
                seq_len=10,
                cache_protected_len=0,
                band=swa_band,
                swa_window_size=6,
                evicted_seqlen=4,
                sink_tokens=4,
            ),
            [RetainedSpan(start=0, end=10, prev_pos=None)],
        )

    def test_disjoint_sink_tail_catches_terminal_flip_on_last_sink_row_and_every_span(
        self,
    ):
        """Disjoint sink [0, 2) + tail [6, 10) must independently verify BOTH
        position 1 (sink end) and position 9 (tail end) without dropping sink tokens."""
        device = _device()
        swa_band, _ = _make_band(device=device, kind=PoolKind.SWA, sub_pool="swa")
        tokens = [100 + i for i in range(10)]
        slots = [1 + i for i in range(10)]
        req_row = torch.zeros(16, dtype=torch.int32, device=device)
        req_row[:10] = torch.tensor(slots, dtype=torch.int32, device=device)
        h_end = _stamp_chain(
            labels=swa_band.labels,
            slots=slots,
            tokens=tokens,
            sources=swa_band.real_kv_sources,
            hash_mode=RealKvHashMode.PARTIAL,
        )
        req = _make_req("sink-tail-1", tokens)
        self.assertIsNone(
            verify_band_at_admission(
                req=req,
                req_row=req_row,
                band=swa_band,
                seq_len=10,
                cache_protected_len=0,
                expected_terminal_hash=h_end,
                real_kv_hash_mode=RealKvHashMode.PARTIAL,
                swa_window_size=4,
                evicted_seqlen=6,
                sink_tokens=2,
            )
        )
        # Labels can travel with the last segment. Corrupt the first KV
        # payload while leaving every label and the entire tail untouched.
        first_byte = swa_band.real_kv_sources[0].tensor[slots[0], 0]
        first_byte.bitwise_xor_(1)
        self.assertIsNotNone(
            verify_band_at_admission(
                req=req,
                req_row=req_row,
                band=swa_band,
                seq_len=10,
                cache_protected_len=0,
                expected_terminal_hash=h_end,
                real_kv_hash_mode=RealKvHashMode.PARTIAL,
                swa_window_size=4,
                evicted_seqlen=6,
                sink_tokens=2,
            )
        )
        first_byte.bitwise_xor_(1)
        rows = swa_band.labels.view(torch.int64).reshape(-1, 4)
        for bad_pos in (0, 1, 6, 9):
            with self.subTest(bad_pos=bad_pos):
                orig = int(rows[slots[bad_pos], CANARY_FIELD_TOKEN].item())
                rows[slots[bad_pos], CANARY_FIELD_TOKEN] = orig ^ 0x77
                err = verify_band_at_admission(
                    req=req,
                    req_row=req_row,
                    band=swa_band,
                    seq_len=10,
                    cache_protected_len=0,
                    expected_terminal_hash=h_end,
                    real_kv_hash_mode=RealKvHashMode.PARTIAL,
                    swa_window_size=4,
                    evicted_seqlen=6,
                    sink_tokens=2,
                )
                rows[slots[bad_pos], CANARY_FIELD_TOKEN] = orig
                self.assertIsNotNone(
                    err, f"Expected failure when corrupting pos={bad_pos}"
                )

    def test_gate_refuses_pd_with_pp_and_allows_non_pd_pp(self):
        from sglang.srt.kv_canary.gate import CanaryGateConfig, _config_refusals

        for mode in ("prefill", "decode"):
            with self.subTest(disaggregation_mode=mode):
                reasons = _config_refusals(
                    CanaryGateConfig(disaggregation_mode=mode, pp_size=2, device="cuda")
                )
                self.assertTrue(
                    any("pipeline parallelism" in r for r in reasons),
                    f"Expected PD+PP refusal for mode={mode}, got {reasons}",
                )
        non_pd = _config_refusals(
            CanaryGateConfig(disaggregation_mode="null", pp_size=2, device="cuda")
        )
        self.assertFalse(
            any("pipeline parallelism" in r for r in non_pd),
            f"Non-PD PP must remain allowed, got {non_pd}",
        )

    def test_admission_checks_only_the_live_window(self):
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
        from sglang.test.kv_canary.runner_test_base import (
            make_config,
            make_perturb_config,
        )

        device = _device()
        window = IdSpaceKind.SLIDING_WINDOW
        band, cache = _make_band(device=device, kind=PoolKind.SWA, sub_pool=window)
        pool = NS(
            size=3,
            row_width=16,
            req_to_token=torch.zeros((4, 16), device=device, dtype=torch.int32),
        )
        pool.req_to_token[1, :10] = torch.arange(1, 11, device=device)
        manager = CanaryManager(
            config=make_config(
                mode=CanaryMode.ABORT,
                real_kv_hash_mode=RealKvHashMode.PARTIAL,
                enable_verify_token_assert=False,
            ),
            perturb_config=make_perturb_config(),
            bands=(band,),
            device=device,
            req_to_token_pool=pool,
            swa_window_size=4,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=64,
                per_forward_write_req_capacity=4,
                per_forward_write_entry_capacity=16,
            ),
        )
        tokens = list(range(10))
        _stamp_chain(
            labels=band.labels,
            slots=list(range(1, 11)),
            tokens=tokens,
            sources=band.real_kv_sources,
        )
        for cursor, first in ((2, 6), (8, 8)):
            req = _make_req("window", tokens, evicted_seqlens={window: cursor})
            for pos in range(10):
                with self.subTest(cursor=cursor, pos=pos):
                    cache[pos + 1].view(torch.uint8)[0, 0] ^= 1
                    try:
                        outcome = evaluate_pd_canary_admission(
                            reqs=[req], canary_manager=manager, req_to_token_pool=pool
                        )
                        self.assertEqual(
                            outcome.fail, [int(pos >= first)], outcome.messages
                        )
                        self.assertEqual(outcome.unavail, [0])
                    finally:
                        cache[pos + 1].view(torch.uint8)[0, 0] ^= 1

    def test_admission_abort_suppresses_unsent_handoff_payload_for_fresh_and_resumed_streams(
        self,
    ):
        """Admission rejection must suppress unsent handoff tokens, logprobs,
        reasoning counts, sampling masks, and hidden states while preserving
        already-sent history on resume, across checksum-only, canary-only, and joint aborts."""
        from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
        from sglang.srt.environ import envs

        class _MaskStub:
            def __init__(self, rows):
                self.rows = list(rows)

            def take(self):
                out = list(self.rows)
                self.rows.clear()
                return out

        for case_name, send_offset, init_ids, from_cs, from_cn in (
            ("fresh_canary_only", 0, [1234], False, True),
            ("fresh_checksum_only", 0, [1234], True, False),
            ("fresh_joint", 0, [1234], True, True),
            ("resumed_canary_only", 2, [10, 11, 1234], False, True),
        ):
            with self.subTest(case=case_name):
                streamed_snapshots = []

                def _capture_stream(reqs, _ret_lp):
                    for r in reqs:
                        out_through = r.output_ids[: r.finished_len]
                        streamed_snapshots.append(
                            {
                                "unsent_ids": out_through[r.send_token_offset :],
                                "all_ids": list(out_through),
                                "unsent_lp": r.logprob.output_token_logprobs_val[
                                    r.send_output_token_logprobs_offset :
                                ],
                                "mask_left": list(r.sampling_mask_rows.rows),
                                "hidden_left": list(r.hidden_states),
                                "finish_reason": r.finished_reason.to_json(),
                            }
                        )

                released = []
                sink = CanaryMetricsSink()
                sched = NS(
                    _suppress_unsent_admission_payload=(
                        SchedulerDisaggregationDecodeMixin._suppress_unsent_admission_payload
                    ),
                    output_streamer=NS(stream_output=_capture_stream),
                    request_retirer=NS(
                        release=lambda r, checkpoint=True: released.append(
                            (r.rid, checkpoint)
                        )
                    ),
                    metrics_reporter=NS(enable_metrics=False),
                    metrics_collector=NS(increment_transfer_failed_reqs=lambda: None),
                    _canary_metrics_sink=sink,
                )
                req = NS(
                    rid=f"req-{case_name}",
                    output_ids=list(init_ids),
                    send_token_offset=send_offset,
                    finished_len=None,
                    reasoning_tokens=len(init_ids),
                    return_logprob=True,
                    send_output_token_logprobs_offset=send_offset,
                    logprob=NS(
                        input_token_logprobs_val=[0.1],
                        input_token_logprobs_idx=[1],
                        input_top_logprobs_val=[[0.1]],
                        input_top_logprobs_idx=[[1]],
                        input_token_ids_logprobs_val=[[0.1]],
                        input_token_ids_logprobs_idx=[[1]],
                        output_token_logprobs_val=[-0.5] * len(init_ids),
                        output_token_logprobs_idx=list(init_ids),
                        output_top_logprobs_val=[[-0.5]] * len(init_ids),
                        output_top_logprobs_idx=[[1]] * len(init_ids),
                        output_token_ids_logprobs_val=[[-0.5]] * len(init_ids),
                        output_token_ids_logprobs_idx=[[1]] * len(init_ids),
                    ),
                    sampling_mask_rows=_MaskStub([("mask", 1)]),
                    hidden_states=[[0.1]] * len(init_ids),
                    finished_reason=None,
                )
                req.finish_outside_step = lambda reason, r=req: setattr(
                    r, "finished_reason", reason
                )

                with envs.SGLANG_IS_IN_CI.override(False):
                    SchedulerDisaggregationDecodeMixin._handle_pd_admission_abort(
                        sched,
                        req,
                        "test admission abort",
                        from_checksum=from_cs,
                        from_canary=from_cn,
                    )

                self.assertEqual(len(streamed_snapshots), 1)
                snap = streamed_snapshots[0]
                self.assertEqual(snap["unsent_ids"], [])
                self.assertEqual(snap["all_ids"], init_ids[:send_offset])
                self.assertEqual(snap["unsent_lp"], [])
                self.assertEqual(snap["mask_left"], [])
                self.assertEqual(len(snap["hidden_left"]), send_offset)
                self.assertEqual(snap["finish_reason"]["type"], "abort")
                self.assertEqual(snap["finish_reason"]["status_code"], 500)
                self.assertEqual(released, [(f"req-{case_name}", False)])

    def test_scheduler_verify_pd_admission_aborts_on_single_rank_unavail_and_still_checks_bytes(
        self,
    ):
        """Under ABORT mode, a request missing authoritative tokens on rank 0 while
        rank 1 is clean must abort on all ranks with canary/abort attribution, and
        evaluate_pd_canary_admission must still catch byte corruption on input_embeds."""
        from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin

        device = _device()
        full_band, k_cache = _make_band(
            device=device, kind=PoolKind.FULL, sub_pool="full"
        )
        req_pool = NS(
            size=8,
            row_width=16,
            req_to_token=torch.zeros((8, 16), dtype=torch.int32, device=device),
        )
        req_pool.req_to_token[1, :4] = torch.tensor(
            [1, 2, 3, 4], dtype=torch.int32, device=device
        )
        _stamp_chain(
            labels=full_band.labels,
            slots=[1, 2, 3, 4],
            tokens=[1, 2, 3, 4],
            sources=full_band.real_kv_sources,
            hash_mode=RealKvHashMode.PARTIAL,
        )
        # Corrupt 1 covered KV byte on an input_embeds request -> MUST still set fail=[1] AND unavail=[1].
        k_cache[2].view(torch.uint8)[0] ^= 0x01
        req_embeds = _make_req(
            "embeds-bad-kv",
            [1, 2, 3, 4],
            req_pool_idx=1,
            input_embeds=torch.zeros((4, 8)),
        )
        fake_canary = NS(
            config=NS(mode=CanaryMode.ABORT, real_kv_hash_mode=RealKvHashMode.PARTIAL),
            _bands=(full_band,),
            _swa_window_size=0,
            state_canary=None,
        )
        ev = evaluate_pd_canary_admission(
            reqs=[req_embeds],
            canary_manager=fake_canary,
            req_to_token_pool=req_pool,
        )
        self.assertEqual(ev.unavail, [1])
        self.assertEqual(ev.fail, [1])

        # Now test SchedulerDisaggregationDecodeMixin._verify_pd_admission with rank 1 clean
        # and peer rank 0 reporting unavail=[1] via all_reduce_flags MAX!
        k_cache[2].view(torch.uint8)[0] ^= 0x01  # restore clean KV
        req_clean_local = _make_req("peer-unavail-req", [1, 2, 3, 4], req_pool_idx=1)
        aborts = []
        kept = []
        sink = CanaryMetricsSink()
        sched = NS(
            kv_checksum_computer=None,
            tp_worker=NS(model_runner=NS(canary_manager=fake_canary, runner_ids=None)),
            spec_worker=None,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=None,
            attn_tp_cpu_group=None,
            _canary_metrics_sink=sink,
            _handle_kv_checksum_mismatch=lambda r, m: aborts.append(("cs", r.rid, m)),
            _handle_pd_admission_abort=lambda r, m, *, from_checksum, from_canary: (
                aborts.append((("cn" if from_canary else "other"), r.rid, m))
            ),
        )
        batch = NS(
            reqs=[req_clean_local],
            filter_batch=lambda keep_indices: kept.extend(keep_indices),
        )

        # Peer rank 0 had canary_unavail=[1] while local rank 1 had [0].
        def _peer_unavail_reduce(packed, _grp, _op):
            # packed = [cs_fail(0), cs_unavail(0), cn_fail(0), cn_unavail(0)]
            return [0, 0, 0, 1]

        with mock.patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_peer_unavail_reduce,
        ):
            SchedulerDisaggregationDecodeMixin._verify_pd_admission(sched, batch)

        self.assertEqual(kept, [])
        self.assertEqual(len(aborts), 1)
        self.assertEqual(aborts[0][0], "cn")
        self.assertEqual(aborts[0][1], "peer-unavail-req")
        self.assertIn("unavailable", aborts[0][2])

    def test_verify_band_at_admission_catches_1row_suffix_cropped_swa_rebootstrap_and_swap(
        self,
    ):
        device = _device()
        full_band, full_k = _make_band(
            device=device, kind=PoolKind.FULL, sub_pool="full"
        )
        swa_band, swa_k = _make_band(device=device, kind=PoolKind.SWA, sub_pool="swa")

        # Prompt of 8 tokens + 2 retained outputs (rebootstrap with last output pending -> seq_len=9).
        prompt = [10, 11, 12, 13, 14, 15, 16, 17]
        outputs = [18, 99]  # pre_alloc_fill_len = 8 + (2 - 1) = 9
        seq_tokens = prompt + [18]
        slots = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        req_row = torch.zeros(32, dtype=torch.int32, device=device)
        req_row[:9] = torch.tensor(slots, dtype=torch.int32, device=device)

        h_expected = _stamp_chain(
            labels=full_band.labels,
            slots=slots,
            tokens=seq_tokens,
            sources=full_band.real_kv_sources,
            hash_mode=RealKvHashMode.PARTIAL,
        )
        _stamp_chain(
            labels=swa_band.labels,
            slots=slots,
            tokens=seq_tokens,
            sources=swa_band.real_kv_sources,
            hash_mode=RealKvHashMode.PARTIAL,
        )

        req = _make_req(
            "reboot",
            prompt,
            outputs=outputs,
            cache_protected_len=8,
        )
        # 1. Clean 1-row suffix (rebootstrap seq_len=9, cache_protected=8).
        self.assertIsNone(
            verify_band_at_admission(
                req=req,
                req_row=req_row,
                band=full_band,
                seq_len=9,
                cache_protected_len=8,
                expected_terminal_hash=h_expected,
                real_kv_hash_mode=RealKvHashMode.PARTIAL,
            )
        )
        # 2. Clean 0-new-row full hit (cache_protected=9).
        self.assertIsNone(
            verify_band_at_admission(
                req=req,
                req_row=req_row,
                band=full_band,
                seq_len=9,
                cache_protected_len=9,
                expected_terminal_hash=h_expected,
                real_kv_hash_mode=RealKvHashMode.PARTIAL,
            )
        )
        # 3. Equal-length whole-prefix swap (different valid tokens of same length 9).
        wrong_hash = ExpectedPrefix().through(
            [20, 21, 22, 23, 24, 25, 26, 27], [28, 99], 9
        )
        err = verify_band_at_admission(
            req=req,
            req_row=req_row,
            band=full_band,
            seq_len=9,
            cache_protected_len=8,
            expected_terminal_hash=wrong_hash,
            real_kv_hash_mode=RealKvHashMode.PARTIAL,
        )
        self.assertIsNotNone(err)
        self.assertIn("terminal-hash mismatch", err)

        # 4. Clean cropped SWA tail [5, 9) + disjoint sink [0, 2) + tail [5, 9).
        self.assertIsNone(
            verify_band_at_admission(
                req=req,
                req_row=req_row,
                band=swa_band,
                seq_len=9,
                cache_protected_len=0,
                expected_terminal_hash=h_expected,
                real_kv_hash_mode=RealKvHashMode.PARTIAL,
                swa_window_size=4,
                evicted_seqlen=5,
                sink_tokens=2,
            )
        )
        # 5. Flip 1 byte in cropped SWA start slot (pos=5 -> slot=6) -> caught!
        swa_k[6].view(torch.uint8)[0] ^= 0x01
        swa_err = verify_band_at_admission(
            req=req,
            req_row=req_row,
            band=swa_band,
            seq_len=9,
            cache_protected_len=0,
            expected_terminal_hash=h_expected,
            real_kv_hash_mode=RealKvHashMode.PARTIAL,
            swa_window_size=4,
            evicted_seqlen=5,
            sink_tokens=2,
        )
        self.assertIsNotNone(swa_err)
        self.assertIn("slot=6 pos=5 fail_bits=0x4", swa_err)

        # 6. Flip 1 byte in 1-row suffix slot (pos=8 -> slot=9) -> caught!
        full_k[9].view(torch.uint8)[0] ^= 0x01
        k_err = verify_band_at_admission(
            req=req,
            req_row=req_row,
            band=full_band,
            seq_len=9,
            cache_protected_len=8,
            expected_terminal_hash=h_expected,
            real_kv_hash_mode=RealKvHashMode.PARTIAL,
        )
        self.assertIsNotNone(k_err)

    def test_four_column_dual_run_reduction_with_rank0_vs_rank1_differing_errors(self):
        """Rank 0 sees checksum failure on req 0 and canary unavail on req 2;
        Rank 1 sees canary failure on req 1 and clean req 0. Both ranks reduce
        all 4 columns via MAX and enforce the identical keep set [2] (or [] if
        mandatory expectation is enabled)."""
        rank0_cs = AdmissionEvalResult(fail=[1, 0, 0], unavail=[0, 0, 0])
        rank0_cn = AdmissionEvalResult(fail=[0, 0, 0], unavail=[0, 0, 1])
        rank1_cs = AdmissionEvalResult(fail=[0, 0, 0], unavail=[0, 0, 0])
        rank1_cn = AdmissionEvalResult(fail=[0, 1, 0], unavail=[0, 0, 0])

        def _fake_all_reduce(flags, group, op):
            # Simulate elementwise MAX across rank 0 and rank 1.
            r1 = rank1_cs.fail + rank1_cs.unavail + rank1_cn.fail + rank1_cn.unavail
            return [max(a, b) for a, b in zip(flags, r1, strict=True)]

        sink = CanaryMetricsSink()
        with mock.patch(
            "sglang.srt.kv_canary.pd_admission.all_reduce_flags",
            side_effect=_fake_all_reduce,
        ):
            dec = reduce_and_decide_dual_run(
                num_reqs=3,
                checksum_active=True,
                checksum_eval=rank0_cs,
                canary_mode=CanaryMode.ABORT,
                canary_eval=rank0_cn,
                tp_cpu_group=None,
                mandatory_canary_expectation=False,
                metrics_sink=sink,
            )
            self.assertEqual(dec.checksum_fail, [1, 0, 0])
            self.assertEqual(dec.canary_fail, [0, 1, 0])
            self.assertEqual(dec.canary_unavail, [0, 0, 1])
            # Both req 0 (checksum on rank 0) and req 1 (canary on rank 1) abort together.
            self.assertEqual(dec.abort_indices, [0, 1])
            self.assertEqual(dec.raise_indices, [])
            # Dual-run recorded 2 disagreements (req 0 & req 1); req 2 was unavail.
            snap = sink.snapshot()
            self.assertEqual(snap["pd_admission"][("dual_run", "disagree")], 2)

            # With mandatory_canary_expectation=True, req 2 (unavail) also aborts.
            dec_mandatory = reduce_and_decide_dual_run(
                num_reqs=3,
                checksum_active=True,
                checksum_eval=rank0_cs,
                canary_mode=CanaryMode.ABORT,
                canary_eval=rank0_cn,
                tp_cpu_group=None,
                mandatory_canary_expectation=True,
            )
            self.assertEqual(dec_mandatory.abort_indices, [0, 1, 2])

    def test_local_admission_exchange_matches_max_and_falls_back_on_overflow(self):
        clean = AdmissionEvalResult(fail=[0, 0], unavail=[0, 0])
        peer = [1, 0, 0, 0, 0, 0, 0, 1]
        for width in (7, 8, 12):
            with self.subTest(width=width):
                exchange = mock.Mock(width=width)
                exchange.allgather.return_value = [
                    [0] * width,
                    peer + [0] * (width - len(peer)),
                ]
                reduce = mock.Mock(return_value=peer)
                result = reduce_and_decide_dual_run(
                    num_reqs=2,
                    checksum_active=True,
                    checksum_eval=clean,
                    canary_mode=CanaryMode.ABORT,
                    canary_eval=clean,
                    mandatory_canary_expectation=True,
                    tp_cpu_group=None,
                    all_reduce_fn=reduce,
                    flag_exchange=exchange,
                )
                self.assertEqual(result.abort_indices, [0, 1])
                self.assertEqual(result.canary_unavail, [0, 1])
                if width < len(peer):
                    exchange.allgather.assert_not_called()
                    reduce.assert_called_once()
                else:
                    exchange.allgather.assert_called_once_with([0] * width)
                    reduce.assert_not_called()

    def test_evaluate_pd_admission_marks_input_embeds_unavail(self):
        device = _device()
        full_band, _ = _make_band(device=device, kind=PoolKind.FULL, sub_pool="full")
        req_pool = NS(
            size=8,
            row_width=16,
            req_to_token=torch.zeros((8, 16), dtype=torch.int32, device=device),
        )
        req_pool.req_to_token[1, :4] = torch.tensor(
            [1, 2, 3, 4], dtype=torch.int32, device=device
        )
        req_pool.req_to_token[2, :4] = torch.tensor(
            [1, 2, 3, 4], dtype=torch.int32, device=device
        )
        _stamp_chain(
            labels=full_band.labels,
            slots=[1, 2, 3, 4],
            tokens=[1, 2, 3, 4],
            sources=full_band.real_kv_sources,
            hash_mode=RealKvHashMode.PARTIAL,
        )
        req_clean = _make_req("clean-1", [1, 2, 3, 4], req_pool_idx=1)
        req_embeds = _make_req(
            "embeds-2", [1, 2, 3, 4], req_pool_idx=2, input_embeds=torch.zeros((4, 8))
        )
        fake_canary = NS(
            config=NS(mode=CanaryMode.ABORT, real_kv_hash_mode=RealKvHashMode.PARTIAL),
            _bands=(full_band,),
            _swa_window_size=0,
            state_canary=None,
        )
        sink = CanaryMetricsSink()
        ev = evaluate_pd_canary_admission(
            reqs=[req_clean, req_embeds],
            canary_manager=fake_canary,
            req_to_token_pool=req_pool,
            metrics_sink=sink,
        )
        self.assertEqual(ev.fail, [0, 0])
        self.assertEqual(ev.unavail, [0, 1])
        snap = sink.snapshot()
        self.assertEqual(snap["pd_admission"][("canary", "pass")], 1)
        self.assertEqual(snap["pd_admission"][("canary", "unavail")], 1)

    def test_evaluate_pd_admission_marks_input_embeds_unavail_and_catches_state_flip(
        self,
    ):
        device = _device()
        full_band, _ = _make_band(device=device, kind=PoolKind.FULL, sub_pool="full")
        req_pool = NS(
            size=8,
            row_width=16,
            req_to_token=torch.zeros((8, 16), dtype=torch.int32, device=device),
        )
        req_pool.req_to_token[1, :4] = torch.tensor(
            [1, 2, 3, 4], dtype=torch.int32, device=device
        )
        req_pool.req_to_token[2, :4] = torch.tensor(
            [1, 2, 3, 4], dtype=torch.int32, device=device
        )
        _stamp_chain(
            labels=full_band.labels,
            slots=[1, 2, 3, 4],
            tokens=[1, 2, 3, 4],
            sources=full_band.real_kv_sources,
            hash_mode=RealKvHashMode.PARTIAL,
        )

        # Attach real StateCanaryManager and flip 1 state byte post-seal.
        state_mgr, conv = _make_state_mgr(
            device,
            mode=CanaryMode.ABORT,
        )
        req_state = _make_req(
            "hybrid-1", [1, 2, 3, 4], req_pool_idx=1, holds_mamba=True, mamba_pool_idx=2
        )
        req_embeds = _make_req(
            "embeds-2", [1, 2, 3, 4], req_pool_idx=2, input_embeds=torch.zeros((4, 8))
        )
        state_mgr.seal_req_at_boundary(req_state, slot=2, boundary_len=4)
        conv[2].view(torch.uint8)[0] ^= 0x01

        fake_canary = NS(
            config=NS(mode=CanaryMode.ABORT, real_kv_hash_mode=RealKvHashMode.PARTIAL),
            _bands=(full_band,),
            _swa_window_size=0,
            state_canary=state_mgr,
        )
        sink = CanaryMetricsSink()
        ev = evaluate_pd_canary_admission(
            reqs=[req_state, req_embeds],
            canary_manager=fake_canary,
            req_to_token_pool=req_pool,
            metrics_sink=sink,
        )
        self.assertEqual(ev.fail, [1, 0])
        self.assertEqual(ev.unavail, [0, 1])
        self.assertIn("state_digest_mismatch", ev.messages[0])
        snap = sink.snapshot()
        self.assertEqual(snap["pd_admission"][("canary", "fail")], 1)
        self.assertEqual(snap["pd_admission"][("canary", "unavail")], 1)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA stream")
    def test_abort_mode_logs_late_post_admission_gpu_and_prefix_violations(self):
        device = _device()
        full_band, _ = _make_band(device=device, kind=PoolKind.FULL, sub_pool="full")
        req_pool = NS(
            size=8,
            row_width=16,
            req_to_token=torch.zeros((8, 16), dtype=torch.int32, device=device),
        )
        sink = CanaryMetricsSink()
        mgr = CanaryManager(
            config=CanaryConfig(
                mode=CanaryMode.ABORT,
                ring_capacity=2,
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
            bands=(full_band,),
            device=device,
            req_to_token_pool=req_pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=64,
                per_forward_write_req_capacity=8,
                per_forward_write_entry_capacity=64,
            ),
        )
        mgr.attach_metrics_sink(sink)
        # Late GPU violations (4 > ring_capacity=2 -> 2 dropped) must log+count, NOT raise!
        mgr._device_state.violation_log.violation_ring[0, 0] = 1
        mgr._device_state.violation_log.violation_ring[1, 0] = 1
        mgr._violation_reporter.log_or_raise_violation(
            write_index=4, outer_step_counter=mgr._outer_step_counter
        )
        self.assertFalse(mgr._violation_reporter.is_raised)

        # Late prefix error under ABORT logs+counts, does NOT raise!
        checker = PrefixChecker(mgr, (0, 0), metrics_sink=sink)
        checker._pending_lanes = 1
        checker.drain()

        snap = sink.snapshot()
        self.assertEqual(snap["violations"][("target", "gpu_slot")], 4)
        self.assertEqual(snap["skipped"][("target", "ring_dropped")], 2)
        self.assertEqual(snap["violations"][("target", "prefix")], 1)
        self.assertEqual(snap["prefix_outcomes"][("0", "missing")], 1)


class TestStateTelemetryAndOverlappingPrefixLifecycle(CustomTestCase):
    def test_mixed_active_inactive_missing_state_batch_separates_submitted_vs_device_verified(
        self,
    ):
        """Mixed batch [active slot 1, inactive tag 0 slot 2, missing tag -1 slot 3, OOB slot 99]:
        submitted attempts == 4, while device-verified/sealed counts strictly == 1."""
        device = _device()
        verified_counter = torch.zeros(1, dtype=torch.int64, device=device)
        sink = CanaryMetricsSink()
        mgr, conv = _make_state_mgr(
            device,
            mode=CanaryMode.LOG,
            verified_counter=verified_counter,
        )
        mgr.attach_metrics_sink(sink)

        slots = torch.tensor([1, 2, 3, 4, 99], dtype=torch.int64, device=device)
        tags = torch.tensor(
            [123456, 654321, 0, STATE_TAG_MISSING_EVIDENCE, 777777],
            dtype=torch.int64,
            device=device,
        )
        mgr.seal_slots(slots, tags, source="post_forward")
        # Only active valid slots 1 and 2 are sealed on device.
        self.assertEqual(mgr.device_sealed_count, 2)

        # Corrupt slot 2 post-seal so mixed verify has:
        # slot 1 active pass, slot 2 active corrupt, slot 3 inactive (0),
        # slot 4 missing (-1), slot 99 OOB.
        conv[2].view(torch.uint8)[0] ^= 0x01
        failures = mgr.verify_slots(slots, tags, source="pd_decode_arrival", sync=True)
        # Device completed active slots 1 & 2 -> device_verified_count == 2,
        # while exact source/outcome conservation gives:
        # submitted=5 == verified(1) + failed(3) + skipped(1).
        self.assertEqual(mgr.device_verified_count, 2)
        self.assertEqual(mgr.submitted_verifies_by_source["pd_decode_arrival"], 5)
        self.assertEqual(len(failures), 3)
        snap = sink.snapshot()
        self.assertEqual(snap["state_checks"][("pd_decode_arrival", "submitted")], 5)
        self.assertEqual(snap["state_checks"][("pd_decode_arrival", "verified")], 1)
        self.assertEqual(snap["state_checks"][("pd_decode_arrival", "failed")], 3)
        self.assertEqual(snap["state_checks"][("pd_decode_arrival", "skipped")], 1)

        # Now run one asynchronous pre_forward verify on clean slot 1 and flush via
        # PeriodicCanaryStatsLogger with stats_print_every_n_steps=0:
        # pd_decode_arrival MUST NOT be double-counted into pre_forward!
        from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
        from sglang.srt.kv_canary.runner.stats_logger import PeriodicCanaryStatsLogger
        from sglang.srt.kv_canary.state import CanaryDeviceState

        dev_state = CanaryDeviceState.allocate(
            config=CanaryConfig(
                mode=CanaryMode.LOG,
                ring_capacity=8,
                sweep_interval=0,
                real_kv_hash_mode=RealKvHashMode.NONE,
                enable_write_input_assert=False,
                enable_verify_token_assert=False,
                stats_print_every_n_steps=0,
            ),
            device=device,
            num_tags=len(CanaryLaunchTag),
            violation_write_index=torch.zeros(1, dtype=torch.int32, device=device),
        )
        # Wire shared device counter slot to mgr._verified_counter for exact accounting.
        state_idx = CanaryLaunchTag.STATE_VERIFY.value
        dev_state.verify_slot_counters[state_idx] = verified_counter[0]
        dev_state.verify_slot_counters[CanaryLaunchTag.HEAD_FULL.value] = 17
        dev_state.write_slot_counters[CanaryLaunchTag.HEAD_FULL.value] = 9
        mgr._verified_counter = dev_state.verify_slot_counters[
            state_idx : state_idx + 1
        ]
        mgr.verify_slots(
            torch.tensor([1], dtype=torch.int64, device=device),
            torch.tensor([123456], dtype=torch.int64, device=device),
            source="pre_forward",
            sync=False,
        )
        stats_logger = PeriodicCanaryStatsLogger(
            config=CanaryConfig(
                mode=CanaryMode.LOG,
                ring_capacity=8,
                sweep_interval=0,
                real_kv_hash_mode=RealKvHashMode.NONE,
                enable_write_input_assert=False,
                enable_verify_token_assert=False,
                stats_print_every_n_steps=0,
            ),
            runner_label="target",
            device_state=dev_state,
            active_tags=(CanaryLaunchTag.HEAD_FULL,),
            outer_step_counter_getter=lambda: 1,
            sweep_orchestrator=NS(sweep_passes=0),
            d2h_stream=None,
            state_canary_getter=lambda: mgr,
            metrics_sink=sink,
        )
        with mock.patch.object(
            stats_logger,
            "_snapshot_device_payload",
            wraps=stats_logger._snapshot_device_payload,
        ) as snapshot:
            stats_logger.flush_metrics()
            stats_logger.flush_metrics()
            self.assertEqual(snapshot.call_count, 1)

            # A restore may seal state without advancing the forward counter.
            mgr.seal_slots(slots[:1], tags[:1], source="restore")
            stats_logger.flush_metrics()
            self.assertEqual(snapshot.call_count, 2)
            mgr.verify_slots(slots[:1], tags[:1], source="restore", sync=False)
            stats_logger.flush_metrics()
            stats_logger.flush_metrics()
            self.assertEqual(snapshot.call_count, 3)
        snap2 = sink.snapshot()
        self.assertEqual(snap2["state_checks"][("pd_decode_arrival", "verified")], 1)
        self.assertEqual(snap2["state_checks"][("pre_forward", "verified")], 1)
        self.assertEqual(snap2["state_checks"][("post_forward", "sealed")], 3)
        self.assertEqual(snap2["state_checks"][("retraction_restore", "verified")], 1)
        self.assertEqual(snap2["tokens"][("target", "verify")], 17)
        self.assertEqual(snap2["tokens"][("target", "write")], 9)

    def test_async_state_metrics_classify_corrupt_missing_invalid_and_skip_across_both_forward_sources(
        self,
    ):
        """Mixed 5-lane async verify (sync=False) through BOTH decode_pre_forward
        and cow_or_extend_pre_forward across two export periods and two idle
        flushes with stats_print_every_n_steps=0 must report exact conservation:
        1 verified, 3 failed (corrupt + missing + OOB), 1 skipped per 5 lanes,
        all normalized under pre_forward (zero mislabeled under cow)."""
        from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
        from sglang.srt.kv_canary.runner.stats_logger import (
            _METRICS_ONLY_EXPORT_PERIOD,
            PeriodicCanaryStatsLogger,
        )
        from sglang.srt.kv_canary.state import CanaryDeviceState

        device = _device()
        dev_state = CanaryDeviceState.allocate(
            config=CanaryConfig(
                mode=CanaryMode.LOG,
                ring_capacity=8,
                sweep_interval=0,
                real_kv_hash_mode=RealKvHashMode.NONE,
                enable_write_input_assert=False,
                enable_verify_token_assert=False,
                stats_print_every_n_steps=0,
            ),
            device=device,
            num_tags=len(CanaryLaunchTag),
            violation_write_index=torch.zeros(1, dtype=torch.int32, device=device),
        )
        state_idx = CanaryLaunchTag.STATE_VERIFY.value
        sink = CanaryMetricsSink()
        mgr, conv = _make_state_mgr(
            device,
            mode=CanaryMode.LOG,
            violation_log=dev_state.violation_log,
            verified_counter=dev_state.verify_slot_counters[state_idx : state_idx + 1],
        )
        mgr.attach_metrics_sink(sink)

        slots = torch.tensor([1, 2, 3, 4, 99], dtype=torch.int64, device=device)
        tags = torch.tensor(
            [123456, 654321, 0, STATE_TAG_MISSING_EVIDENCE, 777777],
            dtype=torch.int64,
            device=device,
        )
        mgr.seal_slots(slots, tags, source="post_forward")
        conv[2].view(torch.uint8)[0] ^= 0x01

        step_box = [0]
        stats_logger = PeriodicCanaryStatsLogger(
            config=CanaryConfig(
                mode=CanaryMode.LOG,
                ring_capacity=8,
                sweep_interval=0,
                real_kv_hash_mode=RealKvHashMode.NONE,
                enable_write_input_assert=False,
                enable_verify_token_assert=False,
                stats_print_every_n_steps=0,
            ),
            runner_label="target",
            device_state=dev_state,
            active_tags=(CanaryLaunchTag.HEAD_FULL,),
            outer_step_counter_getter=lambda: step_box[0],
            sweep_orchestrator=NS(sweep_passes=0),
            d2h_stream=None,
            state_canary_getter=lambda: mgr,
            metrics_sink=sink,
        )

        # Period 1: decode_pre_forward (sync=False).
        mgr.verify_slots(slots, tags, source="decode_pre_forward", sync=False)
        step_box[0] = _METRICS_ONLY_EXPORT_PERIOD
        payload1 = stats_logger._compute_on_device()
        self.assertIsNotNone(payload1)
        stats_logger._postprocess_on_host(
            {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in payload1.items()
            }
        )
        s1 = sink.snapshot()["state_checks"]
        self.assertEqual(s1.get(("pre_forward", "submitted"), 0), 5)
        self.assertEqual(s1.get(("pre_forward", "verified"), 0), 1)
        self.assertEqual(s1.get(("pre_forward", "failed"), 0), 3)
        self.assertEqual(s1.get(("pre_forward", "skipped"), 0), 1)
        self.assertEqual(s1.get(("cow", "submitted"), 0), 0)
        self.assertEqual(s1.get(("cow", "verified"), 0), 0)

        # Period 2: cow_or_extend_pre_forward (sync=False) + two idempotent idle flushes.
        mgr.verify_slots(slots, tags, source="cow_or_extend_pre_forward", sync=False)
        step_box[0] = _METRICS_ONLY_EXPORT_PERIOD * 2
        payload2 = stats_logger._compute_on_device()
        self.assertIsNotNone(payload2)
        stats_logger._postprocess_on_host(
            {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in payload2.items()
            }
        )
        stats_logger.flush_metrics()
        stats_logger.flush_metrics()
        s2 = sink.snapshot()["state_checks"]
        self.assertEqual(s2.get(("pre_forward", "submitted"), 0), 10)
        self.assertEqual(s2.get(("pre_forward", "verified"), 0), 2)
        self.assertEqual(s2.get(("pre_forward", "failed"), 0), 6)
        self.assertEqual(s2.get(("pre_forward", "skipped"), 0), 2)
        self.assertEqual(s2.get(("cow", "submitted"), 0), 0)
        self.assertEqual(s2.get(("cow", "verified"), 0), 0)

    def test_health_checks_excluded_from_dual_run_agreement_and_exact_counter_values(
        self,
    ):
        """Health checks skipped by both detectors must emit zero dual_run agreement
        deltas, while eligible clean/disagree/joint-fail/unavail rows emit exact deltas."""
        sink_health = CanaryMetricsSink()
        ev_zero = AdmissionEvalResult(fail=[0, 0], unavail=[0, 0])
        dec_health = reduce_and_decide_dual_run(
            num_reqs=2,
            checksum_active=True,
            checksum_eval=ev_zero,
            canary_mode=CanaryMode.ABORT,
            canary_eval=ev_zero,
            tp_cpu_group=None,
            mandatory_canary_expectation=True,
            eligible_mask=[False, False],
            metrics_sink=sink_health,
            all_reduce_fn=lambda vals, _g, _op: list(vals),
        )
        self.assertEqual(dec_health.abort_indices, [])
        self.assertEqual(sink_health.snapshot()["pd_admission"], {})

        # Mixed 5-row batch:
        # 0: health check (excluded)
        # 1: clean (agree_pass)
        # 2: checksum fail only (disagree)
        # 3: joint fail (agree_fail)
        # 4: canary unavail (excluded from dual_run agreement, aborted under mandatory)
        sink_mix = CanaryMetricsSink()
        cs_ev = AdmissionEvalResult(fail=[0, 0, 1, 1, 0], unavail=[0, 0, 0, 0, 0])
        cn_ev = AdmissionEvalResult(fail=[0, 0, 0, 1, 0], unavail=[0, 0, 0, 0, 1])
        dec_mix = reduce_and_decide_dual_run(
            num_reqs=5,
            checksum_active=True,
            checksum_eval=cs_ev,
            canary_mode=CanaryMode.ABORT,
            canary_eval=cn_ev,
            tp_cpu_group=None,
            mandatory_canary_expectation=True,
            eligible_mask=[False, True, True, True, True],
            metrics_sink=sink_mix,
            all_reduce_fn=lambda vals, _g, _op: list(vals),
        )
        self.assertEqual(dec_mix.abort_indices, [2, 3, 4])
        adm = sink_mix.snapshot()["pd_admission"]
        self.assertEqual(adm.get(("dual_run", "agree_pass"), 0), 1)
        self.assertEqual(adm.get(("dual_run", "disagree"), 0), 1)
        self.assertEqual(adm.get(("dual_run", "agree_fail"), 0), 1)

    def test_sync_and_async_state_failures_report_exactly_one_violation_each_across_polls_and_overflow(
        self,
    ):
        """A synchronous state failure must report once under kind='state' without
        being re-counted under kind='gpu_slot' when the shared violation ring is
        subsequently polled; asynchronous failures report strictly via the ring
        (including ring overflow drop accounting)."""
        from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
        from sglang.srt.kv_canary.runner.stats_logger import (
            _METRICS_ONLY_EXPORT_PERIOD,
            PeriodicCanaryStatsLogger,
        )
        from sglang.srt.kv_canary.runner.violation_reporter import ViolationReporter
        from sglang.srt.kv_canary.state import CanaryDeviceState

        device = _device()
        cfg = CanaryConfig(
            mode=CanaryMode.ABORT,
            ring_capacity=1,
            sweep_interval=0,
            real_kv_hash_mode=RealKvHashMode.NONE,
            enable_write_input_assert=False,
            enable_verify_token_assert=False,
            stats_print_every_n_steps=0,
        )
        dev_state = CanaryDeviceState.allocate(
            config=cfg,
            device=device,
            num_tags=len(CanaryLaunchTag),
            violation_write_index=torch.zeros(1, dtype=torch.int32, device=device),
        )
        sink = CanaryMetricsSink()
        step_box = [1]
        reporter = ViolationReporter(
            config=cfg,
            device_state=dev_state,
            runner_label="target",
            metrics_sink=sink,
        )
        state_idx = CanaryLaunchTag.STATE_VERIFY.value
        mgr, conv = _make_state_mgr(
            device,
            mode=CanaryMode.ABORT,
            violation_log=dev_state.violation_log,
            verified_counter=dev_state.verify_slot_counters[state_idx : state_idx + 1],
        )
        mgr.attach_metrics_sink(sink)
        stats_logger = PeriodicCanaryStatsLogger(
            config=cfg,
            runner_label="target",
            device_state=dev_state,
            active_tags=(CanaryLaunchTag.HEAD_FULL,),
            outer_step_counter_getter=lambda: step_box[0],
            sweep_orchestrator=NS(sweep_passes=0),
            d2h_stream=None,
            state_canary_getter=lambda: mgr,
            metrics_sink=sink,
        )

        # Seal slots 1 & 2 cleanly, then corrupt slot 2.
        mgr.seal_slots(
            torch.tensor([1, 2], dtype=torch.int64, device=device),
            torch.tensor([111, 222], dtype=torch.int64, device=device),
            source="post_forward",
        )
        conv[2].view(torch.uint8)[0] ^= 0x01

        # 1. Synchronous PD arrival check on corrupt slot 2 -> MUST report 1 state violation,
        # 0 gpu_slot violations even across a clean following forward, repeated polls, and idle flush.
        failures = mgr.verify_slots(
            torch.tensor([2], dtype=torch.int64, device=device),
            torch.tensor([222], dtype=torch.int64, device=device),
            source="pd_decode_arrival",
            sync=True,
            raise_on_failure=False,
        )
        self.assertEqual(len(failures), 1)
        mgr.verify_slots(
            torch.tensor([1], dtype=torch.int64, device=device),
            torch.tensor([111], dtype=torch.int64, device=device),
            source="decode_pre_forward",
            sync=False,
        )
        ring_idx_after_sync = int(dev_state.violation_log.violation_write_index.item())
        self.assertEqual(ring_idx_after_sync, 0)
        reporter.log_or_raise_violation(
            write_index=ring_idx_after_sync, outer_step_counter=step_box[0]
        )
        reporter.log_or_raise_violation(
            write_index=ring_idx_after_sync, outer_step_counter=step_box[0]
        )
        stats_logger.flush_metrics()
        stats_logger.flush_metrics()
        snap1 = sink.snapshot()
        self.assertEqual(snap1["violations"].get(("target", "state"), 0), 1)
        self.assertEqual(snap1["violations"].get(("target", "gpu_slot"), 0), 0)
        self.assertEqual(sum(snap1["violations"].values()), 1)
        self.assertEqual(
            snap1["state_checks"].get(("pd_decode_arrival", "failed"), 0), 1
        )
        self.assertEqual(snap1["state_checks"].get(("pre_forward", "verified"), 0), 1)

        # 2. Asynchronous pre_forward check with 2 failing lanes (overflowing ring_capacity=1)
        # -> MUST report strictly via gpu_slot (+2) + ring_dropped (+1), leaving state at 1.
        step_box[0] = _METRICS_ONLY_EXPORT_PERIOD
        mgr.verify_slots(
            torch.tensor([2, 99], dtype=torch.int64, device=device),
            torch.tensor([222, 333], dtype=torch.int64, device=device),
            source="decode_pre_forward",
            sync=False,
        )
        ring_idx_after_async = int(dev_state.violation_log.violation_write_index.item())
        self.assertEqual(ring_idx_after_async, 2)
        reporter.log_or_raise_violation(
            write_index=ring_idx_after_async, outer_step_counter=step_box[0]
        )
        reporter.log_or_raise_violation(
            write_index=ring_idx_after_async, outer_step_counter=step_box[0]
        )
        stats_logger.flush_metrics()
        snap2 = sink.snapshot()
        self.assertEqual(snap2["violations"].get(("target", "state"), 0), 1)
        self.assertEqual(snap2["violations"].get(("target", "gpu_slot"), 0), 2)
        self.assertEqual(snap2["skipped"].get(("target", "ring_dropped"), 0), 1)
        self.assertEqual(sum(snap2["violations"].values()), 3)
        self.assertEqual(snap2["state_checks"].get(("pre_forward", "failed"), 0), 2)

    def test_batched_pd_admission_uses_single_launch_on_clean_batch_and_attributes_mixed_failures(
        self,
    ):
        """Multi-request PD admission batches clean verification into one verify
        launch per band, and falls back to exact per-request attribution when any
        request in the batch has a KV byte mismatch, terminal mismatch, or unbound slot."""
        import sglang.srt.kv_canary.pd_admission as pd_mod

        device = _device()
        band, k_cache = _make_band(
            device=device, num_slots=64, hash_mode=RealKvHashMode.PARTIAL
        )
        req_to_token = torch.zeros((8, 16), dtype=torch.int32, device=device)
        reqs = []
        prompts = [
            [10, 11, 12, 13],
            [20, 21, 22, 23],
            [30, 31, 32, 33],
            [40, 41, 42, 43],
        ]
        for b, prompt in enumerate(prompts):
            slots = [1 + b * 4 + j for j in range(4)]
            req_to_token[b, :4] = torch.tensor(slots, dtype=torch.int32, device=device)
            _stamp_chain(
                labels=band.labels,
                slots=slots,
                tokens=prompt,
                sources=band.real_kv_sources,
                hash_mode=RealKvHashMode.PARTIAL,
            )
            reqs.append(_make_req(f"batch-r{b}", prompt, req_pool_idx=b))

        cm = NS(
            _bands=(band,),
            _swa_window_size=0,
            config=NS(real_kv_hash_mode=RealKvHashMode.PARTIAL),
            state_canary=None,
        )
        req_pool = NS(req_to_token=req_to_token)
        sink_clean = CanaryMetricsSink()
        real_launch = pd_mod.launch_canary_verify_kernel
        call_count = [0]

        def _counting_launch(*args, **kwargs):
            call_count[0] += 1
            return real_launch(*args, **kwargs)

        with mock.patch.object(pd_mod, "launch_canary_verify_kernel", _counting_launch):
            ev_clean = evaluate_pd_canary_admission(
                reqs=reqs,
                canary_manager=cm,
                req_to_token_pool=req_pool,
                metrics_sink=sink_clean,
            )
        self.assertEqual(call_count[0], 1)
        self.assertEqual(ev_clean.fail, [0, 0, 0, 0])
        self.assertEqual(ev_clean.unavail, [0, 0, 0, 0])
        self.assertEqual(
            sink_clean.snapshot()["pd_admission"].get(("canary", "pass"), 0), 4
        )

        # Mixed failures in one 4-request batch:
        # req 0: clean
        # req 1: corrupted real KV byte on slot 6
        # req 2: wrong prompt token (terminal hash mismatch)
        # req 3: unbound slot 0 in req_to_token
        k_cache[6].view(torch.uint8)[0] ^= 0xFF
        reqs[2].origin_input_ids = array("q", [30, 31, 32, 999])
        reqs[2].canary_prefix = None
        req_to_token[3, 2] = 0

        sink_mixed = CanaryMetricsSink()
        ev_mixed = evaluate_pd_canary_admission(
            reqs=reqs,
            canary_manager=cm,
            req_to_token_pool=req_pool,
            metrics_sink=sink_mixed,
        )
        self.assertEqual(ev_mixed.fail, [0, 1, 1, 1])
        self.assertNotIn(0, ev_mixed.messages)
        self.assertIn("verify violation", ev_mixed.messages[1])
        self.assertIn("terminal-hash mismatch", ev_mixed.messages[2])
        self.assertIn("unbound slot=", ev_mixed.messages[3])
        adm = sink_mixed.snapshot()["pd_admission"]
        self.assertEqual(adm.get(("canary", "pass"), 0), 1)
        self.assertEqual(adm.get(("canary", "fail"), 0), 3)

    def test_batched_pd_admission_first_pass_attribution_handles_transient_faults_and_ring_boundaries(
        self,
    ):
        """Transient first-pass failures that disappear before diagnostic replay
        must remain attributed to the owning request(s) across stored-position
        corruption, OOB slots, appearing+disappearing faults, isolated row/term
        ring boundaries, combined overflow, mid-batch missing expectations, and
        shared physical slots."""
        import sglang.srt.kv_canary.pd_admission as pd_mod

        device = _device()

        def _make_clean_setup(prompts: list[list[int]], *, num_slots: int = 128):
            band, k_cache = _make_band(
                device=device, num_slots=num_slots, hash_mode=RealKvHashMode.PARTIAL
            )
            req_to_token = torch.zeros(
                (len(prompts), 16), dtype=torch.int32, device=device
            )
            reqs = []
            slot_lists = []
            next_slot = 1
            for b, prompt in enumerate(prompts):
                slots = [next_slot + j for j in range(len(prompt))]
                next_slot += len(prompt)
                slot_lists.append(slots)
                req_to_token[b, : len(prompt)] = torch.tensor(
                    slots, dtype=torch.int32, device=device
                )
                _stamp_chain(
                    labels=band.labels,
                    slots=slots,
                    tokens=prompt,
                    sources=band.real_kv_sources,
                    hash_mode=RealKvHashMode.PARTIAL,
                )
                reqs.append(_make_req(f"t-r{b}", prompt, req_pool_idx=b))
            cm = NS(
                _bands=(band,),
                _swa_window_size=0,
                config=NS(real_kv_hash_mode=RealKvHashMode.PARTIAL),
                state_canary=None,
            )
            return band, k_cache, NS(req_to_token=req_to_token), reqs, slot_lists, cm

        def _run_with_post_first_pass_hook(reqs, cm, req_pool, on_first_outcome):
            real_launch = pd_mod._run_band_verify_launch
            observed: list[tuple[int, int, int]] = []

            def _wrapped(**kwargs):
                out = real_launch(**kwargs)
                observed.append((out.n_unbound, out.vcount, out.term_vcount))
                if len(observed) == 1:
                    on_first_outcome(out)
                return out

            with mock.patch.object(pd_mod, "_run_band_verify_launch", _wrapped):
                ev = evaluate_pd_canary_admission(
                    reqs=reqs, canary_manager=cm, req_to_token_pool=req_pool
                )
            return ev, observed[0]

        # 1. Corrupt stored position (slot 5, stored pos 99) on A restored before replay.
        with self.subTest("transient_corrupt_stored_pos_only_rejects_owner"):
            band, _k, req_pool, reqs, slot_lists, cm = _make_clean_setup(
                [[10, 11, 12, 13, 14, 15], [20, 21, 22], [30, 31, 32]]
            )
            rows = band.labels.view(torch.int64).reshape(-1, 4)
            # slot_lists[0][4] == slot 5 (non-terminal pos 4).
            self.assertEqual(slot_lists[0][4], 5)
            orig_pos = int(rows[5, CANARY_FIELD_POSITION].item())
            rows[5, CANARY_FIELD_POSITION] = 99
            ev, counts = _run_with_post_first_pass_hook(
                reqs,
                cm,
                req_pool,
                lambda _o: rows.__setitem__((5, CANARY_FIELD_POSITION), orig_pos),
            )
            self.assertEqual(counts, (0, 2, 0))  # pos mismatch on 5 + chain link on 6
            self.assertEqual(ev.fail, [1, 0, 0])
            self.assertIn("slot=5", ev.messages[0])

        # 2. OOB slot 73 on A restored before replay -> ONLY A rejected, B & C survive.
        with self.subTest("transient_oob_slot_73_only_rejects_owner"):
            band, _k, req_pool, reqs, slot_lists, cm = _make_clean_setup(
                [[10, 11, 12], [20, 21, 22], [30, 31, 32]], num_slots=64
            )
            orig_slot = int(req_pool.req_to_token[0, 2].item())
            req_pool.req_to_token[0, 2] = 73
            ev, counts = _run_with_post_first_pass_hook(
                reqs,
                cm,
                req_pool,
                lambda _o: req_pool.req_to_token.__setitem__((0, 2), orig_slot),
            )
            self.assertEqual(counts, (1, 1, 1))
            self.assertEqual(ev.fail, [1, 0, 0])
            self.assertIn("unbound slot=-2", ev.messages[0])

        # 3. Disappearing A + newly appearing B (unchanged count 1) -> A & B rejected, C survives.
        with self.subTest("disappearing_a_plus_appearing_b_rejects_both"):
            band, k_cache, req_pool, reqs, slot_lists, cm = _make_clean_setup(
                [[10, 11, 12], [20, 21, 22], [30, 31, 32]]
            )
            slot_a = slot_lists[0][1]
            slot_b = slot_lists[1][1]
            k_cache[slot_a].view(torch.uint8)[0] ^= 0x01

            def _swap_fault(_o):
                k_cache[slot_a].view(torch.uint8)[0] ^= 0x01
                k_cache[slot_b].view(torch.uint8)[0] ^= 0x01

            ev, counts = _run_with_post_first_pass_hook(reqs, cm, req_pool, _swap_fault)
            self.assertEqual(counts, (0, 1, 0))
            self.assertEqual(ev.fail, [1, 1, 0])

        # 4. Isolated terminal ring boundary: (row=0, term=4) vs (row=0, term=5).
        for bad_n, expect_overflow in ((4, False), (5, True)):
            with self.subTest(
                f"isolated_terminal_ring_bad_{bad_n}_overflow_{expect_overflow}"
            ):
                prompts = [[100 + i] for i in range(bad_n + 1)]
                band, _k, req_pool, reqs, slot_lists, cm = _make_clean_setup(prompts)
                rows = band.labels.view(torch.int64).reshape(-1, 4)
                saved = []
                for i in range(bad_n):
                    s = slot_lists[i][0]
                    saved.append((s, int(rows[s, CANARY_FIELD_TOKEN].item())))
                    rows[s, CANARY_FIELD_TOKEN] = 9999 + i

                def _restore_terms(_o, _saved=saved, _rows=rows):
                    for s, tok in _saved:
                        _rows[s, CANARY_FIELD_TOKEN] = tok

                ev, counts = _run_with_post_first_pass_hook(
                    reqs, cm, req_pool, _restore_terms
                )
                self.assertEqual(counts, (0, 0, bad_n))
                if expect_overflow:
                    self.assertEqual(ev.fail, [1] * (bad_n + 1))
                else:
                    self.assertEqual(ev.fail, [1] * bad_n + [0])

        # 5. Isolated row ring boundary: (row=8, term=0) vs (row=9, term=0).
        for bad_n, expect_overflow in ((8, False), (9, True)):
            with self.subTest(
                f"isolated_row_ring_bad_{bad_n}_overflow_{expect_overflow}"
            ):
                prompts = [[200 + 2 * i, 201 + 2 * i] for i in range(bad_n + 1)]
                band, _k, req_pool, reqs, slot_lists, cm = _make_clean_setup(prompts)
                rows = band.labels.view(torch.int64).reshape(-1, 4)
                saved = []
                # Corrupt pos=0 token ONLY: s0 still passes row verify (prev=-1),
                # s1 fails row verify (prev_hash != hash(s0)), while s1 terminal
                # hash extend(s1.prev_hash, s1.tok, 1) stays valid (term_vcount==0)!
                for i in range(bad_n):
                    s0 = slot_lists[i][0]
                    saved.append((s0, int(rows[s0, CANARY_FIELD_TOKEN].item())))
                    rows[s0, CANARY_FIELD_TOKEN] = 8888 + i

                def _restore_rows(_o, _saved=saved, _rows=rows):
                    for s0, tok in _saved:
                        _rows[s0, CANARY_FIELD_TOKEN] = tok

                ev, counts = _run_with_post_first_pass_hook(
                    reqs, cm, req_pool, _restore_rows
                )
                self.assertEqual(counts, (0, bad_n, 0))
                if expect_overflow:
                    self.assertEqual(ev.fail, [1] * (bad_n + 1))
                else:
                    self.assertEqual(ev.fail, [1] * bad_n + [0])

        # 6. Combined overflow control: (row=8, term=8) -> terminal ring overflows despite row ring fitting.
        with self.subTest("combined_row8_term8_overflows_terminal_ring"):
            prompts = [[300 + i] for i in range(9)]
            band, _k, req_pool, reqs, slot_lists, cm = _make_clean_setup(prompts)
            rows = band.labels.view(torch.int64).reshape(-1, 4)
            saved = []
            for i in range(8):
                s = slot_lists[i][0]
                saved.append((s, int(rows[s, CANARY_FIELD_POSITION].item())))
                rows[s, CANARY_FIELD_POSITION] = 77

            def _restore_comb(_o, _saved=saved, _rows=rows):
                for s, pos in _saved:
                    _rows[s, CANARY_FIELD_POSITION] = pos

            ev, counts = _run_with_post_first_pass_hook(
                reqs, cm, req_pool, _restore_comb
            )
            self.assertEqual(counts, (0, 8, 8))
            self.assertEqual(ev.fail, [1] * 9)

        # 7. Mid-batch missing expectation (input_embeds at req 1) does not shift req 2 ownership.
        with self.subTest("mid_batch_input_embeds_preserves_terminal_ownership"):
            prompts = [[10, 11], [20, 21], [30, 31]]
            band, _k, req_pool, reqs, slot_lists, cm = _make_clean_setup(prompts)
            reqs[1].input_embeds = torch.zeros((2, 8))
            rows = band.labels.view(torch.int64).reshape(-1, 4)
            s_term2 = slot_lists[2][1]
            orig_tok = int(rows[s_term2, CANARY_FIELD_TOKEN].item())
            rows[s_term2, CANARY_FIELD_TOKEN] = 7777
            ev, counts = _run_with_post_first_pass_hook(
                reqs,
                cm,
                req_pool,
                lambda _o: rows.__setitem__((s_term2, CANARY_FIELD_TOKEN), orig_tok),
            )
            self.assertEqual(counts, (0, 0, 1))
            self.assertEqual(ev.unavail, [0, 1, 0])
            self.assertEqual(ev.fail, [0, 0, 1])

        # 8. Shared physical slot across 2 requests restored before replay -> both fail, C survives.
        with self.subTest("shared_physical_slot_implicates_both_owners_only"):
            prompts = [[10, 11, 12], [10, 11, 12], [30, 31, 32]]
            band, k_cache, req_pool, reqs, slot_lists, cm = _make_clean_setup(prompts)
            # Share slots [1, 2, 3] between req 0 and req 1.
            req_pool.req_to_token[1, :3] = req_pool.req_to_token[0, :3]
            shared_slot = slot_lists[0][1]
            k_cache[shared_slot].view(torch.uint8)[0] ^= 0x01

            def _restore_shared(_o):
                k_cache[shared_slot].view(torch.uint8)[0] ^= 0x01

            ev, counts = _run_with_post_first_pass_hook(
                reqs, cm, req_pool, _restore_shared
            )
            self.assertEqual(counts, (0, 2, 0))
            self.assertEqual(ev.fail, [1, 1, 0])

        # 9. Prompt replacement requires resetting canary_prefix to avoid stale cache.
        with self.subTest("prompt_replacement_requires_canary_prefix_reset"):
            from sglang.srt.kv_canary.pd_admission import (
                compute_authoritative_terminal_hash,
            )

            req = _make_req("replace-prompt", [1, 2, 3, 4])
            h1 = compute_authoritative_terminal_hash(req, 4)
            self.assertIsNotNone(h1)
            req.origin_input_ids = array("q", [9, 8, 7, 6])
            req.canary_prefix = None
            h2 = compute_authoritative_terminal_hash(req, 4)
            self.assertNotEqual(h1, h2)
            self.assertEqual(h2, ExpectedPrefix().through([9, 8, 7, 6], [], 4))

    def test_writes_only_log_fails_cached_read_coverage_assertion(self):
        writes_only = (
            "[canary] runner=target step=100 protected_tokens=512 "
            "verify_tokens=0 write_tokens=512 sweep_passes=0 violations=0\n"
        )
        with self.assertRaises(AssertionError):
            assert_cached_reads_verified_in_log(writes_only)

        good_log = (
            "[canary] runner=target step=100 protected_tokens=1024 "
            "verify_tokens=512 write_tokens=512 sweep_passes=0 violations=0\n"
        )
        self.assertEqual(assert_cached_reads_verified_in_log(good_log), 512)


class TestDraftAdmissionAllocatorAuditAndIsolation(CustomTestCase):
    def test_draft_only_fault_rejects_affected_req_and_respects_draft_allocator(self):
        device = _device()
        t_band, t_k = _make_band(device=device, hash_mode=RealKvHashMode.ALL)
        d_band, d_k = _make_band(device=device, hash_mode=RealKvHashMode.ALL)

        # Target uses virtual IDs shifted by +10 (simulating unified virtual addressing),
        # while draft owns a separate direct static req_to_token_pool!
        t_pool = NS(req_to_token=torch.zeros((4, 16), dtype=torch.int32, device=device))
        d_pool = NS(req_to_token=torch.zeros((4, 16), dtype=torch.int32, device=device))
        prompts = [[10, 11, 12, 13], [20, 21, 22, 23]]
        for idx, p in enumerate(prompts):
            phys = [1 + idx * 4 + j for j in range(4)]
            virt = [s + 10 for s in phys]
            t_pool.req_to_token[idx + 1, :4] = torch.tensor(
                virt, dtype=torch.int32, device=device
            )
            d_pool.req_to_token[idx + 1, :4] = torch.tensor(
                phys, dtype=torch.int32, device=device
            )
            _stamp_chain(
                labels=t_band.labels,
                slots=phys,
                tokens=p,
                sources=t_band.real_kv_sources,
                hash_mode=RealKvHashMode.ALL,
            )
            _stamp_chain(
                labels=d_band.labels,
                slots=phys,
                tokens=p,
                sources=d_band.real_kv_sources,
                hash_mode=RealKvHashMode.ALL,
            )

        t_alloc = NS(translate_kv_indices_for_transfer=lambda x: x - 10)
        d_alloc_identity = NS(translate_kv_indices_for_transfer=lambda x: x)
        t_cm = NS(
            config=NS(real_kv_hash_mode=RealKvHashMode.ALL),
            _bands=(t_band,),
            _swa_window_size=0,
            state_canary=None,
            _req_to_token_pool=t_pool,
        )
        d_cm = NS(
            config=NS(real_kv_hash_mode=RealKvHashMode.ALL),
            _bands=(d_band,),
            _swa_window_size=0,
            state_canary=None,
            _req_to_token_pool=d_pool,
        )
        reqs = [
            _make_req("req-bad-draft", prompts[0], req_pool_idx=1),
            _make_req("req-healthy", prompts[1], req_pool_idx=2),
        ]

        # 1. Both clean: succeeds with explicit identity draft_allocator AND with implicit separate pool.
        ev_clean = evaluate_pd_canary_admission(
            reqs=reqs,
            canary_manager=t_cm,
            req_to_token_pool=t_pool,
            allocator=t_alloc,
            draft_canary_manager=d_cm,
            draft_allocator=d_alloc_identity,
        )
        self.assertEqual(ev_clean.fail, [0, 0])
        ev_clean_implicit = evaluate_pd_canary_admission(
            reqs=reqs,
            canary_manager=t_cm,
            req_to_token_pool=t_pool,
            allocator=t_alloc,
            draft_canary_manager=d_cm,
        )
        self.assertEqual(ev_clean_implicit.fail, [0, 0])

        # Exercise the scheduler path. A stale draft-only row must not drop its sibling.
        from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin

        d_k[2].view(torch.uint8)[0] ^= 0xFF
        t_cm.config.mode = CanaryMode.ABORT
        draft = NS(canary_manager=d_cm, token_to_kv_pool_allocator=d_alloc_identity)
        aborted, kept = [], []
        sched = NS(
            kv_checksum_computer=None,
            tp_worker=NS(model_runner=NS(canary_manager=t_cm, runner_ids=None)),
            spec_worker=NS(draft_model_runners=lambda: (draft,)),
            req_to_token_pool=t_pool,
            token_to_kv_pool_allocator=t_alloc,
            attn_tp_cpu_group=None,
            _handle_pd_admission_abort=lambda req, msg, **kw: aborted.append(
                (req.rid, msg)
            ),
        )
        batch = NS(
            reqs=reqs, filter_batch=lambda keep_indices: kept.extend(keep_indices)
        )
        with mock.patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=lambda flags, *_: flags,
        ):
            SchedulerDisaggregationDecodeMixin._verify_pd_admission(sched, batch)
        self.assertEqual(kept, [1])
        self.assertEqual([rid for rid, _ in aborted], [reqs[0].rid])
        self.assertTrue(aborted[0][1].startswith("draft "))


class TestHybridStateAdmissionFailClosed(CustomTestCase):
    """Fail-closed admission checks for hybrid recurrent-state targets."""

    def _setup_kv_rows(
        self, device: torch.device, prompts: list[list[int]], *, holds_state_slots: bool
    ):
        band, k_cache = _make_band(device=device, kind=PoolKind.FULL, sub_pool="full")
        req_pool = NS(
            size=8,
            row_width=16,
            holds_state_slots=holds_state_slots,
            req_to_token=torch.zeros((8, 16), dtype=torch.int32, device=device),
        )
        for idx, prompt in enumerate(prompts):
            if not prompt:
                continue
            row_id = idx + 1
            slots = [1 + idx * 4 + j for j in range(len(prompt))]
            req_pool.req_to_token[row_id, : len(prompt)] = torch.tensor(
                slots, dtype=torch.int32, device=device
            )
            _stamp_chain(
                labels=band.labels,
                slots=slots,
                tokens=prompt,
                sources=band.real_kv_sources,
                hash_mode=RealKvHashMode.PARTIAL,
            )
        return band, k_cache, req_pool

    def test_state_mgr_none_fails_closed_for_hybrid_pool_and_passes_conventional_pool(
        self,
    ):
        device = _device()
        prompt = [11, 12, 13, 14]
        # 1. Hybrid pool (holds_state_slots=True) with state_mgr=None -> unavail=1 -> mandatory abort.
        band_h, _, pool_h = self._setup_kv_rows(
            device, [prompt], holds_state_slots=True
        )
        req_h = _make_req(
            "hyb-no-mgr", prompt, req_pool_idx=1, holds_mamba=True, mamba_pool_idx=1
        )
        cm_h = NS(
            config=NS(mode=CanaryMode.ABORT, real_kv_hash_mode=RealKvHashMode.PARTIAL),
            _bands=(band_h,),
            _swa_window_size=0,
            state_canary=None,
        )
        sink_h = CanaryMetricsSink()
        ev_h = evaluate_pd_canary_admission(
            reqs=[req_h],
            canary_manager=cm_h,
            req_to_token_pool=pool_h,
            metrics_sink=sink_h,
        )
        self.assertEqual(ev_h.fail, [0])
        self.assertEqual(ev_h.unavail, [1])
        self.assertIn("without an attached state canary manager", ev_h.messages[0])
        self.assertEqual(
            sink_h.snapshot()["pd_admission"].get(("canary", "unavail"), 0), 1
        )
        dec_h = reduce_and_decide_dual_run(
            num_reqs=1,
            checksum_active=False,
            checksum_eval=AdmissionEvalResult(fail=[0], unavail=[0]),
            canary_mode=CanaryMode.ABORT,
            canary_eval=ev_h,
            tp_cpu_group=None,
            mandatory_canary_expectation=True,
            all_reduce_fn=lambda vals, _g, _op: vals,
        )
        self.assertEqual(dec_h.abort_indices, [0])

        # 2. Conventional KV-only pool (holds_state_slots=False) with state_mgr=None -> clean pass.
        band_c, _, pool_c = self._setup_kv_rows(
            device, [prompt], holds_state_slots=False
        )
        req_c = _make_req("conv-ok", prompt, req_pool_idx=1, holds_mamba=False)
        cm_c = NS(
            config=NS(mode=CanaryMode.ABORT, real_kv_hash_mode=RealKvHashMode.PARTIAL),
            _bands=(band_c,),
            _swa_window_size=0,
            state_canary=None,
        )
        sink_c = CanaryMetricsSink()
        ev_c = evaluate_pd_canary_admission(
            reqs=[req_c],
            canary_manager=cm_c,
            req_to_token_pool=pool_c,
            metrics_sink=sink_c,
        )
        self.assertEqual(ev_c.fail, [0])
        self.assertEqual(ev_c.unavail, [0])
        self.assertEqual(
            sink_c.snapshot()["pd_admission"].get(("canary", "pass"), 0), 1
        )

    def test_missing_mamba_slot_on_one_tp_rank_aborts_only_affected_row_and_preserves_sibling(
        self,
    ):
        device = _device()
        p0, p1 = [21, 22, 23, 24], [31, 32, 33, 34]
        band, _, pool = self._setup_kv_rows(device, [p0, p1], holds_state_slots=True)
        state_mgr, _ = _make_state_mgr(device)
        cm = NS(
            config=NS(mode=CanaryMode.ABORT, real_kv_hash_mode=RealKvHashMode.PARTIAL),
            _bands=(band,),
            _swa_window_size=0,
            state_canary=state_mgr,
        )
        req0_r0 = _make_req(
            "r0-missing-on-r1", p0, req_pool_idx=1, holds_mamba=True, mamba_pool_idx=1
        )
        req1_r0 = _make_req(
            "r1-healthy", p1, req_pool_idx=2, holds_mamba=True, mamba_pool_idx=2
        )
        state_mgr.seal_req_at_boundary(req0_r0, slot=1, boundary_len=4)
        state_mgr.seal_req_at_boundary(req1_r0, slot=2, boundary_len=4)

        # Rank 0 has both slots held & sealed -> clean.
        ev_r0 = evaluate_pd_canary_admission(
            reqs=[req0_r0, req1_r0], canary_manager=cm, req_to_token_pool=pool
        )
        self.assertEqual(ev_r0.fail, [0, 0])
        self.assertEqual(ev_r0.unavail, [0, 0])

        # A stale mapping can point at a healthy sibling's slot. Only the
        # request with the wrong expected prefix should fail admission.
        req0_r0.kv.mamba_pool_idx = req1_r0.kv.mamba_pool_idx
        aliased = evaluate_pd_canary_admission(
            reqs=[req0_r0, req1_r0], canary_manager=cm, req_to_token_pool=pool
        )
        self.assertEqual(aliased.fail, [1, 0])

        # Rank 1 lost holds_mamba on row 0 while row 1 remains healthy.
        req0_r1 = _make_req(
            "r0-missing-on-r1", p0, req_pool_idx=1, holds_mamba=False, mamba_pool_idx=1
        )
        req1_r1 = _make_req(
            "r1-healthy", p1, req_pool_idx=2, holds_mamba=True, mamba_pool_idx=2
        )
        sink_r1 = CanaryMetricsSink()
        ev_r1 = evaluate_pd_canary_admission(
            reqs=[req0_r1, req1_r1],
            canary_manager=cm,
            req_to_token_pool=pool,
            metrics_sink=sink_r1,
        )
        self.assertEqual(ev_r1.fail, [0, 0])
        self.assertEqual(ev_r1.unavail, [1, 0])
        self.assertIn("missing recurrent state slot", ev_r1.messages[0])
        self.assertEqual(
            sink_r1.snapshot()["pd_admission"].get(("canary", "unavail"), 0), 1
        )
        self.assertEqual(
            sink_r1.snapshot()["pd_admission"].get(("canary", "pass"), 0), 1
        )

        # Simulated MAX all-reduce across rank 0 and rank 1 agrees on aborting row 0 only.
        def _max_reduce(vals_r0, vals_r1):
            return [max(a, b) for a, b in zip(vals_r0, vals_r1, strict=True)]

        packed_r0 = [0, 0] + [0, 0] + ev_r0.fail + ev_r0.unavail
        packed_r1 = [0, 0] + [0, 0] + ev_r1.fail + ev_r1.unavail
        reduced = _max_reduce(packed_r0, packed_r1)
        dec_r0 = reduce_and_decide_dual_run(
            num_reqs=2,
            checksum_active=False,
            checksum_eval=AdmissionEvalResult(fail=[0, 0], unavail=[0, 0]),
            canary_mode=CanaryMode.ABORT,
            canary_eval=ev_r0,
            tp_cpu_group=None,
            mandatory_canary_expectation=True,
            all_reduce_fn=lambda _vals, _g, _op: list(reduced),
        )
        dec_r1 = reduce_and_decide_dual_run(
            num_reqs=2,
            checksum_active=False,
            checksum_eval=AdmissionEvalResult(fail=[0, 0], unavail=[0, 0]),
            canary_mode=CanaryMode.ABORT,
            canary_eval=ev_r1,
            tp_cpu_group=None,
            mandatory_canary_expectation=True,
            all_reduce_fn=lambda _vals, _g, _op: list(reduced),
        )
        self.assertEqual(dec_r0.abort_indices, [0])
        self.assertEqual(dec_r1.abort_indices, [0])

    def test_input_embeds_and_short_token_history_do_not_raise_or_double_count_and_keep_kv_checks(
        self,
    ):
        import sglang.srt.kv_canary.pd_admission as pd_mod

        device = _device()
        p_ok, p_emb, p_short = [41, 42, 43, 44], [51, 52, 53, 54], [61, 62]
        band, k_cache, pool = self._setup_kv_rows(
            device, [p_ok, p_emb, [61, 62, 63, 64]], holds_state_slots=True
        )
        state_mgr, _ = _make_state_mgr(device)
        cm = NS(
            config=NS(mode=CanaryMode.ABORT, real_kv_hash_mode=RealKvHashMode.PARTIAL),
            _bands=(band,),
            _swa_window_size=0,
            state_canary=state_mgr,
        )
        req_ok = _make_req(
            "ok", p_ok, req_pool_idx=1, holds_mamba=True, mamba_pool_idx=1
        )
        state_mgr.seal_req_at_boundary(req_ok, slot=1, boundary_len=4)
        req_emb = _make_req(
            "emb",
            p_emb,
            req_pool_idx=2,
            holds_mamba=True,
            mamba_pool_idx=2,
            input_embeds=torch.zeros((4, 8)),
        )
        req_short = _make_req(
            "short-hist",
            p_short,
            req_pool_idx=3,
            holds_mamba=True,
            mamba_pool_idx=3,
        )
        from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX

        req_health = _make_req(
            f"{HEALTH_CHECK_RID_PREFIX}1", p_ok, req_pool_idx=1, holds_mamba=False
        )
        req_empty = _make_req("empty", [], req_pool_idx=1, holds_mamba=False)

        # Force pre_alloc_fill_len to report 4 for req_short (2 committed tokens < 4),
        # exercising the exact short-history path that previously raised ValueError
        # inside compute_req_expected_prefix_tag before TP all-reduce.
        orig_fill = pd_mod.pre_alloc_fill_len

        def _fake_fill(r):
            if r.rid == "short-hist":
                return 4
            return orig_fill(r)

        sink = CanaryMetricsSink()
        with mock.patch.object(pd_mod, "pre_alloc_fill_len", _fake_fill):
            ev = evaluate_pd_canary_admission(
                reqs=[req_ok, req_emb, req_short, req_health, req_empty],
                canary_manager=cm,
                req_to_token_pool=pool,
                metrics_sink=sink,
            )
        self.assertEqual(ev.fail, [0, 0, 0, 0, 0])
        self.assertEqual(ev.unavail, [0, 1, 1, 0, 0])
        self.assertEqual(state_mgr.unverifiable_count, 1)
        adm = sink.snapshot()["pd_admission"]
        self.assertEqual(adm.get(("canary", "pass"), 0), 1)
        self.assertEqual(adm.get(("canary", "unavail"), 0), 2)

        # Diagnostic mode still catches real-KV byte corruption on input_embeds rows!
        k_cache[5].view(torch.uint8)[0] ^= 0xFF
        ev_diag = evaluate_pd_canary_admission(
            reqs=[req_emb], canary_manager=cm, req_to_token_pool=pool
        )
        self.assertEqual(ev_diag.fail, [1])
        self.assertEqual(ev_diag.unavail, [1])

        # All-abort batch followed by healthy subsequent reuse.
        k_cache[5].view(torch.uint8)[0] ^= 0xFF
        ev_all_bad = evaluate_pd_canary_admission(
            reqs=[
                req_emb,
                _make_req("no-slot", p_ok, req_pool_idx=1, holds_mamba=False),
            ],
            canary_manager=cm,
            req_to_token_pool=pool,
        )
        dec_all = reduce_and_decide_dual_run(
            num_reqs=2,
            checksum_active=False,
            checksum_eval=AdmissionEvalResult(fail=[0, 0], unavail=[0, 0]),
            canary_mode=CanaryMode.ABORT,
            canary_eval=ev_all_bad,
            tp_cpu_group=None,
            mandatory_canary_expectation=True,
            all_reduce_fn=lambda vals, _g, _op: vals,
        )
        self.assertEqual(dec_all.abort_indices, [0, 1])

        ev_reuse = evaluate_pd_canary_admission(
            reqs=[req_ok], canary_manager=cm, req_to_token_pool=pool
        )
        self.assertEqual(ev_reuse.fail, [0])
        self.assertEqual(ev_reuse.unavail, [0])


if __name__ == "__main__":
    unittest.main()
