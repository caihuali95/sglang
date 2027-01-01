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
    RealKvHashMode,
    canary_chain_extend_hash,
    canary_chain_initial_hash,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES
from sglang.kernels.ops.kv_canary.verify import RealKvSource
from sglang.kernels.ops.kv_canary.verify_ref import (
    _compute_real_kv_hash_scalar,
    materialize_real_kv_sources,
)
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.metrics import CanaryMetricsSink
from sglang.srt.kv_canary.pd_admission import (
    RetainedSpan,
    evaluate_pd_canary_admission,
    resolve_retained_spans,
    verify_band_at_admission,
)
from sglang.srt.kv_canary.prefix import ExpectedPrefix
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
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


class TestPDAdmissionSpanAndVerification(CustomTestCase):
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
                mode=CanaryMode.LOG,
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
            config=NS(mode=CanaryMode.LOG, real_kv_hash_mode=RealKvHashMode.PARTIAL),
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


if __name__ == "__main__":
    unittest.main()
