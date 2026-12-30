"""Read-only PD decode admission-boundary verifier and 4-column dual-run reducer.

Runs after host restore and strictly before ``process_prebuilt`` inserts any
received KV or state into radix caches or streams tokens. Local evaluation
never drops requests on its own: all TP ranks first reduce four independent
per-request columns ``(checksum_fail, checksum_unavail, canary_fail,
canary_unavail)`` via ``MAX`` so every rank enforces the exact same keep set
in a single ``filter_batch`` before the next collective.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional, Sequence

import msgspec
import torch
import torch.distributed as dist

from sglang.kernels.ops.kv_canary.consts import (
    TOKEN_TO_KV_SLOT_PADDING,
    U64_MASK,
    VIOLATION_FIELDS,
    RealKvHashMode,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.label_rows import as_label_rows
from sglang.kernels.ops.kv_canary.verify import (
    CanaryLaunchTag,
    VerifyOrWriteContext,
    VerifyPlan,
    launch_canary_verify_kernel,
    launch_canary_verify_terminal_hashes_kernel,
)
from sglang.srt.disaggregation.checksum import is_health_check_req
from sglang.srt.disaggregation.utils import all_reduce_flags
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.metrics import CanaryMetricsSink
from sglang.srt.kv_canary.prefix import ExpectedPrefix
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.mem_cache.decode_prealloc import pre_alloc_fill_len

logger = logging.getLogger(__name__)


class RetainedSpan(msgspec.Struct, frozen=True):
    """One retained logical token span ``[start, end)`` to verify at admission.

    ``prev_pos`` is the logical position of the immediately preceding retained
    token if contiguous and available (e.g. ``cache_protected_len - 1`` for a
    suffix transfer after a decode radix hit), or ``None`` when ``start == 0``
    or the preceding position was cropped/evicted (e.g. SWA window start or
    disjoint sink/tail gap).
    """

    start: int
    end: int
    prev_pos: Optional[int] = None


class AdmissionEvalResult(msgspec.Struct):
    fail: list[int]
    unavail: list[int]
    messages: dict[int, str] = {}


class DualRunDecision(msgspec.Struct):
    checksum_fail: list[int]
    checksum_unavail: list[int]
    canary_fail: list[int]
    canary_unavail: list[int]
    abort_indices: list[int]
    raise_indices: list[int]
    log_indices: list[int]


def resolve_retained_spans(
    *,
    seq_len: int,
    cache_protected_len: int,
    band: CanaryBand,
    swa_window_size: int = 0,
    evicted_seqlen: int = 0,
    sink_tokens: int = 0,
) -> list[RetainedSpan]:
    """Compute every retained logical span ``[start, end)`` to check for one band.

    Handles:
    - full prompt (``cache_protected_len == 0``),
    - suffix transfer after decode radix hit (``0 < cache_protected_len < seq_len``),
    - 1-row suffix (``seq_len - cache_protected_len == 1``),
    - 0-new-row full decode hit (``cache_protected_len >= seq_len`` -> terminal
      boundary row ``[seq_len - 1, seq_len)`` still checked),
    - cropped SWA starts (``evicted_seqlen > 0`` or ``seq_len > swa_window_size``),
    - touching/overlapping sink + tail (merged into one contiguous span without
      dropping the sink), and
    - disjoint sink + tail spans (``sink_tokens > 0`` with an evicted gap).
    """
    if seq_len <= 0:
        return []

    protected = max(0, min(int(cache_protected_len), seq_len))
    if band.kind is PoolKind.FULL:
        if protected < seq_len:
            prev_pos = protected - 1 if protected > 0 else None
            return [RetainedSpan(start=protected, end=seq_len, prev_pos=prev_pos)]
        # 0 new rows transferred: still verify the terminal boundary row.
        return [RetainedSpan(start=seq_len - 1, end=seq_len, prev_pos=None)]

    # SWA band.
    retained_start = max(0, int(evicted_seqlen))
    if swa_window_size > 0:
        retained_start = max(retained_start, seq_len - int(swa_window_size))
    retained_start = min(retained_start, seq_len)

    spans: list[RetainedSpan] = []
    sink = max(0, min(int(sink_tokens), seq_len))
    if retained_start <= sink:
        # Touching sink and tail form one contiguous prefix.
        retained_start = 0
    elif protected < sink:
        spans.append(
            RetainedSpan(protected, sink, protected - 1 if protected else None)
        )
    tail_start = max(protected, retained_start)
    if tail_start < seq_len:
        # Never take a predecessor from an evicted gap.
        prev_pos = tail_start - 1 if tail_start > retained_start else None
        spans.append(RetainedSpan(tail_start, seq_len, prev_pos))

    if not spans:
        # 0 new rows transferred for this window band: verify terminal boundary row.
        spans.append(RetainedSpan(start=seq_len - 1, end=seq_len, prev_pos=None))
    return spans


_ROW_RING_CAPACITY = 8
_TERM_RING_CAPACITY = 4


class _AdmissionWorkspace:
    """Per-device reusable scratch buffers for synchronous PD admission checks.

    Every ``_run_band_verify_launch`` call synchronously reads ``counts_buf`` on
    host before returning (and clones any non-empty violation rings), guaranteeing
    the active stream has completed before the next admission call reuses these
    buffers."""

    __slots__ = (
        "scratch_ring",
        "term_ring",
        "counts_buf",
        "scratch_slots",
        "scratch_kerns",
        "num_valid",
        "enable",
        "enable_pos_assert",
        "term_active_u8",
        "pinned_counts",
        "pinned_terms",
        "dev_terms",
        "counts_event",
    )

    def __init__(self, device: torch.device) -> None:
        pin = device.type == "cuda"
        self.scratch_ring = torch.zeros(
            (_ROW_RING_CAPACITY, VIOLATION_FIELDS), dtype=torch.int64, device=device
        )
        self.term_ring = torch.zeros(
            (_TERM_RING_CAPACITY, VIOLATION_FIELDS), dtype=torch.int64, device=device
        )
        self.counts_buf = torch.zeros((3,), dtype=torch.int32, device=device)
        self.scratch_slots = torch.zeros((1,), dtype=torch.int64, device=device)
        self.scratch_kerns = torch.zeros((1,), dtype=torch.int64, device=device)
        self.num_valid = torch.zeros((1,), dtype=torch.int32, device=device)
        self.enable = torch.ones((1,), dtype=torch.int32, device=device)
        self.enable_pos_assert = torch.ones((1,), dtype=torch.int32, device=device)
        self.term_active_u8 = torch.ones((64,), dtype=torch.uint8, device=device)
        self.pinned_counts = torch.empty((3,), dtype=torch.int32, pin_memory=pin)
        self.pinned_terms = torch.empty(128, dtype=torch.int64, pin_memory=pin)
        self.dev_terms = torch.empty_like(self.pinned_terms, device=device)
        self.counts_event = torch.cuda.Event() if pin else None

    def stage_term_inputs(
        self, hashes: list[int], positions: list[int] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The terminal verifier needs adjacent vectors. State verification
        # needs just the first one. Both callers synchronize before reusing them.
        n = len(hashes)
        if positions is not None and len(positions) != n:
            raise ValueError(
                "KV canary terminal positions and hashes must have equal length"
            )
        width = n if positions is None else 2 * n
        if width > self.dev_terms.numel():
            cap = max(width, 2 * self.dev_terms.numel())
            dev = self.dev_terms.device
            self.pinned_terms = torch.empty(
                cap, dtype=torch.int64, pin_memory=dev.type == "cuda"
            )
            self.dev_terms = torch.empty_like(self.pinned_terms, device=dev)
        host = self.pinned_terms[:width]
        values = host.numpy()
        values[:n] = hashes
        if positions is not None:
            values[n:] = positions
        out = self.dev_terms[:width]
        out.copy_(host, non_blocking=True)
        return out[:n], out[n:]

    def read_counts(self) -> tuple[int, int, int]:
        if self.counts_event is not None:
            self.pinned_counts.copy_(self.counts_buf, non_blocking=True)
            self.counts_event.record(torch.cuda.current_stream(self.counts_buf.device))
            self.counts_event.synchronize()
            c = self.pinned_counts.tolist()
            return int(c[0]), int(c[1]), int(c[2])
        c = self.counts_buf.detach().cpu().tolist()
        return int(c[0]), int(c[1]), int(c[2])

    def get_term_active(self, n: int) -> torch.Tensor:
        if int(self.term_active_u8.numel()) < n:
            self.term_active_u8 = torch.ones(
                (max(n, int(self.term_active_u8.numel()) * 2),),
                dtype=torch.uint8,
                device=self.term_active_u8.device,
            )
        return self.term_active_u8[:n]


_ADMISSION_WORKSPACES: dict[torch.device, _AdmissionWorkspace] = {}


def _get_admission_workspace(device: torch.device) -> _AdmissionWorkspace:
    ws = _ADMISSION_WORKSPACES.get(device)
    if ws is None:
        ws = _AdmissionWorkspace(device)
        _ADMISSION_WORKSPACES[device] = ws
    return ws


class _BandAdmissionEntry(msgspec.Struct, frozen=True):
    req_idx: int
    req: object
    req_row: torch.Tensor
    seq_len: int
    cache_protected: int
    expected_hash: Optional[int]
    evicted_seqlen: int


class _BandSpanBatch(msgspec.Struct):
    span_slots: list[torch.Tensor] = []
    span_positions: list[torch.Tensor] = []
    span_prevs: list[torch.Tensor] = []
    span_ranges: list[tuple[int, int, int]] = []
    term_slots: list[torch.Tensor] = []
    term_positions: list[int] = []
    term_hashes: list[int] = []
    term_ranges: list[tuple[int, int, int]] = []
    total_slots: int = 0
    total_terms: int = 0

    def append(
        self,
        entry: _BandAdmissionEntry,
        *,
        band: CanaryBand,
        swa_window_size: int = 0,
        sink_tokens: int = 0,
        translate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        ss, sp, spr, ts, tp, th = _collect_band_span_tensors(
            req=entry.req,
            req_row=entry.req_row,
            band=band,
            seq_len=entry.seq_len,
            cache_protected_len=entry.cache_protected,
            expected_terminal_hash=entry.expected_hash,
            swa_window_size=swa_window_size,
            evicted_seqlen=entry.evicted_seqlen,
            sink_tokens=sink_tokens,
            translate_fn=translate_fn,
        )
        added_slots = sum(int(t.numel()) for t in ss)
        if added_slots > 0:
            self.span_slots.extend(ss)
            self.span_positions.extend(sp)
            self.span_prevs.extend(spr)
            self.span_ranges.append(
                (entry.req_idx, self.total_slots, self.total_slots + added_slots)
            )
            self.total_slots += added_slots
        added_terms = len(tp)
        if added_terms > 0:
            self.term_slots.extend(ts)
            self.term_positions.extend(tp)
            self.term_hashes.extend(th)
            self.term_ranges.append(
                (entry.req_idx, self.total_terms, self.total_terms + added_terms)
            )
            self.total_terms += added_terms


class _BandLaunchOutcome(msgspec.Struct, frozen=True):
    n_unbound: int
    vcount: int
    term_vcount: int
    unbound_mask: torch.Tensor
    verify_slots: torch.Tensor
    verify_positions: torch.Tensor
    term_slots: Optional[torch.Tensor]
    term_positions: list[int]
    scratch_ring: torch.Tensor
    term_ring: torch.Tensor
    num_label_slots: int


def compute_authoritative_terminal_hash(req, seq_len: int) -> Optional[int]:
    """Compute the authoritative expected chain hash at logical end ``seq_len``.

    Covers fresh prompts and rebootstrapped requests (``origin_input_ids`` +
    retained ``output_ids`` up to ``seq_len``). Returns ``None`` when no
    authoritative token sequence exists (e.g. ``input_embeds`` or missing tokens).

    Reuses ``req.canary_prefix`` under the invariant that the hashed token
    prefix ``origin_input_ids + output_ids[:seq_len]`` is immutable and
    append-only for the lifetime of a request; any caller that replaces or
    rewinds ``origin_input_ids`` in place (e.g. retraction) must reset
    ``req.canary_prefix = None``.
    """
    if seq_len <= 0:
        return None
    if getattr(req, "input_embeds", None) is not None:
        return None
    prompt = getattr(req, "origin_input_ids", None)
    if prompt is None:
        return None
    outputs = getattr(req, "output_ids", ()) or ()
    prefix = getattr(req, "canary_prefix", None)
    if prefix is None:
        prefix = ExpectedPrefix()
        if hasattr(req, "canary_prefix"):
            req.canary_prefix = prefix
    return prefix.through(prompt, outputs, seq_len)


def _collect_band_span_tensors(
    *,
    req,
    req_row: torch.Tensor,
    band: CanaryBand,
    seq_len: int,
    cache_protected_len: int,
    expected_terminal_hash: Optional[int],
    swa_window_size: int = 0,
    evicted_seqlen: int = 0,
    sink_tokens: int = 0,
    translate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[int],
    list[int],
]:
    spans = resolve_retained_spans(
        seq_len=seq_len,
        cache_protected_len=cache_protected_len,
        band=band,
        swa_window_size=swa_window_size,
        evicted_seqlen=evicted_seqlen,
        sink_tokens=sink_tokens,
    )
    if not spans:
        return [], [], [], [], [], []

    device = band.labels.device
    span_slots: list[torch.Tensor] = []
    span_positions: list[torch.Tensor] = []
    span_prevs: list[torch.Tensor] = []
    term_slots_list: list[torch.Tensor] = []
    term_positions_list: list[int] = []
    term_hashes_list: list[int] = []

    for sp in spans:
        if sp.end <= sp.start:
            continue
        pos_t = torch.arange(sp.start, sp.end, dtype=torch.int64, device=device)
        raw = req_row[sp.start : sp.end].to(device=device, dtype=torch.int64)
        if translate_fn is not None and band.kind is PoolKind.FULL:
            raw = translate_fn(raw).to(device=device, dtype=torch.int64)
        slots = band.resolve_rows(raw).to(device=device, dtype=torch.int64)

        prev = torch.empty_like(slots)
        if slots.numel() > 1:
            prev[1:] = slots[:-1]
        if sp.start == 0:
            prev[0] = -1
        elif sp.prev_pos is not None:
            raw_prev = req_row[sp.prev_pos : sp.prev_pos + 1].to(
                device=device, dtype=torch.int64
            )
            if translate_fn is not None and band.kind is PoolKind.FULL:
                raw_prev = translate_fn(raw_prev).to(device=device, dtype=torch.int64)
            prev[0] = band.resolve_rows(raw_prev).to(device=device, dtype=torch.int64)[
                0
            ]
        else:
            # Cropped window / disjoint span start: skip unavailable predecessor
            # link via padding slot 0 while keeping position and byte checks.
            prev[0] = TOKEN_TO_KV_SLOT_PADDING

        span_slots.append(slots)
        span_positions.append(pos_t)
        span_prevs.append(prev)

        if expected_terminal_hash is not None:
            sp_hash = (
                expected_terminal_hash
                if sp.end == seq_len
                else compute_authoritative_terminal_hash(req, sp.end)
            )
            if sp_hash is not None:
                term_slots_list.append(slots[-1:])
                term_positions_list.append(sp.end - 1)
                term_hashes_list.append(to_signed_int64(sp_hash))

    return (
        span_slots,
        span_positions,
        span_prevs,
        term_slots_list,
        term_positions_list,
        term_hashes_list,
    )


def _can_prepare_uniform_rows(band: CanaryBand) -> bool:
    return (
        band.kind is PoolKind.FULL
        and band.swa_index_lut is None
        and band.labels.is_cuda
        and torch.version.hip is None
    )


def warmup_pd_admission(managers) -> None:
    """Compile the decode admission kernel before the first real transfer."""
    bands = (band for mgr in managers for band in mgr._bands)
    band = next((b for b in bands if _can_prepare_uniform_rows(b)), None)
    if band is None:
        return

    from sglang.kernels.ops.kv_canary.plan.admission import prepare_admission_rows

    # All bands on this worker use the same int64 signature.
    # Use isolated scratch, never a live slot, label or counter.
    device = band.labels.device
    counts = torch.zeros(1, dtype=torch.int32, device=device)
    prepare_admission_rows(
        torch.ones((1, 1), dtype=torch.int64, device=device),
        start=0,
        width=1,
        first=1,
        limit=2,
        counts=counts,
        num_valid=torch.empty_like(counts),
    )


def _try_prepare_uniform_rows(
    entries: Sequence[_BandAdmissionEntry],
    band: CanaryBand,
    translate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
    batch: _BandSpanBatch,
    ws: _AdmissionWorkspace,
    limit: int,
) -> Optional[tuple[torch.Tensor, ...]]:
    """Stage one full-band span per request, including singleton admissions."""
    if not _can_prepare_uniform_rows(band) or any(
        e.expected_hash is None for e in entries
    ):
        return None

    def spans(e):
        return resolve_retained_spans(
            seq_len=e.seq_len, cache_protected_len=e.cache_protected, band=band
        )

    first = spans(entries[0])
    if len(first) != 1 or any(spans(e) != first for e in entries[1:]):
        return None
    span = first[0]
    if any(entry.seq_len != span.end for entry in entries):
        return None
    width = span.end - span.start
    begin = span.prev_pos if span.prev_pos is not None else span.start
    slices = [e.req_row[begin : span.end] for e in entries]
    if any(row.numel() != span.end - begin for row in slices):
        raise ValueError("KV canary admission span exceeds request row")
    ids = slices[0] if len(slices) == 1 else torch.stack(slices).view(-1)
    ids = ids.to(device=band.labels.device, dtype=torch.int64)
    if translate_fn is not None:
        ids = translate_fn(ids).to(device=band.labels.device, dtype=torch.int64)

    from sglang.kernels.ops.kv_canary.plan.admission import prepare_admission_rows

    for i, entry in enumerate(entries):
        batch.span_ranges.append((entry.req_idx, i * width, (i + 1) * width))
        batch.term_ranges.append((entry.req_idx, i, i + 1))
        batch.term_positions.append(span.end - 1)
        batch.term_hashes.append(to_signed_int64(entry.expected_hash))
    return prepare_admission_rows(
        ids.contiguous().view(len(entries), span.end - begin),
        start=span.start,
        width=width,
        first=band.first_slot,
        limit=limit,
        counts=ws.counts_buf,
        num_valid=ws.num_valid,
    )


def _run_band_verify_launch(
    *,
    entries: Sequence[_BandAdmissionEntry],
    batch: _BandSpanBatch,
    band: CanaryBand,
    real_kv_hash_mode: RealKvHashMode,
    swa_window_size: int,
    sink_tokens: int,
    translate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
) -> Optional[_BandLaunchOutcome]:
    label_rows = as_label_rows(band.labels)
    num_label_slots = int(label_rows.shape[0]) * int(label_rows.shape[1])
    ws = _get_admission_workspace(band.labels.device)
    ws.counts_buf.zero_()
    prepared = _try_prepare_uniform_rows(
        entries, band, translate_fn, batch, ws, num_label_slots
    )
    if prepared is not None:
        verify_slots, verify_positions, verify_prevs, term_slots, unbound_mask = (
            prepared
        )
    else:
        # Disjoint windows, ragged batches and missing expectations need
        # separate retained spans and possibly fewer terminals than requests.
        for entry in entries:
            batch.append(
                entry,
                band=band,
                swa_window_size=swa_window_size,
                sink_tokens=sink_tokens,
                translate_fn=translate_fn,
            )
        if not batch.span_slots:
            return None

        def flatten(parts):
            return parts[0].contiguous() if len(parts) == 1 else torch.cat(parts)

        verify_slots = flatten(batch.span_slots)
        verify_positions = flatten(batch.span_positions)
        verify_prevs = flatten(batch.span_prevs)
        unbound_mask = (verify_slots < band.first_slot) | (
            verify_slots >= num_label_slots
        )
        torch.sum(unbound_mask, dim=0, dtype=torch.int32, out=ws.counts_buf[0])
        ws.num_valid.fill_(verify_slots.numel())
        term_slots = None
        if batch.term_slots:
            terms = flatten(batch.term_slots)
            term_slots = torch.where(
                (terms >= band.first_slot) & (terms < num_label_slots), terms, 0
            )

    scratch_vidx = ws.counts_buf[1:2]
    term_vidx = ws.counts_buf[2:3]

    # check_verify_expected_token=False: verify_expected_tokens is never read by
    # the kernel, so reuse verify_slots as a shape-matched int64 tensor without
    # allocating or filling a temporary (-1) buffer.
    plan = VerifyPlan(
        verify_slot_indices=verify_slots,
        verify_expected_tokens=verify_slots,
        verify_expected_positions=verify_positions,
        verify_prev_slot_indices=verify_prevs,
        verify_num_valid=ws.num_valid,
        enable=ws.enable,
    )
    tag = (
        CanaryLaunchTag.TAIL_SWA
        if band.kind is PoolKind.SWA
        else CanaryLaunchTag.TAIL_FULL
    )
    ctx = VerifyOrWriteContext(
        canary_buf=band.labels,
        kernel_kind=tag,
        violation_ring=ws.scratch_ring,
        violation_write_index=scratch_vidx,
        slot_run_counter=ws.scratch_slots,
        kernel_run_counter=ws.scratch_kerns,
        real_kv_sources=band.real_kv_sources,
        real_kv_hash_mode=real_kv_hash_mode,
        enable_chain_position_assert=ws.enable_pos_assert,
    )
    launch_canary_verify_kernel(
        context=ctx,
        plan=plan,
        check_verify_expected_token=False,
        check_fingerprint=real_kv_hash_mode is not RealKvHashMode.NONE,
    )

    if term_slots is not None:
        exp_hashes_dev, term_pos_dev = ws.stage_term_inputs(
            batch.term_hashes, batch.term_positions
        )
        launch_canary_verify_terminal_hashes_kernel(
            draft_canary_buf=band.labels,
            draft_last_slots=term_slots,
            target_canary_buf=None,
            target_last_slots=None,
            expected_hashes=exp_hashes_dev,
            positions=term_pos_dev,
            active_mask=ws.get_term_active(len(batch.term_positions)),
            violation_ring=ws.term_ring,
            violation_write_index=term_vidx,
            slot_run_counter=ws.scratch_slots,
            kernel_kind=tag,
        )

    n_unbound, vcount, term_vcount = ws.read_counts()
    out_scratch_ring = ws.scratch_ring.clone() if vcount > 0 else ws.scratch_ring
    out_term_ring = ws.term_ring.clone() if term_vcount > 0 else ws.term_ring
    return _BandLaunchOutcome(
        n_unbound=n_unbound,
        vcount=vcount,
        term_vcount=term_vcount,
        unbound_mask=unbound_mask,
        verify_slots=verify_slots,
        verify_positions=verify_positions,
        term_slots=term_slots,
        term_positions=batch.term_positions,
        scratch_ring=out_scratch_ring,
        term_ring=out_term_ring,
        num_label_slots=num_label_slots,
    )


def verify_band_at_admission(
    *,
    req,
    req_row: torch.Tensor,
    band: CanaryBand,
    seq_len: int,
    cache_protected_len: int,
    expected_terminal_hash: Optional[int],
    real_kv_hash_mode: RealKvHashMode,
    swa_window_size: int = 0,
    evicted_seqlen: int = 0,
    sink_tokens: int = 0,
    translate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Optional[str]:
    """Device-side read-only verification of one band's retained spans and span ends.

    Stays strictly on device without per-token Python loops or CPU slot round-trips:
    - Uses ``TOKEN_TO_KV_SLOT_PADDING`` (0) as ``prev_slot`` for cropped/disjoint
      span starts so the verify kernel skips only the unavailable predecessor link
      while retaining full position and real-KV fingerprint checks on device
      (reserving ``-1`` strictly for the chain anchor at logical position 0).
    - Verifies every independent retained span's terminal row against the
      authoritative ``ExpectedPrefix`` hash (closing disjoint sink + tail ends as
      well as 1-row suffixes and equal-length swaps).
    - Performs one compact result readback on the clean path. Never mutates
      labels or persistent manager violation rings.
    """
    entry = _BandAdmissionEntry(
        req_idx=0,
        req=req,
        req_row=req_row,
        seq_len=seq_len,
        cache_protected=cache_protected_len,
        expected_hash=expected_terminal_hash,
        evicted_seqlen=evicted_seqlen,
    )
    outcome = _run_band_verify_launch(
        entries=(entry,),
        batch=_BandSpanBatch(),
        band=band,
        real_kv_hash_mode=real_kv_hash_mode,
        swa_window_size=swa_window_size,
        sink_tokens=sink_tokens,
        translate_fn=translate_fn,
    )
    if outcome is None:
        return None
    if outcome.n_unbound > 0:
        bad_idx = int(torch.nonzero(outcome.unbound_mask, as_tuple=False)[0].item())
        bad_slot = int(outcome.verify_slots[bad_idx].item())
        bad_pos = int(outcome.verify_positions[bad_idx].item())
        return (
            f"kv-canary admission unbound slot={bad_slot} band={band.sub_pool} "
            f"pos={bad_pos} req={getattr(req, 'rid', '?')}"
        )
    if outcome.vcount > 0:
        row0 = outcome.scratch_ring[0].detach().cpu().tolist()
        return (
            f"kv-canary admission verify violation count={outcome.vcount} band={band.sub_pool} "
            f"slot={row0[1]} pos={row0[2]} fail_bits={row0[7]:#x} "
            f"req={getattr(req, 'rid', '?')}"
        )
    if outcome.term_vcount > 0:
        row0 = outcome.term_ring[0].detach().cpu().tolist()
        return (
            f"kv-canary admission terminal-hash mismatch band={band.sub_pool} "
            f"slot={row0[1]} pos={row0[2]} seq_len={seq_len} "
            f"stored={int(row0[5]) & U64_MASK:#018x} "
            f"expected={int(row0[6]) & U64_MASK:#018x} "
            f"req={getattr(req, 'rid', '?')}"
        )
    return None


def _attribute_first_pass_failures(
    *,
    batch: _BandSpanBatch,
    entries: Sequence[_BandAdmissionEntry],
    outcome: _BandLaunchOutcome,
    band: CanaryBand,
) -> tuple[dict[int, str], bool]:
    """Attribute first-pass device failures back to owning request indices.

    Respects the distinct report formats of both kernels:
    - Row verify violations record the *stored* (possibly corrupt) position, so
      ownership is resolved strictly via physical slot membership across
      ``batch.span_ranges`` (implicating all plausible owners when slots are shared).
    - Terminal hash mismatches record the *expected* position and clamp invalid
      terminal slots to ``0``, so ``slot == 0`` correlates against invalid
      terminal inputs at that expected position while valid slots match
      ``(slot, expected_pos)`` across ``batch.term_ranges``.
    Returns ``(first_pass_failed, unresolved)`` where ``unresolved`` is True
    only on ring overflow or genuinely unattributable rows.
    """
    entry_by_idx = {e.req_idx: e for e in entries}
    first_pass_failed: dict[int, str] = {}
    unresolved = False

    def _owner_of_flat(flat_idx: int) -> Optional[int]:
        for req_idx, start, end in batch.span_ranges:
            if start <= flat_idx < end:
                return req_idx
        return None

    slots_cpu: Optional[list[int]] = None
    if outcome.n_unbound > 0 or outcome.vcount > 0:
        slots_cpu = outcome.verify_slots.detach().cpu().tolist()

    # 1. Unbound slots from the exact device unbound mask.
    if outcome.n_unbound > 0:
        assert slots_cpu is not None
        pos_cpu = outcome.verify_positions.detach().cpu().tolist()
        bad_indices = (
            torch.nonzero(outcome.unbound_mask, as_tuple=False)
            .view(-1)
            .detach()
            .cpu()
            .tolist()
        )
        for fi in bad_indices:
            owner = _owner_of_flat(int(fi))
            if owner is None:
                unresolved = True
                continue
            if owner not in first_pass_failed:
                first_pass_failed[owner] = (
                    f"kv-canary admission unbound slot={slots_cpu[fi]} "
                    f"band={band.sub_pool} pos={pos_cpu[fi]} "
                    f"req={getattr(entry_by_idx[owner].req, 'rid', '?')}"
                )

    # 2. Row verify violations (attribute by physical slot ownership; stored pos may be corrupt).
    if outcome.vcount > 0:
        assert slots_cpu is not None
        slot_to_owners: dict[int, list[int]] = {}
        for req_idx, start, end in batch.span_ranges:
            seen_for_req: set[int] = set()
            for s in slots_cpu[start:end]:
                if s not in seen_for_req:
                    seen_for_req.add(s)
                    slot_to_owners.setdefault(s, []).append(req_idx)
        if outcome.vcount > _ROW_RING_CAPACITY:
            unresolved = True
        valid_rows = min(outcome.vcount, _ROW_RING_CAPACITY)
        for row in outcome.scratch_ring[:valid_rows].detach().cpu().tolist():
            rep_slot = int(row[1])
            rep_pos = int(row[2])
            fail_bits = int(row[7])
            owners = slot_to_owners.get(rep_slot)
            if not owners:
                unresolved = True
                continue
            for owner in owners:
                if owner not in first_pass_failed:
                    first_pass_failed[owner] = (
                        f"kv-canary admission verify violation count={outcome.vcount} "
                        f"band={band.sub_pool} slot={rep_slot} pos={rep_pos} "
                        f"fail_bits={fail_bits:#x} "
                        f"req={getattr(entry_by_idx[owner].req, 'rid', '?')}"
                    )

    # 3. Terminal mismatches (expected pos; clamped slot 0 maps to invalid terminal inputs).
    if outcome.term_vcount > 0:
        if outcome.term_vcount > _TERM_RING_CAPACITY:
            unresolved = True
        if outcome.term_slots is None:
            unresolved = True
        else:
            tslots_cpu = outcome.term_slots.detach().cpu().tolist()
            tpos_cpu = outcome.term_positions
            term_key_to_owners: dict[tuple[int, int], list[int]] = {}
            invalid_pos_to_owners: dict[int, list[int]] = {}
            for req_idx, start, end in batch.term_ranges:
                for ti in range(start, end):
                    s = int(tslots_cpu[ti])
                    p = int(tpos_cpu[ti])
                    if s < band.first_slot or s >= outcome.num_label_slots:
                        owners_list = invalid_pos_to_owners.setdefault(p, [])
                    else:
                        owners_list = term_key_to_owners.setdefault((s, p), [])
                    if req_idx not in owners_list:
                        owners_list.append(req_idx)
            valid_terms = min(outcome.term_vcount, _TERM_RING_CAPACITY)
            for row in outcome.term_ring[:valid_terms].detach().cpu().tolist():
                rep_slot = int(row[1])
                rep_pos = int(row[2])
                stored_h = int(row[5]) & U64_MASK
                exp_h = int(row[6]) & U64_MASK
                owners = (
                    invalid_pos_to_owners.get(rep_pos)
                    if rep_slot == 0
                    else term_key_to_owners.get((rep_slot, rep_pos))
                )
                if not owners:
                    unresolved = True
                    continue
                for owner in owners:
                    if owner not in first_pass_failed:
                        e = entry_by_idx[owner]
                        first_pass_failed[owner] = (
                            f"kv-canary admission terminal-hash mismatch "
                            f"band={band.sub_pool} slot={rep_slot} pos={rep_pos} "
                            f"seq_len={e.seq_len} stored={stored_h:#018x} "
                            f"expected={exp_h:#018x} req={getattr(e.req, 'rid', '?')}"
                        )

    return first_pass_failed, unresolved


def _verify_band_batch_at_admission(
    *,
    entries: Sequence[_BandAdmissionEntry],
    band: CanaryBand,
    real_kv_hash_mode: RealKvHashMode,
    swa_window_size: int = 0,
    sink_tokens: int = 0,
    translate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> dict[int, str]:
    """Verify a batch of requests for one band with a single clean-path sync.

    Concatenates retained spans across all requests in ``entries`` into one
    verify launch, one terminal-hash launch, and one D2H readback. When any
    first-pass violation or unbound slot is observed, preserves exact
    first-pass ownership and takes the union with per-request diagnostic
    replay so a disappearing transient fault can never be converted into a
    pass, failing closed across unresolved entries on ring overflow.
    """
    if not entries:
        return {}
    if len(entries) == 1:
        e = entries[0]
        err = verify_band_at_admission(
            req=e.req,
            req_row=e.req_row,
            band=band,
            seq_len=e.seq_len,
            cache_protected_len=e.cache_protected,
            expected_terminal_hash=e.expected_hash,
            real_kv_hash_mode=real_kv_hash_mode,
            swa_window_size=swa_window_size,
            evicted_seqlen=e.evicted_seqlen,
            sink_tokens=sink_tokens,
            translate_fn=translate_fn,
        )
        return {e.req_idx: err} if err is not None else {}

    batch = _BandSpanBatch()
    outcome = _run_band_verify_launch(
        entries=entries,
        batch=batch,
        band=band,
        real_kv_hash_mode=real_kv_hash_mode,
        swa_window_size=swa_window_size,
        sink_tokens=sink_tokens,
        translate_fn=translate_fn,
    )
    if outcome is None:
        return {}
    if outcome.n_unbound == 0 and outcome.vcount == 0 and outcome.term_vcount == 0:
        return {}

    first_pass_failed, unresolved = _attribute_first_pass_failures(
        batch=batch,
        entries=entries,
        outcome=outcome,
        band=band,
    )

    # Diagnostic replay enriches error messages and detects any newly appearing
    # faults, but NEVER clears a failure already recorded on the first pass.
    replay_errs: dict[int, str] = {}
    for e in entries:
        err = verify_band_at_admission(
            req=e.req,
            req_row=e.req_row,
            band=band,
            seq_len=e.seq_len,
            cache_protected_len=e.cache_protected,
            expected_terminal_hash=e.expected_hash,
            real_kv_hash_mode=real_kv_hash_mode,
            swa_window_size=swa_window_size,
            evicted_seqlen=e.evicted_seqlen,
            sink_tokens=sink_tokens,
            translate_fn=translate_fn,
        )
        if err is not None:
            replay_errs[e.req_idx] = err

    errors: dict[int, str] = {}
    for e in entries:
        if e.req_idx in replay_errs:
            errors[e.req_idx] = replay_errs[e.req_idx]
        elif e.req_idx in first_pass_failed:
            errors[e.req_idx] = first_pass_failed[e.req_idx]

    if unresolved or not errors:
        for e in entries:
            if e.req_idx not in errors:
                errors[e.req_idx] = (
                    f"kv-canary admission unattributed/overflow first-pass violation "
                    f"band={band.sub_pool} unbound={outcome.n_unbound} "
                    f"row_violations={outcome.vcount} term_violations={outcome.term_vcount} "
                    f"req={getattr(e.req, 'rid', '?')}"
                )
    return errors


def evaluate_pd_canary_admission(
    *,
    reqs: Sequence,
    canary_manager,
    req_to_token_pool,
    allocator=None,
    runner_ids=None,
    draft_canary_manager=None,
    draft_allocator=None,
    metrics_sink: Optional[CanaryMetricsSink] = None,
) -> AdmissionEvalResult:
    """Evaluate transferred KV bands for each arriving PD decode request.

    Batches device-side KV verification across all active requests per band so
    clean batches pay one verify launch, one terminal-hash launch, and one
    device-to-host readback instead of serializing per request. When
    authoritative token expectations are unavailable (e.g. raw
    ``input_embeds``), marks ``unavail[i] = 1`` AND still runs independent
    device-side position, adjacent chain-link, and real-KV fingerprint checks
    so diagnostic modes retain byte-integrity coverage while mandatory abort
    profiles reject unavailable requests via the shared 4-column TP reduction.
    """
    n = len(reqs)
    fail = [0] * n
    unavail = [0] * n
    messages: dict[int, str] = {}
    if canary_manager is None or n == 0:
        return AdmissionEvalResult(fail=fail, unavail=unavail, messages=messages)

    translate_fn = (
        getattr(allocator, "translate_kv_indices_for_transfer", None)
        if allocator is not None
        else None
    )
    req_to_token = req_to_token_pool.req_to_token
    swa_window = canary_manager._swa_window_size
    hash_mode = canary_manager.config.real_kv_hash_mode

    def _mark_unavail(idx: int, msg: str) -> None:
        if not unavail[idx]:
            unavail[idx] = 1
            messages[idx] = msg
            if metrics_sink is not None:
                metrics_sink.record_pd_admission(detector="canary", outcome="unavail")

    active_items: list[_BandAdmissionEntry] = []
    for i, req in enumerate(reqs):
        if is_health_check_req(req):
            continue
        seq_len = pre_alloc_fill_len(req)
        if seq_len <= 0:
            continue

        expected_hash = compute_authoritative_terminal_hash(req, seq_len)
        if expected_hash is None:
            _mark_unavail(
                i,
                f"kv-canary admission expectation unavailable "
                f"req={getattr(req, 'rid', '?')} seq_len={seq_len}",
            )

        req_row = req_to_token[req.kv.req_pool_idx]
        cache_protected = int(getattr(req.kv, "cache_protected_len", 0) or 0)
        base_entry = _BandAdmissionEntry(
            req_idx=i,
            req=req,
            req_row=req_row,
            seq_len=seq_len,
            cache_protected=cache_protected,
            expected_hash=expected_hash,
            evicted_seqlen=0,
        )
        active_items.append(base_entry)

    req_errs: dict[int, str] = {}

    # 1. Target KV bands (Full + SWA), batched across all currently-clean requests.
    # Qualified static routes transfer contiguous retained spans; sink_tokens=0
    # here until a disjoint retention producer supplies explicit sink metadata.
    for band in canary_manager._bands:
        band_entries = [
            msgspec.structs.replace(
                entry, evicted_seqlen=entry.req.kv.get_evicted_seqlen(band.sub_pool)
            )
            if band.kind is PoolKind.SWA
            else entry
            for entry in active_items
            if entry.req_idx not in req_errs
        ]
        if band_entries:
            req_errs.update(
                _verify_band_batch_at_admission(
                    entries=band_entries,
                    band=band,
                    real_kv_hash_mode=hash_mode,
                    swa_window_size=swa_window if band.kind is PoolKind.SWA else 0,
                    sink_tokens=0,
                    translate_fn=translate_fn,
                )
            )

    # 2. Transferred draft full band (if present, e.g. single-full-band PD draft).
    # Rotated EAGLE draft bands (kv_token_id_vs_position_offset != 0) are
    # intentionally scoped to first draft forward verification.
    if draft_canary_manager is not None:
        draft_pool = getattr(draft_canary_manager, "_req_to_token_pool", None)
        if draft_allocator is not None:
            draft_translate_fn = getattr(
                draft_allocator, "translate_kv_indices_for_transfer", None
            )
        elif draft_pool is not None and draft_pool is not req_to_token_pool:
            # Separate draft req_to_token_pool (e.g. direct static compact cache)
            # must not silently borrow an unrelated target virtual allocator.
            draft_translate_fn = None
        else:
            draft_translate_fn = translate_fn
        for band in draft_canary_manager._bands:
            if band.kind is not PoolKind.FULL:
                continue
            if band.kv_token_id_vs_position_offset != 0:
                continue
            draft_entries = [
                msgspec.structs.replace(
                    entry, req_row=draft_pool.req_to_token[entry.req.kv.req_pool_idx]
                )
                if draft_pool is not None and draft_pool is not req_to_token_pool
                else entry
                for entry in active_items
                if entry.req_idx not in req_errs
            ]
            if draft_entries:
                draft_errs = _verify_band_batch_at_admission(
                    entries=draft_entries,
                    band=band,
                    real_kv_hash_mode=draft_canary_manager.config.real_kv_hash_mode,
                    translate_fn=draft_translate_fn,
                )
                for idx, err in draft_errs.items():
                    req_errs[idx] = f"draft {err}"

    # 3. Recurrent state (hybrid models), batched into ONE device sync across
    # all clean arriving requests, then optional per-rank fault injector + metrics.
    # Derive whether recurrent-state verification is required from the target
    # pool independently of state_mgr / req.kv.holds_mamba so mandatory abort
    # fails closed if a hybrid pool arrives without an attached state manager,
    # missing state slot, or short committed token history.
    requires_state = bool(getattr(req_to_token_pool, "holds_state_slots", False))
    state_mgr = canary_manager.state_canary
    if state_mgr is None:
        if requires_state:
            for base_entry in active_items:
                i = base_entry.req_idx
                if i in req_errs:
                    continue
                _mark_unavail(
                    i,
                    f"kv-canary state admission unavailable: target pool holds "
                    f"state slots without an attached state canary manager "
                    f"req={getattr(base_entry.req, 'rid', '?')} "
                    f"seq_len={base_entry.seq_len}",
                )
    else:
        from sglang.srt.kv_canary.state_canary import (
            compute_req_expected_prefix_tag,
            extract_req_sharing_domain,
        )

        state_items: list[tuple[int, torch.Tensor, int]] = []
        has_state_sub_pool = runner_ids is not None and hasattr(
            req_to_token_pool, "state_sub_pool"
        )
        state_id_map = (
            runner_ids.state_ids(req_to_token_pool.state_sub_pool)
            if has_state_sub_pool
            else None
        )
        for base_entry in active_items:
            i = base_entry.req_idx
            if i in req_errs:
                continue
            req = base_entry.req
            mamba_slot = getattr(req.kv, "mamba_pool_idx", None)
            if not getattr(req.kv, "holds_mamba", False) or mamba_slot is None:
                _mark_unavail(
                    i,
                    f"kv-canary state admission unavailable: hybrid request "
                    f"missing recurrent state slot "
                    f"req={getattr(req, 'rid', '?')} seq_len={base_entry.seq_len}",
                )
                continue
            if base_entry.expected_hash is None:
                _, unverifiable = extract_req_sharing_domain(req)
                if unverifiable:
                    state_mgr.unverifiable_count += 1
                continue
            tag = compute_req_expected_prefix_tag(
                req,
                boundary_len=base_entry.seq_len,
                role=state_mgr.role,
                require_verifiable=False,
            )
            if tag is None:
                state_mgr.unverifiable_count += 1
                _mark_unavail(
                    i,
                    f"kv-canary state admission expectation unavailable "
                    f"req={getattr(req, 'rid', '?')} seq_len={base_entry.seq_len}",
                )
                continue
            slot = mamba_slot.unsqueeze(0)
            if state_id_map is not None:
                slot = state_id_map.ids(slot)
            state_items.append((i, slot.reshape(1), int(tag)))

        if state_items:
            ws_state = _get_admission_workspace(state_mgr.device)
            tags_dev, _ = ws_state.stage_term_inputs([tag for _, _, tag in state_items])
            slots = (
                state_items[0][1]
                if len(state_items) == 1
                else torch.cat([slot for _, slot, _ in state_items])
            )
            failures = state_mgr.verify_slots(
                slots.to(device=state_mgr.device, dtype=torch.int64),
                tags_dev,
                source="pd_decode_arrival",
                sync=True,
                raise_on_failure=False,
            )
            # A physical slot can be referenced by more than one request.
            for failure in failures:
                i = state_items[failure.batch_index][0]
                req_errs[i] = failure.format_message()

    for base_entry in active_items:
        i = base_entry.req_idx
        req_err = req_errs.get(i)

        if req_err is not None:
            fail[i] = 1
            messages[i] = req_err
            if metrics_sink is not None:
                metrics_sink.record_pd_admission(detector="canary", outcome="fail")
        elif not unavail[i] and metrics_sink is not None:
            metrics_sink.record_pd_admission(detector="canary", outcome="pass")

    return AdmissionEvalResult(fail=fail, unavail=unavail, messages=messages)


def reduce_and_decide_dual_run(
    *,
    num_reqs: int,
    checksum_active: bool,
    checksum_eval: AdmissionEvalResult,
    canary_mode: CanaryMode,
    canary_eval: AdmissionEvalResult,
    tp_cpu_group,
    mandatory_canary_expectation: bool = False,
    eligible_mask: Optional[Sequence[bool]] = None,
    metrics_sink: Optional[CanaryMetricsSink] = None,
    all_reduce_fn=None,
    flag_exchange=None,
) -> DualRunDecision:
    """Reduce 4 independent columns across TP ranks via MAX before any drop."""
    if num_reqs == 0:
        return DualRunDecision([], [], [], [], [], [], [])

    packed = (
        list(checksum_eval.fail)
        + list(checksum_eval.unavail)
        + list(canary_eval.fail)
        + list(canary_eval.unavail)
    )
    if flag_exchange is not None and len(packed) <= flag_exchange.width:
        # Publish every cell on every call, including when a smaller batch
        # follows a larger one. A rank cannot act until all peers have voted.
        padded = packed + [0] * (flag_exchange.width - len(packed))
        rows = flag_exchange.allgather(padded)
        reduced = [max(col) for col in zip(*rows, strict=True)][: len(packed)]
    else:
        reducer = all_reduce_fn if all_reduce_fn is not None else all_reduce_flags
        reduced = reducer(packed, tp_cpu_group, dist.ReduceOp.MAX)
    g_cs_fail = reduced[0:num_reqs]
    g_cs_unavail = reduced[num_reqs : 2 * num_reqs]
    g_cn_fail = reduced[2 * num_reqs : 3 * num_reqs]
    g_cn_unavail = reduced[3 * num_reqs : 4 * num_reqs]

    canary_active = canary_mode is not CanaryMode.NONE
    abort_indices: list[int] = []
    raise_indices: list[int] = []
    log_indices: list[int] = []

    for i in range(num_reqs):
        cs_bad = bool(checksum_active and g_cs_fail[i])
        cn_bad = bool(
            canary_active
            and (g_cn_fail[i] or (mandatory_canary_expectation and g_cn_unavail[i]))
        )
        row_eligible = eligible_mask is None or bool(eligible_mask[i])
        if (
            checksum_active
            and canary_active
            and metrics_sink is not None
            and row_eligible
        ):
            if not g_cs_unavail[i] and not g_cn_unavail[i]:
                if cs_bad and cn_bad:
                    metrics_sink.record_pd_admission(
                        detector="dual_run", outcome="agree_fail"
                    )
                elif not cs_bad and not cn_bad:
                    metrics_sink.record_pd_admission(
                        detector="dual_run", outcome="agree_pass"
                    )
                else:
                    metrics_sink.record_pd_admission(
                        detector="dual_run", outcome="disagree"
                    )
        if cs_bad:
            abort_indices.append(i)
        elif cn_bad:
            if canary_mode is CanaryMode.ABORT:
                abort_indices.append(i)
            elif canary_mode is CanaryMode.RAISE:
                raise_indices.append(i)
            else:
                log_indices.append(i)

    return DualRunDecision(
        checksum_fail=g_cs_fail,
        checksum_unavail=g_cs_unavail,
        canary_fail=g_cn_fail,
        canary_unavail=g_cn_unavail,
        abort_indices=abort_indices,
        raise_indices=raise_indices,
        log_indices=log_indices,
    )
