"""Compare sealed target KV with committed input tokens at step completion."""

from __future__ import annotations

import logging
from array import array
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from sglang.kernels.ops.kv_canary.consts import (
    OBS_INCOMPLETE,
    OBS_PLANNED,
    OBS_STAMPED,
    U64_MASK,
    canary_chain_extend_hash,
    canary_chain_initial_hash,
)
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.metrics import CanaryMetricsSink

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ExpectedPrefix:
    length: int = 0
    digest: int = field(default_factory=canary_chain_initial_hash)
    # 3-entry rolling history of recent (length, digest) pairs so overlap
    # scheduling (where build_batch_info and PrefixChecker.consume alternate
    # between seq_len and seq_len - 1 / seq_len - 2) resolves in O(1) instead
    # of rewinding to 0 and re-hashing the entire prompt every decode step.
    _prev_len: int = field(default=-1, repr=False, compare=False)
    _prev_digest: int = field(default=0, repr=False, compare=False)
    _prev2_len: int = field(default=-1, repr=False, compare=False)
    _prev2_digest: int = field(default=0, repr=False, compare=False)
    _prev3_len: int = field(default=-1, repr=False, compare=False)
    _prev3_digest: int = field(default=0, repr=False, compare=False)

    def _push_history(self) -> None:
        self._prev3_len = self._prev2_len
        self._prev3_digest = self._prev2_digest
        self._prev2_len = self._prev_len
        self._prev2_digest = self._prev_digest
        self._prev_len = self.length
        self._prev_digest = self.digest

    def append(self, token: int) -> None:
        self._push_history()
        self.digest = canary_chain_extend_hash(self.digest, token, self.length)
        self.length += 1

    def _extend_span_fast(self, seq, start: int, stop: int) -> bool:
        """Advance ``[start, stop)`` of ``seq`` through the C++ host kernel."""
        count = stop - start
        if count < 32 or not torch.cuda.is_available():
            return False
        if isinstance(seq, array) and seq.typecode == "q":
            tokens = torch.frombuffer(
                seq,
                dtype=torch.int64,
                count=count,
                offset=start * 8,
            )
        elif isinstance(seq, np.ndarray) and seq.dtype == np.int64 and seq.ndim == 1:
            tokens = torch.from_numpy(np.ascontiguousarray(seq[start:stop]))
        elif (
            isinstance(seq, torch.Tensor)
            and seq.dtype == torch.int64
            and seq.device.type == "cpu"
            and seq.ndim == 1
        ):
            tokens = seq[start:stop].contiguous()
        else:
            try:
                chunk = seq[start:stop] if (start > 0 or stop < len(seq)) else seq
                arr = np.asarray(chunk, dtype=np.int64)
            except (OverflowError, TypeError, ValueError):
                return False
            if arr.ndim != 1 or arr.shape[0] != count:
                return False
            tokens = torch.from_numpy(np.ascontiguousarray(arr))
        from sglang.kernels.ops.kv_canary.write import extend_prefix_host

        self._push_history()
        self.digest = extend_prefix_host(tokens, self.digest, self.length)
        self.length += count
        return True

    def through(self, prompt, outputs, end: int) -> int | None:
        """Only read the delta, even if the next sample has already committed."""
        n = len(prompt)
        if end < 0 or end > n + len(outputs):
            return None
        if end == self.length:
            return self.digest
        if end < self.length:
            if end == self._prev_len:
                return self._prev_digest
            if end == self._prev2_len:
                return self._prev2_digest
            if end == self._prev3_len:
                return self._prev3_digest
            self.length, self.digest = 0, canary_chain_initial_hash()
            self._prev_len = self._prev2_len = self._prev3_len = -1
        stop = min(n, end)
        if stop - self.length >= 32:
            self._extend_span_fast(prompt, self.length, stop)
        if self.length >= n and end - self.length >= 32:
            self._extend_span_fast(outputs, self.length - n, end - n)
        while self.length < end:
            p = self.length
            self.append(int(prompt[p] if p < n else outputs[p - n]))
        return self.digest


@dataclass(slots=True)
class PrefixStep:
    iteration: int
    generation: int
    ends: tuple[int, ...]
    retractions: tuple[int, ...]
    speculative: bool = False
    # Committed output lengths immediately before this step's result. CPU
    # launch can be ahead of the previous verify under overlap.
    output_starts: tuple[int, ...] | None = None
    mixed_tail_count: int = 0
    ends_pending: bool = False
    captured: bool = False
    consumed: bool = False
    _ring_slot: int = -1


@dataclass(slots=True)
class PrefixObservation:
    step: PrefixStep
    pairs: torch.Tensor
    candidate_offsets: torch.Tensor | None = None
    candidate_hashes: torch.Tensor | None = None
    copy_done: torch.Event | None = None

    def map_device_tensors(self, fn) -> None:
        if self.pairs.device.type != "cpu":
            self.pairs = fn(self.pairs)
        if (
            self.candidate_offsets is not None
            and self.candidate_offsets.device.type != "cpu"
        ):
            self.candidate_offsets = fn(self.candidate_offsets)
        if (
            self.candidate_hashes is not None
            and self.candidate_hashes.device.type != "cpu"
        ):
            self.candidate_hashes = fn(self.candidate_hashes)

    def wait_copy_done(self) -> None:
        if self.copy_done is not None:
            self.copy_done.synchronize()
            self.copy_done = None


def _int64_memoryview(tensor: torch.Tensor) -> memoryview:
    """Return a flat int64 memoryview over a contiguous CPU view without .tolist() allocation."""
    if (
        tensor.device.type == "cpu"
        and tensor.dtype == torch.int64
        and tensor.is_contiguous()
    ):
        return memoryview(tensor.view(-1).numpy())
    cpu = tensor if tensor.device.type == "cpu" else tensor.cpu()
    return memoryview(cpu.to(torch.int64).contiguous().view(-1).numpy())


def _resolve_speculative_retained_end(
    *,
    req,
    start: int | None,
    lane: int,
    lane_width: int,
    lane_off_valid: bool,
    result: GenerationBatchResult | None,
) -> tuple[bool, int, int]:
    """Compute ``(cancelled, accepted, end)`` for one speculative lane."""
    if start is not None and start < 0:
        return True, 0, -1
    if start is None or not lane_off_valid:
        return False, 0, -1
    # The first input is the previous sample. Normally the new bonus has no KV,
    # but a streaming turn may keep a written stop token after trimming the rest
    # of an accepted run.
    visible = min(
        len(req.output_ids),
        req.finished_len if req.finished_len is not None else len(req.output_ids),
    )
    first_input = len(req.origin_input_ids) + start - 1
    retained = getattr(req, "session_kv_end", None)
    accepted = visible - start if retained is None else retained - first_input
    if lane_width == 0:
        # Idle lane in a ragged verify batch: 0 inputs committed.
        if accepted == 0 and start > 0:
            return False, accepted, first_input
        return False, accepted, -1
    if (
        (0 < accepted <= lane_width or (accepted == 0 and req.finished_len == start))
        and start > 0
        and result is not None
        and result.accept_lens_cpu is not None
        and 0 < result.accept_lens_cpu[lane] <= lane_width
        and accepted <= result.accept_lens_cpu[lane]
    ):
        return False, accepted, first_input + accepted
    return False, accepted, -1


class PrefixChecker:
    """One checker per target rank. The normal scheduler queue owns all results."""

    def __init__(self, manager, rank, *, metrics_sink: CanaryMetricsSink | None = None):
        self.manager = manager
        self.rank = rank
        self.counters = [Counter() for _ in range(manager.num_prefix_bands)]
        self._pending_lanes = 0
        self._error_count = 0
        self._metrics_sink = metrics_sink
        # Pre-allocated pinned host ring + event ring for zero-allocation
        # steady-state PrefixObservation capture (avoids per-step GPU clone()
        # and pinned cudaHostAlloc across TP ranks).
        self._capture_ring_size = 8
        self._owners: list[PrefixObservation | None] = [None] * self._capture_ring_size
        self._capture_ring_cursor = 0
        self._capture_ring_bufs: list[torch.Tensor | None] = [
            None
        ] * self._capture_ring_size
        self._capture_ring_events: list[torch.Event | None] = [
            None
        ] * self._capture_ring_size
        self._capture_ring_dev_type: str | None = None

    def _acquire_capture_ring_slot(
        self, pairs: torch.Tensor
    ) -> tuple[int, torch.Tensor, torch.Event] | None:
        if pairs.device.type == "cpu" or pairs.dtype != torch.int64:
            return None
        from sglang.srt.utils.device import is_pin_memory_available

        if not is_pin_memory_available(pairs.device):
            return None
        ring_n = self._capture_ring_size
        slot = -1
        cur = self._capture_ring_cursor
        for offset in range(ring_n):
            idx = (cur + offset) % ring_n
            if self._owners[idx] is None:
                slot = idx
                break
        if slot < 0:
            return None
        numel = int(pairs.numel())
        buf = self._capture_ring_bufs[slot]
        if buf is None or int(buf.numel()) < numel:
            cap = max(numel, 512)
            buf = torch.empty((cap,), dtype=torch.int64, pin_memory=True)
            self._capture_ring_bufs[slot] = buf
        ev = self._capture_ring_events[slot]
        if ev is None or self._capture_ring_dev_type != pairs.device.type:
            mod = torch.get_device_module(pairs.device)
            ev = mod.Event()
            self._capture_ring_events[slot] = ev
            self._capture_ring_dev_type = pairs.device.type
        self._capture_ring_cursor = (slot + 1) % ring_n
        host_view = buf[:numel].view(pairs.shape)
        return slot, host_view, ev

    def _release_capture_ring_slot(self, step: PrefixStep) -> None:
        slot = step._ring_slot
        if slot < 0:
            return
        owner = self._owners[slot]
        if owner is not None and owner.step is step:
            owner.wait_copy_done()
            self._owners[slot] = None
            step._ring_slot = -1

    def _update_pending_metric(self) -> None:
        if self._metrics_sink is not None:
            self._metrics_sink.set_prefix_pending(self._pending_lanes)

    def launch(self, batch: ScheduleBatch) -> PrefixStep | None:
        if (
            not batch.launched_reqs
            or batch.forward_mode.is_prebuilt()
            or batch.forward_mode.is_idle()
        ):
            return None
        n_lanes = len(batch.launched_reqs)
        speculative = (
            not batch.spec_algorithm.is_none() and batch.forward_mode.is_decode()
        )
        mix_indices = getattr(batch, "mix_running_indices", None)
        mixed_tail_count = (
            int(mix_indices.shape[0])
            if (
                not speculative
                and not batch.spec_algorithm.is_none()
                and mix_indices is not None
            )
            else 0
        )
        if mixed_tail_count < 0 or mixed_tail_count > n_lanes:
            raise RuntimeError(
                f"kv-canary: invalid mixed tail count {mixed_tail_count} for {n_lanes} lanes"
            )
        ends_pending = mixed_tail_count > 0
        if speculative or ends_pending:
            ends = (-1,) * n_lanes
        else:
            seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
            if seq_lens_cpu is None or len(seq_lens_cpu) != n_lanes:
                raise RuntimeError("kv-canary: missing launch lengths")
            ends = tuple(int(x) for x in seq_lens_cpu.tolist())
        self._pending_lanes += len(ends)
        self._update_pending_metric()
        return PrefixStep(
            batch.forward_iter,
            self.manager.prefix_generation,
            ends,
            tuple(req.retraction_count for req in batch.launched_reqs),
            speculative=speculative,
            mixed_tail_count=mixed_tail_count,
            ends_pending=ends_pending,
        )

    def on_inputs_resolved(self, batch: ScheduleBatch) -> None:
        """Bind late-resolved mixed speculative lane ends once after input resolution."""
        step = getattr(batch, "prefix_step", None)
        if step is None or not step.ends_pending:
            return
        n_lanes = len(step.ends)
        n_tails = step.mixed_tail_count
        n_prefill = n_lanes - n_tails

        mirror_ends: tuple[int, ...] | None = None
        seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
        if seq_lens_cpu is not None and int(seq_lens_cpu.shape[0]) == n_lanes:
            mirror_ends = tuple(int(x) for x in seq_lens_cpu.tolist())

        derived_ends: tuple[int, ...] | None = None
        prefix_lens = getattr(batch, "prefix_lens", None)
        extend_lens = getattr(batch, "extend_lens", None)
        if (
            prefix_lens is not None
            and extend_lens is not None
            and len(prefix_lens) == n_lanes
            and len(extend_lens) in (n_prefill, n_lanes)
        ):
            if len(extend_lens) == n_lanes and any(
                int(extend_lens[i]) != 1 for i in range(n_prefill, n_lanes)
            ):
                raise RuntimeError(
                    "kv-canary: mixed decode tails must have extend_len == 1"
                )
            derived_ends = tuple(
                int(prefix_lens[i]) + (1 if i >= n_prefill else int(extend_lens[i]))
                for i in range(n_lanes)
            )

        if (
            mirror_ends is not None
            and derived_ends is not None
            and mirror_ends != derived_ends
        ):
            raise RuntimeError(
                f"kv-canary: conflicting mixed prefix ends mirror={mirror_ends} derived={derived_ends}"
            )
        resolved = mirror_ends if mirror_ends is not None else derived_ends
        if resolved is None:
            raise RuntimeError(
                "kv-canary: incomplete mixed launch lengths after input resolution"
            )
        step.ends = resolved
        step.ends_pending = False

    def on_result_ready(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        *,
        async_copy: bool,
    ) -> None:
        """Capture once, even if the producer left no payload for this step."""
        step = batch.prefix_step
        if step is None or step.captured:
            return
        step.captured = True
        pairs = self.manager.prefix_result(step.generation, len(step.ends))
        if pairs is None:
            result.prefix_observation = None
            return
        if isinstance(pairs, tuple):
            if len(pairs) == 2:
                host, event = pairs
                result.prefix_observation = PrefixObservation(
                    step, host, copy_done=event
                )
                return
            observation = PrefixObservation(step, *pairs)
        elif pairs.shape[-1] == 2:
            # The next replay reuses this view. Copy directly into a leased
            # host slot on the producer stream before publishing the result.
            item = self._acquire_capture_ring_slot(pairs)
            if item is not None:
                slot, host, event = item
                stream = torch.get_device_module(pairs.device).current_stream(
                    pairs.device
                )
                observation = PrefixObservation(step, host, copy_done=event)
                self._owners[slot] = observation
                step._ring_slot = slot
                try:
                    host.copy_(pairs, non_blocking=True)
                    event.record(stream)
                    result.prefix_observation = observation
                except BaseException:
                    # Recording may itself have failed after enqueue.
                    stream.synchronize()
                    observation.copy_done = None
                    self._release_capture_ring_slot(step)
                    raise
                return
            if not async_copy or pairs.device.type == "cpu":
                pairs = pairs.clone(memory_format=torch.contiguous_format)
            observation = PrefixObservation(step, pairs)
        else:
            # Candidate ranges already own their storage.
            observation = PrefixObservation(step, pairs)
        if async_copy and observation.pairs.device.type != "cpu":
            from sglang.srt.utils.device import async_d2h

            mod = torch.get_device_module(observation.pairs.device)
            stream = mod.current_stream(observation.pairs.device)
            observation.map_device_tensors(async_d2h)
            observation.copy_done = mod.Event()
            observation.copy_done.record(stream)
        result.prefix_observation = observation

    def _error(self, message):
        text = f"kv-canary: prefix error rank={self.rank} {message}"
        if self._metrics_sink is not None:
            self._metrics_sink.record_violation(runner="target", kind="prefix")
        if self.manager.config.mode == CanaryMode.RAISE:
            raise RuntimeError(text)
        self._error_count += 1
        if self._error_count <= 4 or self._error_count % 1000 == 0:
            logger.error("%s (prefix errors=%d)", text, self._error_count)

    def _protocol_error(self, step: PrefixStep, reason: str) -> None:
        # A malformed result cannot be paired with any lane of this launch.
        for band, counts in enumerate(self.counters):
            counts["expected"] += len(step.ends)
            counts["protocol"] += len(step.ends)
            if self._metrics_sink is not None:
                self._metrics_sink.record_prefix_outcome(
                    band=band, outcome="protocol", count=len(step.ends)
                )
        self._error(f"protocol step={step.iteration} {reason}")

    def drain(self) -> None:
        # At full idle all scheduler results (including PP) have committed.
        # A dropped step never reaches consume, even with an empty payload.
        for owner in self._owners:
            if owner is not None:
                self._release_capture_ring_slot(owner.step)
                owner.step.consumed = True
        if self._pending_lanes:
            lost, self._pending_lanes = self._pending_lanes, 0
            self._update_pending_metric()
            for band, counts in enumerate(self.counters):
                counts["expected"] += lost
                counts["missing"] += lost
                if self._metrics_sink is not None:
                    self._metrics_sink.record_prefix_outcome(
                        band=band, outcome="missing", count=lost
                    )
            self._error(f"missing {lost} launched lanes at idle")

    def consume(
        self, batch: ScheduleBatch, result: GenerationBatchResult | None
    ) -> None:
        from sglang.srt.managers.req_types import FINISH_ABORT

        step = batch.prefix_step
        payload = result.prefix_observation if result is not None else None
        if step.consumed:
            self._error(f"duplicate step={step.iteration}")
            return
        step.consumed = True
        self._pending_lanes -= len(step.ends)
        pairs_mv: memoryview | None = None
        pairs_lanes = len(step.ends)
        pairs_cols = 0
        ragged_offsets_mv: memoryview | None = None
        ragged_hashes_mv: memoryview | None = None
        packed_len = 0
        width = 0
        failures: list[str] = []
        metrics_sink = self._metrics_sink
        outcome_batch: dict[tuple[int, str], int] | None = (
            {} if metrics_sink is not None else None
        )
        try:
            self._update_pending_metric()
            if len(batch.launched_reqs) != len(step.ends):
                return self._protocol_error(step, "changed lane count")
            if step.ends_pending:
                return self._protocol_error(step, "unresolved mixed launch lengths")
            if payload is not None:
                if payload.step is not step or (
                    step._ring_slot >= 0
                    and self._owners[step._ring_slot] is not payload
                ):
                    return self._protocol_error(step, "wrong step")
                payload.wait_copy_done()
                is_ragged = (
                    payload.candidate_offsets is not None
                    or payload.candidate_hashes is not None
                )
                if is_ragged:
                    if (
                        not step.speculative
                        or payload.candidate_offsets is None
                        or payload.candidate_hashes is None
                        or tuple(payload.pairs.shape)
                        != (len(self.counters), len(step.ends), 2)
                        or tuple(payload.candidate_offsets.shape)
                        != (len(step.ends) + 1,)
                        or payload.candidate_hashes.ndim != 2
                        or int(payload.candidate_hashes.shape[0]) != len(self.counters)
                    ):
                        return self._protocol_error(step, "unexpected result shape")
                    pairs_cols = 2
                    packed_len = int(payload.candidate_hashes.shape[1])
                    pairs_mv = _int64_memoryview(payload.pairs)
                    ragged_offsets_mv = _int64_memoryview(payload.candidate_offsets)
                    ragged_hashes_mv = _int64_memoryview(payload.candidate_hashes)
                else:
                    if step.speculative and payload.pairs.ndim == 3:
                        width = payload.pairs.shape[-1] - 2
                        if width <= 0:
                            return self._protocol_error(
                                step, "missing candidate boundaries"
                            )
                    if tuple(payload.pairs.shape) != (
                        len(self.counters),
                        len(step.ends),
                        width + 2,
                    ):
                        return self._protocol_error(step, "unexpected result shape")
                    pairs_cols = width + 2
                    pairs_mv = _int64_memoryview(payload.pairs)
            for lane, req in enumerate(batch.launched_reqs):
                cancelled = (
                    req.retraction_count != step.retractions[lane]
                    or req.is_retracted
                    or isinstance(req.finished_reason, FINISH_ABORT)
                )
                end = step.ends[lane]
                accepted = 0
                lane_width = width
                lane_off_start = 0
                lane_off_valid = True
                if ragged_offsets_mv is not None and ragged_hashes_mv is not None:
                    lane_off_start = ragged_offsets_mv[lane]
                    lane_off_end = ragged_offsets_mv[lane + 1]
                    if not (0 <= lane_off_start <= lane_off_end <= packed_len):
                        lane_off_valid = False
                        lane_width = -1
                    else:
                        lane_width = lane_off_end - lane_off_start
                if step.speculative:
                    start = (
                        step.output_starts[lane]
                        if step.output_starts is not None
                        else None
                    )
                    spec_cancelled, accepted, end = _resolve_speculative_retained_end(
                        req=req,
                        start=start,
                        lane=lane,
                        lane_width=lane_width,
                        lane_off_valid=lane_off_valid,
                        result=result,
                    )
                    cancelled = cancelled or spec_cancelled
                expected = None
                if not cancelled and req.input_embeds is None:
                    if req.canary_prefix is None:
                        req.canary_prefix = ExpectedPrefix()
                    expected = req.canary_prefix.through(
                        req.origin_input_ids, req.output_ids, end
                    )
                for band, counts in enumerate(self.counters):
                    counts["expected"] += 1
                    observed, bits = OBS_PLANNED, 0
                    if pairs_mv is not None:
                        row_base = (band * pairs_lanes + lane) * pairs_cols
                        observed = pairs_mv[row_base]
                        if observed >= 0 and step.speculative:
                            if (
                                not lane_off_valid
                                or end < 0
                                or not 0 <= accepted <= lane_width
                                or observed < lane_width
                            ):
                                observed = OBS_INCOMPLETE
                            elif ragged_hashes_mv is not None:
                                observed = observed - lane_width + accepted
                                if accepted == lane_width:
                                    bits = pairs_mv[row_base + 1]
                                else:
                                    bits = ragged_hashes_mv[
                                        band * packed_len + lane_off_start + accepted
                                    ]
                            else:
                                observed = observed - lane_width + accepted
                                bits = pairs_mv[row_base + 1 + accepted]
                        elif not step.speculative:
                            bits = pairs_mv[row_base + 1]
                    if cancelled:
                        counts["cancelled"] += 1
                        if outcome_batch is not None:
                            k = (band, "cancelled")
                            outcome_batch[k] = outcome_batch.get(k, 0) + 1
                        continue
                    if req.input_embeds is not None:
                        counts["unverifiable"] += 1
                        if outcome_batch is not None:
                            k = (band, "unverifiable")
                            outcome_batch[k] = outcome_batch.get(k, 0) + 1
                        continue
                    if observed in (OBS_PLANNED, OBS_STAMPED):
                        outcome = "missing"
                    elif observed == OBS_INCOMPLETE or expected is None:
                        outcome = "incomplete"
                    elif observed < 0:
                        outcome = "protocol"
                    elif observed != end or bits & U64_MASK != expected:
                        outcome = "mismatched"
                    else:
                        counts["matched"] += 1
                        if outcome_batch is not None:
                            k = (band, "matched")
                            outcome_batch[k] = outcome_batch.get(k, 0) + 1
                        continue
                    counts[outcome] += 1
                    if outcome_batch is not None:
                        k = (band, outcome)
                        outcome_batch[k] = outcome_batch.get(k, 0) + 1
                    detail = (
                        ("length_mismatch" if observed != end else "digest_mismatch")
                        if outcome == "mismatched"
                        else outcome
                    )
                    failures.append(
                        f"{detail} step={step.iteration} band={band} lane={lane} rid={req.rid} expected_end={end} observed_end={observed}"
                    )
        finally:
            self._release_capture_ring_slot(step)
        if outcome_batch and metrics_sink is not None:
            for (band_idx, oc), cnt in outcome_batch.items():
                metrics_sink.record_prefix_outcome(band=band_idx, outcome=oc, count=cnt)
        if failures:
            self._error(", ".join(failures))
        if step.iteration == 1 or step.iteration % 1000 == 0:
            logger.info(
                "kv-canary: prefix rank=%s step=%d bands=%s",
                self.rank,
                step.iteration,
                self.counters,
            )
