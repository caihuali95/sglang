from __future__ import annotations

import logging

from sglang.kernels.ops.kv_canary.consts import FailReason
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.endpoint import is_sweep_tag
from sglang.srt.kv_canary.metrics import CanaryMetricsSink
from sglang.srt.kv_canary.state import CanaryDeviceState

logger = logging.getLogger(__name__)

_WRITE_BITS = FailReason.WRITE_TOKEN_MISMATCH | FailReason.WRITE_POSITION_MISMATCH
_TOKEN_BITS = FailReason.WRITE_TOKEN_MISMATCH | FailReason.VERIFY_TOKEN_MISMATCH
_STATE_BITS = (
    FailReason.STATE_MISSING
    | FailReason.STATE_PREFIX_MISMATCH
    | FailReason.STATE_DIGEST_MISMATCH
    | FailReason.STATE_INVALID_SLOT
)


def _reason_label(bit: FailReason) -> str:
    return bit.name.lower().removesuffix("_mismatch")


class ViolationReporter:
    def __init__(
        self,
        *,
        config: CanaryConfig,
        device_state: CanaryDeviceState,
        runner_label: str = "target",
        metrics_sink: CanaryMetricsSink | None = None,
    ) -> None:
        self._config = config
        self._device_state = device_state
        self._runner_label = runner_label
        self._metrics_sink = metrics_sink
        self._raised: bool = False
        self._last_logged_write_index: int = 0
        self._last_observed_write_index: int = 0

    def attach_metrics_sink(self, sink: CanaryMetricsSink) -> None:
        self._metrics_sink = sink

    @property
    def is_raised(self) -> bool:
        return self._raised

    def log_or_raise_violation(
        self, *, write_index: int, outer_step_counter: int
    ) -> None:
        start = self._last_logged_write_index
        if write_index <= start or self._raised:
            return
        ring = self._device_state.violation_log.violation_ring
        ring_capacity = int(ring.shape[0])
        if (
            self._metrics_sink is not None
            and write_index > self._last_observed_write_index
        ):
            delta_total = write_index - self._last_observed_write_index
            self._metrics_sink.record_violation(
                runner=self._runner_label, kind="gpu_slot", count=delta_total
            )
            prev_dropped = max(0, self._last_observed_write_index - ring_capacity)
            curr_dropped = max(0, write_index - ring_capacity)
            if curr_dropped > prev_dropped:
                self._metrics_sink.record_skipped(
                    runner=self._runner_label,
                    reason="ring_dropped",
                    count=curr_dropped - prev_dropped,
                )
            self._last_observed_write_index = write_index
        if start > ring_capacity:
            self._last_logged_write_index = write_index
            return
        if start == ring_capacity:
            # The previous sample filled the ring exactly. No new row can carry
            # the first overflow warning, so report it once without a device copy.
            logger.warning(
                "kv-canary: violation buffer full, dropping further details "
                "total_violations=%d ring_overflow=True step_when_pumped=%d",
                write_index,
                outer_step_counter,
            )
            self._last_logged_write_index = write_index
            return

        valid_count = min(write_index, ring_capacity)
        ring_overflow = write_index > ring_capacity
        messages: list[str] = [
            _format_violation(
                row=row.tolist(),
                total=write_index,
                ring_overflow=ring_overflow,
                step_when_pumped=outer_step_counter,
            )
            for row in ring[start:valid_count].cpu()
        ]
        self._last_logged_write_index = write_index

        # log and abort modes log+count late post-admission violations without
        # crashing the worker (abort enforces fail-closed rejection at admission).
        if self._config.mode in (CanaryMode.LOG, CanaryMode.ABORT):
            for message in messages:
                logger.warning(message)
            return
        self._raised = True
        raise RuntimeError("\n".join(messages))


def _canary_kind_label(tag: CanaryLaunchTag) -> str:
    if tag is CanaryLaunchTag.STATE_VERIFY:
        return "state_verify"
    name_lower = tag.name.lower()
    if is_sweep_tag(tag):
        return name_lower
    return f"per_forward_{name_lower}"


def _format_violation(
    *,
    row: list[int],
    total: int,
    ring_overflow: bool,
    step_when_pumped: int,
) -> str:
    (
        kernel_kind,
        slot_idx,
        position,
        stored_token,
        expected_token,
        stored_chain_hash,
        expected_aux,
        fail_reason_bits,
    ) = row
    try:
        tag_label = CanaryLaunchTag(int(kernel_kind)).name
        canary_kind = _canary_kind_label(CanaryLaunchTag(int(kernel_kind)))
    except ValueError:
        tag_label = f"unknown({int(kernel_kind)})"
        canary_kind = tag_label
    bits_int = int(fail_reason_bits)
    if bits_int & FailReason.VERIFY_PAGE_MISMATCH:
        tag_label = "MLA_PAGE_GATHER"
        canary_kind = "per_forward_mla_page_gather"
    reasons = [_reason_label(bit) for bit in FailReason if bits_int & int(bit)]
    is_write = bool(bits_int & int(_WRITE_BITS))
    u64_mask = (1 << 64) - 1

    # Stable single-line key=value summary, parsed by the regex in
    # python/sglang/test/kv_canary/violation_log_utils.py and asserted by
    # assert_violation_logged_any in python/sglang/test/kv_canary/violation_assert_mixin.py.
    # Format frozen: do not reorder / rename / change separators without updating those helpers.
    structured_line = (
        f"kv_canary violation: "
        f"launch_tag={tag_label} "
        f"fail_reason={'+'.join(reasons) if reasons else 'none'} "
        f"slot_idx={int(slot_idx)} "
        f"position={int(position)} "
        f"stored_token={int(stored_token)} "
        f"expected_token={int(expected_token)} "
        f"stored_chain_hash={int(stored_chain_hash) & u64_mask:#018x} "
        f"expected_aux={int(expected_aux) & u64_mask:#018x}"
    )

    header = (
        f"KV cache canary violation detected (kernel_kind={tag_label}, "
        f"slot_idx={int(slot_idx)}, position={int(position)})"
    )
    kind_line = f"canary_kind:       {canary_kind}"
    reasons_line = f"  fail_reasons: {' '.join(reasons) if reasons else 'none'}"
    footer = (
        f"  total_violations={total} ring_overflow={ring_overflow} "
        f"step_when_pumped={step_when_pumped}"
    )

    has_token_check = bool(bits_int & int(_TOKEN_BITS))
    # Address failures use the auxiliary word for slot IDs, never a chain hash.
    if bits_int & FailReason.VERIFY_PAGE_MISMATCH:
        body = [f"  address: token slot={slot_idx} page-derived slot={expected_aux}"]
    elif bits_int & FailReason.VERIFY_ROW_UNBOUND:
        body = [f"  address: current slot={slot_idx} predecessor slot={expected_aux}"]
    elif bits_int & FailReason.WRITE_ROW_UNBOUND:
        body = ["  address: write destination or predecessor unavailable"]
    elif bits_int & int(_STATE_BITS):
        stored_tag = int(stored_token) & u64_mask
        expected_tag = int(expected_token) & u64_mask
        stored_digest = int(stored_chain_hash) & u64_mask
        actual_digest = int(expected_aux) & u64_mask
        body = [
            f"  stored:   prefix_tag={stored_tag:#018x} digest={stored_digest:#018x}",
            f"  expected: prefix_tag={expected_tag:#018x} digest={actual_digest:#018x}",
        ]
    elif is_write:
        running_prev_hash = int(stored_chain_hash) & u64_mask
        body = [
            (
                f"  actual:   token_id={int(stored_token)}   position={int(position)} "
                f"prev_hash={running_prev_hash:#018x}"
            ),
            (
                f"  expected: token_id={int(expected_token)}   position={int(expected_aux)}"
            ),
        ]
    else:
        stored_prev_hash = int(stored_chain_hash) & u64_mask
        expected_prev_hash = int(expected_aux) & u64_mask
        stored_body = (
            f"  stored:   token_id={int(stored_token)}   position={int(position)} "
            f"prev_hash={stored_prev_hash:#018x}"
        )
        expected_body = (
            f"  expected: token_id={int(expected_token)} prev_hash={expected_prev_hash:#018x}"
            if has_token_check
            else f"  expected: prev_hash={expected_prev_hash:#018x}"
        )
        body = [stored_body, expected_body]

    return "\n".join([structured_line, header, kind_line, reasons_line, *body, footer])
