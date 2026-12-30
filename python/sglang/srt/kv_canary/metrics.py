"""Bounded-label Prometheus and in-process telemetry for KV canary.

All label dimensions use fixed, bounded vocabularies so metric cardinality
stays constant regardless of request volume, sequence length, or model depth.
"""

from __future__ import annotations

import threading
from collections import Counter
from typing import Any, Optional

TOKEN_KINDS = frozenset({"write", "verify", "decode_prefix_reuse"})
SKIP_REASONS = frozenset({"overflow", "malformed", "ring_dropped"})
PREFIX_OUTCOMES = frozenset(
    {
        "matched",
        "missing",
        "mismatched",
        "incomplete",
        "protocol",
        "cancelled",
        "unverifiable",
    }
)
STATE_SOURCES_ORDERED: tuple[str, ...] = (
    "pre_forward",
    "post_forward",
    "pd_decode_arrival",
    "retraction_restore",
    "cow",
    "other",
)
STATE_SOURCES = frozenset(STATE_SOURCES_ORDERED)
STATE_SOURCE_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(STATE_SOURCES_ORDERED)
}
STATE_CHECK_KINDS = frozenset({"submitted", "verified", "failed", "skipped", "sealed"})
VIOLATION_KINDS = frozenset({"gpu_slot", "prefix", "state"})
ADMISSION_DETECTORS = frozenset({"canary", "checksum", "dual_run"})
ADMISSION_OUTCOMES = frozenset(
    {"pass", "fail", "unavail", "abort", "agree_pass", "agree_fail", "disagree"}
)


def normalize_runner_label(runner: str) -> str:
    if runner == "target":
        return "target"
    if runner == "draft" or runner.startswith("draft_step_"):
        return "draft"
    return "other"


def normalize_state_source(source: str) -> str:
    if source in STATE_SOURCES:
        return source
    if "pd_decode" in source or "arrival" in source:
        return "pd_decode_arrival"
    if "retract" in source or "restore" in source:
        return "retraction_restore"
    if "pre_forward" in source or "pre" == source:
        return "pre_forward"
    if "post_forward" in source or "forward" in source:
        return "post_forward"
    if "cow" in source:
        return "cow"
    return "other"


class CanaryMetricsSink:
    """Thread-safe bounded-label metrics recorder with optional Prometheus forwarding."""

    def __init__(self, *, collector: Optional[Any] = None) -> None:
        self._lock = threading.Lock()
        self._collector = collector
        self._tokens: Counter[tuple[str, str]] = Counter()
        self._skipped: Counter[tuple[str, str]] = Counter()
        self._prefix_outcomes: Counter[tuple[str, str]] = Counter()
        self._prefix_pending_lanes: int = 0
        self._state_checks: Counter[tuple[str, str]] = Counter()
        self._violations: Counter[tuple[str, str]] = Counter()
        self._pd_admission: Counter[tuple[str, str]] = Counter()

    def record_tokens(
        self,
        *,
        runner: str,
        write_delta: int = 0,
        verify_delta: int = 0,
        decode_prefix_reuse_delta: int = 0,
    ) -> None:
        r = normalize_runner_label(runner)
        entries = (
            ("write", int(write_delta)),
            ("verify", int(verify_delta)),
            ("decode_prefix_reuse", int(decode_prefix_reuse_delta)),
        )
        with self._lock:
            collector = self._collector
            for kind, delta in entries:
                if delta <= 0:
                    continue
                self._tokens[(r, kind)] += delta
                if collector is not None and hasattr(
                    collector, "increment_kv_canary_tokens"
                ):
                    collector.increment_kv_canary_tokens(
                        runner=r, kind=kind, count=delta
                    )

    def record_skipped(self, *, runner: str, reason: str, count: int = 1) -> None:
        if count <= 0:
            return
        if reason not in SKIP_REASONS:
            raise ValueError(f"kv-canary: invalid skip reason {reason!r}")
        r = normalize_runner_label(runner)
        with self._lock:
            self._skipped[(r, reason)] += int(count)
            collector = self._collector
            if collector is not None and hasattr(
                collector, "increment_kv_canary_skipped"
            ):
                collector.increment_kv_canary_skipped(
                    runner=r, reason=reason, count=int(count)
                )

    def record_prefix_outcome(self, *, band: int, outcome: str, count: int = 1) -> None:
        if count <= 0:
            return
        if outcome not in PREFIX_OUTCOMES:
            raise ValueError(f"kv-canary: invalid prefix outcome {outcome!r}")
        band_label = str(int(band))
        with self._lock:
            self._prefix_outcomes[(band_label, outcome)] += int(count)
            collector = self._collector
            if collector is not None and hasattr(
                collector, "increment_kv_canary_prefix_outcome"
            ):
                collector.increment_kv_canary_prefix_outcome(
                    band=band_label, outcome=outcome, count=int(count)
                )

    def set_prefix_pending(self, pending_lanes: int) -> None:
        val = max(0, int(pending_lanes))
        with self._lock:
            self._prefix_pending_lanes = val
            collector = self._collector
            if collector is not None and hasattr(
                collector, "set_kv_canary_prefix_pending"
            ):
                collector.set_kv_canary_prefix_pending(val)

    def record_state_check(self, *, source: str, kind: str, count: int = 1) -> None:
        if count <= 0:
            return
        if kind not in STATE_CHECK_KINDS:
            raise ValueError(f"kv-canary: invalid state check kind {kind!r}")
        src = normalize_state_source(source)
        with self._lock:
            self._state_checks[(src, kind)] += int(count)
            collector = self._collector
            if collector is not None and hasattr(
                collector, "increment_kv_canary_state_check"
            ):
                collector.increment_kv_canary_state_check(
                    source=src, kind=kind, count=int(count)
                )

    def record_violation(self, *, runner: str, kind: str, count: int = 1) -> None:
        if count <= 0:
            return
        if kind not in VIOLATION_KINDS:
            raise ValueError(f"kv-canary: invalid violation kind {kind!r}")
        r = normalize_runner_label(runner)
        with self._lock:
            self._violations[(r, kind)] += int(count)
            collector = self._collector
            if collector is not None and hasattr(
                collector, "increment_kv_canary_violation"
            ):
                collector.increment_kv_canary_violation(
                    runner=r, kind=kind, count=int(count)
                )

    def record_pd_admission(
        self, *, detector: str, outcome: str, count: int = 1
    ) -> None:
        if count <= 0:
            return
        if detector not in ADMISSION_DETECTORS:
            raise ValueError(f"kv-canary: invalid admission detector {detector!r}")
        if outcome not in ADMISSION_OUTCOMES:
            raise ValueError(f"kv-canary: invalid admission outcome {outcome!r}")
        with self._lock:
            self._pd_admission[(detector, outcome)] += int(count)
            collector = self._collector
            if collector is not None and hasattr(
                collector, "increment_kv_canary_pd_admission"
            ):
                collector.increment_kv_canary_pd_admission(
                    detector=detector, outcome=outcome, count=int(count)
                )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tokens": dict(self._tokens),
                "skipped": dict(self._skipped),
                "prefix_outcomes": dict(self._prefix_outcomes),
                "prefix_pending_lanes": self._prefix_pending_lanes,
                "state_checks": dict(self._state_checks),
                "violations": dict(self._violations),
                "pd_admission": dict(self._pd_admission),
            }
