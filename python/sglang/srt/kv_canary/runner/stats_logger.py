from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.metrics import STATE_SOURCES_ORDERED, CanaryMetricsSink
from sglang.srt.kv_canary.runner.future_tensor import DelayedDeviceHostHandler
from sglang.srt.kv_canary.runner.sweep import SweepOrchestrator
from sglang.srt.kv_canary.state import CanaryDeviceState

if TYPE_CHECKING:
    from sglang.srt.kv_canary.state_canary import StateCanaryManager

logger = logging.getLogger(__name__)

# Default cadence for Prometheus metric exports when periodic log printing is
# disabled (stats_print_every_n_steps == 0). Final partial deltas also flush at
# idle via flush_metrics().
_METRICS_ONLY_EXPORT_PERIOD = 64

_ASYNC_OUTCOME_KINDS: tuple[str, str, str] = ("verified", "failed", "skipped")


class PeriodicCanaryStatsLogger:
    """Count slot operations across passes and bands, including sweep checks.

    A token can contribute more than once. protected_tokens is the combined
    verify and write count retained for existing log consumers.
    """

    def __init__(
        self,
        *,
        config: CanaryConfig,
        runner_label: str,
        device_state: CanaryDeviceState,
        active_tags: tuple[CanaryLaunchTag, ...],
        outer_step_counter_getter: Callable[[], int],
        sweep_orchestrator: SweepOrchestrator,
        d2h_stream: torch.Stream,
        decode_prefix_reuse_getter: Optional[Callable[[], tuple[int, int]]] = None,
        state_canary_getter: Optional[
            Callable[[], Optional[StateCanaryManager]]
        ] = None,
        metrics_sink: Optional[CanaryMetricsSink] = None,
    ) -> None:
        self._config = config
        self._runner_label = runner_label
        self._device_state = device_state
        self._active_tags = active_tags
        self._outer_step_counter_getter = outer_step_counter_getter
        self._sweep_orchestrator = sweep_orchestrator
        self._handler = DelayedDeviceHostHandler(d2h_stream=d2h_stream)
        self._decode_prefix_reuse_getter = decode_prefix_reuse_getter
        self._state_canary_getter = state_canary_getter
        self._metrics_sink = metrics_sink
        self._last_idle_progress: tuple[int, ...] | None = None
        self._last_verify_tokens: int = 0
        self._last_write_tokens: int = 0
        self._last_reuse_tokens: int = 0
        self._last_state_sealed: int = 0
        self._last_async_outcomes: list[list[int]] = [
            [0, 0, 0] for _ in STATE_SOURCES_ORDERED
        ]

    def attach_metrics_sink(self, sink: CanaryMetricsSink) -> None:
        self._metrics_sink = sink
        self._last_idle_progress = None

    def step(self) -> None:
        if self._metrics_sink is None and self._config.stats_print_every_n_steps <= 0:
            return
        self._handler.step(
            compute_on_device=self._compute_on_device,
            postprocess_on_host=self._postprocess_on_host,
            blocking=False,
        )

    def drain(self) -> None:
        self._handler.drain(self._postprocess_on_host)

    def _snapshot_device_payload(self, *, step: int, emit_log: bool) -> dict[str, Any]:
        device_state = self._device_state
        state_idx = CanaryLaunchTag.STATE_VERIFY.value
        verify_counters = device_state.verify_slot_counters
        kv_verify_sum = (
            verify_counters[:state_idx].sum() + verify_counters[state_idx + 1 :].sum()
        ).view(1)
        state_verify_sum = verify_counters[state_idx : state_idx + 1]
        state_mgr = (
            self._state_canary_getter()
            if self._state_canary_getter is not None
            else None
        )
        reuse_tokens, reuse_reqs = (
            self._decode_prefix_reuse_getter()
            if self._decode_prefix_reuse_getter is not None
            else (0, 0)
        )
        payload: dict[str, Any] = {
            "step": step,
            "emit_log": emit_log,
            "verify_sum": kv_verify_sum,
            "state_verify_sum": state_verify_sum,
            "write_sum": device_state.write_slot_counters.sum().view(1),
            "write_index": device_state.violation_log.violation_write_index,
            "reuse_tokens": reuse_tokens,
            "reuse_reqs": reuse_reqs,
        }
        if state_mgr is not None:
            payload["state_sealed_sum"] = state_mgr._sealed_counter
            payload["async_outcomes"] = state_mgr.async_outcomes
        return payload

    def _compute_on_device(self) -> Optional[dict[str, Any]]:
        log_period = self._config.stats_print_every_n_steps
        outer_step_counter = self._outer_step_counter_getter()
        if outer_step_counter <= 0:
            return None
        emit_log = log_period > 0 and outer_step_counter % log_period == 0
        emit_metrics = (
            self._metrics_sink is not None
            and log_period <= 0
            and outer_step_counter % _METRICS_ONLY_EXPORT_PERIOD == 0
        )
        if not emit_log and not emit_metrics:
            return None
        return self._snapshot_device_payload(step=outer_step_counter, emit_log=emit_log)

    def _export_deltas(
        self,
        *,
        verify_tokens: int,
        write_tokens: int,
        reuse_tokens: int,
        state_sealed_total: Optional[int],
        async_outcomes_host: Optional[list[list[int]]],
    ) -> None:
        if self._metrics_sink is not None:
            self._metrics_sink.record_tokens(
                runner=self._runner_label,
                write_delta=max(0, write_tokens - self._last_write_tokens),
                verify_delta=max(0, verify_tokens - self._last_verify_tokens),
                decode_prefix_reuse_delta=max(
                    0, reuse_tokens - self._last_reuse_tokens
                ),
            )
            # Export exact device-classified asynchronous state outcomes per
            # normalized source. Synchronous boundary calls report directly.
            if async_outcomes_host is not None:
                for src_idx, src_name in enumerate(STATE_SOURCES_ORDERED):
                    prev_row = self._last_async_outcomes[src_idx]
                    cur_row = async_outcomes_host[src_idx]
                    for col_idx, kind in enumerate(_ASYNC_OUTCOME_KINDS):
                        cur_val = int(cur_row[col_idx])
                        if cur_val > prev_row[col_idx]:
                            self._metrics_sink.record_state_check(
                                source=src_name,
                                kind=kind,
                                count=cur_val - prev_row[col_idx],
                            )
                            prev_row[col_idx] = cur_val
            if state_sealed_total is not None:
                if state_sealed_total > self._last_state_sealed:
                    self._metrics_sink.record_state_check(
                        source="post_forward",
                        kind="sealed",
                        count=state_sealed_total - self._last_state_sealed,
                    )
                self._last_state_sealed = max(
                    self._last_state_sealed, state_sealed_total
                )
        self._last_verify_tokens = max(self._last_verify_tokens, verify_tokens)
        self._last_write_tokens = max(self._last_write_tokens, write_tokens)
        self._last_reuse_tokens = max(self._last_reuse_tokens, reuse_tokens)

    def _postprocess_on_host(self, host_data: dict[str, Any]) -> None:
        verify_tokens = int(host_data["verify_sum"].item())
        state_verify = int(host_data["state_verify_sum"].item())
        state_sealed = (
            int(host_data["state_sealed_sum"].item())
            if "state_sealed_sum" in host_data
            else None
        )
        async_outcomes_host = (
            host_data["async_outcomes"].tolist()
            if "async_outcomes" in host_data
            else None
        )
        write_tokens = int(host_data["write_sum"].item())
        reuse_tokens = int(host_data["reuse_tokens"])
        reuse_reqs = int(host_data["reuse_reqs"])
        self._export_deltas(
            verify_tokens=verify_tokens,
            write_tokens=write_tokens,
            reuse_tokens=reuse_tokens,
            state_sealed_total=state_sealed,
            async_outcomes_host=async_outcomes_host,
        )
        if host_data.get("emit_log", True):
            logger.info(
                "[canary] runner=%s step=%d protected_tokens=%d verify_tokens=%d "
                "write_tokens=%d sweep_passes=%d violations=%d launch_tags_active=%d/%d "
                "decode_prefix_reuse=%d decode_prefix_reuse_reqs=%d state_verify=%d",
                self._runner_label,
                int(host_data["step"]),
                verify_tokens + write_tokens,
                verify_tokens,
                write_tokens,
                self._sweep_orchestrator.sweep_passes,
                int(host_data["write_index"].item()),
                len(self._active_tags),
                len(CanaryLaunchTag),
                reuse_tokens,
                reuse_reqs,
                state_verify,
            )

    def invalidate_idle_snapshot(self) -> None:
        """A writer outside a scheduler step changed the device counters."""
        self._last_idle_progress = None

    def flush_metrics(self) -> None:
        """Synchronously flush any remaining unsampled token/state metric deltas at idle."""
        if self._metrics_sink is None:
            return
        # The scheduler can poll full idle thousands of times between batches.
        # Only skip the synchronous readback. State transfers and prefix reuse
        # can advance independently of model forwards.
        step = self._outer_step_counter_getter()
        state = self._state_canary_getter() if self._state_canary_getter else None
        progress = (
            step,
            self._sweep_orchestrator.sweep_passes,
            self._decode_prefix_reuse_getter()[0]
            if self._decode_prefix_reuse_getter
            else 0,
            state.submitted_verifies_by_source.total() if state is not None else 0,
            state.submitted_seals_by_source.total() if state is not None else 0,
        )
        if progress == self._last_idle_progress:
            return
        payload = self._snapshot_device_payload(step=step, emit_log=False)
        self._export_deltas(
            verify_tokens=int(payload["verify_sum"].item()),
            write_tokens=int(payload["write_sum"].item()),
            reuse_tokens=int(payload["reuse_tokens"]),
            state_sealed_total=(
                int(payload["state_sealed_sum"].item())
                if "state_sealed_sum" in payload
                else None
            ),
            async_outcomes_host=(
                payload["async_outcomes"].detach().cpu().tolist()
                if "async_outcomes" in payload
                else None
            ),
        )
        self._last_idle_progress = progress
