from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Optional

import torch

from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.metrics import CanaryMetricsSink
from sglang.srt.kv_canary.runner.future_tensor import DelayedDeviceHostHandler
from sglang.srt.kv_canary.runner.sweep import SweepOrchestrator
from sglang.srt.kv_canary.state import CanaryDeviceState

logger = logging.getLogger(__name__)

# Default cadence for Prometheus metric exports when periodic log printing is
# disabled (stats_print_every_n_steps == 0). Final partial deltas also flush at
# idle via flush_metrics().
_METRICS_ONLY_EXPORT_PERIOD = 64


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
        metrics_sink: Optional[CanaryMetricsSink] = None,
    ) -> None:
        self._config = config
        self._runner_label = runner_label
        self._device_state = device_state
        self._active_tags = active_tags
        self._outer_step_counter_getter = outer_step_counter_getter
        self._sweep_orchestrator = sweep_orchestrator
        self._handler = DelayedDeviceHostHandler(d2h_stream=d2h_stream)
        self._metrics_sink = metrics_sink
        self._last_verify_tokens: int = 0
        self._last_write_tokens: int = 0

    def attach_metrics_sink(self, sink: CanaryMetricsSink) -> None:
        self._metrics_sink = sink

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
        return {
            "step": step,
            "emit_log": emit_log,
            "verify_sum": device_state.verify_slot_counters.sum().view(1),
            "write_sum": device_state.write_slot_counters.sum().view(1),
            "write_index": device_state.violation_log.violation_write_index,
        }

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

    def _export_deltas(self, *, verify_tokens: int, write_tokens: int) -> None:
        if self._metrics_sink is not None:
            self._metrics_sink.record_tokens(
                runner=self._runner_label,
                write_delta=max(0, write_tokens - self._last_write_tokens),
                verify_delta=max(0, verify_tokens - self._last_verify_tokens),
            )
        self._last_verify_tokens = max(self._last_verify_tokens, verify_tokens)
        self._last_write_tokens = max(self._last_write_tokens, write_tokens)

    def _postprocess_on_host(self, host_data: dict[str, Any]) -> None:
        verify_tokens = int(host_data["verify_sum"].item())
        write_tokens = int(host_data["write_sum"].item())
        self._export_deltas(verify_tokens=verify_tokens, write_tokens=write_tokens)
        if host_data.get("emit_log", True):
            logger.info(
                "[canary] runner=%s step=%d protected_tokens=%d verify_tokens=%d "
                "write_tokens=%d sweep_passes=%d violations=%d launch_tags_active=%d/%d",
                self._runner_label,
                int(host_data["step"]),
                verify_tokens + write_tokens,
                verify_tokens,
                write_tokens,
                self._sweep_orchestrator.sweep_passes,
                int(host_data["write_index"].item()),
                len(self._active_tags),
                len(CanaryLaunchTag),
            )

    def flush_metrics(self) -> None:
        """Synchronously flush any remaining unsampled token metric deltas at idle."""
        if self._metrics_sink is None:
            return
        payload = self._snapshot_device_payload(
            step=self._outer_step_counter_getter(), emit_log=False
        )
        self._export_deltas(
            verify_tokens=int(payload["verify_sum"].item()),
            write_tokens=int(payload["write_sum"].item()),
        )
