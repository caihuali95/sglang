from __future__ import annotations

import contextlib
import dataclasses
import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Mapping, Optional, Sequence

import torch

from sglang.kernels.ops.kv_canary.canary_info import launch_canary_info_kernel
from sglang.kernels.ops.kv_canary.consts import (
    TOKEN_TO_KV_SLOT_PADDING,
)
from sglang.kernels.ops.kv_canary.plan.offsets_kernel import (
    gather_fixed_candidate_hashes,
    gather_ragged_candidate_hashes,
)
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag, CanaryPass
from sglang.kernels.ops.kv_canary.write import WritePlan
from sglang.srt.environ import envs
from sglang.srt.kv_canary.canary_info.aux_output import CanaryInfoDeviceOutput
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.endpoint import (
    CanaryEndpoint,
    build_endpoints_from_group,
)
from sglang.srt.kv_canary.gate import refuse_unsupported_at_serving
from sglang.srt.kv_canary.metrics import CanaryMetricsSink
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.perturb.manager import PerturbManager
from sglang.srt.kv_canary.req_to_expected_token_ids_manager import stage_history
from sglang.srt.kv_canary.runner.future_tensor import DelayedHostInts
from sglang.srt.kv_canary.runner.health_checker import KernelRunCounterHealthChecker
from sglang.srt.kv_canary.runner.stats_logger import PeriodicCanaryStatsLogger
from sglang.srt.kv_canary.runner.swa_divergence import SwaDivergenceReporter
from sglang.srt.kv_canary.runner.sweep import SweepOrchestrator
from sglang.srt.kv_canary.runner.violation_reporter import ViolationReporter
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
from sglang.srt.kv_canary.single_forward_manager.manager import (
    PreparedForward,
    SingleForwardManager,
)
from sglang.srt.kv_canary.state import CanaryDeviceState, ViolationLog
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.kv_canary.token_oracle.oracle_manager import TokenOracleManager
from sglang.srt.managers.auxiliary_output import append_auxiliary_output
from sglang.srt.utils import create_device_stream

if TYPE_CHECKING:
    from sglang.srt.kv_canary.runner.injected_draft import InjectedDraftCanary
    from sglang.srt.kv_canary.state_canary import StateCanaryManager
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


class CanaryManager:
    def __init__(
        self,
        *,
        config: CanaryConfig,
        perturb_config: PerturbConfig,
        bands: tuple[CanaryBand, ...],
        device: torch.device,
        req_to_token_pool: ReqToTokenPool,
        launch_capacities: CanaryLaunchCapacities,
        swa_window_size: int = 0,
        token_oracle_manager: Optional[TokenOracleManager] = None,
        swa_allocator: Optional[SWATokenToKVPoolAllocator] = None,
        backend_provider=None,
        speculative_num_steps: int = 1,
        is_eagle_draft_decode: bool = False,
        runner_label: str = "target",
    ) -> None:
        # The sampler installs its input oracle only on the target. Draft
        # prefill and extend still verify known tokens from their own history.
        if (
            is_eagle_draft_decode
            and token_oracle_manager is None
            and config.enable_write_input_assert
        ):
            config = dataclasses.replace(config, enable_write_input_assert=False)
        self.config = config
        self._outer_step_counter: int = 0
        self._candidate_width = 0
        self._candidate_ragged_tokens = 0
        self._failed: bool = False
        self._init_finished: bool = False
        self._last_launch_read_shared_tables_after_forward: bool = False
        self._active_single_forward_manager_index: Optional[int] = None
        self._model_forward_bracket_depth: int = 0
        self._state_canary: Optional[StateCanaryManager] = None
        self._active_capture_decode_state_bs: int = 0
        self._graph_decode_state_captured: bool = False
        self._graph_decode_state_missed_any: bool = False
        self._injected_draft: Optional[InjectedDraftCanary] = None
        self._runner_ids = None
        self._decode_prefix_reuse_tokens: int = 0
        self._decode_prefix_reuse_reqs: int = 0
        self._runner_label: str = runner_label
        self._is_eagle_draft_decode = is_eagle_draft_decode
        self._metrics_sink: Optional[CanaryMetricsSink] = None

        self._bands: tuple[CanaryBand, ...] = tuple(bands)
        self._launch_capacities = launch_capacities
        self._req_to_token_pool = req_to_token_pool
        self._swa_window_size = swa_window_size
        # Injected drafts also need the target boundary when sampling info is off.
        self._full_band_index = next(
            (i for i, band in enumerate(self._bands) if band.kind is PoolKind.FULL),
            None,
        )
        self._canary_info_band = (
            self._full_band_index
            if config.enable_info and not is_eagle_draft_decode
            else None
        )
        if config.enable_info and not is_eagle_draft_decode:
            assert self._canary_info_band is not None, (
                "KvCanaryInfo requires a FULL pool group"
            )
            assert self._bands[self._canary_info_band].labels.is_contiguous()

        num_sfms = max(1, speculative_num_steps - 1) if is_eagle_draft_decode else 1
        # Slot 0 is the ring write index, followed by one enable flag for
        # each inner forward. All producers write these capture-stable views.
        # With one target band, live prefix pairs immediately follow the two
        # int32 status words. Graph writes go straight to these stable views.
        self._packed_output = None
        self._prefix_snapshot: tuple[torch.Tensor, torch.Event] | None = None
        observations = None
        if (
            not is_eagle_draft_decode
            and len(self._bands) == 1
            and device.type == "cuda"
        ):
            lanes = launch_capacities.per_forward_write_req_capacity
            self._packed_output = torch.empty(
                1 + 2 * lanes, dtype=torch.int64, device=device
            )
            step_status = self._packed_output[:1].view(torch.int32).zero_()
            observations = self._packed_output[1:].view(1, lanes, 2)
        else:
            step_status = torch.zeros(1 + num_sfms, dtype=torch.int32, device=device)
        self._delayed_status = DelayedHostInts(step_status, ring_size=8)
        self._status_indices: tuple[int, ...] = ()
        if is_eagle_draft_decode and config.draft_verify_stride > 1:
            logger.warning(
                "kv-canary: runner=%s using diagnostic draft_verify_stride=%d "
                "(reduced coverage: draft prefix verification runs every %d "
                "non-captured steps; draft rows overwritten or evicted between "
                "strided checks are not verified).",
                runner_label,
                config.draft_verify_stride,
                config.draft_verify_stride,
            )
        self._device_state = CanaryDeviceState.allocate(
            config=config,
            device=device,
            num_tags=len(CanaryLaunchTag),
            violation_write_index=step_status[:1],
        )
        # Disable the chain-step position assert until warmup / cuda-graph capture finishes
        # (synthetic positions trip the +1 invariant). mark_init_finished() sets it to 1.
        self._device_state.enable_chain_position_assert.fill_(0)

        # A band owns its endpoints even if another band has the same kind.
        self._band_endpoints: tuple[tuple[CanaryEndpoint, ...], ...] = tuple(
            build_endpoints_from_group(group=group, device_state=self._device_state)
            for group in self._bands
        )
        self._active_tags: tuple[CanaryLaunchTag, ...] = tuple(
            sorted(
                {ep.kernel_kind for group in self._band_endpoints for ep in group},
                key=lambda tag: tag.value,
            )
        )

        self._d2h_stream: torch.Stream = create_device_stream(device)

        swa_divergence_interval = (
            envs.SGLANG_KV_CANARY_SWA_DIVERGENCE_STATS_INTERVAL.get()
        )
        if swa_divergence_interval > 0:
            self._swa_divergence_report: Optional[SwaDivergenceReporter] = (
                SwaDivergenceReporter(
                    device=device,
                    d2h_stream=self._d2h_stream,
                    interval=swa_divergence_interval,
                    swa_allocator=swa_allocator,
                    req_to_token_pool=req_to_token_pool,
                )
            )
        else:
            self._swa_divergence_report = None

        self._violation_reporter = ViolationReporter(
            config=config,
            device_state=self._device_state,
            runner_label=runner_label,
        )
        self._sweep_orchestrator = SweepOrchestrator(
            config=config,
            device_state=self._device_state,
            bands=self._bands,
            band_endpoints=self._band_endpoints,
            outer_step_counter_getter=self._get_outer_step_counter,
        )
        self._perturb_manager = PerturbManager(
            config=perturb_config,
            req_to_token_pool=req_to_token_pool,
            bands=self._bands,
            outer_step_counter_getter=self._get_outer_step_counter,
            swa_window_size=swa_window_size,
            sweep_interval=config.sweep_interval,
        )
        self._health_checker = KernelRunCounterHealthChecker(
            config=config,
            is_draft_runner=is_eagle_draft_decode,
            device_state=self._device_state,
            active_tags=self._active_tags,
            outer_step_counter_getter=self._get_outer_step_counter,
            d2h_stream=self._d2h_stream,
            first_eligible_step_getter=lambda: (
                self._sweep_orchestrator.first_eligible_step
            ),
        )
        self._stats_logger = PeriodicCanaryStatsLogger(
            config=config,
            runner_label=runner_label,
            device_state=self._device_state,
            active_tags=self._active_tags,
            outer_step_counter_getter=self._get_outer_step_counter,
            sweep_orchestrator=self._sweep_orchestrator,
            d2h_stream=self._d2h_stream,
            decode_prefix_reuse_getter=lambda: (
                self._decode_prefix_reuse_tokens,
                self._decode_prefix_reuse_reqs,
            ),
            state_canary_getter=lambda: self._state_canary,
        )

        self._workspace = ForwardWorkspace.allocate(
            history_capacity=req_to_token_pool.req_to_token.numel()
            if config.enable_verify_token_assert
            else 0,
            enable_write_input_assert=config.enable_write_input_assert,
            enable_info=self._canary_info_band is not None,
            observe_prefix=not is_eagle_draft_decode,
            observations=observations,
            token_shifts=tuple(b.kv_token_id_vs_position_offset for b in self._bands),
            num_bands=len(self._bands),
            verify_capacity=launch_capacities.per_forward_verify_capacity,
            write_req_capacity=launch_capacities.per_forward_write_req_capacity,
            write_entry_capacity=launch_capacities.per_forward_write_entry_capacity,
            device=device,
        )
        self._single_forward_managers: tuple[SingleForwardManager, ...] = tuple(
            SingleForwardManager(
                backend_provider=backend_provider,
                config=config,
                device=device,
                device_state=self._device_state,
                bands=self._bands,
                band_endpoints=self._band_endpoints,
                table_shape=req_to_token_pool.req_to_token.shape,
                swa_window_size=swa_window_size,
                workspace=self._workspace,
                verify_enabled=step_status[index + 1 : index + 2],
                token_oracle_manager=token_oracle_manager,
                swa_divergence_report=self._swa_divergence_report,
                is_eagle_draft_decode=is_eagle_draft_decode,
                info_band_index=self._canary_info_band,
                outer_step_counter_getter=self._get_outer_step_counter,
            )
            for index in range(num_sfms)
        )

    @property
    def decode_prefix_reuse(self) -> int:
        """Total decoder-side reused prefix tokens (distinct from prefill cache hits)."""
        return self._decode_prefix_reuse_tokens

    @property
    def decode_prefix_reuse_reqs(self) -> int:
        return self._decode_prefix_reuse_reqs

    def record_decode_prefix_reuse(self, reused_tokens: int) -> None:
        if reused_tokens > 0:
            self._decode_prefix_reuse_tokens += int(reused_tokens)
            self._decode_prefix_reuse_reqs += 1

    @property
    def injected_draft(self) -> Optional[InjectedDraftCanary]:
        return self._injected_draft

    def attach_injected_draft(self, injected_draft: InjectedDraftCanary) -> None:
        self._injected_draft = injected_draft

    @property
    def state_canary(self) -> Optional[StateCanaryManager]:
        return self._state_canary

    def attach_metrics_sink(self, sink: CanaryMetricsSink) -> None:
        self._metrics_sink = sink
        self._violation_reporter.attach_metrics_sink(sink)
        self._stats_logger.attach_metrics_sink(sink)
        if self._state_canary is not None:
            self._state_canary.attach_metrics_sink(sink)
        for sfm in self._single_forward_managers:
            sfm._enable_warner._runner_label = self._runner_label
            sfm._enable_warner.attach_metrics_sink(sink)

    def attach_state_canary(
        self, state_canary: StateCanaryManager, *, runner_ids=None
    ) -> None:
        self._state_canary = state_canary
        self._graph_state_stream = (
            create_device_stream(state_canary.device)
            if state_canary.device.type == "cuda"
            else None
        )
        self._runner_ids = runner_ids
        state_canary.configure_graph_decode_buffers(
            max_bs=max(64, self._launch_capacities.per_forward_write_req_capacity),
            max_req_pool_rows=int(self._req_to_token_pool.req_to_token.shape[0]),
        )
        if self._metrics_sink is not None:
            state_canary.attach_metrics_sink(self._metrics_sink)
        self._perturb_manager.attach_state_canary(state_canary)

    def _full_band_labels(self) -> Optional[torch.Tensor]:
        if self._full_band_index is None:
            return None
        return self._bands[self._full_band_index].labels

    @property
    def graph_decode_state_captured(self) -> bool:
        return (
            self._graph_decode_state_captured
            and not self._graph_decode_state_missed_any
        )

    def verify_state_before_forward(
        self,
        forward_batch: ForwardBatch,
        *,
        runner_ids=None,
        replays_decode_graph: bool = False,
    ) -> None:
        if self._state_canary is None:
            return
        use_runner_ids = runner_ids if runner_ids is not None else self._runner_ids
        if (
            replays_decode_graph
            and self.graph_decode_state_captured
            and forward_batch.forward_mode.is_decode()
        ):
            self._state_canary.prepare_before_graph_decode_replay(
                forward_batch,
                req_to_token_pool=self._req_to_token_pool,
                runner_ids=use_runner_ids,
                full_band_labels=self._full_band_labels(),
            )
            return
        self._state_canary.verify_before_forward(
            forward_batch,
            req_to_token_pool=self._req_to_token_pool,
            runner_ids=use_runner_ids,
            full_band_labels=self._full_band_labels(),
        )

    def seal_state_after_forward(
        self, forward_batch: ForwardBatch, *, runner_ids=None
    ) -> None:
        if self._state_canary is None:
            return
        if self._state_canary.has_pending_graph_decode_replay(forward_batch):
            self._state_canary.complete_after_graph_decode_replay(
                forward_batch,
                full_band_labels=self._full_band_labels(),
            )
            return
        self._state_canary.seal_after_forward(
            forward_batch,
            req_to_token_pool=self._req_to_token_pool,
            runner_ids=runner_ids if runner_ids is not None else self._runner_ids,
            full_band_labels=self._full_band_labels(),
        )

    @property
    def num_prefix_bands(self) -> int:
        return len(self._bands)

    @property
    def prefix_generation(self) -> int:
        return self._outer_step_counter

    def prefix_result(
        self, before: int, lanes: int
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Event]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | None
    ):
        if (
            getattr(self, "_failed", False)
            or self._workspace.observations is None
            or self.prefix_generation != before + 1
        ):
            return None
        observed = self._workspace.observations[:, :lanes]
        ragged_tokens = getattr(self, "_candidate_ragged_tokens", 0)
        if ragged_tokens > 0:
            # Device-only ragged capture: clone observations, per-lane exclusive
            # write offsets (e.g. [0, 3, 4, 8]), and gather the packed candidate
            # prev_hashes in one fused kernel per band with zero intermediate
            # allocations. CPU selects the truncated committed end later.
            pairs = observed.clone(memory_format=torch.contiguous_format)
            offsets = (
                self._workspace.write_plans[0]
                .write_offsets[: lanes + 1]
                .clone(memory_format=torch.contiguous_format)
            )
            hashes = observed.new_empty((len(self._bands), ragged_tokens))
            for i, band in enumerate(self._bands):
                gather_ragged_candidate_hashes(
                    labels=band.labels,
                    write_rows=self._workspace.write_rows[i],
                    out=hashes[i],
                    num_tokens=ragged_tokens,
                )
            return pairs, offsets, hashes
        width = getattr(self, "_candidate_width", 0)
        if not width:
            if (
                self._prefix_snapshot is not None
                and self._prefix_snapshot[0].shape == observed.shape
            ):
                return self._prefix_snapshot
            return observed
        # Top-k 1 only. The label at p already holds H(p), and the last
        # sealed row supplied H(P + width). One fused kernel per band packs
        # [observed_end, H(P), ..., H(P + width - 1), H(P + width)] directly
        # into the owned output tensor so grammar/stop truncation stays safe
        # without extra per-band intermediate allocations.
        output = observed.new_empty((len(self._bands), lanes, width + 2))
        for i, band in enumerate(self._bands):
            gather_fixed_candidate_hashes(
                labels=band.labels,
                write_rows=self._workspace.write_rows[i],
                observations=observed[i],
                out=output[i],
                lanes=lanes,
                width=width,
            )
        return output

    @contextlib.contextmanager
    def with_active_single_forward_manager(self, index: int) -> Iterator[None]:
        assert self._active_single_forward_manager_index is None, (
            "kv-canary: nested with_active_single_forward_manager is forbidden"
        )
        self._active_single_forward_manager_index = index
        try:
            yield
        finally:
            assert self._active_single_forward_manager_index == index, (
                f"kv-canary: with_active_single_forward_manager({index}) exited with "
                f"_active_single_forward_manager_index="
                f"{self._active_single_forward_manager_index}; nested or mismatched bracket"
            )
            self._active_single_forward_manager_index = None
            self._active_capture_decode_state_bs = 0

    @contextlib.contextmanager
    def model_forward_bracket_scope(self) -> Iterator[bool]:
        """Return whether this is the outermost patched ``model.forward`` call.

        Some model implementations enter another patched forward from inside the
        top-level forward (for example, a vision-language model calling its inner
        language model). Kv-canary owns one pre/post bracket per active
        SingleForwardManager; nested brackets would run a second pre-op while the
        phase checker is already in the first bracket.
        """
        self._model_forward_bracket_depth += 1
        try:
            yield self._model_forward_bracket_depth == 1
        finally:
            self._model_forward_bracket_depth -= 1

    def snapshot(self, forward_batch: ForwardBatch) -> None:
        # Injected drafts have no forward bracket to consume this snapshot.
        # Only their committed rows are stamped after target verification.
        if self._injected_draft is not None:
            return
        self._active_single_forward_manager().snapshot(forward_batch)
        bs = int(forward_batch.batch_size)
        if (
            self._state_canary is not None
            and not self._is_eagle_draft_decode
            and forward_batch.forward_mode.is_decode()
            and self._state_canary.supports_graph_decode(
                bs=bs,
                req_to_token_pool=self._req_to_token_pool,
                full_band_labels=self._full_band_labels(),
            )
        ):
            self._active_capture_decode_state_bs = bs
        else:
            self._active_capture_decode_state_bs = 0
            if (
                self._state_canary is not None
                and not self._is_eagle_draft_decode
                and forward_batch.forward_mode.is_decode()
                and self._state_canary.device.type == "cuda"
                and torch.cuda.is_current_stream_capturing()
            ):
                self._graph_decode_state_missed_any = True

    def resolve(self, forward_batch: ForwardBatch, backend=None) -> None:
        """Borrow final attention rows and save the current write destinations.

        The runner can publish read_done once all shared inputs are consumed.
        Both canary passes retain the same rows through the end of the forward.
        """
        if self._injected_draft is not None:
            return
        self._active_single_forward_manager().resolve(forward_batch, backend)
        if self._active_capture_decode_state_bs > 0 and self._state_canary is not None:
            full_labels = self._full_band_labels()
            assert full_labels is not None
            self._state_canary.prepare_graph_decode_in_graph(
                forward_batch,
                req_to_token_pool=self._req_to_token_pool,
                runner_ids=self._runner_ids,
                full_band_labels=full_labels,
            )

    def step_injected_draft(self, *, observe_enable: bool = False) -> None:
        """Pump delayed violation checks, enable-skip status, and periodic stats."""
        if not self._init_finished or self._failed:
            return
        self._outer_step_counter += 1
        self._prefix_snapshot = None
        if self._delayed_status is not None:
            meta = (0,) if (observe_enable and self._single_forward_managers) else ()
            for prev, prev_indices in self._delayed_status.step_nonblocking(meta=meta):
                self._observe_status(prev, prev_indices)
        self._stats_logger.step()

    @property
    def reads_shared_tables_after_forward(self) -> bool:
        """A post-forward diagnostic can still read the shared window table."""
        return (
            self._perturb_manager.reads_window_table_after_forward
            or self._sweep_orchestrator.due
        )

    def consume_late_shared_table_read(self) -> bool:
        """Return whether the just-launched forward enqueued a post-forward
        read of scheduler-shared tables (e.g. radix sweep or post-forward
        perturbation) and clear the per-launch flag."""
        flag = self._last_launch_read_shared_tables_after_forward
        self._last_launch_read_shared_tables_after_forward = False
        return flag

    @contextlib.contextmanager
    def _graph_state_check(self, *, seal: bool) -> Iterator[None]:
        bs = self._active_capture_decode_state_bs
        state = self._state_canary
        if not bs or state is None:
            yield
            return

        def run() -> None:
            if seal:
                labels = self._full_band_labels()
                assert labels is not None
                state.seal_graph_decode_in_graph(bs, full_band_labels=labels)
            else:
                state.verify_graph_decode_in_graph(bs)

        stream = self._graph_state_stream
        if stream is None or not torch.cuda.is_current_stream_capturing():
            yield
            run()
            return

        # resolve() has already snapshotted both tags. State and KV use
        # independent scratch and atomically reserve any shared violation rows.
        # Join before model reads (HEAD) or status/result consumption (TAIL).
        main = torch.cuda.current_stream(state.device)
        stream.wait_stream(main)
        try:
            with torch.cuda.stream(stream):
                run()
            yield
        finally:
            main.wait_stream(stream)
        if seal:
            self._graph_decode_state_captured = True

    def pre_ops_maybe_inside_graph(
        self, forward_batch: ForwardBatch
    ) -> PreparedForward:
        with self._graph_state_check(seal=False):
            return self._active_single_forward_manager().pre_ops_maybe_inside_graph(
                forward_batch
            )

    def _active_single_forward_manager(self) -> SingleForwardManager:
        assert self._active_single_forward_manager_index is not None, (
            "kv-canary: forward ops called without active SingleForwardManager; "
            "caller must wrap in CanaryManager.with_active_single_forward_manager(i)"
        )
        return self._single_forward_managers[self._active_single_forward_manager_index]

    def post_ops_maybe_inside_graph(
        self,
        forward_batch: ForwardBatch,
        pre_ops_output: PreparedForward,
    ) -> None:
        with self._graph_state_check(seal=True):
            self._active_single_forward_manager().post_ops_maybe_inside_graph(
                forward_batch, pre_ops_output
            )
        self._active_capture_decode_state_bs = 0

    @contextlib.contextmanager
    def with_ops_outside_graph(
        self,
        *,
        single_forward_indices: Sequence[int],
        maybe_inaccurate_forward_batch: ForwardBatch,
    ) -> Iterator[None]:
        if self._failed:
            raise RuntimeError(
                "kv-canary: manager failed closed after an aborted forward step"
            )
        self._prefix_snapshot = None
        step_before = self._outer_step_counter
        try:
            self._pre_ops_outside_graph(
                single_forward_indices=single_forward_indices,
                maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch,
            )
            reporter = self._swa_divergence_report
            if reporter is not None:
                sample = reporter.sample_before_forward(
                    forward_ct=step_before + 1,
                    maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch,
                )
            yield
            self._post_ops_outside_graph(
                single_forward_indices=single_forward_indices,
                maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch,
            )
            if reporter is not None:
                reporter.report_after_forward(sample)
        except BaseException:
            self._failed = True
            self._active_capture_decode_state_bs = 0
            self._prefix_snapshot = None
            self._outer_step_counter = step_before
            for idx in single_forward_indices:
                sfm = self._single_forward_managers[idx]
                sfm.abort_forward()
                sfm.phase_checker.reset_to_idle()
            raise

    def _pre_ops_outside_graph(
        self,
        *,
        single_forward_indices: Sequence[int],
        maybe_inaccurate_forward_batch: ForwardBatch,
    ) -> None:
        for idx in single_forward_indices:
            self._single_forward_managers[idx].pre_ops_outside_graph(
                maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch
            )
        # All inner forwards consume the same outer batch on this stream.
        # Stage the diagnostic once, including when replaying a captured graph.
        if single_forward_indices and self.config.enable_verify_token_assert:
            stage_history(
                forward_batch=maybe_inaccurate_forward_batch,
                history=self._workspace.history,
                offsets=self._workspace.history_offsets,
            )
        self._perturb_manager.perturb(
            maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch
        )

    def _post_ops_outside_graph(
        self,
        *,
        single_forward_indices: Sequence[int],
        maybe_inaccurate_forward_batch: ForwardBatch,
    ) -> None:
        for idx in single_forward_indices:
            self._single_forward_managers[idx].post_ops_outside_graph()
        # Capture BEFORE maybe_run_sweep updates _last_sweep_step so the
        # scheduler's post-launch ordering sees this launch's actual late reads.
        self._last_launch_read_shared_tables_after_forward = (
            self.reads_shared_tables_after_forward
        )
        if self._state_canary is not None:
            self.seal_state_after_forward(maybe_inaccurate_forward_batch)
        self._perturb_manager.perturb_post_forward(
            maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch
        )
        self._sweep_orchestrator.maybe_run_sweep()
        if maybe_inaccurate_forward_batch.forward_mode.is_target_verify():
            ragged_layout = getattr(
                maybe_inaccurate_forward_batch.spec_info, "ragged_verify_layout", None
            )
            if ragged_layout is not None and ragged_layout.verify_lens is not None:
                self._candidate_width = 0
                # Use exact host-known total_verify_tokens when available (zero
                # host sync); on device-only graph-bucketed layouts, capture is
                # bounded by positions.shape[0] (graph_num_tokens) with offsets
                # still selecting strictly the live rows.
                total_live = getattr(ragged_layout, "total_verify_tokens", None)
                self._candidate_ragged_tokens = (
                    int(total_live)
                    if total_live is not None
                    else int(maybe_inaccurate_forward_batch.positions.shape[0])
                )
            else:
                self._candidate_width = int(
                    maybe_inaccurate_forward_batch.spec_info.draft_token_num
                )
                self._candidate_ragged_tokens = 0
        else:
            self._candidate_width = 0
            self._candidate_ragged_tokens = 0
        self._outer_step_counter += 1
        status = self._snapshot_decode_result(maybe_inaccurate_forward_batch)
        for prev, prev_indices in self._delayed_status.step_nonblocking(
            meta=tuple(single_forward_indices), snapshot=status
        ):
            self._observe_status(prev, prev_indices)
        self._health_checker.step()
        self._stats_logger.step()

    def _snapshot_decode_result(
        self, batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Event] | None:
        if self._packed_output is None or not batch.forward_mode.is_decode():
            return None
        lanes = int(batch.batch_size)
        if not 0 < lanes <= self._workspace.observations.shape[1]:
            return None
        # The status queue can drain before the scheduler consumes a prefix.
        # Each view holds its own reference to the pinned storage and event.
        src = self._packed_output[: 1 + 2 * lanes]
        host = torch.empty_like(src, device="cpu", pin_memory=True)
        done = torch.cuda.Event()
        # Preserve a small device snapshot before the next replay can reuse
        # the producer. The existing D2H stream can copy it during sampling.
        saved = src.clone()
        stream = self._d2h_stream
        stream.wait_stream(torch.cuda.current_stream(src.device))
        with torch.cuda.stream(stream):
            host.copy_(saved, non_blocking=True)
            saved.record_stream(stream)
            done.record(stream)
        self._prefix_snapshot = host[1:].view(1, lanes, 2), done
        return host[:1].view(torch.int32), done

    def _observe_status(
        self,
        previous: list[int] | None,
        indices: tuple[int, ...] | None = None,
    ) -> None:
        if previous is None:
            return
        use_indices = self._status_indices if indices is None else indices
        for idx in use_indices:
            self._single_forward_managers[idx].observe_previous_enable(
                previous[idx + 1]
            )
        self._violation_reporter.log_or_raise_violation(
            write_index=previous[0], outer_step_counter=self._outer_step_counter
        )

    def drain_delayed_status(self) -> None:
        for prev, prev_indices in self._delayed_status.drain_all():
            self._observe_status(prev, prev_indices)

    def drain(self) -> None:
        """The last step has no following launch to report its violations."""
        self.drain_delayed_status()
        self._health_checker.drain()
        self._stats_logger.drain()
        self._stats_logger.flush_metrics()

    def _compute_canary_info(
        self,
        *,
        forward_batch: ForwardBatch,
        out_cache_loc: torch.Tensor,
        next_token_ids: torch.Tensor,
        accept_lens: Optional[torch.Tensor],
    ) -> CanaryInfoDeviceOutput:
        assert self._canary_info_band is not None
        bs = int(out_cache_loc.shape[0])
        sampling_info = forward_batch.sampling_info
        out = torch.empty_like(out_cache_loc, dtype=torch.int64)
        launch_canary_info_kernel(
            canary_buf=self._bands[self._canary_info_band].labels,
            out_cache_loc=out_cache_loc,
            next_token_ids=next_token_ids,
            accept_lens=accept_lens,
            temperatures=sampling_info.temperatures[:bs],
            top_ps=sampling_info.top_ps[:bs],
            top_ks=sampling_info.top_ks[:bs],
            min_ps=sampling_info.min_ps[:bs],
            out=out,
        )
        return CanaryInfoDeviceOutput(values=out)

    def on_sampled(
        self,
        *,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        next_token_ids: torch.Tensor,
    ) -> None:
        if self._canary_info_band is None:
            return
        bs = int(next_token_ids.shape[0])
        logits_output.auxiliary_device_output = append_auxiliary_output(
            logits_output.auxiliary_device_output,
            self._compute_canary_info(
                forward_batch=forward_batch,
                out_cache_loc=self._workspace.last_written_rows[:bs].view(bs, 1),
                next_token_ids=next_token_ids.view(bs, 1),
                accept_lens=None,
            ),
        )

    def on_verify_accept(
        self,
        *,
        logits_output: LogitsProcessorOutput,
        verify_forward_batch: ForwardBatch,
        predict: torch.Tensor,
        accept_lens: torch.Tensor,
        num_draft_tokens: int,
    ) -> None:
        if self._canary_info_band is None:
            return
        bs = accept_lens.numel()
        # The verify forward's new rows, as its plan resolved its out_cache_loc
        # before the forward, in the same order; no forward of this manager ran since.
        rows = self._workspace.write_rows[self._canary_info_band]
        logits_output.auxiliary_device_output = append_auxiliary_output(
            logits_output.auxiliary_device_output,
            self._compute_canary_info(
                forward_batch=verify_forward_batch,
                out_cache_loc=rows[: bs * num_draft_tokens].view(bs, num_draft_tokens),
                next_token_ids=predict.view(bs, num_draft_tokens),
                accept_lens=accept_lens,
            ),
        )

    def decode_graph_capture_refusal(self, *, max_bs: int, width: int) -> Optional[str]:
        """Check the largest aligned bucket against the installed workspace."""
        req_cap = self._launch_capacities.per_forward_write_req_capacity
        if max_bs > req_cap:
            return (
                f"kv-canary: decode CUDA graph batch size {max_bs} exceeds "
                f"per-forward request capacity {req_cap}"
            )
        entry_cap = self._launch_capacities.per_forward_write_entry_capacity
        if max_bs * width > entry_cap:
            return (
                f"kv-canary: decode CUDA graph needs {max_bs * width} tokens "
                f"({max_bs} * {width}), exceeding per-forward entry capacity {entry_cap}"
            )
        state = self._state_canary
        if (
            state is not None
            and state.device.type == "cuda"
            and not self._is_eagle_draft_decode
            and self._full_band_labels() is not None
            and width == 1
        ):
            reason = state.graph_decode_refusal(
                bs=max_bs, req_to_token_pool=self._req_to_token_pool
            )
            if reason:
                return f"kv-canary: decode CUDA graph {reason}"
        return None

    @contextlib.contextmanager
    def suspend_checks_for_graph_capture(self) -> Iterator[None]:
        """Suspend phase and chain-position asserts around late CUDA graph
        capture after a weight reload.

        Drains pending delayed status before teardown/capture, keeps assertion
        ops and device-flag addresses stable inside the captured graph without
        host readback, and restores both checks on exit only if startup
        initialization had already completed.
        """
        was_init_finished = self._init_finished
        if was_init_finished:
            self.drain()
        for single_forward_manager in self._single_forward_managers:
            single_forward_manager.phase_checker.disable_assert()
        self._device_state.enable_chain_position_assert.fill_(0)
        # One generation spans all capture buckets. Do not reset until after
        # the coordinated preflight and the drain have both succeeded.
        self._active_capture_decode_state_bs = 0
        self._graph_decode_state_captured = False
        self._graph_decode_state_missed_any = False
        state = self._state_canary
        try:
            if state is not None:
                state.set_graph_capture_active(True)
            yield
            if (
                self._graph_decode_state_captured
                and self._graph_decode_state_missed_any
            ):
                raise RuntimeError(
                    "kv-canary: inconsistent state capture across decode buckets"
                )
        except BaseException:
            self._graph_decode_state_captured = False
            self._failed = True
            raise
        finally:
            self._active_capture_decode_state_bs = 0
            if state is not None:
                state.set_graph_capture_active(False)
            for single_forward_manager in self._single_forward_managers:
                single_forward_manager.abort_forward()
                if was_init_finished:
                    single_forward_manager.phase_checker.enable_assert()
                else:
                    single_forward_manager.phase_checker.reset_to_idle()
            self._active_single_forward_manager_index = None
            self._model_forward_bracket_depth = 0
            if was_init_finished:
                self._device_state.enable_chain_position_assert.fill_(1)

    @property
    def violation_log(self) -> ViolationLog:
        return self._device_state.violation_log

    def mark_init_finished(self) -> None:
        for single_forward_manager in self._single_forward_managers:
            single_forward_manager.phase_checker.enable_assert()
        self._device_state.enable_chain_position_assert.fill_(1)
        self._init_finished = True
        if self._state_canary is not None:
            self._state_canary.mark_init_finished()

    def attach_radix_cache(self, radix_cache: BasePrefixCache) -> None:
        refuse_unsupported_at_serving(
            tree_cache=radix_cache, sweep_interval=self.config.sweep_interval
        )
        self._sweep_orchestrator.attach_radix_cache(radix_cache)
        self._perturb_manager.attach_radix_cache(radix_cache)

    def stamp_prompt_rows(
        self,
        *,
        input_ids: Sequence[int],
        first_output_id: int,
        slots: torch.Tensor,
        committed_prefix: int,
        retained_from: Mapping[str, int],
    ) -> None:
        """Stamp the prompt rows a fake transfer would have received.

        Preserve the cached prefix and skip evicted window rows. Run HEAD
        over the skipped tokens in padding row 0 to seed the retained chain.
        Only the retained rows need a fingerprint from TAIL.
        """
        num_tokens = len(input_ids)
        if committed_prefix >= num_tokens:
            return
        device = slots.device
        self._stats_logger.invalidate_idle_snapshot()
        # A one-step EAGLE row at p holds token p + 1, including the first
        # output at the last prompt position. Target rows start at token 0.
        prompt = torch.tensor(
            [*input_ids, first_output_id], dtype=torch.int64, device=device
        )
        positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
        for band, band_endpoints in zip(self._bands, self._band_endpoints, strict=True):
            endpoints = {ep.kernel_kind: ep for ep in band_endpoints}
            start = max(committed_prefix, retained_from.get(band.sub_pool, 0))
            if start >= num_tokens:
                continue
            offset = band.kv_token_id_vs_position_offset
            if offset not in (0, 1):
                raise ValueError(
                    f"kv-canary: unsupported fake-transfer token offset {offset}"
                )
            tokens = prompt[offset : offset + num_tokens]
            head = endpoints[
                CanaryLaunchTag.of(canary_pass=CanaryPass.HEAD, band=band.kind)
            ]
            tail = endpoints[
                CanaryLaunchTag.of(canary_pass=CanaryPass.TAIL, band=band.kind)
            ]
            seed = -1
            if start > 0:
                self._stamp(
                    endpoints=(head,),
                    tokens=tokens[:start],
                    positions=positions[:start],
                    rows=torch.full(
                        (start,),
                        TOKEN_TO_KV_SLOT_PADDING,
                        dtype=torch.int64,
                        device=device,
                    ),
                    seed=-1,
                )
                seed = TOKEN_TO_KV_SLOT_PADDING
            self._stamp(
                endpoints=(head, tail),
                tokens=tokens[start:],
                positions=positions[start:],
                # This transfer has no attention metadata. Resolve its slots here.
                rows=band.resolve_rows(slots[start:num_tokens]),
                seed=seed,
            )
        # The scheduler stream wrote them; the request's forward runs on another.
        torch.get_device_module(device).current_stream(device).synchronize()

    def _stamp(
        self,
        *,
        endpoints: Sequence[CanaryEndpoint],
        tokens: torch.Tensor,
        positions: torch.Tensor,
        rows: torch.Tensor,
        seed: int,
    ) -> None:
        """One request's ``rows`` written by ``endpoints``, chaining from the
        label at row ``seed``, or from the anchor when it is -1."""
        device = tokens.device
        plan = WritePlan(
            write_offsets=torch.tensor(
                [0, tokens.shape[0]], dtype=torch.int64, device=device
            ),
            write_seed_slot_indices=torch.full(
                (1,), seed, dtype=torch.int64, device=device
            ),
            write_num_valid_reqs=torch.ones(1, dtype=torch.int32, device=device),
        )
        for endpoint in endpoints:
            endpoint.launch_write(
                write_plan=plan,
                input_ids=tokens,
                positions=positions,
                write_rows=rows,
                violation_log=self._device_state.violation_log,
                real_kv_hash_mode=self.config.real_kv_hash_mode,
            )

    def _get_outer_step_counter(self) -> int:
        return self._outer_step_counter


@contextmanager
def context_tuple(ctx_a, ctx_b):
    with ctx_a, ctx_b:
        yield
