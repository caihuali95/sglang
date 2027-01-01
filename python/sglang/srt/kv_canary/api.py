from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.gate import (
    CanaryGateConfig,
    refuse_unsupported_at_install,
)
from sglang.srt.kv_canary.pd_labels import (
    label_state_entries,
    with_draft_labels,
)
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.pool_patcher.utils import wrap_method
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.runner.injected_draft import InjectedDraftCanary
from sglang.srt.kv_canary.state_canary import (
    StateCanaryManager,
    enumerate_mamba_pool_entries,
)
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import (
    get_disagg,
    get_parallel,
    get_spec,
)

if TYPE_CHECKING:
    from sglang.srt.kv_canary.token_oracle.oracle_manager import TokenOracleManager
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


def install_canary(
    *,
    model_runner: ModelRunner,
    token_oracle_manager: Optional[TokenOracleManager] = None,
) -> Optional[CanaryManager]:
    config = CanaryConfig.from_env()
    if config.mode is CanaryMode.NONE:
        return None
    if not model_runner.owns_kv_pool:
        return None

    refuse_unsupported_at_install(
        pool=model_runner.token_to_kv_pool,
        config=CanaryGateConfig.from_runtime(canary=config, runner=model_runner),
    )
    perturb_config = PerturbConfig.from_env()
    device = torch.device(model_runner.device)
    # EAGLE draft worker pools rotate input_ids so slot ``p`` stores K/V for the
    # token at position ``p + 1`` (multi-layer EAGLE step k rotates k + 1 times).
    # Injected-draft algorithms (DFLASH / DSPARK) write projected target hidden
    # states directly at unshifted logical positions (offset 0). Target pools
    # always have offset 0.
    spec_algo = get_spec().speculative_algorithm
    is_injected_draft = model_runner.is_draft_worker and spec_algo in (
        "DFLASH",
        "DSPARK",
    )
    draft_step = model_runner.draft_model_idx or 0
    kv_token_id_vs_position_offset = (
        0 if (not model_runner.is_draft_worker or is_injected_draft) else 1 + draft_step
    )
    storage = StaticCanaryStorage.attach(
        pool=model_runner.token_to_kv_pool,
        config=config,
        device=device,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )
    bands = storage.bands()
    allocator = model_runner.token_to_kv_pool_allocator
    entries = label_state_entries(
        bands, page_size=model_runner.page_size, hash_mode=config.real_kv_hash_mode
    )
    pd_storage = kv_storage_of(model_runner.req_to_token_pool, allocator)
    if not model_runner.is_draft_worker:
        pd_storage.bind_label_entries(entries)
    elif get_disagg().disaggregation_mode != "null":
        # Under PD a draft's labels join its target's entries: it shares the
        # target's request table and allocator, and the target installs
        # first. Elsewhere they never travel, so a draft window band (a
        # MiMo-V2 MTP step's) is not refused.
        pd_storage.bind_label_entries(
            with_draft_labels(pd_storage.label_entries(), entries)
        )
    swa_allocator = allocator if allocator.has_window_pool else None
    launch_capacities = CanaryLaunchCapacities.from_args(
        req_to_token_pool_size=model_runner.req_to_token_pool.size,
        max_seq_len_per_req=model_runner.req_to_token_pool.row_width,
    )
    swa_window_size = effective_swa_window_size(
        getattr(model_runner, "model", None),
        model_runner.sliding_window_size or 0,
    )
    speculative_num_steps = int(get_spec().speculative_num_steps or 1)
    runner_label = _runner_label(model_runner)
    manager = CanaryManager(
        backend_provider=lambda: model_runner.attn_backend,
        config=config,
        perturb_config=perturb_config,
        bands=bands,
        device=device,
        req_to_token_pool=model_runner.req_to_token_pool,
        launch_capacities=launch_capacities,
        swa_window_size=swa_window_size,
        token_oracle_manager=token_oracle_manager,
        swa_allocator=swa_allocator,
        speculative_num_steps=speculative_num_steps,
        is_eagle_draft_decode=model_runner.is_draft_worker,
        runner_label=runner_label,
    )
    if not model_runner.is_draft_worker and getattr(
        model_runner.req_to_token_pool, "holds_state_slots", False
    ):
        state_obj = getattr(model_runner.req_to_token_pool, "state", None)
        state_pool = getattr(state_obj, "pool", None)
        if isinstance(state_pool, MambaPool) and enumerate_mamba_pool_entries(
            state_pool
        ):
            parallel = get_parallel()
            tag_idx = CanaryLaunchTag.STATE_VERIFY.value
            state_canary = StateCanaryManager.attach_static(
                mamba_pool=state_pool,
                mode=config.mode,
                attn_tp_size=parallel.attn_tp_size,
                attn_tp_rank=parallel.attn_tp_rank,
                pp_size=parallel.pp_size,
                pp_rank=parallel.pp_rank,
                state_layers=config.state_layers,
                violation_log=manager._device_state.violation_log,
                verified_counter=manager._device_state.verify_slot_counters[
                    tag_idx : tag_idx + 1
                ],
                kernel_run_counter=manager._device_state.kernel_run_counters[
                    tag_idx : tag_idx + 1
                ],
            )
            manager.attach_state_canary(
                state_canary,
                runner_ids=getattr(model_runner, "runner_ids", None),
            )
            # Invalidate cached PD state entries so StateType.MAMBA picks up the
            # newly registered StaticStateCanarySlotState sibling and wire key.
            pd_storage._state_entries = None
        elif config.mode is CanaryMode.ABORT:
            raise RuntimeError(
                "kv-canary: --kv-canary abort requires recurrent-state canary "
                "protection on a target with state slots, but no supported "
                "MambaPool entries were attached"
            )

    if is_injected_draft:
        # DFLASH / DSPARK draft forwards write transient query rows during
        # proposal; committed draft KV is stamped and sealed after target-hidden
        # injection via InjectedDraftCanary instead of EAGLE's forward bracket.
        manager.attach_injected_draft(InjectedDraftCanary(draft_manager=manager))
    else:
        _attach_to_model_runner(model_runner=model_runner, manager=manager)

    # Single-line summary of every knob that controls canary behavior at boot time.
    # Disaggregation mode is included so PD logs are unambiguous about which side this is.
    logger.info(
        "install_canary: runner=%s disaggregation_mode=%s config=%s perturb_config=%s "
        "launch_capacities=%s n_bands=%d band_kinds=%s "
        "swa_window_size=%d speculative_num_steps=%d",
        runner_label,
        get_disagg().disaggregation_mode,
        manager.config,
        perturb_config,
        launch_capacities,
        len(bands),
        [band.kind.name for band in bands],
        swa_window_size,
        speculative_num_steps,
    )
    return manager


def effective_swa_window_size(model: object, base_window_size: int) -> int:
    """Resolve the earliest cached prefix span any SWA layer reads before HEAD.

    Block-anchored SWA layers (``window_anchor_at_start=True``) read one cached
    row older than ``layer.sliding_window_size``; sharing the same bound helper
    as ``FlashAttentionBackend`` keeps canary verification exact without a
    second page table.
    """
    window = int(base_window_size or 0)
    if model is None or not hasattr(model, "modules"):
        return window
    for layer in model.modules():
        if getattr(layer, "window_anchor_at_start", False):
            layer_window = getattr(layer, "sliding_window_size", -1)
            if isinstance(layer_window, int) and layer_window >= 0:
                from sglang.srt.layers.attention.flashattention_backend import (
                    anchored_window_prefix_len,
                )

                window = max(window, anchored_window_prefix_len(layer_window))
    return window


def _runner_label(model_runner: ModelRunner) -> str:
    if not model_runner.is_draft_worker:
        return "target"
    if model_runner.draft_model_idx is None:
        return "draft"
    return f"draft_step_{model_runner.draft_model_idx}"


def _attach_to_model_runner(
    *, model_runner: ModelRunner, manager: CanaryManager
) -> None:
    def _with_canary_bracketing(original: Callable, *args: Any, **kwargs: Any) -> Any:
        with manager.model_forward_bracket_scope() as should_bracket:
            if not should_bracket:
                # Nested model.forward calls share the active SingleForwardManager.
                # Only the outermost call may run kv-canary pre/post ops; otherwise
                # the phase checker sees a second pre-op before the first post-op.
                return original(*args, **kwargs)

            forward_batch = _extract_forward_batch(args, kwargs)
            assert forward_batch is not None, (
                "kv-canary: patched model.forward called without a ForwardBatch"
            )

            canary_pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
            output = original(*args, **kwargs)
            manager.post_ops_maybe_inside_graph(forward_batch, canary_pre_ops_output)
            return output

    wrap_method(model_runner.model, "forward", wrapper=_with_canary_bracketing)


def _extract_forward_batch(args, kwargs) -> Optional[ForwardBatch]:
    if "forward_batch" in kwargs and isinstance(kwargs["forward_batch"], ForwardBatch):
        return kwargs["forward_batch"]
    for arg in args:
        if isinstance(arg, ForwardBatch):
            return arg
    return None
