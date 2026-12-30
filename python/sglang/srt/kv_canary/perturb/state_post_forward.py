"""Post-seal recurrent-state perturbation for fault-injection verification.

Selects one active request, one active recurrent-state component, and (when
configured) one target rank strictly AFTER ``StateCanaryManager.seal_after_forward``
has written ``(prefix_tag, digest)`` and BEFORE the next consumer (subsequent
decode step, local CoW copy, retraction backup, or PD send) reads the state.
"""

from __future__ import annotations

import logging
import random
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.perturb.utils import WarmupGate, should_run_perturbation

if TYPE_CHECKING:
    from sglang.srt.kv_canary.state_canary import StateCanaryManager
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


class StatePerturbEvent(msgspec.Struct, frozen=True, kw_only=True):
    rank: int
    req_pool_idx: int
    slot_idx: int
    role: str
    stream_idx: int
    layer_id: int
    byte_offset: int


def _matching_entries(state_canary: StateCanaryManager, component: Optional[str]):
    if component is None:
        return state_canary.entries
    want = component.strip().lower()
    return tuple(
        e
        for e in state_canary.entries
        if e.role.lower() == want or e.role.lower().endswith(f":{want}")
    )


def perturb_state_slot_once(
    *,
    state_canary: StateCanaryManager,
    slot_idx: int,
    req_pool_idx: int = -1,
    component: Optional[str] = None,
    byte_offset: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> Optional[StatePerturbEvent]:
    """Flip one byte in one selected recurrent-state component of ``slot_idx``."""
    candidates = _matching_entries(state_canary, component)
    if not candidates or slot_idx <= 0:
        return None
    picker = rng if rng is not None else random
    entry = picker.choice(candidates)
    nbytes = entry.item_bytes
    if nbytes <= 0:
        return None
    offset = (
        int(byte_offset) % nbytes
        if byte_offset is not None
        else picker.randrange(nbytes)
    )
    row_bytes = entry.tensor[slot_idx].view(torch.uint8).view(-1)
    row_bytes[offset] = row_bytes[offset] ^ 0x01
    event = StatePerturbEvent(
        rank=state_canary.shard_layout.attn_tp_rank,
        req_pool_idx=int(req_pool_idx),
        slot_idx=int(slot_idx),
        role=entry.role,
        stream_idx=entry.stream_idx,
        layer_id=entry.layer_id,
        byte_offset=offset,
    )
    logger.info(
        "kv_canary perturb state_post_forward: rank=%d req_pool_idx=%d slot=%d "
        "role=%s stream=%d layer_id=%d byte_offset=%d",
        event.rank,
        event.req_pool_idx,
        event.slot_idx,
        event.role,
        event.stream_idx,
        event.layer_id,
        event.byte_offset,
    )
    return event


def run(
    *,
    maybe_inaccurate_forward_batch: Optional[ForwardBatch],
    config: PerturbConfig,
    state_canary: Optional[StateCanaryManager],
    warmup_gate: WarmupGate,
    rng: Optional[random.Random] = None,
) -> Optional[StatePerturbEvent]:
    if state_canary is None or not state_canary.init_finished:
        return None
    if config.state_rank >= 0 and (
        state_canary.shard_layout.attn_tp_rank != config.state_rank
    ):
        return None
    if not should_run_perturbation(
        perturb_name="state_post_forward",
        probability=config.state_post_forward_prob,
        warmup_gate=warmup_gate,
        maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch,
    ):
        return None
    if maybe_inaccurate_forward_batch is None:
        return None
    picker = rng if rng is not None else random
    sealed_slots = state_canary.last_sealed_working_slots
    sealed_reqs = state_canary.last_sealed_req_indices
    if (
        sealed_slots is None
        or sealed_reqs is None
        or int(sealed_slots.numel()) == 0
        or int(sealed_reqs.numel()) != int(sealed_slots.numel())
    ):
        logger.debug(
            "kv-canary: skipping state_post_forward perturbation for role=%s "
            "(no successful post-forward state seal published on this step)",
            state_canary.role,
        )
        return None
    sealed_req_list = sealed_reqs.detach().cpu().tolist()
    sealed_slot_list = sealed_slots.detach().cpu().tolist()
    valid_pairs = [
        (int(r), int(s))
        for r, s in zip(sealed_req_list, sealed_slot_list, strict=True)
        if int(r) > 0 and int(s) > 0
    ]
    if not valid_pairs:
        return None
    chosen_req, slot_idx = picker.choice(valid_pairs)
    return perturb_state_slot_once(
        state_canary=state_canary,
        slot_idx=slot_idx,
        req_pool_idx=chosen_req,
        component=config.state_component,
        rng=picker,
    )
