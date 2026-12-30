"""Shared injected-draft KV and auxiliary-state canary for DFLASH and DSPARK.

Unlike autoregressive EAGLE drafts (whose slot ``p`` holds token ``p + 1 + step``),
DFLASH and DSPARK inject projected target hidden states directly into draft KV at
unshifted logical positions (offset ``0``):

  committed logical token -> position p -> chain seed H(p) -> physical draft slot

Lifecycle invariants:
1. Proposal forwards run a strictly read-only identity + real-KV fingerprint
   verification over cached committed draft rows BEFORE draft attention reads
   them, catching draft-only corruption even when all proposals are rejected.
2. Transient query rows written during proposal forwards (e.g. ``[commit_len,
   block_size)`` when ``save_kv_cache=True``) are excluded from persistent chains
   via ``-1`` skip masking.
3. Prefill (including nonfinal chunks) and decode accepted commits (both folded
   and non-folded, and side-stream overlapped) order stamp + seal strictly AFTER
   the producing stream finishes writing draft KV.
4. The static compatibility gate refuses draft and corrector rings.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING, Optional, Sequence

import torch
import torch.distributed as dist

from sglang.kernels.ops.kv_canary.consts import (
    TOKEN_TO_KV_SLOT_PADDING,
    UNBOUND_ROW,
    RealKvHashMode,
)
from sglang.kernels.ops.kv_canary.label_rows import num_label_rows
from sglang.kernels.ops.kv_canary.plan.offsets_kernel import (
    launch_plan_offsets_kernel,
)
from sglang.kernels.ops.kv_canary.verify import (
    CanaryPass,
    launch_canary_verify_kernel,
    launch_canary_verify_terminal_hashes_kernel,
)
from sglang.kernels.ops.kv_canary.write import WritePlan
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.srt.kv_canary.endpoint import is_sweep_tag, launches_for
from sglang.srt.kv_canary.perturb.utils import flip_random_source_byte_and_log
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool


def _resolve_seed_slots(
    *,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    band: CanaryBand,
) -> torch.Tensor:
    """Resolve each lane's predecessor label slot at ``prefix_lens[b] - 1`` on GPU.

    Returns ``-1`` when ``prefix_lens[b] <= 0`` (chain anchors on
    ``CANARY_CHAIN_ANCHOR``) or when the predecessor was evicted from an SWA
    window (the first retained SWA row then re-anchors cleanly).
    """
    bs = int(req_pool_indices.shape[0])
    device = req_pool_indices.device
    if bs == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    req_i64 = req_pool_indices.to(dtype=torch.int64, device=device)
    pref_i64 = prefix_lens.to(dtype=torch.int64, device=device)
    num_rows = int(req_to_token.shape[0])
    row_width = int(req_to_token.shape[1])
    if num_rows <= 0 or row_width <= 0:
        return torch.full((bs,), -1, dtype=torch.int64, device=device)
    has_prefix = (
        (req_i64 > 0) & (req_i64 < num_rows) & (pref_i64 > 0) & (pref_i64 <= row_width)
    )
    clamped_req = req_i64.clamp(min=0, max=num_rows - 1)
    clamped_pos = (pref_i64 - 1).clamp(min=0, max=row_width - 1)
    seeds = _resolve_band_write_rows(
        band=band,
        cache_loc=req_to_token[clamped_req, clamped_pos],
        swa_cache_loc=None,
    )
    return torch.where(has_prefix, seeds, -1)


def _resolve_band_write_rows(
    *,
    band: CanaryBand,
    cache_loc: torch.Tensor,
    swa_cache_loc: Optional[torch.Tensor],
) -> torch.Tensor:
    """Skip masked and evicted rows. Invalid live IDs must never index labels."""
    rows = cache_loc
    lut = band.swa_index_lut
    if band.kind is PoolKind.SWA and swa_cache_loc is not None:
        rows = swa_cache_loc
        lut = None
    rows = rows.to(torch.int64)
    skip = (rows == -1) | (rows == TOKEN_TO_KV_SLOT_PADDING)
    if lut is not None:
        # An evicted slot (0) can re-anchor the chain. A bad lookup cannot.
        if not lut.shape[0]:
            return torch.where(skip, -1, torch.full_like(rows, UNBOUND_ROW))
        in_table = (rows >= band.first_slot) & (rows < lut.shape[0])
        rows = lut[torch.where(in_table, rows, 0)].long()
        skip |= in_table & (rows == 0)
        rows = torch.where(in_table, rows, UNBOUND_ROW)
    valid = (rows >= band.first_slot) & (rows < num_label_rows(band.labels))
    return torch.where(skip, -1, torch.where(valid, rows, UNBOUND_ROW))


class InjectedDraftCanary:
    """Coordinates offset-0 stamp/seal commits and read-only prefix checks for
    DFLASH and DSPARK draft workers."""

    def __init__(self, *, draft_manager: CanaryManager) -> None:
        for band in draft_manager._bands:
            if band.kv_token_id_vs_position_offset != 0:
                raise ValueError(
                    "kv-canary: injected-draft bands must use position offset 0, "
                    f"got {band.kv_token_id_vs_position_offset}"
                )
        self.manager = draft_manager
        self.device = draft_manager._bands[0].labels.device
        self._target_manager: Optional[CanaryManager] = None
        self.prefill_commit_calls: int = 0
        self.decode_commit_calls: int = 0
        self.proposal_verify_calls: int = 0
        self.last_draft_perturb_events: list[dict[str, int | str]] = []

    def _draft_perturb_rank_ok(self, wanted_rank: int) -> tuple[bool, int]:
        cur_rank = (
            int(dist.get_rank()) if dist.is_available() and dist.is_initialized() else 0
        )
        return (wanted_rank < 0 or cur_rank == wanted_rank), cur_rank

    def _first_full_band(self) -> Optional[CanaryBand]:
        for band in self.manager._bands:
            if band.kind is PoolKind.FULL and band.real_kv_sources:
                return band
        return None

    def _maybe_perturb_draft_post_commit(self, cache_loc: torch.Tensor) -> None:
        """Test-only runner-scoped draft corruption strictly AFTER draft prefill
        commit/seal and BEFORE PD transfer. Never touches target KV."""
        pcfg = getattr(getattr(self.manager, "_perturb_manager", None), "_config", None)
        if pcfg is None or pcfg.draft_post_commit_prob <= 0.0:
            return
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return
        if self.prefill_commit_calls < pcfg.warmup_steps:
            return
        rank_ok, cur_rank = self._draft_perturb_rank_ok(pcfg.draft_rank)
        if not rank_ok:
            return
        if torch.rand((), device="cpu").item() >= pcfg.draft_post_commit_prob:
            return
        band = self._first_full_band()
        if band is None:
            return
        valid = cache_loc[cache_loc > TOKEN_TO_KV_SLOT_PADDING]
        if valid.numel() == 0:
            return
        slot = int(valid[0].item())
        flip_random_source_byte_and_log(
            perturb_name="draft_post_commit",
            group=band,
            slot_idx=slot,
        )
        ev: dict[str, int | str] = {
            "stage": "draft_post_commit",
            "runner": getattr(self.manager, "_runner_label", "draft"),
            "rank": cur_rank,
            "band": band.kind.name,
            "slot": slot,
            "commit_call": self.prefill_commit_calls,
        }
        if len(self.last_draft_perturb_events) >= 32:
            self.last_draft_perturb_events.pop(0)
        self.last_draft_perturb_events.append(ev)
        logger.info("kv_canary draft_only_perturb event=%s", ev)

    def _maybe_perturb_draft_pre_verify(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        req_to_token: torch.Tensor,
    ) -> None:
        """Test-only runner-scoped draft corruption strictly AFTER PD admission
        and immediately BEFORE ``verify_cached_prefix`` reads committed draft KV.
        Never touches target KV."""
        pcfg = getattr(getattr(self.manager, "_perturb_manager", None), "_config", None)
        if pcfg is None or pcfg.draft_pre_verify_prob <= 0.0:
            return
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return
        if self.proposal_verify_calls < pcfg.warmup_steps:
            return
        rank_ok, cur_rank = self._draft_perturb_rank_ok(pcfg.draft_rank)
        if not rank_ok:
            return
        if torch.rand((), device="cpu").item() >= pcfg.draft_pre_verify_prob:
            return
        band = self._first_full_band()
        if band is None:
            return
        num_rows, row_width = int(req_to_token.shape[0]), int(req_to_token.shape[1])
        r_list = req_pool_indices.detach().cpu().tolist()
        p_list = prefix_lens.detach().cpu().tolist()
        for r_idx, p_len in zip(r_list, p_list, strict=True):
            if 0 < r_idx < num_rows and 0 < p_len <= row_width:
                pos = p_len - 1
                slot = int(req_to_token[r_idx, pos].item())
                if slot > TOKEN_TO_KV_SLOT_PADDING:
                    flip_random_source_byte_and_log(
                        perturb_name="draft_pre_verify",
                        group=band,
                        slot_idx=slot,
                    )
                    ev: dict[str, int | str] = {
                        "stage": "draft_pre_verify",
                        "runner": getattr(self.manager, "_runner_label", "draft"),
                        "rank": cur_rank,
                        "band": band.kind.name,
                        "req_pool_idx": int(r_idx),
                        "prefix_len": int(p_len),
                        "pos": int(pos),
                        "slot": slot,
                        "verify_call": self.proposal_verify_calls,
                    }
                    if len(self.last_draft_perturb_events) >= 32:
                        self.last_draft_perturb_events.pop(0)
                    self.last_draft_perturb_events.append(ev)
                    logger.info("kv_canary draft_only_perturb event=%s", ev)
                    return

    def attach_target_manager(self, target_manager: CanaryManager) -> None:
        """Bind the paired target ``CanaryManager`` so proposal verification
        closes the draft's terminal chain hash H(0..P-1) against target's
        independently verified FULL-band label at the committed boundary."""
        self._target_manager = target_manager

    def resolve_seed_slots(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        req_to_token_pool: Optional[ReqToTokenPool] = None,
    ) -> tuple[torch.Tensor, ...]:
        """Pre-resolve owned per-band predecessor seed slots BEFORE target
        forward / ``shared_read_done`` can release scheduler-shared tables."""
        pool = (
            req_to_token_pool
            if req_to_token_pool is not None
            else self.manager._req_to_token_pool
        )
        req_i64 = req_pool_indices.to(device=self.device, dtype=torch.int64)
        pref_i64 = prefix_lens.to(device=self.device, dtype=torch.int64)
        return tuple(
            _resolve_seed_slots(
                req_pool_indices=req_i64,
                prefix_lens=pref_i64,
                req_to_token=pool.req_to_token,
                band=band,
            )
            for band in self.manager._bands
        )

    def _band_head_and_tail(self, band_idx: int):
        band = self.manager._bands[band_idx]
        endpoints = [
            ep
            for ep in self.manager._band_endpoints[band_idx]
            if not is_sweep_tag(ep.kernel_kind) and launches_for(ep, band)
        ]
        head = [ep for ep in endpoints if ep.kernel_kind.canary_pass is CanaryPass.HEAD]
        tail = [ep for ep in endpoints if ep.kernel_kind.canary_pass is CanaryPass.TAIL]
        return band, head, tail

    def _launch_stamp_and_seal(
        self,
        *,
        band_idx: int,
        write_plan: WritePlan,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        write_rows: torch.Tensor,
    ) -> None:
        _, head_eps, tail_eps = self._band_head_and_tail(band_idx)
        vlog = self.manager._device_state.violation_log
        mode = self.manager.config.real_kv_hash_mode
        # HEAD stamps identity (token, position, prev_hash) with no sources.
        for ep in head_eps:
            ep.launch_write(
                write_plan=write_plan,
                input_ids=input_ids,
                positions=positions,
                write_rows=write_rows,
                violation_log=vlog,
                real_kv_hash_mode=RealKvHashMode.NONE,
            )
        # TAIL verifies stamped identity and seals real-KV fingerprint bytes.
        for ep in tail_eps:
            ep.launch_write(
                write_plan=write_plan,
                input_ids=input_ids,
                positions=positions,
                write_rows=write_rows,
                violation_log=vlog,
                real_kv_hash_mode=mode,
            )

    def commit_prefill_rows(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        extend_lens: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        swa_cache_loc: Optional[torch.Tensor] = None,
        req_to_token_pool: Optional[ReqToTokenPool] = None,
        precomputed_seeds: Optional[Sequence[torch.Tensor]] = None,
    ) -> None:
        """Stamp and seal committed draft KV rows written during prefill
        (covering both full prefills and nonfinal prefill chunks)."""
        bs = int(req_pool_indices.shape[0])
        if bs <= 0 or cache_loc.numel() == 0:
            return
        device = self.device
        pool = (
            req_to_token_pool
            if req_to_token_pool is not None
            else self.manager._req_to_token_pool
        )
        req_i64 = req_pool_indices.to(device=device, dtype=torch.int64)
        pref_i64 = prefix_lens.to(device=device, dtype=torch.int64)
        ext_i64 = extend_lens.to(device=device, dtype=torch.int64)
        offsets = torch.zeros(bs + 1, dtype=torch.int64, device=device)
        torch.cumsum(ext_i64, dim=0, out=offsets[1:])
        num_valid = torch.tensor([bs], dtype=torch.int32, device=device)

        n_tokens = int(cache_loc.numel())
        ids64 = input_ids[:n_tokens].to(device=device, dtype=torch.int64).contiguous()
        pos64 = positions[:n_tokens].to(device=device, dtype=torch.int64).contiguous()
        loc64 = cache_loc.to(device=device, dtype=torch.int64).contiguous()
        swa64 = (
            swa_cache_loc.to(device=device, dtype=torch.int64).contiguous()
            if swa_cache_loc is not None
            else None
        )

        for band_idx, band in enumerate(self.manager._bands):
            seeds = (
                precomputed_seeds[band_idx].to(device=device, dtype=torch.int64)
                if precomputed_seeds is not None
                else _resolve_seed_slots(
                    req_pool_indices=req_i64,
                    prefix_lens=pref_i64,
                    req_to_token=pool.req_to_token,
                    band=band,
                )
            )
            rows = _resolve_band_write_rows(
                band=band, cache_loc=loc64, swa_cache_loc=swa64
            )
            plan = WritePlan(
                write_offsets=offsets,
                write_seed_slot_indices=seeds,
                write_num_valid_reqs=num_valid,
            )
            self._launch_stamp_and_seal(
                band_idx=band_idx,
                write_plan=plan,
                input_ids=ids64,
                positions=pos64,
                write_rows=rows,
            )
        self._maybe_perturb_draft_post_commit(loc64)
        self.prefill_commit_calls += 1
        self.manager.step_injected_draft(observe_enable=False)

    def commit_decode_rows(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        commit_lens: torch.Tensor,
        verify_ids_2d: torch.Tensor,
        positions_2d: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        swa_cache_loc_2d: Optional[torch.Tensor] = None,
        req_to_token_pool: Optional[ReqToTokenPool] = None,
        producing_stream: Optional[torch.cuda.Stream] = None,
        precomputed_seeds: Optional[Sequence[torch.Tensor]] = None,
    ) -> None:
        """Stamp and seal committed decode draft KV rows ``[0, commit_lens[b])``,
        strictly excluding rejected / transient query rows ``[commit_lens[b],
        stride)`` from persistent chains.

        Device-only on ``commit_lens`` (zero host sync). When ``producing_stream``
        is supplied (e.g. ``DFlashWorkerV2._aux_stream``), runs directly on that
        stream so stream ordering guarantees stamp+seal happens after KV write.
        """
        bs, stride = int(cache_loc_2d.shape[0]), int(cache_loc_2d.shape[1])
        if bs <= 0 or stride <= 0:
            return
        use_side_stream = producing_stream is not None and self.device.type == "cuda"
        if use_side_stream:
            # Keep every caller-stream tensor (including precomputed_seeds)
            # alive in PyTorch's caching allocator until producing_stream finishes.
            for tensor in (
                req_pool_indices,
                prefix_lens,
                commit_lens,
                verify_ids_2d,
                positions_2d,
                cache_loc_2d,
                swa_cache_loc_2d,
                *(precomputed_seeds or ()),
            ):
                if tensor is not None and tensor.device.type == "cuda":
                    tensor.record_stream(producing_stream)
        ctx = torch.cuda.stream(producing_stream) if use_side_stream else nullcontext()
        with ctx:
            device = self.device
            pool = (
                req_to_token_pool
                if req_to_token_pool is not None
                else self.manager._req_to_token_pool
            )
            req_i64 = req_pool_indices[:bs].to(device=device, dtype=torch.int64)
            pref_i64 = prefix_lens[:bs].to(device=device, dtype=torch.int64)
            commit_lens_i64 = commit_lens[:bs].to(device=device, dtype=torch.int64)
            cols = torch.arange(stride, dtype=torch.int64, device=device).unsqueeze(0)
            keep_mask = (cols < commit_lens_i64.unsqueeze(1)) & (
                req_i64.unsqueeze(1) > 0
            )

            offsets = torch.arange(bs + 1, dtype=torch.int64, device=device) * stride
            num_valid = torch.tensor([bs], dtype=torch.int32, device=device)
            ids_flat = (
                verify_ids_2d[:bs, :stride]
                .to(device=device, dtype=torch.int64)
                .reshape(-1)
                .contiguous()
            )
            pos_flat = (
                positions_2d[:bs, :stride]
                .to(device=device, dtype=torch.int64)
                .reshape(-1)
                .contiguous()
            )
            skip = torch.full((bs, stride), -1, dtype=torch.int64, device=device)
            loc_masked = (
                torch.where(
                    keep_mask,
                    cache_loc_2d[:bs, :stride].to(device=device, dtype=torch.int64),
                    skip,
                )
                .reshape(-1)
                .contiguous()
            )
            swa_masked = (
                torch.where(
                    keep_mask,
                    swa_cache_loc_2d[:bs, :stride].to(device=device, dtype=torch.int64),
                    skip,
                )
                .reshape(-1)
                .contiguous()
                if swa_cache_loc_2d is not None
                else None
            )

            for band_idx, band in enumerate(self.manager._bands):
                seeds = (
                    precomputed_seeds[band_idx].to(device=device, dtype=torch.int64)
                    if precomputed_seeds is not None
                    else _resolve_seed_slots(
                        req_pool_indices=req_i64,
                        prefix_lens=pref_i64,
                        req_to_token=pool.req_to_token,
                        band=band,
                    )
                )
                rows = _resolve_band_write_rows(
                    band=band, cache_loc=loc_masked, swa_cache_loc=swa_masked
                )
                plan = WritePlan(
                    write_offsets=offsets,
                    write_seed_slot_indices=seeds,
                    write_num_valid_reqs=num_valid,
                )
                self._launch_stamp_and_seal(
                    band_idx=band_idx,
                    write_plan=plan,
                    input_ids=ids_flat,
                    positions=pos_flat,
                    write_rows=rows,
                )
        self.manager._stats_logger.invalidate_idle_snapshot()
        self.decode_commit_calls += 1

    def verify_cached_prefix(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        req_to_token_pool: Optional[ReqToTokenPool] = None,
    ) -> None:
        """Read-only identity + terminal-hash + real-KV fingerprint verification
        of cached committed draft KV rows BEFORE proposal forwards read them.

        Detects draft-only corruption (including final-token flips and
        equal-length whole-prefix swaps) even when every proposal is rejected."""
        bs = int(req_pool_indices.shape[0])
        if bs <= 0:
            return
        stride = self.manager.config.draft_verify_stride
        if (
            stride > 1
            and self.proposal_verify_calls % stride
            and not (
                self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
            )
        ):
            self.proposal_verify_calls += 1
            self.manager.step_injected_draft()
            return
        device = self.device
        pool = (
            req_to_token_pool
            if req_to_token_pool is not None
            else self.manager._req_to_token_pool
        )
        req_i64 = req_pool_indices[:bs].to(device=device, dtype=torch.int64)
        pref_i64 = prefix_lens[:bs].to(device=device, dtype=torch.int64)
        self._maybe_perturb_draft_pre_verify(
            req_pool_indices=req_i64,
            prefix_lens=pref_i64,
            req_to_token=pool.req_to_token,
        )
        # Both workers enqueue the entire check before draft attention and
        # read_done. No view of the scheduler table escapes this stream.
        table = pool.req_to_token
        workspace = self.manager._workspace
        zero_ext = workspace.extend_seq_lens[:bs].zero_()
        vlog = self.manager._device_state.violation_log
        mode = self.manager.config.real_kv_hash_mode
        status = self.manager._single_forward_managers[0]._verify_enabled
        target = self._target_manager
        target_labels = target._full_band_labels() if target is not None else None
        for band_idx, band in enumerate(self.manager._bands):
            _, _, tail_eps = self._band_head_and_tail(band_idx)
            if not tail_eps:
                continue
            ep = tail_eps[0]
            window = self.manager._swa_window_size if band.kind is PoolKind.SWA else 0
            if band.kind is PoolKind.SWA and band.swa_index_lut is not None:
                # Only the retained window needs translating to local slots.
                width = table.size(1)
                starts = (pref_i64.clamp(0, width) - (window or width)).clamp_min_(0)
                cols = starts[:, None] + torch.arange(
                    min(window or width, width), device=device
                )
                slots = table[req_i64.clamp(0, table.size(0) - 1)[:, None], cols]
                rows = PhysicalRows(band.resolve_rows(slots), origin=starts)
            else:
                rows = PhysicalRows.table(table, 1)

            checks = workspace.checks(
                band_idx,
                rows,
                band.first_slot,
                lanes=bs,
                enable=status if band_idx == 0 else None,
            )
            writes = workspace.write_plans[band_idx]
            launch_plan_offsets_kernel(
                req_pool_indices=req_i64,
                prefix_lens=pref_i64,
                extend_seq_lens=zero_ext,
                table_shape=table.shape,
                out_verify_offsets_scratch=checks.offsets,
                out_write_offsets=writes.write_offsets,
                out_write_seed_slot_indices=writes.write_seed_slot_indices,
                out_verify_num_valid=checks.verify_num_valid,
                out_verify_enable=checks.enable,
                out_write_num_valid_reqs=writes.write_num_valid_reqs,
                swa_window_size=window,
                verify_capacity=checks.reference_limit,
                rows=rows,
                index_by_request=rows.ids is table,
                row_layout=checks.row_layout,
                first=band.first_slot,
                limit=num_label_rows(band.labels),
                num_tokens=0,
            )
            if band_idx:
                torch.minimum(status, checks.enable, out=status)
            context = ep._make_verify_or_write_context(
                violation_log=vlog,
                real_kv_hash_mode=mode,
                slot_run_counter=ep.verify_slot_counter_view,
            )
            launch_canary_verify_kernel(
                context=context,
                plan=checks,
                check_verify_expected_token=False,
                check_fingerprint=mode is not RealKvHashMode.NONE,
                skip_unknown_stored_token=False,
            )
            if band.kind is PoolKind.FULL and target_labels is not None:
                # The planner already fetched the final retained slot per lane.
                last_slots = writes.write_seed_slot_indices[:bs]
                target_table = target._req_to_token_pool.req_to_token
                target_slots = last_slots
                if target_table is not table:
                    target_slots = target_table[
                        req_i64.clamp(0, target_table.size(0) - 1),
                        (pref_i64 - 1).clamp(0, target_table.size(1) - 1),
                    ].long()
                launch_canary_verify_terminal_hashes_kernel(
                    draft_canary_buf=band.labels,
                    draft_last_slots=last_slots,
                    positions=pref_i64 - 1,
                    active_mask=last_slots != -1,
                    kernel_kind=ep.kernel_kind,
                    violation_ring=vlog.violation_ring,
                    violation_write_index=vlog.violation_write_index,
                    slot_run_counter=ep.verify_slot_counter_view,
                    target_canary_buf=target_labels,
                    target_last_slots=target_slots,
                )

        self.proposal_verify_calls += 1
        self.manager.step_injected_draft(observe_enable=True)
