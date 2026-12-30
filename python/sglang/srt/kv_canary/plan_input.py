from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def live_extend_token_count(forward_batch: ForwardBatch) -> int | None:
    """DP can pad extend_num_tokens. Use attention's original count, even for
    zero live tokens on an idle rank. Other modes retain their physical layout.
    """
    if forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
        return None
    live = forward_batch.global_num_token_non_padded_cpu
    if live is None or live < 0:
        raise ValueError(f"kv-canary: invalid live extend token count={live}")
    return live


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanInput:
    """One launch's inputs. Ordinary prefill and mixed token vectors exclude padding.

    Save tokens and positions before the model can rewrite them in place.
    The write destinations are borrowed until the per-band rows are saved.
    """

    req_pool_indices: torch.Tensor
    prefix_lens: torch.Tensor
    extend_seq_lens: torch.Tensor
    input_ids: torch.Tensor
    positions: torch.Tensor
    out_cache_loc: torch.Tensor
    # A packed prefill must account for every row. Decode graphs can have spare rows.
    require_exact_writes: bool = False

    @classmethod
    def snapshot(
        cls, forward_batch: ForwardBatch, workspace: ForwardWorkspace
    ) -> PlanInput:
        ids, pos, loc = (
            forward_batch.input_ids,
            forward_batch.positions,
            forward_batch.out_cache_loc,
        )
        live = live_extend_token_count(forward_batch)
        for name, tensor in (
            ("input_ids", ids),
            ("positions", pos),
            ("out_cache_loc", loc),
        ):
            if tensor.dtype not in (torch.int32, torch.int64):
                raise TypeError(
                    f"kv-canary: forward_batch.{name} must have dtype torch.int32 or torch.int64, got {tensor.dtype}"
                )
            if live is not None and live > tensor.numel():
                raise ValueError(
                    f"kv-canary: forward_batch.{name} has {tensor.numel()} elements, "
                    f"fewer than live extend token count={live}"
                )
            required = live if live is not None else tensor.numel()
            if required > workspace.saved_inputs.shape[1]:
                raise ValueError(
                    f"kv-canary: forward_batch.{name} exceeds the write capacity"
                )
        if live is not None:
            ids, pos, loc = ids[:live], pos[:live], loc[:live]
        req_pool_indices = forward_batch.req_pool_indices
        bs = int(req_pool_indices.shape[0])
        capacity = int(workspace.req_pool_indices.shape[0])
        if bs > capacity:
            raise RuntimeError(
                f"kv-canary: per-forward batch size {bs} exceeds static capacity {capacity}; "
                "raise the buffer size in CanaryLaunchCapacities"
            )
        plan_bs = max(1, bs)
        plan = cls(
            req_pool_indices=workspace.req_pool_indices[:plan_bs],
            prefix_lens=workspace.prefix_lens[:plan_bs],
            extend_seq_lens=workspace.extend_seq_lens[:plan_bs],
            input_ids=workspace.saved_inputs[0, : ids.numel()],
            positions=workspace.saved_inputs[1, : pos.numel()],
            out_cache_loc=loc.contiguous(),
            require_exact_writes=live is not None,
        )
        if (
            bs >= 1
            and forward_batch.forward_mode.is_decode()
            and req_pool_indices.is_cuda
            and torch.version.hip is None
            and req_pool_indices.is_contiguous()
            and ids.is_contiguous()
            and pos.is_contiguous()
            and ids.numel() == pos.numel()
            and req_pool_indices.dtype in (torch.int32, torch.int64)
            and ids.dtype in (torch.int32, torch.int64)
            and pos.dtype in (torch.int32, torch.int64)
        ):
            from sglang.kernels.ops.kv_canary.write import (
                launch_canary_snapshot_decode_inputs,
            )

            launch_canary_snapshot_decode_inputs(
                req_pool_indices=req_pool_indices,
                input_ids=ids,
                positions=pos,
                out_req_pool_indices=plan.req_pool_indices,
                out_prefix_lens=plan.prefix_lens,
                out_extend_seq_lens=plan.extend_seq_lens,
                out_input_ids=plan.input_ids,
                out_positions=plan.positions,
            )
            return plan
        plan.fill_from_forward_batch(forward_batch=forward_batch)
        plan.input_ids.copy_(ids)
        plan.positions.copy_(pos)
        return plan

    def fill_from_forward_batch(self, *, forward_batch: ForwardBatch) -> None:
        req_pool_indices = forward_batch.req_pool_indices
        bs = int(req_pool_indices.shape[0])
        capacity = int(self.req_pool_indices.shape[0])
        if bs > capacity:
            raise RuntimeError(
                f"kv-canary: per-forward batch size {bs} exceeds static capacity {capacity}; "
                "raise the buffer size in CanaryLaunchCapacities"
            )

        if bs < capacity:
            self.req_pool_indices[bs:].zero_()
            self.prefix_lens[bs:].zero_()
            self.extend_seq_lens[bs:].zero_()
        if bs > 0:
            self.req_pool_indices[:bs].copy_(req_pool_indices)

        _extract_prefix_lens_and_extend_seq_lens(
            forward_batch=forward_batch,
            out_prefix_lens=self.prefix_lens[:bs],
            out_extend_seq_lens=self.extend_seq_lens[:bs],
            bs=bs,
        )


def _extract_prefix_lens_and_extend_seq_lens(
    *,
    forward_batch: ForwardBatch,
    out_prefix_lens: torch.Tensor,
    out_extend_seq_lens: torch.Tensor,
    bs: int,
) -> None:
    # TODO: once ForwardMode is refactored upstream so every mode ships a canonical
    # (prefix_lens, extend_seq_lens) pair on forward_batch, collapse this back to a single
    # unconditional copy.
    forward_mode = forward_batch.forward_mode
    spec_info = forward_batch.spec_info
    if forward_mode.is_idle():
        # Graph padding can provide many dummy positions for one idle lane.
        out_prefix_lens.zero_()
        out_extend_seq_lens.zero_()
        return
    if forward_mode.is_decode():
        # Draft decode can leave seq_lens one step behind. Positions are
        # authoritative. Graphs may pad either the token or request dimension.
        n = min(bs, forward_batch.positions.numel())
        if n > 0:
            out_prefix_lens[:n].copy_(forward_batch.positions[:n])
        if n < bs:
            out_prefix_lens[n:].zero_()
        out_extend_seq_lens.fill_(1)
    elif forward_mode.is_target_verify():
        # Evidence: EagleVerifyInputV2Mixin.prepare_for_verify assigns out_cache_loc in
        # [seq_lens, seq_lens + draft_token_num) without bumping seq_lens. Compact ragged
        # verify packs per-lane verify_lens from spec_info.ragged_verify_layout instead
        # of uniform draft_token_num.
        out_prefix_lens.copy_(forward_batch.seq_lens[:bs].to(torch.int64))
        ragged_layout = getattr(spec_info, "ragged_verify_layout", None)
        if ragged_layout is None:
            ragged_layout = getattr(forward_batch, "ragged_verify_layout", None)
        if ragged_layout is not None and ragged_layout.verify_lens is not None:
            live_lens = getattr(ragged_layout, "live_verify_lens", None)
            verify_lens = (
                live_lens if live_lens is not None else ragged_layout.verify_lens
            )
            out_extend_seq_lens.copy_(verify_lens[:bs].to(torch.int64))
        else:
            out_extend_seq_lens.fill_(int(spec_info.draft_token_num))
    elif forward_mode.is_draft_extend_v2():
        # Evidence: eagle_worker_common.prepare_for_draft_extend bumps
        # seq_lens by num_draft_tokens. FlashAttentionBackend.init_forward_metadata reads the
        # draft-extend-v2 query length from spec_info.extend_seq_lens_tensor when available.
        # CUDA-graph replay passes extend_seq_lens but omits extend_prefix_lens, so derive the
        # prefix as seq_lens - extend_seq_lens.
        extend_seq_lens = forward_batch.extend_seq_lens[:bs].to(torch.int64)
        out_extend_seq_lens.copy_(extend_seq_lens)
        out_prefix_lens.copy_(
            forward_batch.seq_lens[:bs].to(torch.int64) - extend_seq_lens
        )
    elif forward_mode.is_extend():
        # Evidence: ForwardBatch.init_new copies batch.prefix_lens and batch.extend_lens into
        # extend_prefix_lens / extend_seq_lens for non-decode, non-idle modes, matching regular
        # extend metadata builders that consume those tensors directly.
        out_prefix_lens.copy_(forward_batch.extend_prefix_lens[:bs].to(torch.int64))
        out_extend_seq_lens.copy_(forward_batch.extend_seq_lens[:bs].to(torch.int64))
    else:
        raise NotImplementedError(
            f"Unsupported forward mode for kv-canary: {forward_mode}"
        )
