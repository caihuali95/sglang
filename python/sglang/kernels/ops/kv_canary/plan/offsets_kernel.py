from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kv_canary.consts import (
    OBS_INCOMPLETE,
    OBS_PADDING,
    OBS_PLANNED,
    REQ_POOL_IDX_PADDING,
)
from sglang.kernels.ops.kv_canary.plan.utils import (
    _compute_window_start,
    _require_dtype,
    _require_len,
    _require_min_len,
    _require_same_device,
)
from sglang.kernels.ops.kv_canary.verify import _assert_contiguous
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows

# Upper bound on bs for _plan_offsets_kernel's block-level cumsum. Reqs larger than this exceed Triton's
# single-program tl.cumsum reach. Increase if real workloads ever push past it; the cap is intentionally
# generous so the wrapper never silently truncates.
_PLAN_BS_BLOCK_SIZE: int = 4096


def launch_plan_offsets_kernel(
    *,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    table_shape: tuple[int, int],
    out_verify_offsets_scratch: torch.Tensor,
    out_write_offsets: torch.Tensor,
    out_write_seed_slot_indices: torch.Tensor,
    out_verify_num_valid: torch.Tensor,
    out_verify_enable: torch.Tensor,
    out_write_num_valid_reqs: torch.Tensor,
    swa_window_size: int,
    verify_capacity: int,
    observations: Optional[torch.Tensor] = None,
    num_tokens: int = 2**31 - 1,
    require_exact_writes: bool = False,
    index_by_request: bool = False,
    rows: PhysicalRows | None = None,
    row_layout: torch.Tensor | None = None,
    first: int = 1,
    limit: int = 1,
    stores: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    bs = int(req_pool_indices.shape[0])
    write_offsets_len = int(out_write_offsets.shape[0])
    write_req_capacity = int(out_write_seed_slot_indices.shape[0])

    _validate_offsets_kernel_inputs(
        req_pool_indices=req_pool_indices,
        prefix_lens=prefix_lens,
        extend_seq_lens=extend_seq_lens,
        out_verify_offsets_scratch=out_verify_offsets_scratch,
        out_write_offsets=out_write_offsets,
        out_write_seed_slot_indices=out_write_seed_slot_indices,
        out_verify_num_valid=out_verify_num_valid,
        out_verify_enable=out_verify_enable,
        out_write_num_valid_reqs=out_write_num_valid_reqs,
        bs=bs,
        write_offsets_len=write_offsets_len,
        write_req_capacity=write_req_capacity,
        verify_capacity=verify_capacity,
    )

    if observations is not None:
        if (
            observations.shape != (write_req_capacity, 2)
            or observations.dtype != torch.int64
            or not observations.is_contiguous()
            or observations.device != req_pool_indices.device
        ):
            raise ValueError(
                "kv-canary: expected contiguous int64 observations [lanes, 2] on the plan device"
            )
    if index_by_request and (
        rows is None
        or rows.indptr is not None
        or rows.origin is not None
        or rows.page_size != 1
        or rows.ids.shape != table_shape
    ):
        raise ValueError("Request-indexed reads require the original slot table")
    if (rows is None) != (row_layout is None):
        raise ValueError("Expected both attention rows and a forward layout")
    if rows is not None and (
        row_layout.shape != (bs, 5)
        or row_layout.dtype != torch.int64
        or row_layout.device != req_pool_indices.device
        or not row_layout.is_contiguous()
        or rows.ids.device != req_pool_indices.device
        or not 0 < first <= limit
        or (swa_window_size and rows.suffix_tokens)
    ):
        raise ValueError("Invalid canary row layout")
    ids = rows.flat() if rows is not None else None
    origin = rows.origin if rows else None
    # One token per lane fits the existing scan. Keep the independent
    # tiled copy for packed prefill or padded layouts with more destinations.
    if stores is not None:
        if num_tokens == bs:
            _check_stores(*stores, num_tokens)
        else:
            snapshot_stores(*stores, first, limit, num_tokens)
            stores = None
    _plan_offsets_kernel[(1,)](
        req_pool_indices,
        prefix_lens,
        extend_seq_lens,
        out_verify_offsets_scratch,
        out_write_offsets,
        out_write_seed_slot_indices,
        out_verify_num_valid,
        out_verify_enable,
        out_write_num_valid_reqs,
        observations,
        row_layout,
        ids,
        stores[0] if stores else None,
        stores[1] if stores else None,
        rows.indptr if rows else None,
        origin if isinstance(origin, torch.Tensor) else None,
        rows.lanes if rows else 0,
        ids.numel() if rows else 0,
        rows.ids.stride(0) if rows else 0,
        rows.ids.size(-1) if rows else 0,
        first,
        limit,
        rows.page_size if rows else 1,
        origin if isinstance(origin, str) else None,
        rows.sink_tokens + rows.suffix_tokens if rows and rows.suffix_tokens else None,
        int(table_shape[0]),
        int(table_shape[1]),
        num_tokens,
        bs,
        BS_BLOCK=triton.next_power_of_2(max(1, bs)),
        REQUIRE_EXACT_WRITES=require_exact_writes,
        INDEX_BY_REQUEST=index_by_request,
        SWA_WINDOW=int(swa_window_size),
        VERIFY_CAPACITY=verify_capacity,
        REQ_POOL_IDX_PADDING=REQ_POOL_IDX_PADDING,
        OBS_PADDING=OBS_PADDING,
        OBS_PLANNED=OBS_PLANNED,
        OBS_INCOMPLETE=OBS_INCOMPLETE,
    )


def _validate_offsets_kernel_inputs(
    *,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    out_verify_offsets_scratch: torch.Tensor,
    out_write_offsets: torch.Tensor,
    out_write_seed_slot_indices: torch.Tensor,
    out_verify_num_valid: torch.Tensor,
    out_verify_enable: torch.Tensor,
    out_write_num_valid_reqs: torch.Tensor,
    bs: int,
    write_offsets_len: int,
    write_req_capacity: int,
    verify_capacity: int,
) -> None:
    _assert_contiguous(req_pool_indices, "req_pool_indices")
    _assert_contiguous(prefix_lens, "prefix_lens")
    _assert_contiguous(extend_seq_lens, "extend_seq_lens")
    _assert_contiguous(out_verify_offsets_scratch, "out_verify_offsets_scratch")
    _assert_contiguous(out_write_offsets, "out_write_offsets")
    _assert_contiguous(out_write_seed_slot_indices, "out_write_seed_slot_indices")
    _assert_contiguous(out_verify_num_valid, "out_verify_num_valid")
    _assert_contiguous(out_verify_enable, "out_verify_enable")
    _assert_contiguous(out_write_num_valid_reqs, "out_write_num_valid_reqs")

    _require_dtype(req_pool_indices, "req_pool_indices", torch.int64)
    _require_dtype(prefix_lens, "prefix_lens", torch.int64)
    _require_dtype(extend_seq_lens, "extend_seq_lens", torch.int64)
    _require_dtype(
        out_verify_offsets_scratch, "out_verify_offsets_scratch", torch.int64
    )
    _require_dtype(out_write_offsets, "out_write_offsets", torch.int64)
    _require_dtype(
        out_write_seed_slot_indices, "out_write_seed_slot_indices", torch.int64
    )
    _require_dtype(out_verify_num_valid, "out_verify_num_valid", torch.int32)
    _require_dtype(out_verify_enable, "out_verify_enable", torch.int32)
    _require_dtype(out_write_num_valid_reqs, "out_write_num_valid_reqs", torch.int32)

    if bs < 0 or bs > _PLAN_BS_BLOCK_SIZE:
        raise ValueError(
            f"kv-canary: offsets kernel bs must be in [0, {_PLAN_BS_BLOCK_SIZE}], got {bs}"
        )
    if write_offsets_len <= 0:
        raise ValueError(
            f"kv-canary: write_offsets_len must be positive, got {write_offsets_len}"
        )
    if write_req_capacity < 0:
        raise ValueError(
            f"kv-canary: write_req_capacity must be non-negative, got {write_req_capacity}"
        )
    if verify_capacity < 0:
        raise ValueError(
            f"kv-canary: verify_capacity must be non-negative, got {verify_capacity}"
        )
    _require_len(req_pool_indices, "req_pool_indices", bs)
    _require_len(prefix_lens, "prefix_lens", bs)
    _require_len(extend_seq_lens, "extend_seq_lens", bs)
    _require_min_len(
        out_verify_offsets_scratch,
        "out_verify_offsets_scratch",
        bs + 1,
    )
    _require_len(out_write_offsets, "out_write_offsets", write_offsets_len)
    _require_len(
        out_write_seed_slot_indices,
        "out_write_seed_slot_indices",
        write_req_capacity,
    )
    _require_len(out_verify_num_valid, "out_verify_num_valid", 1)
    _require_len(out_verify_enable, "out_verify_enable", 1)
    _require_len(out_write_num_valid_reqs, "out_write_num_valid_reqs", 1)

    if write_offsets_len != write_req_capacity + 1:
        raise ValueError(
            f"kv-canary: write_offsets_len must equal write_req_capacity + 1, got "
            f"{write_offsets_len} and {write_req_capacity}"
        )
    if bs > write_req_capacity:
        raise ValueError(
            f"kv-canary: bs={bs} exceeds write_req_capacity={write_req_capacity}"
        )
    _require_same_device(
        out_verify_offsets_scratch,
        "out_verify_offsets_scratch",
        (
            (req_pool_indices, "req_pool_indices"),
            (prefix_lens, "prefix_lens"),
            (extend_seq_lens, "extend_seq_lens"),
            (out_write_offsets, "out_write_offsets"),
            (out_write_seed_slot_indices, "out_write_seed_slot_indices"),
            (out_verify_num_valid, "out_verify_num_valid"),
            (out_verify_enable, "out_verify_enable"),
            (out_write_num_valid_reqs, "out_write_num_valid_reqs"),
        ),
    )


@triton.jit(do_not_specialize=["clipped_length"])
def _plan_offsets_kernel(
    # Input pointers.
    req_pool_indices_ptr,
    prefix_lens_ptr,
    extend_seq_lens_ptr,
    # Output pointers.
    out_verify_offsets_ptr,
    out_write_offsets_ptr,
    out_write_seed_slot_indices_ptr,
    out_verify_num_valid_ptr,
    out_verify_enable_ptr,
    out_write_num_valid_reqs_ptr,
    observations,
    row_layout,
    ids,
    stores,
    write_rows,
    indptr,
    origins,
    lanes,
    storage_size,
    stride,
    columns,
    first,
    limit,
    PAGE: tl.constexpr,
    PACKED_END: tl.constexpr,
    clipped_length,
    num_reqs,
    row_width,
    num_tokens,
    # Runtime sizes.
    bs,
    # Compile-time constants.
    BS_BLOCK: tl.constexpr,
    REQUIRE_EXACT_WRITES: tl.constexpr,
    INDEX_BY_REQUEST: tl.constexpr,
    SWA_WINDOW: tl.constexpr,
    VERIFY_CAPACITY: tl.constexpr,
    REQ_POOL_IDX_PADDING: tl.constexpr,
    OBS_PADDING: tl.constexpr,
    OBS_PLANNED: tl.constexpr,
    OBS_INCOMPLETE: tl.constexpr,
):
    bs_offs = tl.arange(0, BS_BLOCK)  # [BS_BLOCK]
    bs_mask = bs_offs < bs  # [BS_BLOCK] bool

    if stores is not None:
        _save_rows(stores, write_rows, first, limit, bs_offs, bs_mask)

    # All scan inputs use int64.
    rpi = tl.load(
        req_pool_indices_ptr + bs_offs, mask=bs_mask, other=REQ_POOL_IDX_PADDING
    )  # [BS_BLOCK]
    prefix_lens = tl.load(
        prefix_lens_ptr + bs_offs, mask=bs_mask, other=0
    )  # [BS_BLOCK]
    extend_lens = tl.load(
        extend_seq_lens_ptr + bs_offs, mask=bs_mask, other=0
    )  # [BS_BLOCK]

    is_active = (rpi != REQ_POOL_IDX_PADDING) & bs_mask  # [BS_BLOCK] bool
    # Neither pass may index an invalid request or read past the input.
    # Do the range check before the scans, even on corrupt int64 metadata.
    malformed = is_active & (
        (rpi < 0)
        | (rpi >= num_reqs)
        | (prefix_lens < 0)
        | (prefix_lens > row_width)
        | (extend_lens < 0)
        | (extend_lens > num_tokens)
    )
    prefix_lens = tl.where(malformed, 0, prefix_lens)
    extend_lens = tl.where(malformed, 0, extend_lens)
    has_prefix = is_active & (prefix_lens > 0)  # [BS_BLOCK] bool

    window_starts = _compute_window_start(prefix_lens, SWA_WINDOW)  # [BS_BLOCK]

    # A clipped draft stores the sink immediately followed by the recent suffix.
    # Only its logical positions have a gap. Physical entries are consecutive.
    gap = (
        tl.maximum(0, prefix_lens - clipped_length)
        if clipped_length is not None
        else prefix_lens * 0
    )
    verify_lens = prefix_lens - window_starts - gap
    verify_lens = tl.where(verify_lens > 0, verify_lens, 0)
    verify_lens = tl.where(is_active, verify_lens, 0)
    verify_exclusive, total_verify = _exclusive_offsets_and_total(verify_lens)

    write_lens = tl.where(extend_lens > 0, extend_lens, 0)  # [BS_BLOCK]
    write_lens = tl.where(is_active, write_lens, 0)
    write_exclusive, total_write = _exclusive_offsets_and_total(write_lens)

    invalid = (tl.sum(malformed.to(tl.int32), 0) > 0) | (total_write > num_tokens)
    if REQUIRE_EXACT_WRITES:
        invalid = invalid | (total_write < num_tokens)
    # A malformed lane can shift all later writes. Do not stamp a partial plan.
    total_write = tl.where(invalid, 0, total_write)
    write_exclusive = tl.where(invalid, 0, write_exclusive)
    _plan_verify_offsets(
        verify_exclusive,
        total_verify,
        invalid,
        bs_offs,
        bs_mask,
        out_verify_offsets_ptr,
        out_verify_num_valid_ptr,
        out_verify_enable_ptr,
        bs,
        VERIFY_CAPACITY,
    )
    if observations is not None:
        # Fresh on every replay, even if HEAD or TAIL never runs. A plan
        # overflow disables the cached checks, so it cannot certify a lane.
        state = tl.where(
            invalid | (total_verify > VERIFY_CAPACITY), OBS_INCOMPLETE, OBS_PLANNED
        )
        tl.store(
            observations + 2 * bs_offs,
            tl.where(is_active, state, OBS_PADDING),
            mask=bs_mask,
        )
        tl.store(observations + 2 * bs_offs + 1, 0, mask=bs_mask)
    if ids is not None:
        # Read exactly one cached ID per nonempty request. HEAD and TAIL
        # use the same layout to load the remaining labels on demand.
        row = rpi if INDEX_BY_REQUEST else bs_offs.to(tl.int64)
        present = has_prefix & (row < lanes)
        if indptr is not None:
            base = tl.load(indptr + bs_offs, present, 0).to(tl.int64)
            stop = tl.load(indptr + bs_offs + 1, present, 0).to(tl.int64)
        else:
            base = tl.where(present, row, 0) * stride
            stop = base + columns
        if origins is not None:
            origin = tl.load(origins + bs_offs, present, 0).to(tl.int64)
        elif PACKED_END is not None:
            # The producer can retain more keys than this check needs.
            end = (
                prefix_lens if PACKED_END == "prefix_end" else prefix_lens + extend_lens
            )
            origin = end - (stop - base)
        else:
            origin = window_starts * 0
        valid = present & (base >= 0) & (stop >= base) & (stop <= storage_size)
        valid = valid & (origin >= 0) & (origin <= window_starts)
        offset = tl.where(valid, window_starts - origin, 0)
        base = tl.where(valid, base, 0)
        stop = tl.where(valid, stop, 0)
        # [first entry, exclusive end, first token offset, logical start, skipped tokens]
        lane = row_layout + 5 * bs_offs
        tl.store(lane, base, bs_mask)
        tl.store(lane + 1, stop, bs_mask)
        tl.store(lane + 2, offset, bs_mask)
        tl.store(lane + 3, window_starts, bs_mask)
        tl.store(lane + 4, gap, bs_mask)
        last = offset + verify_lens - 1
        index = base + last // PAGE
        readable = valid & (last >= 0) & (index < stop)
        block = tl.load(ids + tl.where(readable, index, 0), readable, 0).to(tl.int64)
        slot = block * PAGE + last % PAGE
        usable = (
            readable
            & (block >= 0)
            & (block <= (limit - 1) // PAGE)
            & (slot >= first)
            & (slot < limit)
        )
        seeds = tl.where(usable, slot, -2)
    else:
        # Explicit test plans supply their own seeds.
        seeds = tl.load(out_write_seed_slot_indices_ptr + bs_offs, bs_mask, -1)
    use_seed = (
        has_prefix
        if observations is not None or INDEX_BY_REQUEST
        else has_prefix & (write_lens > 0) & ~invalid
    )
    tl.store(
        out_write_seed_slot_indices_ptr + bs_offs,
        tl.where(use_seed, seeds, -1),
        bs_mask,
    )
    tl.store(out_write_offsets_ptr + bs_offs, write_exclusive.to(tl.int64), bs_mask)
    tl.store(out_write_offsets_ptr + bs, total_write.to(tl.int64))
    tl.store(out_write_num_valid_reqs_ptr, tl.full((), bs, tl.int32))


@triton.jit
def _exclusive_offsets_and_total(lens):
    inclusive = tl.cumsum(lens, axis=0)
    return inclusive - lens, tl.sum(lens, axis=0)


@triton.jit
def _plan_verify_offsets(
    verify_exclusive,
    total_verify,
    invalid,
    bs_offs,
    bs_mask,
    out_verify_offsets_ptr,
    out_verify_num_valid_ptr,
    out_verify_enable_ptr,
    bs,
    VERIFY_CAPACITY: tl.constexpr,
):
    tl.store(
        out_verify_offsets_ptr + bs_offs,
        verify_exclusive.to(tl.int64),
        mask=bs_mask,
    )
    tl.store(out_verify_offsets_ptr + bs, total_verify.to(tl.int64))

    # The minimum across bands is reported asynchronously. Malformed
    # metadata (-1) takes precedence over overflow (0) and success (1).
    overflow = total_verify > VERIFY_CAPACITY
    enable = tl.where(invalid, -1, tl.where(overflow, 0, 1))
    clamped = tl.where(invalid, 0, tl.minimum(total_verify, VERIFY_CAPACITY))
    tl.store(out_verify_num_valid_ptr, clamped.to(tl.int32))
    tl.store(out_verify_enable_ptr, enable.to(tl.int32))


@triton.jit
def _snapshot_stores(src, dst, first, limit, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    _save_rows(src, dst, first, limit, i, i < n)


@triton.jit
def _save_rows(src, dst, first, limit, i, live):
    slot = tl.load(src + i, live, 0).to(tl.int64)
    tl.store(dst + i, tl.where((slot >= first) & (slot < limit), slot, -2), live)


def _check_stores(src, dst, n):
    if src.device != dst.device or any(
        x.ndim != 1
        or x.numel() < n
        or not x.is_contiguous()
        or x.dtype not in (torch.int32, torch.int64)
        for x in (src, dst)
    ):
        raise ValueError("Invalid physical write slice")


def snapshot_stores(src, dst, first, limit, n):
    """Keep actual write destinations stable through TAIL, excluding reserved slots."""
    _check_stores(src, dst, n)
    if n:
        _snapshot_stores[(triton.cdiv(n, 256),)](src, dst, first, limit, n, BLOCK=256)


@triton.jit
def _gather_fixed_candidate_hashes_kernel(
    labels_i64_ptr,
    write_rows_ptr,
    obs_ptr,
    out_ptr,
    lanes,
    width,
    num_slots,
    page_size,
    page_stride_i64,
    token_stride_i64,
    obs_row_stride,
    PAGED: tl.constexpr,
    PREV_HASH_FIELD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    out_cols = width + 2
    total = lanes * out_cols
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    lane = idx // out_cols
    col = idx - lane * out_cols

    is_first = col == 0
    is_last = col == (width + 1)
    is_mid = (~is_first) & (~is_last)

    obs_base = lane * obs_row_stride
    obs_first = tl.load(obs_ptr + obs_base, mask=mask & is_first, other=0)
    obs_last = tl.load(obs_ptr + obs_base + 1, mask=mask & is_last, other=0)

    mid_j = tl.where(is_mid, col - 1, 0)
    row_id = tl.load(
        write_rows_ptr + lane * width + mid_j, mask=mask & is_mid, other=0
    ).to(tl.int64)
    clamped = tl.minimum(tl.maximum(row_id, 0), num_slots - 1)
    if PAGED:
        page = clamped // page_size
        off = clamped - page * page_size
        label_off = page * page_stride_i64 + off * token_stride_i64 + PREV_HASH_FIELD
    else:
        label_off = clamped * token_stride_i64 + PREV_HASH_FIELD
    mid_hash = tl.load(labels_i64_ptr + label_off, mask=mask & is_mid, other=0)

    val = tl.where(is_first, obs_first, tl.where(is_last, obs_last, mid_hash))
    tl.store(out_ptr + idx, val, mask=mask)


@triton.jit
def _gather_ragged_candidate_hashes_kernel(
    labels_i64_ptr,
    write_rows_ptr,
    out_ptr,
    n,
    num_slots,
    page_size,
    page_stride_i64,
    token_stride_i64,
    PAGED: tl.constexpr,
    PREV_HASH_FIELD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    row_id = tl.load(write_rows_ptr + idx, mask=mask, other=0).to(tl.int64)
    clamped = tl.minimum(tl.maximum(row_id, 0), num_slots - 1)
    if PAGED:
        page = clamped // page_size
        off = clamped - page * page_size
        label_off = page * page_stride_i64 + off * token_stride_i64 + PREV_HASH_FIELD
    else:
        label_off = clamped * token_stride_i64 + PREV_HASH_FIELD
    val = tl.load(labels_i64_ptr + label_off, mask=mask, other=0)
    tl.store(out_ptr + idx, val, mask=mask)


def gather_fixed_candidate_hashes(
    *,
    labels: torch.Tensor,
    write_rows: torch.Tensor,
    observations: torch.Tensor,
    out: torch.Tensor,
    lanes: int,
    width: int,
) -> None:
    """Gather one band's ``[lanes, width + 2]`` speculative candidate table in one launch.

    Column 0 is ``observations[lane, 0]``, columns ``1..width`` are the stored
    ``prev_hash`` fields at ``write_rows[lane * width + j]``, and column
    ``width + 1`` is ``observations[lane, 1]``. Supports flat and gapped/strided
    page layouts with zero intermediate allocations.
    """
    from sglang.kernels.ops.kv_canary.consts import CANARY_FIELD_PREV_HASH
    from sglang.kernels.ops.kv_canary.label_rows import (
        as_label_rows,
        needs_page_addressing,
    )

    if lanes <= 0 or width <= 0:
        return
    label_rows = as_label_rows(labels)
    rows_i64 = label_rows.view(torch.int64)
    num_pages, page_size = int(rows_i64.shape[0]), int(rows_i64.shape[1])
    num_slots = num_pages * page_size
    if not out.is_contiguous() or tuple(out.shape) != (lanes, width + 2):
        raise ValueError(
            f"kv-canary: out must be contiguous ({lanes}, {width + 2}), got {tuple(out.shape)}"
        )
    if not labels.is_cuda:
        out[:, 0] = observations[:lanes, 0]
        out[:, -1] = observations[:lanes, 1]
        ids = write_rows[: lanes * width].clamp(0, num_slots - 1)
        if not needs_page_addressing(label_rows):
            hashes = (
                rows_i64[:, :, CANARY_FIELD_PREV_HASH].reshape(-1).index_select(0, ids)
            )
        else:
            hashes = rows_i64[ids // page_size, ids % page_size, CANARY_FIELD_PREV_HASH]
        out[:, 1:-1].copy_(hashes.view(lanes, width))
        return

    obs_2d = observations[:lanes]
    if obs_2d.stride(1) != 1:
        obs_2d = obs_2d.contiguous()
    wrows = write_rows[: lanes * width]
    if not wrows.is_contiguous():
        wrows = wrows.contiguous()
    paged = needs_page_addressing(label_rows)
    flat_slot_stride_i64 = (
        int(rows_i64.stride(0)) if page_size == 1 else int(rows_i64.stride(1))
    )
    total = lanes * (width + 2)
    _gather_fixed_candidate_hashes_kernel[(triton.cdiv(total, 128),)](
        rows_i64,
        wrows,
        obs_2d,
        out,
        lanes,
        width,
        num_slots,
        page_size,
        int(rows_i64.stride(0)),
        int(rows_i64.stride(1)) if paged else flat_slot_stride_i64,
        int(obs_2d.stride(0)),
        PAGED=paged,
        PREV_HASH_FIELD=CANARY_FIELD_PREV_HASH,
        BLOCK=128,
    )


def gather_ragged_candidate_hashes(
    *,
    labels: torch.Tensor,
    write_rows: torch.Tensor,
    out: torch.Tensor,
    num_tokens: int,
) -> None:
    """Gather ``num_tokens`` packed ``prev_hash`` entries for ragged verify in one launch."""
    from sglang.kernels.ops.kv_canary.consts import CANARY_FIELD_PREV_HASH
    from sglang.kernels.ops.kv_canary.label_rows import (
        as_label_rows,
        needs_page_addressing,
    )

    if num_tokens <= 0:
        return
    label_rows = as_label_rows(labels)
    rows_i64 = label_rows.view(torch.int64)
    num_pages, page_size = int(rows_i64.shape[0]), int(rows_i64.shape[1])
    num_slots = num_pages * page_size
    if not out.is_contiguous() or int(out.numel()) != num_tokens:
        raise ValueError(
            f"kv-canary: out must be contiguous with {num_tokens} entries, got {tuple(out.shape)}"
        )
    if not labels.is_cuda:
        ids = write_rows[:num_tokens].clamp(0, num_slots - 1)
        if not needs_page_addressing(label_rows):
            hashes = (
                rows_i64[:, :, CANARY_FIELD_PREV_HASH].reshape(-1).index_select(0, ids)
            )
        else:
            hashes = rows_i64[ids // page_size, ids % page_size, CANARY_FIELD_PREV_HASH]
        out.copy_(hashes)
        return

    wrows = write_rows[:num_tokens]
    if not wrows.is_contiguous():
        wrows = wrows.contiguous()
    paged = needs_page_addressing(label_rows)
    flat_slot_stride_i64 = (
        int(rows_i64.stride(0)) if page_size == 1 else int(rows_i64.stride(1))
    )
    _gather_ragged_candidate_hashes_kernel[(triton.cdiv(num_tokens, 128),)](
        rows_i64,
        wrows,
        out,
        num_tokens,
        num_slots,
        page_size,
        int(rows_i64.stride(0)),
        int(rows_i64.stride(1)) if paged else flat_slot_stride_i64,
        PAGED=paged,
        PREV_HASH_FIELD=CANARY_FIELD_PREV_HASH,
        BLOCK=128,
    )
