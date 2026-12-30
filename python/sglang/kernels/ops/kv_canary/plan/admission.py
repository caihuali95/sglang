"""Prepare physical rows for read-only PD canary admission."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kv_canary.consts import TOKEN_TO_KV_SLOT_PADDING, UNBOUND_ROW


@triton.jit(
    do_not_specialize=["start", "width", "stride", "first", "limit"],
    # Odd-length batches and sliced inputs must reuse the warmed variant.
    do_not_specialize_on_alignment=["ids", "positions", "terminal"],
)
def _prepare_admission_rows(
    ids,
    slots,
    positions,
    previous,
    terminal,
    unbound,
    counts,
    num_valid,
    start,
    width,
    stride,
    first,
    limit,
    INVALID: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Each tile belongs to one request. A suffix includes its adjacent
    # predecessor as an extra input column, never as another verified token.
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = col < width
    src = row * stride + (stride - width) + col
    dst = row * width + col
    slot = tl.load(ids + src, live, 0).to(tl.int64)
    valid = (slot >= first) & (slot < limit)
    has_prev = (col > 0) | (stride > width)
    prev = tl.load(ids + src - 1, live & has_prev, 0).to(tl.int64)
    prev = tl.where((prev >= first) & (prev < limit), prev, INVALID)
    # A full cache hit checks the terminal row without a predecessor.
    anchor = tl.where(start == 0, -1, PAD)
    tl.store(slots + dst, tl.where(valid, slot, INVALID), live)
    tl.store(positions + dst, start + col, live)
    tl.store(previous + dst, tl.where(has_prev, prev, anchor), live)
    tl.store(unbound + dst, ~valid, live)
    if tl.program_id(0) == 0:
        last = tl.load(ids + row * stride + stride - 1).to(tl.int64)
        tl.store(terminal + row, tl.where((last >= first) & (last < limit), last, PAD))
    bad = tl.sum((live & ~valid).to(tl.int32), axis=0)
    if bad != 0:
        tl.atomic_add(counts, bad, sem="relaxed")
    if (row == 0) & (tl.program_id(0) == 0):
        tl.store(num_valid, tl.num_programs(1) * width)


def prepare_admission_rows(
    ids: torch.Tensor,
    *,
    start: int,
    width: int,
    first: int,
    limit: int,
    counts: torch.Tensor,
    num_valid: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Stage uniform full-band spans from translated, contiguous CUDA IDs.

    Each row contains the verified slice, optionally preceded by one retained
    boundary slot. The caller zeros counts before launch. A bad terminal maps
    to padding for safe lookup and stays unbound in the row evidence.
    """
    if (
        not ids.is_cuda
        or ids.ndim != 2
        or not ids.is_contiguous()
        or ids.dtype not in (torch.int32, torch.int64)
        or not 0 < ids.shape[0] <= 65535
        or width <= 0
        or start < 0
        or ids.shape[1] not in (width, width + int(start > 0))
        or max(ids.numel(), start + width) > 2**31 - 1
        or any(
            x.device != ids.device or x.dtype != torch.int32 or not x.numel()
            for x in (counts, num_valid)
        )
    ):
        raise ValueError("Invalid uniform admission rows or counters")
    rows, stride = ids.shape
    n = rows * width
    buf = torch.empty(3 * n + rows, dtype=torch.int64, device=ids.device)
    slots, positions, previous, terminal = buf.split((n, n, n, rows))
    unbound = torch.empty(n, dtype=torch.bool, device=ids.device)
    _prepare_admission_rows[(triton.cdiv(width, 256), rows)](
        ids,
        slots,
        positions,
        previous,
        terminal,
        unbound,
        counts,
        num_valid,
        start,
        width,
        stride,
        first,
        limit,
        UNBOUND_ROW,
        TOKEN_TO_KV_SLOT_PADDING,
        BLOCK=256,
    )
    return slots, positions, previous, terminal, unbound
