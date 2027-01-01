"""Bit-exact PyTorch/NumPy reference for recurrent-state XXH64 canary kernels."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from sglang.kernels.ops.kv_canary import consts
from sglang.kernels.ops.kv_canary.label_rows import as_label_rows

STATE_DIGEST_BLOCK_SIZE = 128
STATE_DIGEST_ILP_LANES = STATE_DIGEST_BLOCK_SIZE * 4
STATE_DIGEST_CHUNK_BYTES = 65536

_PRIME64_1 = 0x9E3779B185EBCA87
_PRIME64_2 = 0xC2B2AE3D27D4EB4F
_PRIME64_3 = 0x165667B19E3779F9
_PRIME64_4 = 0x85EBCA77C2B2AE63
_PRIME64_5 = 0x27D4EB2F165667C5

_NP_P1 = np.uint64(_PRIME64_1)
_NP_P2 = np.uint64(_PRIME64_2)
_NP_P3 = np.uint64(_PRIME64_3)
_NP_P4 = np.uint64(_PRIME64_4)
_NP_31 = np.uint64(31)
_NP_33 = np.uint64(33)
_NP_29 = np.uint64(29)
_NP_32 = np.uint64(32)


def xxh64_rotl(x: int, r: int) -> int:
    x &= consts.U64_MASK
    return ((x << r) | (x >> (64 - r))) & consts.U64_MASK


def xxh64_round(acc: int, inp: int) -> int:
    acc = (acc + ((inp & consts.U64_MASK) * _PRIME64_2)) & consts.U64_MASK
    acc = xxh64_rotl(acc, 31)
    return (acc * _PRIME64_1) & consts.U64_MASK


def xxh64_merge_round(acc: int, val: int) -> int:
    val = xxh64_round(0, val)
    acc ^= val
    return ((acc * _PRIME64_1) + _PRIME64_4) & consts.U64_MASK


def xxh64_avalanche(h: int) -> int:
    h &= consts.U64_MASK
    h = ((h ^ (h >> 33)) * _PRIME64_2) & consts.U64_MASK
    h = ((h ^ (h >> 29)) * _PRIME64_3) & consts.U64_MASK
    return (h ^ (h >> 32)) & consts.U64_MASK


def xxh64_bytes(data: bytes, seed: int = 0) -> int:
    """Canonical XXH64 over arbitrary host bytes (for metadata & domain hashes)."""
    length = len(data)
    offset = 0
    if length >= 32:
        v1 = (seed + _PRIME64_1 + _PRIME64_2) & consts.U64_MASK
        v2 = (seed + _PRIME64_2) & consts.U64_MASK
        v3 = seed & consts.U64_MASK
        v4 = (seed - _PRIME64_1) & consts.U64_MASK
        limit = length - 32
        while offset <= limit:
            v1 = xxh64_round(v1, int.from_bytes(data[offset : offset + 8], "little"))
            v2 = xxh64_round(
                v2, int.from_bytes(data[offset + 8 : offset + 16], "little")
            )
            v3 = xxh64_round(
                v3, int.from_bytes(data[offset + 16 : offset + 24], "little")
            )
            v4 = xxh64_round(
                v4, int.from_bytes(data[offset + 24 : offset + 32], "little")
            )
            offset += 32
        h = (
            xxh64_rotl(v1, 1)
            + xxh64_rotl(v2, 7)
            + xxh64_rotl(v3, 12)
            + xxh64_rotl(v4, 18)
        ) & consts.U64_MASK
        h = xxh64_merge_round(h, v1)
        h = xxh64_merge_round(h, v2)
        h = xxh64_merge_round(h, v3)
        h = xxh64_merge_round(h, v4)
    else:
        h = (seed + _PRIME64_5) & consts.U64_MASK

    h = (h + length) & consts.U64_MASK
    while offset + 8 <= length:
        k1 = xxh64_round(0, int.from_bytes(data[offset : offset + 8], "little"))
        h ^= k1
        h = ((xxh64_rotl(h, 27) * _PRIME64_1) + _PRIME64_4) & consts.U64_MASK
        offset += 8
    while offset + 4 <= length:
        k1 = (
            int.from_bytes(data[offset : offset + 4], "little") * _PRIME64_1
        ) & consts.U64_MASK
        h ^= k1
        h = ((xxh64_rotl(h, 23) * _PRIME64_2) + _PRIME64_3) & consts.U64_MASK
        offset += 4
    while offset < length:
        h ^= (data[offset] * _PRIME64_5) & consts.U64_MASK
        h = (xxh64_rotl(h, 11) * _PRIME64_1) & consts.U64_MASK
        offset += 1
    return xxh64_avalanche(h)


def compute_state_prefix_tag_u64(
    chain_hash: int, seq_len: int, domain_hash: int, role_hash: int
) -> int:
    h = xxh64_avalanche((chain_hash & consts.U64_MASK) ^ _PRIME64_1)
    h = xxh64_merge_round(h, seq_len & consts.U64_MASK)
    h = xxh64_merge_round(h, domain_hash & consts.U64_MASK)
    h = xxh64_merge_round(h, role_hash & consts.U64_MASK)
    h = xxh64_avalanche(h)
    return 1 if h in (0, consts.U64_MASK) else h


def _entry_digest_u64(raw_bytes: bytes, meta_hash: int, domain_seed: int) -> int:
    length = len(raw_bytes)
    entry_seed = xxh64_avalanche(
        (domain_seed ^ (meta_hash & consts.U64_MASK) ^ length) & consts.U64_MASK
    )
    n_words = length >> 3
    with np.errstate(over="ignore"):
        lanes = (
            np.uint64(entry_seed)
            + np.arange(STATE_DIGEST_ILP_LANES, dtype=np.uint64) * _NP_P1
        )
        if n_words > 0:
            words = np.frombuffer(raw_bytes, dtype="<u8", count=n_words)
            full_rows = n_words // STATE_DIGEST_ILP_LANES
            if full_rows > 0:
                grid = words[: full_rows * STATE_DIGEST_ILP_LANES].reshape(
                    full_rows, STATE_DIGEST_ILP_LANES
                )
                for row in grid:
                    lanes = lanes + row * _NP_P2
                    lanes = (lanes << _NP_31) | (lanes >> _NP_33)
                    lanes = lanes * _NP_P1
            rem = n_words - full_rows * STATE_DIGEST_ILP_LANES
            if rem > 0:
                tail_words = words[full_rows * STATE_DIGEST_ILP_LANES :]
                sub = lanes[:rem] + tail_words * _NP_P2
                sub = (sub << _NP_31) | (sub >> _NP_33)
                lanes[:rem] = sub * _NP_P1
        # Avalanche all 512 lanes and merge 4-way per thread (paired 128-bit
        # loads: [0, :, 0], [0, :, 1], [1, :, 0], [1, :, 1]) into 128 lanes.
        lanes = (lanes ^ (lanes >> _NP_33)) * _NP_P2
        lanes = (lanes ^ (lanes >> _NP_29)) * _NP_P3
        lanes = lanes ^ (lanes >> _NP_32)
        g = lanes.reshape(2, STATE_DIGEST_BLOCK_SIZE, 2)
        merged = g[0, :, 0].copy()
        for piece in (g[0, :, 1], g[1, :, 0], g[1, :, 1]):
            v = piece * _NP_P2
            v = ((v << _NP_31) | (v >> _NP_33)) * _NP_P1
            merged = (merged ^ v) * _NP_P1 + _NP_P4
        merged = (merged ^ (merged >> _NP_33)) * _NP_P2
        merged = (merged ^ (merged >> _NP_29)) * _NP_P3
        merged = merged ^ (merged >> _NP_32)
        # Position-bound per-thread avalanche + 4-warp XOR reduction.
        pos_seeds = np.arange(1, STATE_DIGEST_BLOCK_SIZE + 1, dtype=np.uint64) * _NP_P2
        lane_vals = pos_seeds + merged * _NP_P2
        lane_vals = ((lane_vals << _NP_31) | (lane_vals >> _NP_33)) * _NP_P1
        lane_vals = (lane_vals ^ (lane_vals >> _NP_33)) * _NP_P2
        lane_vals = (lane_vals ^ (lane_vals >> _NP_29)) * _NP_P3
        lane_vals = lane_vals ^ (lane_vals >> _NP_32)
        warp_vals = np.bitwise_xor.reduce(
            lane_vals.reshape(STATE_DIGEST_BLOCK_SIZE // 32, 32), axis=1
        )

    entry_acc = (
        entry_seed + ((length * _PRIME64_5) & consts.U64_MASK)
    ) & consts.U64_MASK
    for w_val in warp_vals.tolist():
        entry_acc = (((entry_acc ^ w_val) * _PRIME64_1) + _PRIME64_4) & consts.U64_MASK

    tail_offset = n_words << 3
    for byte_val in raw_bytes[tail_offset:]:
        entry_acc ^= (byte_val * _PRIME64_5) & consts.U64_MASK
        entry_acc = (xxh64_rotl(entry_acc, 11) * _PRIME64_1) & consts.U64_MASK
    return xxh64_avalanche(entry_acc)


def chunk_meta_hash(meta_hash: int, chunk_idx: int) -> int:
    return consts.to_signed_int64(
        xxh64_merge_round(meta_hash & consts.U64_MASK, chunk_idx & consts.U64_MASK)
    )


def _tensor_slot_bytes(tensor: torch.Tensor, slot_idx: int) -> bytes:
    row = tensor[slot_idx].detach().contiguous().view(torch.uint8).cpu()
    return row.numpy().tobytes()


def compute_slot_state_digest_ref(
    *,
    entry_tensors: Sequence[torch.Tensor],
    entry_meta_hashes: Sequence[int],
    slot_idx: int,
    expected_prefix_tag: int,
    shard_layout_hash: int,
) -> int:
    expected_u64 = expected_prefix_tag & consts.U64_MASK
    shard_u64 = shard_layout_hash & consts.U64_MASK
    domain_seed = xxh64_avalanche(
        expected_u64 ^ ((shard_u64 * _PRIME64_2) & consts.U64_MASK) ^ _PRIME64_3
    )
    chunks: list[tuple[bytes, int]] = []
    for tensor, meta_hash in zip(entry_tensors, entry_meta_hashes, strict=True):
        raw = _tensor_slot_bytes(tensor, slot_idx)
        if len(raw) <= STATE_DIGEST_CHUNK_BYTES:
            chunks.append((raw, meta_hash))
        else:
            for c_idx, off in enumerate(range(0, len(raw), STATE_DIGEST_CHUNK_BYTES)):
                chunks.append(
                    (
                        raw[off : off + STATE_DIGEST_CHUNK_BYTES],
                        chunk_meta_hash(meta_hash, c_idx),
                    )
                )
    slot_acc = (
        domain_seed + ((len(chunks) * _PRIME64_5) & consts.U64_MASK)
    ) & consts.U64_MASK
    for chunk_raw, c_meta in chunks:
        entry_acc = _entry_digest_u64(chunk_raw, c_meta, domain_seed)
        slot_acc = xxh64_merge_round(slot_acc, entry_acc)
    return xxh64_avalanche(slot_acc ^ expected_u64 ^ shard_u64)


def launch_state_canary_seal_torch_reference(
    *,
    records: torch.Tensor,
    slots: torch.Tensor,
    expected_prefix_tags: torch.Tensor,
    entry_tensors: Sequence[torch.Tensor],
    entry_meta_hashes: Sequence[int],
    shard_layout_hash: int,
    violation_ring: torch.Tensor | None = None,
    violation_write_index: torch.Tensor | None = None,
    sealed_counter: torch.Tensor | None = None,
    kernel_kind: int = 0,
) -> None:
    num_record_slots = int(records.shape[0])
    slots_list = slots.detach().cpu().tolist()
    tags_list = expected_prefix_tags.detach().cpu().tolist()
    sealed = 0
    for slot, expected_tag in zip(slots_list, tags_list, strict=True):
        if expected_tag == 0:
            continue
        if expected_tag == consts.STATE_TAG_MISSING_EVIDENCE:
            if 0 < slot < num_record_slots:
                records[slot, consts.STATE_CANARY_FIELD_PREFIX_TAG] = 0
                records[slot, consts.STATE_CANARY_FIELD_DIGEST] = 0
            if violation_ring is not None and violation_write_index is not None:
                ring_cap = int(violation_ring.shape[0])
                seq = int(violation_write_index.item())
                violation_write_index.add_(1)
                if seq < ring_cap:
                    violation_ring[seq, consts.VIOLATION_FIELD_KERNEL_KIND] = int(
                        kernel_kind
                    )
                    violation_ring[seq, consts.VIOLATION_FIELD_SLOT_IDX] = int(slot)
                    violation_ring[seq, consts.VIOLATION_FIELD_POSITION] = -1
                    violation_ring[seq, consts.VIOLATION_FIELD_STORED_TOKEN] = 0
                    violation_ring[seq, consts.VIOLATION_FIELD_EXPECTED_TOKEN] = (
                        consts.STATE_TAG_MISSING_EVIDENCE
                    )
                    violation_ring[seq, consts.VIOLATION_FIELD_STORED_CHAIN_HASH] = 0
                    violation_ring[seq, consts.VIOLATION_FIELD_EXPECTED_AUX] = 0
                    violation_ring[seq, consts.VIOLATION_FIELD_FAIL_REASON_BITS] = int(
                        consts.FailReason.STATE_MISSING
                    )
            continue
        if slot <= 0 or slot >= num_record_slots:
            if violation_ring is not None and violation_write_index is not None:
                ring_cap = int(violation_ring.shape[0])
                seq = int(violation_write_index.item())
                violation_write_index.add_(1)
                if seq < ring_cap:
                    violation_ring[seq, consts.VIOLATION_FIELD_KERNEL_KIND] = int(
                        kernel_kind
                    )
                    violation_ring[seq, consts.VIOLATION_FIELD_SLOT_IDX] = int(slot)
                    violation_ring[seq, consts.VIOLATION_FIELD_POSITION] = -1
                    violation_ring[seq, consts.VIOLATION_FIELD_STORED_TOKEN] = 0
                    violation_ring[seq, consts.VIOLATION_FIELD_EXPECTED_TOKEN] = int(
                        expected_tag
                    )
                    violation_ring[seq, consts.VIOLATION_FIELD_STORED_CHAIN_HASH] = 0
                    violation_ring[seq, consts.VIOLATION_FIELD_EXPECTED_AUX] = 0
                    violation_ring[seq, consts.VIOLATION_FIELD_FAIL_REASON_BITS] = int(
                        consts.FailReason.STATE_INVALID_SLOT
                    )
            continue
        digest_u64 = compute_slot_state_digest_ref(
            entry_tensors=entry_tensors,
            entry_meta_hashes=entry_meta_hashes,
            slot_idx=slot,
            expected_prefix_tag=expected_tag,
            shard_layout_hash=shard_layout_hash,
        )
        records[slot, consts.STATE_CANARY_FIELD_PREFIX_TAG] = int(expected_tag)
        records[slot, consts.STATE_CANARY_FIELD_DIGEST] = consts.to_signed_int64(
            digest_u64
        )
        sealed += 1
    if sealed_counter is not None and sealed > 0:
        sealed_counter.add_(sealed)


def launch_state_canary_verify_torch_reference(
    *,
    records: torch.Tensor,
    slots: torch.Tensor,
    expected_prefix_tags: torch.Tensor,
    entry_tensors: Sequence[torch.Tensor],
    entry_meta_hashes: Sequence[int],
    shard_layout_hash: int,
    out_fail_bits: torch.Tensor | None = None,
    out_stored_tags: torch.Tensor | None = None,
    out_stored_digests: torch.Tensor | None = None,
    out_actual_digests: torch.Tensor | None = None,
    violation_ring: torch.Tensor | None = None,
    violation_write_index: torch.Tensor | None = None,
    verified_counter: torch.Tensor | None = None,
    kernel_run_counter: torch.Tensor | None = None,
    async_outcomes_row: torch.Tensor | None = None,
    kernel_kind: int = 0,
) -> None:
    if kernel_run_counter is not None:
        kernel_run_counter.add_(1)
    num_record_slots = int(records.shape[0])
    slots_list = slots.detach().cpu().tolist()
    tags_list = expected_prefix_tags.detach().cpu().tolist()
    records_cpu = records.detach().cpu()

    def _write_outputs(b_idx: int, fail_v: int, st: int, sd: int, ad: int) -> None:
        if out_fail_bits is not None:
            out_fail_bits[b_idx] = fail_v
        if out_stored_tags is not None:
            out_stored_tags[b_idx] = st
        if out_stored_digests is not None:
            out_stored_digests[b_idx] = sd
        if out_actual_digests is not None:
            out_actual_digests[b_idx] = ad

    verified = 0
    ao_verified = 0
    ao_failed = 0
    ao_skipped = 0
    for b, (slot, expected_tag) in enumerate(zip(slots_list, tags_list, strict=True)):
        if expected_tag == 0:
            _write_outputs(b, 0, 0, 0, 0)
            ao_skipped += 1
            continue
        if expected_tag == consts.STATE_TAG_MISSING_EVIDENCE:
            fail_int = int(consts.FailReason.STATE_MISSING)
            _write_outputs(b, fail_int, 0, 0, 0)
            ao_failed += 1
            _record_ref_violation(
                violation_ring=violation_ring,
                violation_write_index=violation_write_index,
                kernel_kind=kernel_kind,
                slot=slot,
                stored_tag=0,
                expected_tag=expected_tag,
                stored_digest=0,
                actual_digest=0,
                fail_int=fail_int,
            )
            continue
        if slot <= 0 or slot >= num_record_slots:
            fail_int = int(consts.FailReason.STATE_INVALID_SLOT)
            _write_outputs(b, fail_int, 0, 0, 0)
            ao_failed += 1
            _record_ref_violation(
                violation_ring=violation_ring,
                violation_write_index=violation_write_index,
                kernel_kind=kernel_kind,
                slot=slot,
                stored_tag=0,
                expected_tag=expected_tag,
                stored_digest=0,
                actual_digest=0,
                fail_int=fail_int,
            )
            continue

        actual_u64 = compute_slot_state_digest_ref(
            entry_tensors=entry_tensors,
            entry_meta_hashes=entry_meta_hashes,
            slot_idx=slot,
            expected_prefix_tag=expected_tag,
            shard_layout_hash=shard_layout_hash,
        )
        actual_signed = consts.to_signed_int64(actual_u64)
        stored_tag = int(records_cpu[slot, consts.STATE_CANARY_FIELD_PREFIX_TAG].item())
        stored_digest = int(records_cpu[slot, consts.STATE_CANARY_FIELD_DIGEST].item())

        fail = consts.FailReason(0)
        if stored_tag == 0:
            fail |= consts.FailReason.STATE_MISSING
        else:
            if stored_tag != int(expected_tag):
                fail |= consts.FailReason.STATE_PREFIX_MISMATCH
            if stored_digest != actual_signed:
                fail |= consts.FailReason.STATE_DIGEST_MISMATCH

        fail_int = int(fail)
        _write_outputs(b, fail_int, stored_tag, stored_digest, actual_signed)
        verified += 1
        if fail_int != 0:
            ao_failed += 1
            _record_ref_violation(
                violation_ring=violation_ring,
                violation_write_index=violation_write_index,
                kernel_kind=kernel_kind,
                slot=slot,
                stored_tag=stored_tag,
                expected_tag=expected_tag,
                stored_digest=stored_digest,
                actual_digest=actual_signed,
                fail_int=fail_int,
            )
        else:
            ao_verified += 1

    if verified_counter is not None and verified > 0:
        verified_counter.add_(verified)
    if async_outcomes_row is not None:
        if ao_verified > 0:
            async_outcomes_row[0].add_(ao_verified)
        if ao_failed > 0:
            async_outcomes_row[1].add_(ao_failed)
        if ao_skipped > 0:
            async_outcomes_row[2].add_(ao_skipped)


def _record_ref_violation(
    *,
    violation_ring: torch.Tensor | None,
    violation_write_index: torch.Tensor | None,
    kernel_kind: int,
    slot: int,
    stored_tag: int,
    expected_tag: int,
    stored_digest: int,
    actual_digest: int,
    fail_int: int,
) -> None:
    if violation_ring is None or violation_write_index is None:
        return
    seq = int(violation_write_index[0].item())
    violation_write_index[0] = seq + 1
    if seq < int(violation_ring.shape[0]):
        row = torch.tensor(
            [
                int(kernel_kind),
                int(slot),
                0,
                int(stored_tag),
                int(expected_tag),
                int(stored_digest),
                int(actual_digest),
                int(fail_int),
            ],
            dtype=torch.int64,
            device=violation_ring.device,
        )
        violation_ring[seq].copy_(row)


def launch_state_canary_derive_tags_from_labels_torch_reference(
    *,
    canary_buf: torch.Tensor,
    kv_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    domain_hashes: torch.Tensor,
    active_mask: torch.Tensor | None,
    role_hash: int,
    out_tags: torch.Tensor,
) -> None:
    rows = as_label_rows(canary_buf).view(torch.int64).detach().cpu()
    num_pages, page_size = int(rows.shape[0]), int(rows.shape[1])
    num_label_slots = num_pages * page_size
    kv_list = kv_slots.detach().cpu().tolist()
    lens_list = seq_lens.detach().cpu().tolist()
    dom_list = domain_hashes.detach().cpu().tolist()
    mask_list = (
        active_mask.detach().cpu().tolist()
        if active_mask is not None
        else [True] * len(kv_list)
    )

    out_vals = []
    for kv_slot, seq_len, dom_hash, active in zip(
        kv_list, lens_list, dom_list, mask_list, strict=True
    ):
        if not active or seq_len <= 0:
            out_vals.append(0)
            continue
        if kv_slot <= 0 or kv_slot >= num_label_slots:
            out_vals.append(consts.STATE_TAG_MISSING_EVIDENCE)
            continue
        row = rows[kv_slot // page_size, kv_slot % page_size]
        token = int(row[consts.CANARY_FIELD_TOKEN].item())
        pos = int(row[consts.CANARY_FIELD_POSITION].item())
        prev_hash = int(row[consts.CANARY_FIELD_PREV_HASH].item())
        chain_hash = consts.splitmix64_mix3(prev_hash, token, pos)
        tag_u64 = compute_state_prefix_tag_u64(chain_hash, seq_len, dom_hash, role_hash)
        out_vals.append(consts.to_signed_int64(tag_u64))

    out_tags.copy_(torch.tensor(out_vals, dtype=torch.int64, device=out_tags.device))
