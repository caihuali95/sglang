"""Recurrent-state XXH64 canary kernel wrappers and descriptor helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.kv_canary import consts
from sglang.kernels.ops.kv_canary._dispatch import use_torch_reference
from sglang.kernels.ops.kv_canary.label_rows import as_label_rows
from sglang.kernels.ops.kv_canary.state_ref import (
    STATE_DIGEST_CHUNK_BYTES,
    chunk_meta_hash,
    compute_state_prefix_tag_u64,
    launch_state_canary_derive_tags_from_labels_torch_reference,
    launch_state_canary_seal_torch_reference,
    launch_state_canary_verify_torch_reference,
    xxh64_bytes,
)
from sglang.kernels.ops.kv_canary.verify import (
    CanaryLaunchTag,
    _assert_contiguous,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


class StateEntryDescriptor(msgspec.Struct, frozen=True, kw_only=True):
    """One active recurrent-state tensor slice addressed by slot index dim 0.

    Enumerated by (role, stream_idx, layer_id/visit) and never deduplicated by
    KV layer ID so looped multi-visit models keep every visit slice distinct.
    """

    role: str
    stream_idx: int
    layer_id: int
    tensor: torch.Tensor
    slice_axis: Optional[int]
    conv_shard_groups: Optional[tuple[int, ...]]
    meta_hash: int

    @property
    def item_bytes(self) -> int:
        return int(self.tensor[0].numel()) * int(self.tensor.element_size())

    @property
    def slot_stride_bytes(self) -> int:
        return int(self.tensor.stride(0)) * int(self.tensor.element_size())


def compute_state_entry_meta_hash(
    *,
    role: str,
    stream_idx: int,
    layer_id: int,
    shape_per_slot: tuple[int, ...],
    dtype_str: str,
    slice_axis: Optional[int],
    conv_shard_groups: Optional[tuple[int, ...]],
) -> int:
    """Signed int64 XXH64 binding an entry's identity, visit, layout, and shard spec."""
    payload = (
        f"state_entry.v1|role={role}|stream={stream_idx}|layer={layer_id}|"
        f"shape={shape_per_slot}|dtype={dtype_str}|axis={slice_axis}|"
        f"groups={conv_shard_groups}"
    ).encode("utf-8")
    return consts.to_signed_int64(xxh64_bytes(payload))


def compute_state_prefix_tag(
    *,
    chain_hash: int,
    seq_len: int,
    domain_hash: int,
    role_hash: int,
) -> int:
    """Signed non-zero int64 tag binding a prefix hash, length, domain, and role."""
    if seq_len <= 0:
        raise ValueError(
            f"kv-canary: state prefix length must be positive, got {seq_len}"
        )
    return consts.to_signed_int64(
        compute_state_prefix_tag_u64(chain_hash, seq_len, domain_hash, role_hash)
    )


def compute_role_hash(role: str) -> int:
    return consts.to_signed_int64(xxh64_bytes(f"state_role.v1|{role}".encode("utf-8")))


class StateEntryDeviceTable(msgspec.Struct, frozen=True, kw_only=True):
    """Pre-packed GPU descriptor table for one fixed set of state entries."""

    ptrs: torch.Tensor
    slot_strides: torch.Tensor
    item_bytes: torch.Tensor
    meta_hashes: torch.Tensor
    tensors: tuple[torch.Tensor, ...]
    meta_hashes_host: tuple[int, ...]
    total_entry_bytes: int = 0
    prefer_single_launch: bool = False

    @property
    def num_digest_chunks(self) -> int:
        return int(self.ptrs.numel())

    @classmethod
    def from_entries(
        cls, entries: Sequence[StateEntryDescriptor], *, device: torch.device
    ) -> StateEntryDeviceTable:
        target_device = torch.empty(0, device=device).device
        ptrs: list[int] = []
        strides: list[int] = []
        item_bytes: list[int] = []
        chunk_meta_hashes: list[int] = []
        meta_hashes_host: list[int] = []
        tensors: list[torch.Tensor] = []
        for entry in entries:
            t = entry.tensor
            if t.ndim < 1:
                raise ValueError(
                    f"kv-canary: state entry {entry.role} layer={entry.layer_id} "
                    f"must have slot dim 0, got shape={tuple(t.shape)}"
                )
            if not t[0].is_contiguous():
                raise ValueError(
                    f"kv-canary: state entry {entry.role} layer={entry.layer_id} "
                    "per-slot slice must be contiguous"
                )
            if t.device != target_device:
                raise ValueError(
                    f"kv-canary: state entry {entry.role} layer={entry.layer_id} "
                    f"device {t.device} != {target_device}"
                )
            n_bytes = entry.item_bytes
            if n_bytes <= 0:
                raise ValueError(
                    f"kv-canary: empty state entry {entry.role} layer={entry.layer_id} "
                    "must be excluded before building descriptor table"
                )
            base_ptr = int(t.data_ptr())
            slot_stride = entry.slot_stride_bytes
            m_hash = int(entry.meta_hash)
            meta_hashes_host.append(m_hash)
            tensors.append(t)
            if n_bytes <= STATE_DIGEST_CHUNK_BYTES:
                ptrs.append(base_ptr)
                strides.append(slot_stride)
                item_bytes.append(n_bytes)
                chunk_meta_hashes.append(m_hash)
            else:
                # Split large per-slot state slices (e.g. 512 KiB KDA/GDN ssm)
                # into 32 KiB chunks so even layer-subset policies (first/endpoints)
                # saturate all SMs on high-SM GPUs.
                for c_idx, off in enumerate(
                    range(0, n_bytes, STATE_DIGEST_CHUNK_BYTES)
                ):
                    c_len = min(STATE_DIGEST_CHUNK_BYTES, n_bytes - off)
                    ptrs.append(base_ptr + off)
                    strides.append(slot_stride)
                    item_bytes.append(c_len)
                    chunk_meta_hashes.append(chunk_meta_hash(m_hash, c_idx))

        total_bytes = sum(item_bytes)
        n_chunks = len(item_bytes)
        # On high-SM GPUs (e.g. B200/B300), 2-stage parallel across chunks
        # beats 1-stage sequential for n_chunks >= 2.
        prefer_single = n_chunks == 1
        return cls(
            ptrs=torch.tensor(ptrs, dtype=torch.int64, device=device),
            slot_strides=torch.tensor(strides, dtype=torch.int64, device=device),
            item_bytes=torch.tensor(item_bytes, dtype=torch.int64, device=device),
            meta_hashes=torch.tensor(
                chunk_meta_hashes, dtype=torch.int64, device=device
            ),
            tensors=tuple(tensors),
            meta_hashes_host=tuple(meta_hashes_host),
            total_entry_bytes=total_bytes,
            prefer_single_launch=prefer_single,
        )


def _validate_records(records: torch.Tensor) -> None:
    _assert_contiguous(records, "records")
    if (
        records.ndim != 2
        or records.shape[1] != consts.STATE_CANARY_FIELDS_PER_SLOT
        or records.dtype != torch.int64
    ):
        raise ValueError(
            "kv-canary: state records must be contiguous int64 [num_slots, 2], "
            f"got shape={tuple(records.shape)} dtype={records.dtype}"
        )


def _prepare_entry_scratch(
    *,
    entry_digests_scratch: torch.Tensor | None,
    n_slots: int,
    n_entries: int,
    device: torch.device,
) -> torch.Tensor:
    needed = max(1, int(n_slots) * max(1, int(n_entries)))
    if entry_digests_scratch is not None:
        _assert_contiguous(entry_digests_scratch, "entry_digests_scratch")
        if entry_digests_scratch.dtype != torch.int64:
            raise ValueError(
                "kv-canary: entry_digests_scratch must be int64, "
                f"got {entry_digests_scratch.dtype}"
            )
        if entry_digests_scratch.device != device:
            raise ValueError(
                f"kv-canary: entry_digests_scratch device {entry_digests_scratch.device} != {device}"
            )
        if int(entry_digests_scratch.numel()) < needed:
            raise ValueError(
                f"kv-canary: entry_digests_scratch too small: "
                f"numel={entry_digests_scratch.numel()} < needed={needed}"
            )
        return entry_digests_scratch.view(-1)[:needed]
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "kv-canary: preallocated entry_digests_scratch is required during CUDA graph capture"
        )
    return torch.empty((needed,), dtype=torch.int64, device=device)


def launch_state_canary_seal_kernel(
    *,
    records: torch.Tensor,
    slots: torch.Tensor,
    expected_prefix_tags: torch.Tensor,
    entry_table: StateEntryDeviceTable,
    shard_layout_hash: int,
    violation_ring: torch.Tensor | None = None,
    violation_write_index: torch.Tensor | None = None,
    sealed_counter: torch.Tensor | None = None,
    kernel_kind: CanaryLaunchTag = CanaryLaunchTag.STATE_VERIFY,
    entry_digests_scratch: torch.Tensor | None = None,
    slot_done: torch.Tensor | None = None,
) -> None:
    """Compute XXH64 digests for ``slots`` and write ``(prefix_tag, digest)``.

    Active lanes with ``STATE_TAG_MISSING_EVIDENCE`` invalidate any prior
    record at ``slot`` to ``[0, 0]`` and emit ``FailReason.STATE_MISSING``
    into ``violation_ring`` when supplied."""
    _validate_records(records)
    _assert_contiguous(slots, "slots")
    _assert_contiguous(expected_prefix_tags, "expected_prefix_tags")
    if slots.numel() == 0:
        return
    if use_torch_reference(records.device):
        launch_state_canary_seal_torch_reference(
            records=records,
            slots=slots,
            expected_prefix_tags=expected_prefix_tags,
            entry_tensors=entry_table.tensors,
            entry_meta_hashes=entry_table.meta_hashes_host,
            shard_layout_hash=shard_layout_hash,
            violation_ring=violation_ring,
            violation_write_index=violation_write_index,
            sealed_counter=sealed_counter,
            kernel_kind=int(kernel_kind),
        )
        return

    scratch = _prepare_entry_scratch(
        entry_digests_scratch=entry_digests_scratch,
        n_slots=int(slots.numel()),
        n_entries=int(entry_table.ptrs.numel()),
        device=records.device,
    )
    module = _jit_state_canary_module()
    if slot_done is not None and entry_table.num_digest_chunks > 0:
        module.state_canary_seal_fused_cuda(
            records,
            slots,
            expected_prefix_tags,
            entry_table.ptrs,
            entry_table.slot_strides,
            entry_table.item_bytes,
            entry_table.meta_hashes,
            int(shard_layout_hash),
            scratch,
            slot_done,
            violation_ring,
            violation_write_index,
            sealed_counter,
            int(kernel_kind),
        )
        return
    module.state_canary_seal_cuda(
        records,
        slots,
        expected_prefix_tags,
        entry_table.ptrs,
        entry_table.slot_strides,
        entry_table.item_bytes,
        entry_table.meta_hashes,
        int(shard_layout_hash),
        scratch,
        violation_ring,
        violation_write_index,
        sealed_counter,
        int(kernel_kind),
        bool(entry_table.prefer_single_launch),
    )


def launch_state_canary_verify_kernel(
    *,
    records: torch.Tensor,
    slots: torch.Tensor,
    expected_prefix_tags: torch.Tensor,
    entry_table: StateEntryDeviceTable,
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
    kernel_kind: CanaryLaunchTag = CanaryLaunchTag.STATE_VERIFY,
    entry_digests_scratch: torch.Tensor | None = None,
    slot_done: torch.Tensor | None = None,
) -> None:
    """Read-only verification of ``records[slots]`` against live state bytes and
    independently computed ``expected_prefix_tags``."""
    _validate_records(records)
    _assert_contiguous(slots, "slots")
    _assert_contiguous(expected_prefix_tags, "expected_prefix_tags")
    diag_tensors = (out_stored_tags, out_stored_digests, out_actual_digests)
    if any(t is not None for t in diag_tensors):
        if out_fail_bits is None or any(t is None for t in diag_tensors):
            raise ValueError(
                "kv-canary: detailed verify outputs (out_fail_bits, out_stored_tags, "
                "out_stored_digests, out_actual_digests) must be provided together"
            )
    if (
        out_fail_bits is None
        and (violation_ring is None or violation_write_index is None)
        and async_outcomes_row is None
    ):
        raise ValueError(
            "kv-canary: verify requires out_fail_bits, violation_ring, or async_outcomes_row sink"
        )
    if async_outcomes_row is not None:
        _assert_contiguous(async_outcomes_row, "async_outcomes_row")
        if async_outcomes_row.shape != (3,) or async_outcomes_row.dtype != torch.int64:
            raise ValueError(
                f"kv-canary: async_outcomes_row must be int64[3], got {tuple(async_outcomes_row.shape)} {async_outcomes_row.dtype}"
            )
    for tensor, name in (
        (out_fail_bits, "out_fail_bits"),
        (out_stored_tags, "out_stored_tags"),
        (out_stored_digests, "out_stored_digests"),
        (out_actual_digests, "out_actual_digests"),
    ):
        if tensor is not None:
            _assert_contiguous(tensor, name)
    if slots.numel() == 0:
        return
    if use_torch_reference(records.device):
        launch_state_canary_verify_torch_reference(
            records=records,
            slots=slots,
            expected_prefix_tags=expected_prefix_tags,
            entry_tensors=entry_table.tensors,
            entry_meta_hashes=entry_table.meta_hashes_host,
            shard_layout_hash=shard_layout_hash,
            out_fail_bits=out_fail_bits,
            out_stored_tags=out_stored_tags,
            out_stored_digests=out_stored_digests,
            out_actual_digests=out_actual_digests,
            violation_ring=violation_ring,
            violation_write_index=violation_write_index,
            verified_counter=verified_counter,
            kernel_run_counter=kernel_run_counter,
            async_outcomes_row=async_outcomes_row,
            kernel_kind=int(kernel_kind),
        )
        return

    scratch = _prepare_entry_scratch(
        entry_digests_scratch=entry_digests_scratch,
        n_slots=int(slots.numel()),
        n_entries=int(entry_table.ptrs.numel()),
        device=records.device,
    )
    module = _jit_state_canary_module()
    if slot_done is not None and entry_table.num_digest_chunks > 0:
        module.state_canary_verify_fused_cuda(
            records,
            slots,
            expected_prefix_tags,
            entry_table.ptrs,
            entry_table.slot_strides,
            entry_table.item_bytes,
            entry_table.meta_hashes,
            int(shard_layout_hash),
            scratch,
            slot_done,
            out_fail_bits,
            out_stored_tags,
            out_stored_digests,
            out_actual_digests,
            violation_ring,
            violation_write_index,
            verified_counter,
            kernel_run_counter,
            async_outcomes_row,
            int(kernel_kind),
        )
        return
    module.state_canary_verify_cuda(
        records,
        slots,
        expected_prefix_tags,
        entry_table.ptrs,
        entry_table.slot_strides,
        entry_table.item_bytes,
        entry_table.meta_hashes,
        int(shard_layout_hash),
        scratch,
        out_fail_bits,
        out_stored_tags,
        out_stored_digests,
        out_actual_digests,
        violation_ring,
        violation_write_index,
        verified_counter,
        kernel_run_counter,
        async_outcomes_row,
        int(kernel_kind),
        bool(entry_table.prefer_single_launch),
    )


def launch_state_canary_derive_tags_from_labels_kernel(
    *,
    canary_buf: torch.Tensor,
    kv_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    domain_hashes: torch.Tensor,
    active_mask: torch.Tensor | None,
    role_hash: int,
    out_tags: torch.Tensor,
    enable_flag: torch.Tensor | None = None,
) -> None:
    """Derive state prefix tags on device from sealed full-band KV canary rows."""
    for tensor, name in (
        (kv_slots, "kv_slots"),
        (seq_lens, "seq_lens"),
        (domain_hashes, "domain_hashes"),
        (out_tags, "out_tags"),
    ):
        _assert_contiguous(tensor, name)
    if active_mask is not None:
        _assert_contiguous(active_mask, "active_mask")
    if kv_slots.numel() == 0:
        return
    if use_torch_reference(canary_buf.device):
        if enable_flag is not None and int(enable_flag.item()) == 0:
            out_tags.zero_()
            return
        launch_state_canary_derive_tags_from_labels_torch_reference(
            canary_buf=canary_buf,
            kv_slots=kv_slots,
            seq_lens=seq_lens,
            domain_hashes=domain_hashes,
            active_mask=active_mask,
            role_hash=role_hash,
            out_tags=out_tags,
        )
        return

    label_rows = as_label_rows(canary_buf)
    mask_u8 = (
        active_mask
        if (
            active_mask is not None
            and active_mask.dtype == torch.uint8
            and active_mask.is_contiguous()
        )
        else (
            active_mask.to(torch.uint8).contiguous()
            if active_mask is not None
            else None
        )
    )
    module = _jit_state_canary_module()
    module.state_canary_derive_tags_from_labels_cuda(
        label_rows,
        kv_slots,
        seq_lens,
        domain_hashes,
        mask_u8,
        enable_flag,
        int(role_hash),
        out_tags,
    )


def launch_state_canary_prepare_forward_kernel(
    *,
    req_pool_indices: torch.Tensor,
    req_to_mamba: torch.Tensor,
    state_id_v2p: torch.Tensor | None,
    req_to_token: torch.Tensor,
    seq_lens: torch.Tensor | None,
    extend_prefix_lens: torch.Tensor | None,
    out_cache_loc: torch.Tensor | None,
    canary_buf: torch.Tensor | None,
    domain_hashes: torch.Tensor | None,
    cpu_pre_tags: torch.Tensor | None,
    unverif_mask: torch.Tensor | None,
    is_extend: bool,
    cpu_missing_pre: bool,
    need_post_kv_slots: bool,
    role_hash: int,
    out_req_indices: torch.Tensor,
    out_phys_slots: torch.Tensor,
    out_pre_tags: torch.Tensor,
    out_post_kv_slots: torch.Tensor,
    out_seq_lens: torch.Tensor,
    out_active_mask: torch.Tensor,
) -> None:
    """Single-CTA fused GPU preparation of physical slots, pre-tags, and post KV slots."""
    if req_pool_indices.numel() == 0:
        return
    label_rows = as_label_rows(canary_buf) if canary_buf is not None else None
    module = _jit_state_canary_module()
    module.state_canary_prepare_forward_cuda(
        req_pool_indices.contiguous(),
        req_to_mamba.contiguous(),
        state_id_v2p.contiguous() if state_id_v2p is not None else None,
        req_to_token,
        seq_lens.contiguous() if seq_lens is not None else None,
        extend_prefix_lens.contiguous() if extend_prefix_lens is not None else None,
        out_cache_loc.contiguous() if out_cache_loc is not None else None,
        label_rows,
        domain_hashes,
        cpu_pre_tags,
        unverif_mask,
        bool(is_extend),
        bool(cpu_missing_pre),
        bool(need_post_kv_slots),
        int(role_hash),
        out_req_indices,
        out_phys_slots,
        out_pre_tags,
        out_post_kv_slots,
        out_seq_lens,
        out_active_mask,
    )


def launch_state_canary_prepare_graph_decode_kernel(
    *,
    req_pool_indices: torch.Tensor,
    req_to_mamba: torch.Tensor,
    state_id_v2p: torch.Tensor | None,
    req_to_token: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    canary_buf: torch.Tensor,
    req_domain_table: torch.Tensor,
    req_unverif_table: torch.Tensor,
    enable_flag: torch.Tensor,
    role_hash: int,
    out_req_indices: torch.Tensor,
    out_phys_slots: torch.Tensor,
    out_pre_tags: torch.Tensor,
    out_post_tags: torch.Tensor,
    out_post_kv_slots: torch.Tensor,
    out_seq_lens: torch.Tensor,
    out_domain_hashes: torch.Tensor,
    out_active_mask: torch.Tensor,
) -> None:
    """Graph-capturable 1-CTA decode preparation for in-graph state canary."""
    if req_pool_indices.numel() == 0:
        return
    label_rows = as_label_rows(canary_buf)
    module = _jit_state_canary_module()
    module.state_canary_prepare_graph_decode_cuda(
        req_pool_indices,
        req_to_mamba,
        state_id_v2p,
        req_to_token,
        seq_lens,
        out_cache_loc,
        input_ids,
        positions,
        label_rows,
        req_domain_table,
        req_unverif_table,
        enable_flag,
        int(role_hash),
        out_req_indices,
        out_phys_slots,
        out_pre_tags,
        out_post_tags,
        out_post_kv_slots,
        out_seq_lens,
        out_domain_hashes,
        out_active_mask,
    )


@cache_once
def _jit_state_canary_module() -> Module:
    return load_jit(
        "kv_canary_state",
        cuda_files=["kv_canary/state_canary.cuh"],
        cuda_wrappers=[
            ("state_canary_seal_cuda", "canary::state_canary_seal_cuda"),
            ("state_canary_seal_fused_cuda", "canary::state_canary_seal_fused_cuda"),
            ("state_canary_verify_cuda", "canary::state_canary_verify_cuda"),
            (
                "state_canary_verify_fused_cuda",
                "canary::state_canary_verify_fused_cuda",
            ),
            (
                "state_canary_derive_tags_from_labels_cuda",
                "canary::state_canary_derive_tags_from_labels_cuda",
            ),
            (
                "state_canary_prepare_forward_cuda",
                "canary::state_canary_prepare_forward_cuda",
            ),
            (
                "state_canary_prepare_graph_decode_cuda",
                "canary::state_canary_prepare_graph_decode_cuda",
            ),
        ],
    )
