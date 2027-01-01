"""Prefix-, sharing-domain-, and shard-bound recurrent-state canary manager.

Protects ShortConv, Mamba2, GDN, and KDA recurrent states (and separate ring
states such as DRAFT_RING) against silent byte corruption, stale checkpoints,
unsealed slots, and same-length whole-state swaps.

Core invariants:
1. Active state tensors are enumerated by (role, stream_idx, visit/layer_id,
   shard layout) and never deduplicated by KV layer ID, so looped multi-visit
   models (e.g. Inkling-2 loop-share-cache) cover every visit independently.
2. Each slot stores a 16-byte int64 record ``(prefix_tag, digest)``. ``0`` in
   ``prefix_tag`` is strictly reserved for unsealed/cleared slots.
3. Verification is strictly read-only on both records and state tensors and
   ALWAYS computes ``actual_digest`` using the independently computed expected
   ``prefix_tag`` (never seeded from the stored record).
4. ``prefix_tag`` binds the committed prefix hash and length to the cache
   sharing domain (LoRA, bidirectional prefix, multimodal context, salt) and
   state role — never to a request ID — so cross-request prefix reuse succeeds
   while same-tokens/distinct-context swaps fail.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional, Sequence

import msgspec
import torch

from sglang.kernels.ops.kv_canary.consts import (
    STATE_CANARY_FIELDS_PER_SLOT,
    U64_MASK,
    FailReason,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.state import (
    StateEntryDescriptor,
    compute_role_hash,
    compute_state_entry_meta_hash,
    compute_state_prefix_tag,
)
from sglang.kernels.ops.kv_canary.state_ref import xxh64_bytes
from sglang.srt.kv_canary.prefix import ExpectedPrefix
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.memory_pool import MambaPool

logger = logging.getLogger(__name__)

# Reserved uint32 wire layer ID for static SlotIndexedState canary records
# (adjacent to PLE_NGRAM_STATE_LAYER_ID = (1 << 32) - 1).
KV_CANARY_STATE_LAYER_ID = (1 << 32) - 2

STATE_ROLE_MAMBA_SLOT = "mamba_slot"
STATE_ROLE_DRAFT_RING = "draft_ring"

STATE_CANARY_WIRE_FORMAT = "kv_canary.state.v2"

_STATE_NON_TRANSFER_FIELDS = frozenset(
    {
        "intermediate_ssm",
        "intermediate_conv_window",
        "intermediate_ssm_u",
        "intermediate_ssm_k",
        "intermediate_ssm_g",
        "replayssm_d",
        "replayssm_k",
        "replayssm_g",
        "replayssm_rawv",
        "replayssm_rawk",
        "replayssm_beta",
        "replayssm_cursor",
    }
)


class StateCanaryError(RuntimeError):
    """Raised when recurrent-state verification fails under raise mode."""


class StateCanaryUnverifiableError(RuntimeError):
    """Raised when mandatory recurrent-state verification encounters an
    unverifiable request (for example, raw input_embeds without token IDs)."""


class StateCanaryFailure(msgspec.Struct, frozen=True, kw_only=True):
    batch_index: int
    slot_idx: int
    fail_reason: FailReason
    stored_tag: int
    expected_tag: int
    stored_digest: int
    actual_digest: int
    source: str

    def format_message(self) -> str:
        reasons = [
            bit.name.lower() for bit in FailReason if int(self.fail_reason) & int(bit)
        ]
        return (
            f"kv-canary state violation: source={self.source} "
            f"slot={self.slot_idx} reasons={'+'.join(reasons) or 'none'} "
            f"stored_tag={self.stored_tag & U64_MASK:#018x} "
            f"expected_tag={self.expected_tag & U64_MASK:#018x} "
            f"stored_digest={self.stored_digest & U64_MASK:#018x} "
            f"actual_digest={self.actual_digest & U64_MASK:#018x}"
        )


class StateEntryMeta(msgspec.Struct, frozen=True, kw_only=True):
    role: str
    stream_idx: int
    layer_id: int
    shape_per_slot: tuple[int, ...]
    dtype_str: str
    slice_axis: Optional[int]
    conv_shard_groups: Optional[tuple[int, ...]]


def normalize_state_layers_policy(raw: Optional[str]) -> str:
    """Validate and canonicalize ``SGLANG_KV_CANARY_STATE_LAYERS``.

    Supported policies (mirroring MHA/MLA layer selection):
      - ``all``: every active recurrent layer and tensor entry (default).
      - ``endpoints``: first and last active layer per ``(role, stream_idx)``
        (covers every tensor role and multi-visit boundaries).
      - ``first``: first active layer per ``(role, stream_idx)`` (1-to-1 parity
        with MHA/MLA layer-0 fingerprinting).
      - ``stride:<K>``: every ``K``-th active layer per ``(role, stream_idx)``,
        always including the first and last layer (``K >= 1``).
    """
    val = "all" if raw is None else raw.strip().lower()
    if not val or val == "all":
        return "all"
    if val in ("first", "endpoints"):
        return val
    if val.startswith("stride:"):
        stride_s = val[len("stride:") :]
        try:
            k = int(stride_s)
        except ValueError as exc:
            raise ValueError(
                f"kv-canary: invalid SGLANG_KV_CANARY_STATE_LAYERS={raw!r}"
            ) from exc
        if k < 1:
            raise ValueError(
                f"kv-canary: SGLANG_KV_CANARY_STATE_LAYERS stride must be >= 1, got {k}"
            )
        return "all" if k == 1 else f"stride:{k}"
    raise ValueError(
        f"kv-canary: invalid SGLANG_KV_CANARY_STATE_LAYERS={raw!r}; "
        "expected one of 'all', 'endpoints', 'first', or 'stride:<K>'"
    )


def select_state_entries(
    entries: Sequence[StateEntryDescriptor],
    policy: str = "all",
) -> tuple[StateEntryDescriptor, ...]:
    """Select active recurrent-state entries under ``policy`` preserving order.

    Entries are grouped by ``(role, stream_idx)`` so every state tensor role
    (e.g. ``conv`` and ``ssm``) and sibling stream keeps its selected layers
    without deduplicating multi-visit looped slots.
    """
    canon = normalize_state_layers_policy(policy)
    if canon == "all" or len(entries) <= 1:
        return tuple(entries)
    groups: dict[tuple[str, int], list[int]] = {}
    for idx, e in enumerate(entries):
        groups.setdefault((e.role, e.stream_idx), []).append(idx)
    keep: set[int] = set()
    for idxs in groups.values():
        n = len(idxs)
        if canon == "first":
            keep.add(idxs[0])
        elif canon == "endpoints":
            keep.add(idxs[0])
            keep.add(idxs[-1])
        else:
            stride = int(canon[len("stride:") :])
            for pos in range(0, n, stride):
                keep.add(idxs[pos])
            keep.add(idxs[-1])
    return tuple(entries[i] for i in range(len(entries)) if i in keep)


class StateShardLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Shard and layout identity bound into local digests and PD wire keys."""

    role: str
    attn_tp_size: int
    attn_tp_rank: int
    pp_size: int
    pp_rank: int
    entries: tuple[StateEntryMeta, ...]
    layer_policy: str = "all"

    def _canonical_entries_str(self) -> str:
        parts = [
            f"{e.role}:{e.stream_idx}:{e.layer_id}:{e.shape_per_slot}:{e.dtype_str}:{e.slice_axis}:{e.conv_shard_groups}"
            for e in self.entries
        ]
        return ";".join(parts)

    def _policy_suffix(self) -> str:
        p = normalize_state_layers_policy(self.layer_policy)
        return "" if p == "all" else f"|layers={p}"

    def shard_layout_hash(self) -> int:
        """Local digest binding (includes attn_tp_rank so cross-rank swaps fail)."""
        payload = (
            f"shard_layout.v1|role={self.role}|tp={self.attn_tp_size}|"
            f"tp_rank={self.attn_tp_rank}|pp={self.pp_size}|pp_rank={self.pp_rank}|"
            f"entries={self._canonical_entries_str()}{self._policy_suffix()}"
        ).encode("utf-8")
        return to_signed_int64(xxh64_bytes(payload))

    def wire_recipe_digest(self) -> str:
        """Stage-wide PD wire recipe digest (shared across matching TP ranks)."""
        payload = (
            f"{STATE_CANARY_WIRE_FORMAT}|role={self.role}|tp={self.attn_tp_size}|"
            f"pp={self.pp_size}|pp_rank={self.pp_rank}|"
            f"entries={self._canonical_entries_str()}{self._policy_suffix()}"
        ).encode("utf-8")
        return f"{xxh64_bytes(payload):016x}"

    def wire_key(self) -> str:
        return f"{STATE_CANARY_WIRE_FORMAT}.{self.wire_recipe_digest()}"


def is_state_canary_wire_key(wire_key: Optional[str]) -> bool:
    return isinstance(wire_key, str) and wire_key.startswith("kv_canary.state.")


def parse_state_canary_wire_key(wire_key: str) -> tuple[str, str]:
    """Validate and split ``kv_canary.state.v<N>.<16-hex-digest>``."""
    if not isinstance(wire_key, str) or not wire_key.startswith("kv_canary.state."):
        raise ValueError(f"kv-canary: invalid state wire key {wire_key!r}")
    parts = wire_key.split(".")
    if len(parts) != 4 or parts[0] != "kv_canary" or parts[1] != "state":
        raise ValueError(f"kv-canary: malformed state wire key {wire_key!r}")
    version_tag = f"{parts[0]}.{parts[1]}.{parts[2]}"
    digest = parts[3]
    if version_tag != STATE_CANARY_WIRE_FORMAT:
        raise ValueError(
            f"kv-canary: unsupported state wire version {version_tag!r} "
            f"(expected {STATE_CANARY_WIRE_FORMAT!r})"
        )
    if len(digest) != 16:
        raise ValueError(f"kv-canary: invalid state wire digest {digest!r}")
    if any(ch not in "0123456789abcdefABCDEF" for ch in digest):
        raise ValueError(f"kv-canary: non-hex state wire digest {digest!r}")
    return version_tag, digest


def compute_sharing_domain_hash(
    *,
    extra_key: Optional[str] = None,
    cache_salt: Optional[str] = None,
    lora_id: Optional[str] = None,
    bidir_prefix_len: int = -1,
    multimodal_hashes: Sequence[Any] = (),
) -> int:
    """Compute a deterministic int64 hash of a request's cache sharing domain.

    Intentionally excludes request IDs so cross-request shared-prefix reuse
    produces the exact same tag, while distinct LoRA adapters, bidirectional
    contexts, salts, or multimodal items produce distinct tags.
    """
    mm_repr = ",".join(str(h) for h in multimodal_hashes)
    payload = (
        f"domain.v1|extra={extra_key!r}|salt={cache_salt!r}|lora={lora_id!r}|"
        f"bidir={int(bidir_prefix_len)}|mm=[{mm_repr}]"
    ).encode("utf-8")
    return to_signed_int64(xxh64_bytes(payload))


_DEFAULT_SHARING_DOMAIN_HASH = compute_sharing_domain_hash()


def extract_req_sharing_domain(req: Req) -> tuple[int, bool]:
    """Return ``(domain_hash, unverifiable_input_embeds)`` for ``req``."""
    unverifiable = getattr(req, "input_embeds", None) is not None
    extra_key = getattr(req, "extra_key", None)
    cache_salt = getattr(req, "_user_cache_salt", None)
    lora_id = getattr(req, "lora_id", None)
    bidir_prefix_len = getattr(req, "bidir_prefix_len", -1)
    mm_proof = getattr(req, "mm_cache_proof", None)
    media_identity = getattr(req, "media_prefix_identity", None)
    mm_inputs = getattr(req, "multimodal_inputs", None)
    has_media_identity = (
        media_identity is not None
        and media_identity != ()
        and media_identity != EMPTY_MEDIA_PREFIX
    )
    if (
        extra_key is None
        and cache_salt is None
        and lora_id is None
        and bidir_prefix_len == -1
        and mm_proof is None
        and not has_media_identity
        and mm_inputs is None
    ):
        return _DEFAULT_SHARING_DOMAIN_HASH, unverifiable
    mm_hashes: list[Any] = []
    if mm_proof is not None:
        mm_hashes.append(repr(mm_proof))
    if has_media_identity:
        mm_hashes.append(repr(media_identity))
    if mm_inputs is not None:
        items = getattr(mm_inputs, "mm_items", None) or ()
        for item in items:
            h = getattr(item, "hash", None)
            pad = getattr(item, "pad_value", None)
            offsets = getattr(item, "offsets", None)
            mm_hashes.append(f"{h}:{pad}:{offsets}")
    domain_hash = compute_sharing_domain_hash(
        extra_key=extra_key,
        cache_salt=cache_salt,
        lora_id=lora_id,
        bidir_prefix_len=bidir_prefix_len,
        multimodal_hashes=mm_hashes,
    )
    return domain_hash, unverifiable


def compute_req_expected_prefix_tag(
    req: Req,
    *,
    boundary_len: int,
    role: str = STATE_ROLE_MAMBA_SLOT,
    require_verifiable: bool = True,
) -> Optional[int]:
    """Independently compute the expected state prefix tag for ``req`` at ``boundary_len``."""
    domain_hash, unverifiable = extract_req_sharing_domain(req)
    if unverifiable:
        if require_verifiable:
            raise StateCanaryUnverifiableError(
                f"kv-canary: request rid={getattr(req, 'rid', '?')} uses raw "
                "input_embeds which cannot be independently verified for "
                "recurrent-state integrity under mandatory mode"
            )
        return None
    if boundary_len <= 0:
        raise ValueError(
            f"kv-canary: state boundary_len must be positive, got {boundary_len}"
        )
    prefix = getattr(req, "canary_prefix", None)
    if prefix is None:
        prefix = ExpectedPrefix()
        if hasattr(req, "canary_prefix"):
            req.canary_prefix = prefix
    chain_hash = prefix.through(req.origin_input_ids, req.output_ids, boundary_len)
    if chain_hash is None:
        raise ValueError(
            f"kv-canary: request rid={getattr(req, 'rid', '?')} has insufficient "
            f"committed tokens ({len(req.origin_input_ids)}+{len(req.output_ids)}) "
            f"for state boundary {boundary_len}"
        )
    return compute_state_prefix_tag(
        chain_hash=chain_hash,
        seq_len=boundary_len,
        domain_hash=domain_hash,
        role_hash=compute_role_hash(role),
    )


class StaticStateCanarySlotState:
    """Static ``SlotIndexedState`` sibling registered on ``MambaPool``.

    Holds one 16-byte ``(prefix_tag, digest)`` int64 pair per slot (slot 0
    reserved padding through ``size``) so ``clear_slots``, ``copy_from``,
    ``get_cpu_copy`` / ``load_cpu_copy``, and ``StateType.MAMBA`` PD transfer
    enumeration cover canary records automatically.
    """

    def __init__(
        self,
        *,
        size: int,
        device: torch.device | str,
        wire_key: str,
    ) -> None:
        self.size = int(size)
        self.device = torch.device(device)
        self.wire_key = wire_key
        self.records = torch.zeros(
            (self.size + 1, STATE_CANARY_FIELDS_PER_SLOT),
            dtype=torch.int64,
            device=self.device,
        )

    @property
    def enabled(self) -> bool:
        return self.records is not None

    def finalize_slots(self, size: int) -> None:
        self.size = int(size)

    def reset_slots(self, indices: torch.Tensor) -> None:
        if self.records is not None and indices.numel() > 0:
            self.records.index_fill_(0, indices.to(torch.int64), 0)

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None:
        if self.records is not None and src_index.numel() > 0:
            src64 = src_index.to(torch.int64)
            dst64 = dst_index.to(torch.int64)
            self.records[dst64] = self.records[src64]

    def get_cpu_slots(self, indices: torch.Tensor) -> Any:
        if self.records is None:
            return None
        return self.records[indices.to(torch.int64)].to("cpu", non_blocking=True)

    def load_cpu_slots(self, data: Any, indices: torch.Tensor) -> None:
        if self.records is None or data is None:
            return
        self.records[indices.to(torch.int64)] = data.to(
            self.records.device, non_blocking=True
        )

    def iter_transfer_state_entries(self):
        if self.records is None:
            return
        # slice_axis=None marks this entry replicated across matching-TP peers
        # (dim_per_tensor=0) with a dedicated reserved uint32 layer ID.
        yield ("kv_canary_state", self.records, None, KV_CANARY_STATE_LAYER_ID)


def enumerate_mamba_pool_entries(
    mamba_pool: MambaPool,
    *,
    exclude_sibling: Optional[object] = None,
) -> tuple[StateEntryDescriptor, ...]:
    """Enumerate every active recurrent-state tensor slice on ``mamba_pool``.

    Enumerates by (role, stream_idx, layer_id/visit) without deduplicating by
    KV layer ID, excluding empty tensors, non-transfer scratch fields, and
    canary record siblings themselves.
    """
    descriptors: list[StateEntryDescriptor] = []
    cache = mamba_pool.mamba_cache
    layer_ids = list(mamba_pool.mamba_layer_ids)
    conv_slice_axis = getattr(mamba_pool, "conv_slice_axis", 0)
    conv_shard_groups_raw = getattr(mamba_pool, "conv_shard_groups", None)
    conv_shard_groups = (
        tuple(int(x) for x in conv_shard_groups_raw)
        if conv_shard_groups_raw is not None
        else None
    )

    for field_name, value in vars(cache).items():
        if field_name in _STATE_NON_TRANSFER_FIELDS or value is None:
            continue
        tensors = value if isinstance(value, list) else [value]
        is_conv = field_name == "conv"
        slice_axis = conv_slice_axis if is_conv else 0
        shard_groups = conv_shard_groups if is_conv else None
        for stream_idx, state_tensor in enumerate(tensors):
            if state_tensor is None or state_tensor.numel() == 0:
                continue
            if int(state_tensor.shape[0]) != len(layer_ids):
                raise ValueError(
                    f"kv-canary: mamba state {field_name}[{stream_idx}] leading "
                    f"dim {state_tensor.shape[0]} != len(mamba_layer_ids) "
                    f"({len(layer_ids)})"
                )
            for layer_index, layer_id in enumerate(layer_ids):
                layer_slice = state_tensor[layer_index]
                if layer_slice.numel() == 0 or layer_slice[0].numel() == 0:
                    continue
                shape_per_slot = tuple(int(d) for d in layer_slice.shape[1:])
                dtype_str = str(layer_slice.dtype)
                descriptors.append(
                    StateEntryDescriptor(
                        role=field_name,
                        stream_idx=stream_idx,
                        layer_id=int(layer_id),
                        tensor=layer_slice,
                        slice_axis=slice_axis,
                        conv_shard_groups=shard_groups,
                        meta_hash=compute_state_entry_meta_hash(
                            role=field_name,
                            stream_idx=stream_idx,
                            layer_id=int(layer_id),
                            shape_per_slot=shape_per_slot,
                            dtype_str=dtype_str,
                            slice_axis=slice_axis,
                            conv_shard_groups=shard_groups,
                        ),
                    )
                )

    for sibling in getattr(mamba_pool, "_slot_siblings", ()):
        if sibling is exclude_sibling or isinstance(
            sibling, StaticStateCanarySlotState
        ):
            continue
        for sub_idx, (name, tensor, slice_axis, layer_id) in enumerate(
            sibling.iter_transfer_state_entries()
        ):
            if tensor is None or tensor.numel() == 0 or tensor[0].numel() == 0:
                continue
            role = f"sibling:{name}"
            shape_per_slot = tuple(int(d) for d in tensor.shape[1:])
            dtype_str = str(tensor.dtype)
            descriptors.append(
                StateEntryDescriptor(
                    role=role,
                    stream_idx=sub_idx,
                    layer_id=int(layer_id),
                    tensor=tensor,
                    slice_axis=slice_axis,
                    conv_shard_groups=None,
                    meta_hash=compute_state_entry_meta_hash(
                        role=role,
                        stream_idx=sub_idx,
                        layer_id=int(layer_id),
                        shape_per_slot=shape_per_slot,
                        dtype_str=dtype_str,
                        slice_axis=slice_axis,
                        conv_shard_groups=None,
                    ),
                )
            )

    return tuple(descriptors)


def build_state_shard_layout(
    entries: Sequence[StateEntryDescriptor],
    *,
    role: str,
    attn_tp_size: int,
    attn_tp_rank: int,
    pp_size: int,
    pp_rank: int,
    layer_policy: str = "all",
) -> StateShardLayout:
    return StateShardLayout(
        role=role,
        attn_tp_size=int(attn_tp_size),
        attn_tp_rank=int(attn_tp_rank),
        pp_size=int(pp_size),
        pp_rank=int(pp_rank),
        layer_policy=normalize_state_layers_policy(layer_policy),
        entries=tuple(
            StateEntryMeta(
                role=e.role,
                stream_idx=e.stream_idx,
                layer_id=e.layer_id,
                shape_per_slot=tuple(int(d) for d in e.tensor.shape[1:]),
                dtype_str=str(e.tensor.dtype),
                slice_axis=e.slice_axis,
                conv_shard_groups=e.conv_shard_groups,
            )
            for e in entries
        ),
    )
