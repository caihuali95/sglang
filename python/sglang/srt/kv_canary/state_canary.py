"""Prefix-, sharing-domain-, and shard-bound recurrent-state canary manager.

Protects ShortConv, Mamba2, GDN, and KDA recurrent states against silent byte corruption, stale checkpoints,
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
from collections import Counter
from typing import TYPE_CHECKING, Any, Optional, Sequence

import msgspec
import torch

from sglang.kernels.ops.kv_canary.consts import (
    STATE_CANARY_FIELDS_PER_SLOT,
    STATE_TAG_MISSING_EVIDENCE,
    U64_MASK,
    FailReason,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.state import (
    StateEntryDescriptor,
    StateEntryDeviceTable,
    compute_role_hash,
    compute_state_entry_meta_hash,
    compute_state_prefix_tag,
    launch_state_canary_derive_tags_from_labels_kernel,
    launch_state_canary_prepare_forward_kernel,
    launch_state_canary_prepare_graph_decode_kernel,
    launch_state_canary_seal_kernel,
    launch_state_canary_verify_kernel,
)
from sglang.kernels.ops.kv_canary.state_ref import xxh64_bytes
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.metrics import (
    STATE_SOURCE_INDEX,
    STATE_SOURCES_ORDERED,
    CanaryMetricsSink,
    normalize_state_source,
)
from sglang.srt.kv_canary.prefix import ExpectedPrefix
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX

if TYPE_CHECKING:
    from sglang.srt.kv_canary.state import ViolationLog
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import MambaPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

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


class StateCanaryBatchInfo:
    """Per-forward host snapshot of sharing domains and CPU-known boundary tags.

    Built once in ``ForwardBatch.init_new`` while ``batch.reqs`` is live.
    Avoids allocating pageable CPU tensors on the hot path by storing Python
    lists and constructing CPU ``torch.Tensor`` views lazily on demand.
    """

    __slots__ = (
        "batch_size",
        "_domain_hashes_cpu",
        "_unverifiable_mask_cpu",
        "_pre_tags_cpu",
        "_post_tags_cpu",
        "_track_tags_cpu",
        "domain_hashes_list",
        "unverifiable_list",
        "pre_tags_list",
        "post_tags_list",
        "track_tags_list",
        "req_pool_indices_list",
        "all_default_domain",
        "has_unverifiable",
        "has_missing_pre",
        "all_missing_pre",
        "has_missing_post",
        "all_missing_post",
        "has_missing_track",
        "has_any_track",
    )

    def __init__(
        self,
        *,
        batch_size: int,
        domain_hashes_cpu: Optional[torch.Tensor] = None,
        unverifiable_mask_cpu: Optional[torch.Tensor] = None,
        pre_tags_cpu: Optional[torch.Tensor] = None,
        post_tags_cpu: Optional[torch.Tensor] = None,
        track_tags_cpu: Optional[torch.Tensor] = None,
        domain_hashes_list: Optional[list[int]] = None,
        unverifiable_list: Optional[list[bool]] = None,
        pre_tags_list: Optional[list[int]] = None,
        post_tags_list: Optional[list[int]] = None,
        track_tags_list: Optional[list[int]] = None,
        req_pool_indices_list: Optional[list[Optional[int]]] = None,
        all_default_domain: Optional[bool] = None,
        has_unverifiable: Optional[bool] = None,
        has_missing_pre: Optional[bool] = None,
        all_missing_pre: Optional[bool] = None,
        has_missing_post: Optional[bool] = None,
        all_missing_post: Optional[bool] = None,
        has_missing_track: Optional[bool] = None,
        has_any_track: Optional[bool] = None,
    ) -> None:
        self.batch_size = int(batch_size)
        self._domain_hashes_cpu = domain_hashes_cpu
        self._unverifiable_mask_cpu = unverifiable_mask_cpu
        self._pre_tags_cpu = pre_tags_cpu
        self._post_tags_cpu = post_tags_cpu
        self._track_tags_cpu = track_tags_cpu
        self.domain_hashes_list = domain_hashes_list
        self.unverifiable_list = unverifiable_list
        self.pre_tags_list = pre_tags_list
        self.post_tags_list = post_tags_list
        self.track_tags_list = track_tags_list
        self.req_pool_indices_list = req_pool_indices_list
        self.all_default_domain = all_default_domain
        self.has_unverifiable = has_unverifiable
        self.has_missing_pre = has_missing_pre
        self.all_missing_pre = all_missing_pre
        self.has_missing_post = has_missing_post
        self.all_missing_post = all_missing_post
        self.has_missing_track = has_missing_track
        self.has_any_track = has_any_track

    @property
    def domain_hashes_cpu(self) -> torch.Tensor:
        if self._domain_hashes_cpu is None:
            self._domain_hashes_cpu = torch.tensor(
                self.domain_hashes_list or [], dtype=torch.int64
            )
        return self._domain_hashes_cpu

    @property
    def unverifiable_mask_cpu(self) -> torch.Tensor:
        if self._unverifiable_mask_cpu is None:
            self._unverifiable_mask_cpu = torch.tensor(
                self.unverifiable_list or [], dtype=torch.bool
            )
        return self._unverifiable_mask_cpu

    @property
    def pre_tags_cpu(self) -> torch.Tensor:
        if self._pre_tags_cpu is None:
            self._pre_tags_cpu = torch.tensor(
                self.pre_tags_list or [], dtype=torch.int64
            )
        return self._pre_tags_cpu

    @property
    def post_tags_cpu(self) -> torch.Tensor:
        if self._post_tags_cpu is None:
            self._post_tags_cpu = torch.tensor(
                self.post_tags_list or [], dtype=torch.int64
            )
        return self._post_tags_cpu

    @property
    def track_tags_cpu(self) -> Optional[torch.Tensor]:
        if self._track_tags_cpu is None and self.track_tags_list is not None:
            self._track_tags_cpu = torch.tensor(self.track_tags_list, dtype=torch.int64)
        return self._track_tags_cpu


class _PreparedStateForward(msgspec.Struct, frozen=True, kw_only=True):
    """Pre-forward owned snapshot of physical state slots and boundary KV slots.

    Captured strictly before ``model.forward`` / ``shared_read_done`` so post-forward
    sealing and perturbation never re-read scheduler-shared mapping tables."""

    batch_id: int
    bs: int
    req_indices: torch.Tensor
    phys_slots: torch.Tensor
    active_req: torch.Tensor
    track_phys: Optional[torch.Tensor]
    post_kv_slots: Optional[torch.Tensor]
    track_kv_slots: Optional[torch.Tensor]
    domain_dev: Optional[torch.Tensor] = None
    seq_lens: Optional[torch.Tensor] = None
    cpu_missing_post: bool = False
    all_missing_post: bool = False
    cpu_missing_track: bool = False
    has_any_track: bool = True
    fast_path: bool = False


class StateCanaryManager:
    """Shared recurrent-state canary manager for Static and Unified adapters."""

    def __init__(
        self,
        *,
        records: torch.Tensor,
        entries: Sequence[StateEntryDescriptor],
        shard_layout: StateShardLayout,
        mode: CanaryMode,
        violation_log: Optional[ViolationLog] = None,
        verified_counter: Optional[torch.Tensor] = None,
        kernel_run_counter: Optional[torch.Tensor] = None,
        static_sibling: Optional[StaticStateCanarySlotState] = None,
    ) -> None:
        if not entries:
            raise ValueError(
                "kv-canary: StateCanaryManager requires at least one active state entry"
            )
        self.records = records
        self.device = records.device
        self.entries = tuple(entries)
        self.shard_layout = shard_layout
        self.shard_layout_hash = shard_layout.shard_layout_hash()
        self.role = shard_layout.role
        self.role_hash = compute_role_hash(self.role)
        self.wire_key = shard_layout.wire_key()
        self.mode = mode
        self._violation_log = violation_log
        self._verified_counter = verified_counter
        self._kernel_run_counter = kernel_run_counter
        self._sealed_counter = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.static_sibling = static_sibling
        self._entry_table = StateEntryDeviceTable.from_entries(
            self.entries, device=self.device
        )
        # Submissions include inactive slots. Device counters track completed work.
        self.submitted_verifies_by_source: Counter[str] = Counter()
        self.submitted_seals_by_source: Counter[str] = Counter()
        self.unverifiable_count: int = 0
        self.failure_count: int = 0
        # Device-side [verified, failed, skipped] accumulators per normalized
        # state source for asynchronous verify_slots(sync=False) calls.
        self._async_outcomes = torch.zeros(
            (len(STATE_SOURCES_ORDERED), 3), dtype=torch.int64, device=self.device
        )
        self._metrics_sink: Optional[CanaryMetricsSink] = None
        self._init_finished: bool = False
        self._enable_graph_state_canary = torch.zeros(
            1, dtype=torch.int32, device=self.device
        )
        self._graph_buffers_frozen: bool = False
        self._req_domain_table: Optional[torch.Tensor] = None
        self._req_unverif_table: Optional[torch.Tensor] = None
        self._host_req_domains: list[int] = []
        self._host_req_unverifs: list[int] = []
        self._non_default_req_slots: set[int] = set()
        self._graph_replay_pending: Optional[
            tuple[
                int,
                int,
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                bool,
                bool,
            ]
        ] = None
        self._prepared_forward: Optional[_PreparedStateForward] = None
        self._last_sealed_working_slots: Optional[torch.Tensor] = None
        self._last_sealed_req_indices: Optional[torch.Tensor] = None
        self._last_sealed_raw: Optional[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None
        init_rows = max(32, min(int(records.shape[0]), 256))
        num_chunks = self._entry_table.num_digest_chunks
        # Separate runner-owned scratch buffers for async forward-stream work vs
        # synchronous boundary calls (PD/CoW/restore) so concurrent streams never
        # alias entry digests.
        self._async_entry_scratch = torch.empty(
            (init_rows * num_chunks,), dtype=torch.int64, device=self.device
        )
        self._sync_entry_scratch = torch.empty(
            (init_rows * num_chunks,), dtype=torch.int64, device=self.device
        )
        self._stage_cap = max(64, init_rows)
        self._alloc_stage_buffers(self._stage_cap)

    def _alloc_stage_buffers(self, cap: int) -> None:
        self._stage_cap = int(cap)
        pin = self.device.type == "cuda"
        self._pinned_ring = torch.empty(
            (4, 3, self._stage_cap), dtype=torch.int64, pin_memory=pin
        )
        self._pinned_ring_np = self._pinned_ring.numpy()
        self._stage_cursor = 0
        self._stage_events = (
            [torch.cuda.Event() for _ in self._pinned_ring] if pin else []
        )
        self._dev_stage = torch.empty(
            (3, self._stage_cap), dtype=torch.int64, device=self.device
        )
        self._work_req_indices = torch.empty(
            (self._stage_cap,), dtype=torch.int64, device=self.device
        )
        self._work_phys_slots = torch.empty(
            (self._stage_cap,), dtype=torch.int64, device=self.device
        )
        self._work_pre_tags = torch.empty(
            (self._stage_cap,), dtype=torch.int64, device=self.device
        )
        self._work_post_kv_slots = torch.empty(
            (self._stage_cap,), dtype=torch.int64, device=self.device
        )
        self._work_post_tags = torch.empty(
            (self._stage_cap,), dtype=torch.int64, device=self.device
        )
        self._work_seq_lens = torch.empty(
            (self._stage_cap,), dtype=torch.int64, device=self.device
        )
        self._work_active_mask = torch.empty(
            (self._stage_cap,), dtype=torch.uint8, device=self.device
        )
        # Self-resetting per-slot CTA completion counters for fused multi-CTA
        # verify/seal (row 0 = verify, row 1 = seal on forward_stream).
        self._graph_slot_done = torch.zeros(
            (2, self._stage_cap), dtype=torch.int32, device=self.device
        )
        # Separate reusable scratch for synchronous boundary verify_slots calls
        # (PD admission, CoW, restore) so concurrent streams never alias.
        self._sync_slot_done = torch.zeros(
            (self._stage_cap,), dtype=torch.int32, device=self.device
        )
        self._sync_verify_buf = torch.empty(
            (4, self._stage_cap), dtype=torch.int64, device=self.device
        )
        self._sync_verify_pinned = torch.empty(
            (3, self._stage_cap), dtype=torch.int64, pin_memory=pin
        )
        self._sync_verify_event = torch.cuda.Event() if pin else None

    def _acquire_stage(self) -> int:
        # CPU writes must wait for the previous H2D reader of this slot.
        slot = self._stage_cursor
        self._stage_cursor = (slot + 1) % len(self._stage_events)
        done = self._stage_events[slot]
        if not done.query():
            done.synchronize()
        return slot

    def _copy_stage(self, slot: int, dst: torch.Tensor, src: torch.Tensor) -> None:
        dst.copy_(src, non_blocking=True)
        self._stage_events[slot].record(torch.cuda.current_stream(self.device))

    def _get_sync_verify_scratch(
        self, n_slots: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        need = max(1, int(n_slots))
        if int(self._sync_verify_buf.shape[1]) < need:
            cap = max(need, int(self._sync_verify_buf.shape[1]) * 2)
            pin = self.device.type == "cuda"
            self._sync_slot_done = torch.zeros(
                (cap,), dtype=torch.int32, device=self.device
            )
            self._sync_verify_buf = torch.empty(
                (4, cap), dtype=torch.int64, device=self.device
            )
            self._sync_verify_pinned = torch.empty(
                (3, cap), dtype=torch.int64, pin_memory=pin
            )
        return (
            self._sync_verify_buf[:, :need],
            self._sync_verify_pinned[:, :need],
            self._sync_slot_done[:need],
        )

    def configure_graph_decode_buffers(
        self, *, max_bs: int, max_req_pool_rows: int
    ) -> None:
        """Pre-size capture-stable working, scratch, and per-req domain tables
        before any decode CUDA graph is captured."""
        if self._graph_buffers_frozen:
            return
        target_bs = max(self._stage_cap, int(max_bs))
        if target_bs > self._stage_cap:
            self._alloc_stage_buffers(target_bs)
        needed_scratch = max(1, target_bs * self._entry_table.num_digest_chunks)
        if int(self._async_entry_scratch.numel()) < needed_scratch:
            self._async_entry_scratch = torch.empty(
                (needed_scratch,), dtype=torch.int64, device=self.device
            )
        rows = max(2, int(max_req_pool_rows))
        if (
            self._req_domain_table is None
            or int(self._req_domain_table.shape[0]) < rows
        ):
            self._req_domain_table = torch.full(
                (rows,),
                _DEFAULT_SHARING_DOMAIN_HASH,
                dtype=torch.int64,
                device=self.device,
            )
            self._req_unverif_table = torch.zeros(
                (rows,), dtype=torch.uint8, device=self.device
            )
            self._host_req_domains = [_DEFAULT_SHARING_DOMAIN_HASH] * rows
            self._host_req_unverifs = [0] * rows
            self._non_default_req_slots.clear()

    def _ensure_stage_cap(self, bs: int) -> None:
        if bs > self._stage_cap:
            if self._graph_buffers_frozen:
                raise RuntimeError(
                    f"kv-canary: batch_size={bs} exceeds frozen CUDA-graph "
                    f"state staging capacity={self._stage_cap}"
                )
            new_cap = max(bs, self._stage_cap * 2)
            self._alloc_stage_buffers(new_cap)

    def digest_scratch_bytes(self) -> int:
        """Device bytes used for synchronous and asynchronous entry digests."""
        return (
            self._async_entry_scratch.numel() + self._sync_entry_scratch.numel()
        ) * torch.int64.itemsize

    def _get_entry_scratch(self, n_slots: int, *, sync: bool) -> torch.Tensor:
        needed = max(1, int(n_slots) * self._entry_table.num_digest_chunks)
        attr = "_sync_entry_scratch" if sync else "_async_entry_scratch"
        buf = getattr(self, attr)
        if int(buf.numel()) < needed:
            if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"kv-canary: state scratch capacity ({buf.numel()} int64s) "
                    f"exceeded during CUDA graph capture (need {needed})"
                )
            buf = torch.empty((needed,), dtype=torch.int64, device=self.device)
            setattr(self, attr, buf)
        return buf[:needed]

    def attach_metrics_sink(self, sink: CanaryMetricsSink) -> None:
        self._metrics_sink = sink

    @property
    def device_sealed_count(self) -> int:
        """Exact device-side count of valid active slots sealed by the kernel."""
        return int(self._sealed_counter.item())

    @property
    def device_verified_count(self) -> int:
        """Exact device-side count of valid active slots verified by the kernel."""
        return (
            int(self._verified_counter.item())
            if self._verified_counter is not None
            else 0
        )

    @property
    def async_outcomes(self) -> torch.Tensor:
        """Device-side ``(num_sources, 3)`` int64 counts ``[verified, failed, skipped]``
        accumulated by asynchronous ``verify_slots(..., sync=False)`` calls."""
        return self._async_outcomes

    def _materialize_last_sealed(self) -> None:
        if (
            self._last_sealed_working_slots is None
            and self._last_sealed_req_indices is None
            and self._last_sealed_raw is not None
        ):
            phys_slots, req_indices, post_tags = self._last_sealed_raw
            num_record_slots = int(self.records.shape[0])
            sealed_ok = (
                (phys_slots > 0)
                & (phys_slots < num_record_slots)
                & (post_tags != 0)
                & (post_tags != STATE_TAG_MISSING_EVIDENCE)
            )
            self._last_sealed_working_slots = torch.where(sealed_ok, phys_slots, 0)
            self._last_sealed_req_indices = torch.where(sealed_ok, req_indices, 0)

    @property
    def last_sealed_working_slots(self) -> Optional[torch.Tensor]:
        """Owned pre-snapshotted physical working state slots from the last seal."""
        self._materialize_last_sealed()
        return self._last_sealed_working_slots

    @property
    def last_sealed_req_indices(self) -> Optional[torch.Tensor]:
        self._materialize_last_sealed()
        return self._last_sealed_req_indices

    @classmethod
    def attach_static(
        cls,
        *,
        mamba_pool: MambaPool,
        mode: CanaryMode,
        attn_tp_size: int = 1,
        attn_tp_rank: int = 0,
        pp_size: int = 1,
        pp_rank: int = 0,
        role: str = STATE_ROLE_MAMBA_SLOT,
        state_layers: str = "all",
        violation_log: Optional[ViolationLog] = None,
        verified_counter: Optional[torch.Tensor] = None,
        kernel_run_counter: Optional[torch.Tensor] = None,
    ) -> StateCanaryManager:
        all_entries = enumerate_mamba_pool_entries(mamba_pool)
        policy = normalize_state_layers_policy(state_layers)
        entries = select_state_entries(all_entries, policy)
        shard_layout = build_state_shard_layout(
            entries,
            role=role,
            attn_tp_size=attn_tp_size,
            attn_tp_rank=attn_tp_rank,
            pp_size=pp_size,
            pp_rank=pp_rank,
            layer_policy=policy,
        )
        device = entries[0].tensor.device
        sibling = StaticStateCanarySlotState(
            size=mamba_pool.size,
            device=device,
            wire_key=shard_layout.wire_key(),
        )
        mamba_pool.register_slot_state(sibling)
        manager = cls(
            records=sibling.records,
            entries=entries,
            shard_layout=shard_layout,
            mode=mode,
            violation_log=violation_log,
            verified_counter=verified_counter,
            kernel_run_counter=kernel_run_counter,
            static_sibling=sibling,
        )
        logger.info(
            "kv-canary state manager attached (static): role=%s entries=%d/%d "
            "policy=%s slots=%d wire_key=%s",
            role,
            len(entries),
            len(all_entries),
            policy,
            mamba_pool.size,
            manager.wire_key,
        )
        return manager

    def mark_init_finished(self) -> None:
        self._init_finished = True
        self._enable_graph_state_canary.fill_(1)

    def graph_decode_refusal(self, *, bs: int, req_to_token_pool) -> Optional[str]:
        """Check capture-stable buffers without changing the current graph."""
        if not 0 < bs <= self._stage_cap:
            return f"state batch {bs} exceeds staging capacity {self._stage_cap}"
        if self._async_entry_scratch.numel() < bs * self._entry_table.num_digest_chunks:
            return "state digest scratch is too small"
        # Row zero is reserved. Pool.size excludes it.
        rows = req_to_token_pool.req_to_token.shape[0]
        for name, table in (
            (
                "state mapping",
                getattr(req_to_token_pool, "req_index_to_mamba_index_mapping", None),
            ),
            ("state domains", self._req_domain_table),
            ("state unverifiable flags", self._req_unverif_table),
            ("host state domains", self._host_req_domains),
            ("host state unverifiable flags", self._host_req_unverifs),
        ):
            if table is None or len(table) < rows:
                return f"{name} require {rows} request rows"
        return None

    def set_graph_capture_active(self, active: bool) -> None:
        # Graphs retain the pointer. Warmup can use nonzero, live request rows.
        self._enable_graph_state_canary.fill_(int(self._init_finished and not active))
        self._graph_replay_pending = None

    def supports_graph_decode(
        self,
        *,
        bs: int,
        req_to_token_pool,
        full_band_labels: Optional[torch.Tensor],
    ) -> bool:
        return (
            self.device.type == "cuda"
            and full_band_labels is not None
            and getattr(req_to_token_pool, "req_to_token", None) is not None
            and self.graph_decode_refusal(bs=bs, req_to_token_pool=req_to_token_pool)
            is None
        )

    def prepare_graph_decode_in_graph(
        self,
        forward_batch: ForwardBatch,
        *,
        req_to_token_pool,
        runner_ids=None,
        full_band_labels: torch.Tensor,
    ) -> None:
        """Graph-capturable decode preparation ahead of shared_read_done."""
        bs = int(forward_batch.batch_size)
        if bs <= 0:
            return
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            self._graph_buffers_frozen = True
        state_id_v2p = None
        if runner_ids is not None and hasattr(req_to_token_pool, "state_sub_pool"):
            sp = runner_ids.state_ids(req_to_token_pool.state_sub_pool)
            state_id_v2p = getattr(sp, "read_v2p", None)
        assert self._req_domain_table is not None
        assert self._req_unverif_table is not None
        launch_state_canary_prepare_graph_decode_kernel(
            req_pool_indices=forward_batch.req_pool_indices[:bs],
            req_to_mamba=req_to_token_pool.req_index_to_mamba_index_mapping,
            state_id_v2p=state_id_v2p,
            req_to_token=req_to_token_pool.req_to_token,
            seq_lens=forward_batch.seq_lens[:bs],
            out_cache_loc=forward_batch.out_cache_loc,
            input_ids=forward_batch.input_ids,
            positions=forward_batch.positions,
            canary_buf=full_band_labels,
            req_domain_table=self._req_domain_table,
            req_unverif_table=self._req_unverif_table,
            enable_flag=self._enable_graph_state_canary,
            role_hash=self.role_hash,
            out_req_indices=self._work_req_indices[:bs],
            out_phys_slots=self._work_phys_slots[:bs],
            out_pre_tags=self._work_pre_tags[:bs],
            out_post_tags=self._work_post_tags[:bs],
            out_post_kv_slots=self._work_post_kv_slots[:bs],
            out_seq_lens=self._work_seq_lens[:bs],
            out_domain_hashes=self._dev_stage[0, :bs],
            out_active_mask=self._work_active_mask[:bs],
        )

    def verify_graph_decode_in_graph(self, bs: int) -> None:
        """Graph-capturable read-only state verification before model.forward."""
        if bs <= 0:
            return
        src_idx = STATE_SOURCE_INDEX[normalize_state_source("decode_pre_forward")]
        use_ring = self._violation_log is not None
        launch_state_canary_verify_kernel(
            records=self.records,
            slots=self._work_phys_slots[:bs],
            expected_prefix_tags=self._work_pre_tags[:bs],
            entry_table=self._entry_table,
            shard_layout_hash=self.shard_layout_hash,
            violation_ring=(self._violation_log.violation_ring if use_ring else None),
            violation_write_index=(
                self._violation_log.violation_write_index if use_ring else None
            ),
            verified_counter=self._verified_counter,
            kernel_run_counter=self._kernel_run_counter,
            async_outcomes_row=self._async_outcomes[src_idx],
            kernel_kind=CanaryLaunchTag.STATE_VERIFY,
            entry_digests_scratch=self._async_entry_scratch[
                : bs * self._entry_table.num_digest_chunks
            ],
            slot_done=self._graph_slot_done[0, :bs],
        )

    def seal_graph_decode_in_graph(
        self, bs: int, *, full_band_labels: torch.Tensor
    ) -> None:
        """Graph-capturable post-forward state sealing using precomputed post-tags."""
        if bs <= 0:
            return
        launch_state_canary_seal_kernel(
            records=self.records,
            slots=self._work_phys_slots[:bs],
            expected_prefix_tags=self._work_post_tags[:bs],
            entry_table=self._entry_table,
            shard_layout_hash=self.shard_layout_hash,
            violation_ring=(
                self._violation_log.violation_ring
                if self._violation_log is not None
                else None
            ),
            violation_write_index=(
                self._violation_log.violation_write_index
                if self._violation_log is not None
                else None
            ),
            sealed_counter=self._sealed_counter,
            entry_digests_scratch=self._async_entry_scratch[
                : bs * self._entry_table.num_digest_chunks
            ],
            slot_done=self._graph_slot_done[1, :bs],
        )

    def _sync_graph_req_domains(
        self, forward_batch: ForwardBatch, info: StateCanaryBatchInfo, bs: int
    ) -> None:
        assert self._req_domain_table is not None
        assert self._req_unverif_table is not None
        num_rows = int(self._req_domain_table.shape[0])
        rpis = info.req_pool_indices_list
        if rpis is None or len(rpis) < bs or any(r is None for r in rpis[:bs]):
            rpis_resolved = [
                int(x)
                for x in forward_batch.req_pool_indices[:bs].detach().cpu().tolist()
            ]
        else:
            rpis_resolved = [int(x) for x in rpis[:bs]]
        doms = (
            info.domain_hashes_list[:bs]
            if info.domain_hashes_list is not None
            else info.domain_hashes_cpu[:bs].tolist()
        )
        unvs = (
            info.unverifiable_list[:bs]
            if info.unverifiable_list is not None
            else info.unverifiable_mask_cpu[:bs].tolist()
        )
        upd_slots: list[int] = []
        upd_doms: list[int] = []
        upd_unvs: list[int] = []
        host_doms = self._host_req_domains
        host_unvs = self._host_req_unverifs
        for rpi, dom, unv in zip(rpis_resolved, doms, unvs, strict=True):
            if rpi <= 0 or rpi >= num_rows:
                continue
            dom_i = int(dom)
            unv_i = 1 if unv else 0
            # Diff-cached: only write GPU when this req_pool_idx's domain or
            # unverifiable flag actually changed since last sync (zero H2D on
            # steady-state decode even for LoRA/multimodal requests!).
            if host_doms[rpi] == dom_i and host_unvs[rpi] == unv_i:
                continue
            host_doms[rpi] = dom_i
            host_unvs[rpi] = unv_i
            upd_slots.append(rpi)
            upd_doms.append(dom_i)
            upd_unvs.append(unv_i)
            if dom_i != _DEFAULT_SHARING_DOMAIN_HASH or unv_i != 0:
                self._non_default_req_slots.add(rpi)
            else:
                self._non_default_req_slots.discard(rpi)
        if upd_slots:
            n_upd = len(upd_slots)
            if n_upd <= self._stage_cap:
                ring_slot = self._acquire_stage()
                pnp = self._pinned_ring_np[ring_slot]
                pnp[0, :n_upd] = upd_slots
                pnp[1, :n_upd] = upd_doms
                pnp[2, :n_upd] = upd_unvs
                self._copy_stage(
                    ring_slot,
                    self._dev_stage[:3, :n_upd],
                    self._pinned_ring[ring_slot, :3, :n_upd],
                )
                idx_t = self._dev_stage[0, :n_upd]
                self._req_domain_table.index_copy_(0, idx_t, self._dev_stage[1, :n_upd])
                self._req_unverif_table.index_copy_(
                    0, idx_t, self._dev_stage[2, :n_upd].to(torch.uint8)
                )
            else:
                idx_t = torch.tensor(upd_slots, dtype=torch.int64, device=self.device)
                self._req_domain_table.index_copy_(
                    0,
                    idx_t,
                    torch.tensor(upd_doms, dtype=torch.int64, device=self.device),
                )
                self._req_unverif_table.index_copy_(
                    0,
                    idx_t,
                    torch.tensor(upd_unvs, dtype=torch.uint8, device=self.device),
                )

    def prepare_before_graph_decode_replay(
        self,
        forward_batch: ForwardBatch,
        *,
        req_to_token_pool,
        runner_ids=None,
        full_band_labels: Optional[torch.Tensor] = None,
    ) -> None:
        """Ultra-lightweight host hook before replaying a decode CUDA graph that
        already captured state-canary prepare, verify, and working-slot seal."""
        self._prepared_forward = None
        self._last_sealed_working_slots = None
        self._last_sealed_req_indices = None
        self._last_sealed_raw = None
        self._graph_replay_pending = None
        if (
            not self._init_finished
            or forward_batch.forward_mode.is_idle()
            or not forward_batch.forward_mode.is_decode()
        ):
            return
        info: Optional[StateCanaryBatchInfo] = getattr(
            forward_batch, "state_canary_batch_info", None
        )
        if info is None or info.batch_size <= 0:
            return
        bs = min(int(forward_batch.batch_size), info.batch_size)
        if bs <= 0:
            return
        if (
            self._non_default_req_slots
            or info.has_unverifiable
            or info.all_default_domain is not True
        ):
            self._sync_graph_req_domains(forward_batch, info, bs)

        track_indices = getattr(forward_batch, "mamba_track_indices", None)
        track_mask = getattr(forward_batch, "mamba_track_mask", None)
        has_any_track = (
            track_mask is not None
            and track_indices is not None
            and (info.has_any_track is not False)
        )
        if not has_any_track:
            self._graph_replay_pending = (
                id(forward_batch),
                bs,
                None,
                None,
                None,
                None,
                None,
                False,
                False,
            )
            return

        # Rare decode boundary step writing a ping-pong track checkpoint:
        # snapshot track slot & boundary KV slot before graph replay.
        req_indices = self._owned_int64(forward_batch.req_pool_indices[:bs])
        full_slice = bs == info.batch_size
        has_unverif = (
            info.has_unverifiable
            if full_slice and info.has_unverifiable is not None
            else bool(info.unverifiable_mask_cpu[:bs].any().item())
        )
        if has_unverif:
            unverif = info.unverifiable_mask_cpu[:bs].to(
                device=self.device, non_blocking=True
            )
            active_req = (req_indices > 0) & (~unverif)
        else:
            active_req = req_indices > 0
        track_phys = self._owned_int64(
            self._physical_state_slots(
                track_indices[:bs],
                req_to_token_pool=req_to_token_pool,
                runner_ids=runner_ids,
            )
        )
        if info.track_tags_cpu is None:
            cpu_missing_track = True
        elif full_slice and info.has_missing_track is not None:
            cpu_missing_track = info.has_missing_track
        else:
            cpu_missing_track = bool(
                ((info.track_tags_cpu[:bs] == 0) & (~info.unverifiable_mask_cpu[:bs]))
                .any()
                .item()
            )
        seq_lens = (
            forward_batch.seq_lens[:bs].to(torch.int64) if cpu_missing_track else None
        )
        domain_dev = (
            info.domain_hashes_cpu[:bs].to(device=self.device, non_blocking=True)
            if cpu_missing_track and full_band_labels is not None
            else None
        )
        track_kv_slots = (
            self._snapshot_post_kv_slots(
                forward_batch,
                bs=bs,
                req_indices=req_indices,
                seq_lens=seq_lens,
                active_mask=active_req
                & track_mask[:bs].to(torch.bool)
                & (seq_lens > 0),
                req_to_token_pool=req_to_token_pool,
            )
            if cpu_missing_track
            and full_band_labels is not None
            and seq_lens is not None
            else None
        )
        self._graph_replay_pending = (
            id(forward_batch),
            bs,
            active_req,
            track_phys,
            track_kv_slots,
            domain_dev,
            seq_lens,
            cpu_missing_track,
            True,
        )

    def has_pending_graph_decode_replay(self, forward_batch: ForwardBatch) -> bool:
        return self._graph_replay_pending is not None and self._graph_replay_pending[
            0
        ] == id(forward_batch)

    def complete_after_graph_decode_replay(
        self,
        forward_batch: ForwardBatch,
        *,
        full_band_labels: Optional[torch.Tensor] = None,
    ) -> None:
        """Accounting + optional ping-pong track seal after decode graph replay."""
        pending = self._graph_replay_pending
        self._graph_replay_pending = None
        self._last_sealed_working_slots = None
        self._last_sealed_req_indices = None
        self._last_sealed_raw = None
        if pending is None or pending[0] != id(forward_batch):
            return
        (
            _bid,
            bs,
            active_req,
            track_phys,
            track_kv_slots,
            domain_dev,
            seq_lens,
            cpu_missing_track,
            has_any_track,
        ) = pending
        self.submitted_verifies_by_source["decode_pre_forward"] += bs
        self.submitted_seals_by_source["forward_working"] += bs
        if self._metrics_sink is not None:
            self._metrics_sink.record_state_check(
                source="decode_pre_forward", kind="submitted", count=bs
            )
            self._metrics_sink.record_state_check(
                source="forward_working", kind="submitted", count=bs
            )
        self._last_sealed_raw = (
            self._work_phys_slots[:bs],
            self._work_req_indices[:bs],
            self._work_post_tags[:bs],
        )
        if not has_any_track or track_phys is None or active_req is None:
            return
        info: Optional[StateCanaryBatchInfo] = getattr(
            forward_batch, "state_canary_batch_info", None
        )
        track_mask = getattr(forward_batch, "mamba_track_mask", None)
        if info is None or track_mask is None:
            return
        mask_bs = track_mask[:bs].to(torch.bool) & active_req
        if info.track_tags_cpu is not None:
            track_tags = info.track_tags_cpu[:bs].to(
                device=self.device, non_blocking=True
            )
        else:
            track_tags = torch.zeros(bs, dtype=torch.int64, device=self.device)
        if cpu_missing_track:
            if seq_lens is None:
                seq_lens = forward_batch.seq_lens[:bs].to(torch.int64)
            need_gpu_track = (track_tags == 0) & mask_bs & (seq_lens > 0)
            if track_kv_slots is not None and full_band_labels is not None:
                if domain_dev is None:
                    domain_dev = info.domain_hashes_cpu[:bs].to(
                        device=self.device, non_blocking=True
                    )
                gpu_track_tags = self._derive_tags_from_slots(
                    kv_slots=track_kv_slots,
                    boundary_lens=seq_lens,
                    domain_hashes=domain_dev,
                    active_mask=need_gpu_track,
                    full_band_labels=full_band_labels,
                )
                track_tags = torch.where(need_gpu_track, gpu_track_tags, track_tags)
            else:
                track_tags = torch.where(
                    need_gpu_track, STATE_TAG_MISSING_EVIDENCE, track_tags
                )
        track_tags = torch.where(mask_bs, track_tags, 0)
        self.seal_slots(track_phys, track_tags, source="forward_track")

    @property
    def init_finished(self) -> bool:
        return self._init_finished

    def _as_contig_int64(self, t: torch.Tensor) -> torch.Tensor:
        if t.device == self.device and t.dtype == torch.int64 and t.is_contiguous():
            return t
        return t.to(device=self.device, dtype=torch.int64).contiguous()

    def _owned_int64(self, t: torch.Tensor) -> torch.Tensor:
        if t.device != self.device or t.dtype != torch.int64:
            return t.to(device=self.device, dtype=torch.int64)
        return t.clone()

    def seal_slots(
        self,
        slots: torch.Tensor,
        expected_prefix_tags: torch.Tensor,
        *,
        source: str = "forward",
    ) -> None:
        """Compute XXH64 digests for ``slots`` and store ``(prefix_tag, digest)``.

        Must be called ONLY after a genuine forward state write (or explicit
        fake-transfer warmup), never on PD receive, CoW restore, or retraction
        restore.
        """
        slots_dev = self._as_contig_int64(slots)
        tags_dev = self._as_contig_int64(expected_prefix_tags)
        n_slots = int(slots_dev.numel())
        if n_slots == 0:
            return
        is_forward = source in ("forward_working", "forward_track")
        seal_slot_done: Optional[torch.Tensor] = None
        if is_forward and n_slots <= int(self._graph_slot_done.shape[1]):
            seal_slot_done = self._graph_slot_done[1, :n_slots]
        elif (not is_forward) and n_slots <= int(self._sync_slot_done.shape[0]):
            seal_slot_done = self._sync_slot_done[:n_slots]
        launch_state_canary_seal_kernel(
            records=self.records,
            slots=slots_dev,
            expected_prefix_tags=tags_dev,
            entry_table=self._entry_table,
            shard_layout_hash=self.shard_layout_hash,
            violation_ring=(
                self._violation_log.violation_ring
                if self._violation_log is not None
                else None
            ),
            violation_write_index=(
                self._violation_log.violation_write_index
                if self._violation_log is not None
                else None
            ),
            sealed_counter=self._sealed_counter,
            entry_digests_scratch=self._get_entry_scratch(
                n_slots, sync=(not is_forward)
            ),
            slot_done=seal_slot_done,
        )
        self.submitted_seals_by_source[source] += n_slots
        if self._metrics_sink is not None:
            self._metrics_sink.record_state_check(
                source=source, kind="submitted", count=n_slots
            )

    def verify_slots(
        self,
        slots: torch.Tensor,
        expected_prefix_tags: torch.Tensor,
        *,
        source: str,
        sync: bool = True,
        raise_on_failure: Optional[bool] = None,
    ) -> list[StateCanaryFailure]:
        """Strictly read-only verification of ``records[slots]`` and live state bytes."""
        slots_dev = self._as_contig_int64(slots)
        tags_dev = self._as_contig_int64(expected_prefix_tags)
        n = int(slots_dev.numel())
        if n == 0:
            return []

        if sync:
            sync_dev, sync_pin, sync_slot_done = self._get_sync_verify_scratch(n)
            out_fail: Optional[torch.Tensor] = sync_dev[0]
            out_stored_tags: Optional[torch.Tensor] = sync_dev[1]
            out_stored_digests: Optional[torch.Tensor] = sync_dev[2]
            out_actual_digests: Optional[torch.Tensor] = sync_dev[3]
            async_outcomes_row: Optional[torch.Tensor] = None
        else:
            sync_pin = None
            sync_slot_done = (
                self._graph_slot_done[0, :n]
                if n <= int(self._graph_slot_done.shape[1])
                else None
            )
            out_fail = None
            out_stored_tags = None
            out_stored_digests = None
            out_actual_digests = None
            src_idx = STATE_SOURCE_INDEX[normalize_state_source(source)]
            async_outcomes_row = self._async_outcomes[src_idx]

        # Synchronous calls return structured StateCanaryFailure objects and
        # report directly under kind="state"; omit the shared GPU violation ring
        # on sync=True so later ring polls do not count the same failure twice
        # under kind="gpu_slot". Async calls rely on the shared ring exclusively.
        use_ring = (not sync) and self._violation_log is not None
        launch_state_canary_verify_kernel(
            records=self.records,
            slots=slots_dev,
            expected_prefix_tags=tags_dev,
            entry_table=self._entry_table,
            shard_layout_hash=self.shard_layout_hash,
            out_fail_bits=out_fail,
            out_stored_tags=out_stored_tags,
            out_stored_digests=out_stored_digests,
            out_actual_digests=out_actual_digests,
            violation_ring=(self._violation_log.violation_ring if use_ring else None),
            violation_write_index=(
                self._violation_log.violation_write_index if use_ring else None
            ),
            verified_counter=self._verified_counter,
            kernel_run_counter=self._kernel_run_counter,
            async_outcomes_row=async_outcomes_row,
            kernel_kind=CanaryLaunchTag.STATE_VERIFY,
            entry_digests_scratch=self._get_entry_scratch(n, sync=sync),
            slot_done=sync_slot_done,
        )
        self.submitted_verifies_by_source[source] += n
        if self._metrics_sink is not None:
            self._metrics_sink.record_state_check(
                source=source, kind="submitted", count=n
            )
        if not sync:
            return []

        if self._sync_verify_event is not None and sync_pin is not None:
            sync_pin[0].copy_(out_fail, non_blocking=True)
            sync_pin[1].copy_(slots_dev, non_blocking=True)
            sync_pin[2].copy_(tags_dev, non_blocking=True)
            self._sync_verify_event.record(torch.cuda.current_stream(self.device))
            self._sync_verify_event.synchronize()
            fail_list = sync_pin[0].tolist()
            slots_list = sync_pin[1].tolist()
            expected_list = sync_pin[2].tolist()
        else:
            fail_list = out_fail.detach().cpu().tolist()
            slots_list = slots_dev.detach().cpu().tolist()
            expected_list = tags_dev.detach().cpu().tolist()
        num_slots = int(self.records.shape[0])

        passed = 0
        failed = 0
        for s, t, f in zip(slots_list, expected_list, fail_list, strict=True):
            active = 0 < s < num_slots and t != 0 and t != STATE_TAG_MISSING_EVIDENCE
            if f != 0:
                failed += 1
            elif active:
                passed += 1
        skipped = n - passed - failed
        if self._metrics_sink is not None:
            if passed > 0:
                self._metrics_sink.record_state_check(
                    source=source, kind="verified", count=passed
                )
            if failed > 0:
                self._metrics_sink.record_state_check(
                    source=source, kind="failed", count=failed
                )
            if skipped > 0:
                self._metrics_sink.record_state_check(
                    source=source, kind="skipped", count=skipped
                )

        if not any(fail_list):
            return []

        stored_tags_list = out_stored_tags.detach().cpu().tolist()
        stored_digests_list = out_stored_digests.detach().cpu().tolist()
        actual_digests_list = out_actual_digests.detach().cpu().tolist()

        failures: list[StateCanaryFailure] = []
        for batch_index, (slot, fail_bits, s_tag, e_tag, s_dig, a_dig) in enumerate(
            zip(
                slots_list,
                fail_list,
                stored_tags_list,
                expected_list,
                stored_digests_list,
                actual_digests_list,
                strict=True,
            )
        ):
            if fail_bits == 0:
                continue
            failures.append(
                StateCanaryFailure(
                    batch_index=batch_index,
                    slot_idx=int(slot),
                    fail_reason=FailReason(int(fail_bits)),
                    stored_tag=int(s_tag),
                    expected_tag=int(e_tag),
                    stored_digest=int(s_dig),
                    actual_digest=int(a_dig),
                    source=source,
                )
            )
        self.failure_count += len(failures)
        if self._metrics_sink is not None and failures:
            self._metrics_sink.record_violation(
                runner="target", kind="state", count=len(failures)
            )
        messages = [f.format_message() for f in failures]
        should_raise = (
            self.mode is CanaryMode.RAISE
            if raise_on_failure is None
            else raise_on_failure
        )
        if should_raise:
            raise StateCanaryError("\n".join(messages))
        for msg in messages:
            logger.warning(msg)
        return failures

    def verify_req_at_boundary(
        self,
        req: Req,
        *,
        slot: int | torch.Tensor,
        boundary_len: int,
        source: str,
        require_verifiable: Optional[bool] = None,
        raise_on_failure: Optional[bool] = None,
    ) -> list[StateCanaryFailure]:
        """Read-only boundary verification for one request against its CPU tokens."""
        mandatory = (
            self.mode is CanaryMode.RAISE
            if require_verifiable is None
            else require_verifiable
        )
        tag = compute_req_expected_prefix_tag(
            req,
            boundary_len=boundary_len,
            role=self.role,
            require_verifiable=mandatory,
        )
        if tag is None:
            self.unverifiable_count += 1
            return []
        slot_tensor = (
            slot.reshape(1).to(device=self.device, dtype=torch.int64)
            if torch.is_tensor(slot)
            else torch.tensor([int(slot)], dtype=torch.int64, device=self.device)
        )
        tag_tensor = torch.tensor([int(tag)], dtype=torch.int64, device=self.device)
        return self.verify_slots(
            slot_tensor,
            tag_tensor,
            source=source,
            sync=True,
            raise_on_failure=raise_on_failure,
        )

    def seal_req_at_boundary(
        self,
        req: Req,
        *,
        slot: int | torch.Tensor,
        boundary_len: int,
        source: str = "forward",
        require_verifiable: Optional[bool] = None,
    ) -> bool:
        """Seal one request's state slot at ``boundary_len`` using CPU tokens."""
        mandatory = (
            self.mode is CanaryMode.RAISE
            if require_verifiable is None
            else require_verifiable
        )
        tag = compute_req_expected_prefix_tag(
            req,
            boundary_len=boundary_len,
            role=self.role,
            require_verifiable=mandatory,
        )
        if tag is None:
            self.unverifiable_count += 1
            return False
        slot_tensor = (
            slot.reshape(1).to(device=self.device, dtype=torch.int64)
            if torch.is_tensor(slot)
            else torch.tensor([int(slot)], dtype=torch.int64, device=self.device)
        )
        tag_tensor = torch.tensor([int(tag)], dtype=torch.int64, device=self.device)
        self.seal_slots(slot_tensor, tag_tensor, source=source)
        return True

    def build_batch_info(self, batch: ScheduleBatch) -> StateCanaryBatchInfo:
        """Snapshot per-req sharing domains and CPU-computable boundary tags."""
        reqs = batch.reqs
        bs = len(reqs)
        domain_hashes: list[int] = []
        unverifiable: list[bool] = []
        req_pool_indices_list: list[Optional[int]] = []
        pre_tags: list[int] = []
        post_tags: list[int] = []
        track_tags: Optional[list[int]] = None

        is_extend = batch.forward_mode.is_extend()
        is_decode = batch.forward_mode.is_decode()
        track_mask_cpu = batch.mamba_prefill_track_mask_cpu if is_extend else None
        has_track_mask = track_mask_cpu is not None and len(track_mask_cpu) >= bs
        # Ordinary decode freezes the allocator-filtered mask at launch. Only a
        # complete mask can rule out a checkpoint without reading device memory.
        has_any_track = False if batch.mamba_track_mask is None else None
        if has_track_mask:
            has_any_track = any(track_mask_cpu[:bs])
        elif is_decode and batch.decode_tracking is not None:
            boundaries = batch.decode_tracking.boundaries
            if boundaries is not None and len(boundaries.mask) == bs:
                has_any_track = any(boundaries.mask)

        # Decode derives working and checkpoint tags from the GPU labels.
        if is_decode and self._graph_buffers_frozen:
            all_default_domain = True
            has_unverif_any = False
            for req in reqs:
                dom_hash, is_unverif = extract_req_sharing_domain(req)
                domain_hashes.append(dom_hash)
                unverifiable.append(is_unverif)
                kv = getattr(req, "kv", None)
                rpi = (
                    getattr(kv, "req_pool_idx", None)
                    if kv is not None
                    else getattr(req, "req_pool_idx", None)
                )
                req_pool_indices_list.append(int(rpi) if rpi is not None else None)
                if dom_hash != _DEFAULT_SHARING_DOMAIN_HASH:
                    all_default_domain = False
                if is_unverif:
                    if self.mode is CanaryMode.RAISE:
                        raise StateCanaryUnverifiableError(
                            f"kv-canary: request rid={getattr(req, 'rid', '?')} uses "
                            "raw input_embeds under mandatory state canary mode"
                        )
                    self.unverifiable_count += 1
                    has_unverif_any = True
            zeros = [0] * bs
            has_active = (not has_unverif_any) or (not all(unverifiable))
            return StateCanaryBatchInfo(
                batch_size=bs,
                domain_hashes_list=domain_hashes,
                unverifiable_list=unverifiable,
                req_pool_indices_list=req_pool_indices_list,
                pre_tags_list=zeros,
                post_tags_list=zeros,
                track_tags_list=None,
                all_default_domain=all_default_domain,
                has_unverifiable=has_unverif_any,
                has_missing_pre=has_active,
                all_missing_pre=has_active,
                has_missing_post=has_active,
                all_missing_post=has_active,
                has_missing_track=True,
                has_any_track=has_any_track,
            )

        seq_lens_cpu = (
            batch.seq_lens_cpu.tolist() if batch.seq_lens_cpu is not None else [0] * bs
        )
        extend_prefix_lens = None
        if is_extend:
            prefix_lens_attr = getattr(batch, "prefix_lens", None)
            if prefix_lens_attr is not None:
                extend_prefix_lens = prefix_lens_attr
            else:
                extend_prefix_lens = getattr(batch, "extend_prefix_lens", None)
        if has_track_mask:
            track_tags = []

        all_default_domain = True
        for i, req in enumerate(reqs):
            dom_hash, is_unverif = extract_req_sharing_domain(req)
            domain_hashes.append(dom_hash)
            unverifiable.append(is_unverif)
            kv = getattr(req, "kv", None)
            rpi = (
                getattr(kv, "req_pool_idx", None)
                if kv is not None
                else getattr(req, "req_pool_idx", None)
            )
            req_pool_indices_list.append(int(rpi) if rpi is not None else None)
            if dom_hash != _DEFAULT_SHARING_DOMAIN_HASH:
                all_default_domain = False
            if is_unverif:
                if self.mode is CanaryMode.RAISE:
                    raise StateCanaryUnverifiableError(
                        f"kv-canary: request rid={getattr(req, 'rid', '?')} uses "
                        "raw input_embeds under mandatory state canary mode"
                    )
                self.unverifiable_count += 1
                pre_tags.append(0)
                post_tags.append(0)
                if track_tags is not None:
                    track_tags.append(0)
                continue

            avail_tokens = len(req.origin_input_ids) + len(req.output_ids)
            seq_end = int(seq_lens_cpu[i]) if i < len(seq_lens_cpu) else 0
            if is_extend:
                pre_len = (
                    int(extend_prefix_lens[i])
                    if extend_prefix_lens is not None and i < len(extend_prefix_lens)
                    else 0
                )
            elif is_decode:
                pre_len = max(0, seq_end - 1)
            else:
                pre_len = 0

            pre_tags.append(
                self._try_cpu_tag(req, pre_len, dom_hash, avail_tokens)
                if pre_len > 0
                else 0
            )
            # Advance req.canary_prefix monotonically: when an extend request
            # checkpoints an intermediate boundary (0 < track_boundary < seq_end),
            # evaluate track_boundary BEFORE seq_end so ExpectedPrefix never
            # rewinds and re-hashes [0, track_boundary) + [track_boundary, seq_end).
            track_boundary = 0
            if track_tags is not None and track_mask_cpu[i]:
                track_boundary = (
                    int(req.kv.mamba_last_track_seqlen)
                    if is_extend and req.kv.mamba_last_track_seqlen is not None
                    else seq_end
                )
            if track_tags is not None and 0 < track_boundary < seq_end:
                t_tag = self._try_cpu_tag(req, track_boundary, dom_hash, avail_tokens)
                p_tag = (
                    self._try_cpu_tag(req, seq_end, dom_hash, avail_tokens)
                    if seq_end > 0
                    else 0
                )
                post_tags.append(p_tag)
                track_tags.append(t_tag)
            else:
                p_tag = (
                    self._try_cpu_tag(req, seq_end, dom_hash, avail_tokens)
                    if seq_end > 0
                    else 0
                )
                post_tags.append(p_tag)
                if track_tags is not None:
                    if track_boundary == seq_end:
                        track_tags.append(p_tag)
                    elif track_boundary > 0:
                        track_tags.append(
                            self._try_cpu_tag(
                                req, track_boundary, dom_hash, avail_tokens
                            )
                        )
                    else:
                        track_tags.append(0)

        has_unverif_any = any(unverifiable)
        has_missing_pre = any(
            (not u) and (t == 0) for u, t in zip(unverifiable, pre_tags, strict=True)
        )
        all_missing_pre = has_missing_pre and all(
            u or (t == 0) for u, t in zip(unverifiable, pre_tags, strict=True)
        )
        has_missing_post = any(
            (not u) and (t == 0) for u, t in zip(unverifiable, post_tags, strict=True)
        )
        all_missing_post = has_missing_post and all(
            u or (t == 0) for u, t in zip(unverifiable, post_tags, strict=True)
        )
        has_missing_track = (
            False
            if (has_track_mask and not has_any_track)
            else (
                True
                if track_tags is None
                else any(
                    (not u) and (t == 0)
                    for u, t in zip(unverifiable, track_tags, strict=True)
                )
            )
        )
        return StateCanaryBatchInfo(
            batch_size=bs,
            domain_hashes_list=domain_hashes,
            unverifiable_list=unverifiable,
            req_pool_indices_list=req_pool_indices_list,
            pre_tags_list=pre_tags,
            post_tags_list=post_tags,
            track_tags_list=track_tags,
            all_default_domain=all_default_domain,
            has_unverifiable=has_unverif_any,
            has_missing_pre=has_missing_pre,
            all_missing_pre=all_missing_pre,
            has_missing_post=has_missing_post,
            all_missing_post=all_missing_post,
            has_missing_track=has_missing_track,
            has_any_track=has_any_track,
        )

    def _try_cpu_tag(
        self, req: Req, boundary_len: int, domain_hash: int, avail_tokens: int
    ) -> int:
        if boundary_len <= 0 or boundary_len > avail_tokens:
            return 0
        prefix = getattr(req, "canary_prefix", None)
        if prefix is None:
            prefix = ExpectedPrefix()
            if hasattr(req, "canary_prefix"):
                req.canary_prefix = prefix
        chain_hash = prefix.through(req.origin_input_ids, req.output_ids, boundary_len)
        if chain_hash is None:
            return 0
        return compute_state_prefix_tag(
            chain_hash=chain_hash,
            seq_len=boundary_len,
            domain_hash=domain_hash,
            role_hash=self.role_hash,
        )

    def _physical_state_slots(
        self,
        logical_slots: torch.Tensor,
        *,
        req_to_token_pool,
        runner_ids=None,
    ) -> torch.Tensor:
        if runner_ids is not None and hasattr(req_to_token_pool, "state_sub_pool"):
            return (
                runner_ids.state_ids(req_to_token_pool.state_sub_pool)
                .ids(logical_slots)
                .to(torch.int64)
            )
        return logical_slots.to(torch.int64)

    def _gather_boundary_kv_slots(
        self,
        *,
        req_pool_indices: torch.Tensor,
        boundary_lens: torch.Tensor,
        active_mask: torch.Tensor,
        req_to_token_pool,
    ) -> torch.Tensor:
        table = req_to_token_pool.req_to_token
        max_req = int(table.shape[0]) - 1
        max_col = int(table.shape[1]) - 1
        safe_req = torch.where(
            active_mask,
            req_pool_indices.clamp(min=0, max=max_req),
            torch.zeros_like(req_pool_indices),
        )
        safe_pos = torch.where(
            active_mask,
            (boundary_lens - 1).clamp(min=0, max=max_col),
            torch.zeros_like(boundary_lens),
        )
        raw = table[safe_req, safe_pos].to(torch.int64)
        in_bounds = (
            active_mask
            & (req_pool_indices > 0)
            & (req_pool_indices <= max_req)
            & (boundary_lens > 0)
            & (boundary_lens <= max_col + 1)
        )
        return torch.where(in_bounds, raw, torch.zeros_like(raw))

    def _derive_tags_from_slots(
        self,
        *,
        kv_slots: torch.Tensor,
        boundary_lens: torch.Tensor,
        domain_hashes: torch.Tensor,
        active_mask: torch.Tensor,
        full_band_labels: torch.Tensor,
    ) -> torch.Tensor:
        bs = int(kv_slots.numel())
        out_tags = torch.zeros(bs, dtype=torch.int64, device=self.device)
        if bs == 0:
            return out_tags
        launch_state_canary_derive_tags_from_labels_kernel(
            canary_buf=full_band_labels,
            kv_slots=kv_slots.to(torch.int64),
            seq_lens=boundary_lens.to(torch.int64),
            domain_hashes=domain_hashes.to(torch.int64),
            active_mask=active_mask.to(torch.bool),
            role_hash=self.role_hash,
            out_tags=out_tags,
        )
        return out_tags

    def _derive_tags_from_full_labels(
        self,
        *,
        req_pool_indices: torch.Tensor,
        boundary_lens: torch.Tensor,
        domain_hashes: torch.Tensor,
        active_mask: torch.Tensor,
        req_to_token_pool,
        full_band_labels: torch.Tensor,
    ) -> torch.Tensor:
        kv_slots = self._gather_boundary_kv_slots(
            req_pool_indices=req_pool_indices,
            boundary_lens=boundary_lens,
            active_mask=active_mask,
            req_to_token_pool=req_to_token_pool,
        )
        return self._derive_tags_from_slots(
            kv_slots=kv_slots,
            boundary_lens=boundary_lens,
            domain_hashes=domain_hashes,
            active_mask=active_mask,
            full_band_labels=full_band_labels,
        )

    def _snapshot_post_kv_slots(
        self,
        forward_batch: ForwardBatch,
        *,
        bs: int,
        req_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        active_mask: torch.Tensor,
        req_to_token_pool,
    ) -> Optional[torch.Tensor]:
        if not forward_batch.forward_mode.is_extend():
            out_loc = getattr(forward_batch, "out_cache_loc", None)
            if out_loc is not None and int(out_loc.numel()) >= bs:
                return self._owned_int64(out_loc[:bs])
        return self._gather_boundary_kv_slots(
            req_pool_indices=req_indices,
            boundary_lens=seq_lens,
            active_mask=active_mask,
            req_to_token_pool=req_to_token_pool,
        )

    def _compute_track_lens(
        self, forward_batch: ForwardBatch, *, bs: int, seq_lens: torch.Tensor
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_extend():
            aligned = forward_batch.mamba_track_aligned_lens()
            if aligned is not None and forward_batch.extend_prefix_lens is not None:
                return forward_batch.extend_prefix_lens[:bs].to(torch.int64) + aligned[
                    :bs
                ].to(torch.int64)
            return torch.zeros(bs, dtype=torch.int64, device=self.device)
        return seq_lens

    def verify_before_forward(
        self,
        forward_batch: ForwardBatch,
        *,
        req_to_token_pool,
        runner_ids=None,
        full_band_labels: Optional[torch.Tensor] = None,
    ) -> None:
        """Async GPU read-only verification before ``model.forward`` consumes state.

        Snapshots all scheduler-shared state slot indices and any needed boundary
        KV slots before ``shared_read_done`` can release shared tables."""
        self._prepared_forward = None
        self._last_sealed_working_slots = None
        self._last_sealed_req_indices = None
        self._last_sealed_raw = None
        if (
            not self._init_finished
            or forward_batch.forward_mode.is_idle()
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return
        info: Optional[StateCanaryBatchInfo] = getattr(
            forward_batch, "state_canary_batch_info", None
        )
        if info is None or info.batch_size <= 0:
            return
        bs = min(int(forward_batch.batch_size), info.batch_size)
        if bs <= 0:
            return

        full_slice = bs == info.batch_size
        has_unverif = (
            info.has_unverifiable
            if full_slice and info.has_unverifiable is not None
            else bool(info.unverifiable_mask_cpu[:bs].any().item())
        )
        cpu_missing_pre = (
            info.has_missing_pre
            if full_slice and info.has_missing_pre is not None
            else bool(
                ((info.pre_tags_cpu[:bs] == 0) & (~info.unverifiable_mask_cpu[:bs]))
                .any()
                .item()
            )
        )
        cpu_missing_post = (
            info.has_missing_post
            if full_slice and info.has_missing_post is not None
            else bool(
                ((info.post_tags_cpu[:bs] == 0) & (~info.unverifiable_mask_cpu[:bs]))
                .any()
                .item()
            )
        )
        all_missing_pre = (
            info.all_missing_pre
            if full_slice and info.all_missing_pre is not None
            else (
                cpu_missing_pre
                and bool(
                    (info.unverifiable_mask_cpu[:bs] | (info.pre_tags_cpu[:bs] == 0))
                    .all()
                    .item()
                )
            )
        )
        all_missing_post = (
            info.all_missing_post
            if full_slice and info.all_missing_post is not None
            else (
                cpu_missing_post
                and bool(
                    (info.unverifiable_mask_cpu[:bs] | (info.post_tags_cpu[:bs] == 0))
                    .all()
                    .item()
                )
            )
        )

        # Skip track snapshotting and forward_track sealing completely when CPU
        # already knows no request in this batch is writing a track checkpoint.
        track_indices = getattr(forward_batch, "mamba_track_indices", None)
        track_mask = getattr(forward_batch, "mamba_track_mask", None)
        has_any_track = (
            track_mask is not None
            and track_indices is not None
            and (info.has_any_track is not False)
        )

        # Fused CUDA fast path: replaces ~25 eager PyTorch micro-kernels and
        # pageable H2D copies with ONE pinned async H2D copy + ONE 1-CTA kernel.
        req_to_mamba_map = getattr(
            req_to_token_pool, "req_index_to_mamba_index_mapping", None
        )
        req_to_token_tbl = getattr(req_to_token_pool, "req_to_token", None)
        if (
            self.device.type == "cuda"
            and req_to_mamba_map is not None
            and req_to_token_tbl is not None
            and not has_any_track
        ):
            self._ensure_stage_cap(bs)
            need_dom = (cpu_missing_pre or cpu_missing_post) and (
                full_band_labels is not None
            )
            need_cpu_pre = not all_missing_pre
            n_stage_rows = (
                3 if has_unverif else (2 if need_cpu_pre else (1 if need_dom else 0))
            )
            if n_stage_rows > 0:
                ring_slot = self._acquire_stage()
                pnp = self._pinned_ring_np[ring_slot]
                if need_dom:
                    if info.domain_hashes_list is not None:
                        pnp[0, :bs] = info.domain_hashes_list[:bs]
                    else:
                        self._pinned_ring[ring_slot, 0, :bs].copy_(
                            info.domain_hashes_cpu[:bs]
                        )
                if need_cpu_pre:
                    if info.pre_tags_list is not None:
                        pnp[1, :bs] = info.pre_tags_list[:bs]
                    else:
                        self._pinned_ring[ring_slot, 1, :bs].copy_(
                            info.pre_tags_cpu[:bs]
                        )
                if has_unverif:
                    if info.unverifiable_list is not None:
                        pnp[2, :bs] = [
                            1 if u else 0 for u in info.unverifiable_list[:bs]
                        ]
                    else:
                        self._pinned_ring[ring_slot, 2, :bs].copy_(
                            info.unverifiable_mask_cpu[:bs].to(torch.int64)
                        )
                self._copy_stage(
                    ring_slot,
                    self._dev_stage[:n_stage_rows, :bs],
                    self._pinned_ring[ring_slot, :n_stage_rows, :bs],
                )

            state_id_v2p = None
            if runner_ids is not None and hasattr(req_to_token_pool, "state_sub_pool"):
                sp = runner_ids.state_ids(req_to_token_pool.state_sub_pool)
                state_id_v2p = getattr(sp, "read_v2p", None)

            is_ext = bool(forward_batch.forward_mode.is_extend())
            out_req = self._work_req_indices[:bs]
            out_phys = self._work_phys_slots[:bs]
            out_pre = self._work_pre_tags[:bs]
            out_post_kv = self._work_post_kv_slots[:bs]
            out_sl = self._work_seq_lens[:bs]
            out_act = self._work_active_mask[:bs]
            dom_dev = self._dev_stage[0, :bs] if need_dom else None
            cpu_pre_dev = self._dev_stage[1, :bs] if need_cpu_pre else None
            unv_dev = self._dev_stage[2, :bs] if has_unverif else None

            launch_state_canary_prepare_forward_kernel(
                req_pool_indices=forward_batch.req_pool_indices[:bs],
                req_to_mamba=req_to_mamba_map,
                state_id_v2p=state_id_v2p,
                req_to_token=req_to_token_tbl,
                seq_lens=(
                    forward_batch.seq_lens[:bs]
                    if getattr(forward_batch, "seq_lens", None) is not None
                    else None
                ),
                extend_prefix_lens=(
                    forward_batch.extend_prefix_lens[:bs]
                    if is_ext and forward_batch.extend_prefix_lens is not None
                    else None
                ),
                out_cache_loc=(
                    forward_batch.out_cache_loc
                    if (
                        not is_ext
                        and getattr(forward_batch, "out_cache_loc", None) is not None
                    )
                    else None
                ),
                canary_buf=full_band_labels,
                domain_hashes=dom_dev,
                cpu_pre_tags=cpu_pre_dev,
                unverif_mask=unv_dev,
                is_extend=is_ext,
                cpu_missing_pre=cpu_missing_pre,
                need_post_kv_slots=bool(
                    cpu_missing_post and full_band_labels is not None
                ),
                role_hash=self.role_hash,
                out_req_indices=out_req,
                out_phys_slots=out_phys,
                out_pre_tags=out_pre,
                out_post_kv_slots=out_post_kv,
                out_seq_lens=out_sl,
                out_active_mask=out_act,
            )

            self._prepared_forward = _PreparedStateForward(
                batch_id=id(forward_batch),
                bs=bs,
                req_indices=out_req,
                phys_slots=out_phys,
                active_req=out_act,
                track_phys=None,
                post_kv_slots=out_post_kv
                if (cpu_missing_post and full_band_labels is not None)
                else None,
                track_kv_slots=None,
                domain_dev=dom_dev,
                seq_lens=out_sl,
                cpu_missing_post=cpu_missing_post,
                all_missing_post=all_missing_post,
                cpu_missing_track=False,
                has_any_track=False,
                fast_path=True,
            )
            source = "cow_or_extend_pre_forward" if is_ext else "decode_pre_forward"
            self.verify_slots(out_phys, out_pre, source=source, sync=False)
            return

        req_indices = self._owned_int64(forward_batch.req_pool_indices[:bs])
        logical_slots = req_to_token_pool.get_mamba_indices(req_indices)
        phys_slots = self._owned_int64(
            self._physical_state_slots(
                logical_slots,
                req_to_token_pool=req_to_token_pool,
                runner_ids=runner_ids,
            )
        )
        if has_unverif:
            unverif = info.unverifiable_mask_cpu[:bs].to(
                device=self.device, non_blocking=True
            )
            active_req = (req_indices > 0) & (~unverif)
        else:
            active_req = req_indices > 0

        # Pre-snapshot track slots and any boundary KV slots needed by
        # seal_after_forward before shared_read_done fires.
        track_phys = (
            self._owned_int64(
                self._physical_state_slots(
                    track_indices[:bs],
                    req_to_token_pool=req_to_token_pool,
                    runner_ids=runner_ids,
                )
            )
            if has_any_track
            else None
        )
        cpu_missing_track = False
        if track_phys is not None:
            if info.track_tags_cpu is None:
                cpu_missing_track = True
            elif full_slice and info.has_missing_track is not None:
                cpu_missing_track = info.has_missing_track
            else:
                cpu_missing_track = bool(
                    (
                        (info.track_tags_cpu[:bs] == 0)
                        & (~info.unverifiable_mask_cpu[:bs])
                    )
                    .any()
                    .item()
                )

        need_any_gpu_derive = cpu_missing_pre or cpu_missing_post or cpu_missing_track
        seq_lens = (
            forward_batch.seq_lens[:bs].to(torch.int64) if need_any_gpu_derive else None
        )
        domain_dev = (
            info.domain_hashes_cpu[:bs].to(device=self.device, non_blocking=True)
            if need_any_gpu_derive and full_band_labels is not None
            else None
        )

        post_kv_slots = (
            self._snapshot_post_kv_slots(
                forward_batch,
                bs=bs,
                req_indices=req_indices,
                seq_lens=seq_lens,
                active_mask=active_req & (seq_lens > 0),
                req_to_token_pool=req_to_token_pool,
            )
            if cpu_missing_post
            and full_band_labels is not None
            and seq_lens is not None
            else None
        )
        track_kv_slots = None
        if (
            track_phys is not None
            and cpu_missing_track
            and full_band_labels is not None
            and seq_lens is not None
        ):
            track_lens = self._compute_track_lens(
                forward_batch, bs=bs, seq_lens=seq_lens
            )
            track_kv_slots = self._snapshot_post_kv_slots(
                forward_batch,
                bs=bs,
                req_indices=req_indices,
                seq_lens=track_lens,
                active_mask=active_req
                & track_mask[:bs].to(torch.bool)
                & (track_lens > 0),
                req_to_token_pool=req_to_token_pool,
            )

        self._prepared_forward = _PreparedStateForward(
            batch_id=id(forward_batch),
            bs=bs,
            req_indices=req_indices,
            phys_slots=phys_slots,
            active_req=active_req,
            track_phys=track_phys,
            post_kv_slots=post_kv_slots,
            track_kv_slots=track_kv_slots,
            domain_dev=domain_dev,
            seq_lens=seq_lens,
            cpu_missing_post=cpu_missing_post,
            all_missing_post=all_missing_post,
            cpu_missing_track=cpu_missing_track,
            has_any_track=has_any_track,
            fast_path=False,
        )

        tags = info.pre_tags_cpu[:bs].to(device=self.device, non_blocking=True)
        # Fallback to full-band KV labels only when CPU tags do not already cover
        # every active lane. Never index req_to_token when CPU tags suffice.
        if cpu_missing_pre:
            if forward_batch.forward_mode.is_extend():
                pre_lens = (
                    forward_batch.extend_prefix_lens[:bs].to(torch.int64)
                    if forward_batch.extend_prefix_lens is not None
                    else torch.zeros(bs, dtype=torch.int64, device=self.device)
                )
            else:
                assert seq_lens is not None
                pre_lens = (seq_lens - 1).clamp(min=0)
            need_gpu = (tags == 0) & (pre_lens > 0) & active_req
            if full_band_labels is not None and domain_dev is not None:
                gpu_tags = self._derive_tags_from_full_labels(
                    req_pool_indices=req_indices,
                    boundary_lens=pre_lens,
                    domain_hashes=domain_dev,
                    active_mask=need_gpu,
                    req_to_token_pool=req_to_token_pool,
                    full_band_labels=full_band_labels,
                )
                tags = torch.where(need_gpu, gpu_tags, tags)
            else:
                tags = torch.where(need_gpu, STATE_TAG_MISSING_EVIDENCE, tags)

        tags = torch.where(active_req, tags, 0)
        source = (
            "cow_or_extend_pre_forward"
            if forward_batch.forward_mode.is_extend()
            else "decode_pre_forward"
        )
        # Asynchronous on forward_stream; violations drain through ViolationLog.
        self.verify_slots(phys_slots, tags, source=source, sync=False)

    def seal_after_forward(
        self,
        forward_batch: ForwardBatch,
        *,
        req_to_token_pool,
        runner_ids=None,
        full_band_labels: Optional[torch.Tensor] = None,
    ) -> None:
        """Seal working slots and tracked ping-pong checkpoint slots after forward.

        Reuses the owned slot snapshot captured by ``verify_before_forward`` so
        post-forward sealing never re-reads scheduler-shared tables."""
        prepared = self._prepared_forward
        self._prepared_forward = None
        self._last_sealed_working_slots = None
        self._last_sealed_req_indices = None
        self._last_sealed_raw = None
        if (
            not self._init_finished
            or forward_batch.forward_mode.is_idle()
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return
        info: Optional[StateCanaryBatchInfo] = getattr(
            forward_batch, "state_canary_batch_info", None
        )
        if info is None or info.batch_size <= 0:
            return
        bs = min(int(forward_batch.batch_size), info.batch_size)
        if bs <= 0:
            return

        if prepared is None or prepared.batch_id != id(forward_batch):
            logger.warning(
                "kv-canary: skipping state seal for role=%s without matching "
                "pre-forward snapshot (post-forward shared-table reads forbidden)",
                self.role,
            )
            return
        req_indices = prepared.req_indices
        phys_slots = prepared.phys_slots
        active_req = prepared.active_req
        domain_dev = prepared.domain_dev
        seq_lens = prepared.seq_lens

        if (
            prepared.all_missing_post
            and prepared.post_kv_slots is not None
            and full_band_labels is not None
            and domain_dev is not None
            and seq_lens is not None
        ):
            if prepared.fast_path:
                post_tags = self._work_post_tags[:bs]
                launch_state_canary_derive_tags_from_labels_kernel(
                    canary_buf=full_band_labels,
                    kv_slots=prepared.post_kv_slots,
                    seq_lens=seq_lens,
                    domain_hashes=domain_dev,
                    active_mask=active_req,
                    role_hash=self.role_hash,
                    out_tags=post_tags,
                )
            else:
                post_tags = self._derive_tags_from_slots(
                    kv_slots=prepared.post_kv_slots,
                    boundary_lens=seq_lens,
                    domain_hashes=domain_dev,
                    active_mask=active_req & (seq_lens > 0),
                    full_band_labels=full_band_labels,
                )
        else:
            active_bool = (
                active_req.to(torch.bool)
                if active_req.dtype != torch.bool
                else active_req
            )
            if prepared.fast_path and info.post_tags_list is not None:
                ring_slot = self._acquire_stage()
                self._pinned_ring_np[ring_slot, 1, :bs] = info.post_tags_list[:bs]
                post_tags = self._work_post_tags[:bs]
                self._copy_stage(
                    ring_slot, post_tags, self._pinned_ring[ring_slot, 1, :bs]
                )
            else:
                post_tags = info.post_tags_cpu[:bs].to(
                    device=self.device, non_blocking=True
                )
            if prepared.cpu_missing_post:
                if seq_lens is None:
                    seq_lens = forward_batch.seq_lens[:bs].to(torch.int64)
                need_gpu = (post_tags == 0) & (seq_lens > 0) & active_bool
                if prepared.post_kv_slots is not None and full_band_labels is not None:
                    if domain_dev is None:
                        domain_dev = info.domain_hashes_cpu[:bs].to(
                            device=self.device, non_blocking=True
                        )
                    gpu_tags = self._derive_tags_from_slots(
                        kv_slots=prepared.post_kv_slots,
                        boundary_lens=seq_lens,
                        domain_hashes=domain_dev,
                        active_mask=need_gpu,
                        full_band_labels=full_band_labels,
                    )
                    post_tags = torch.where(need_gpu, gpu_tags, post_tags)
                else:
                    post_tags = torch.where(
                        need_gpu, STATE_TAG_MISSING_EVIDENCE, post_tags
                    )
            post_tags = torch.where(active_bool, post_tags, 0)

        self.seal_slots(phys_slots, post_tags, source="forward_working")
        self._last_sealed_raw = (phys_slots, req_indices, post_tags)

        # Also seal any extra-buffer ping-pong checkpoint slots written by this forward.
        if not prepared.has_any_track or prepared.track_phys is None:
            return
        track_mask = getattr(forward_batch, "mamba_track_mask", None)
        track_indices = getattr(forward_batch, "mamba_track_indices", None)
        if track_mask is not None and track_indices is not None:
            mask_bs = track_mask[:bs].to(torch.bool) & active_req
            track_phys = prepared.track_phys
            if info.track_tags_cpu is not None:
                track_tags = info.track_tags_cpu[:bs].to(
                    device=self.device, non_blocking=True
                )
            else:
                track_tags = torch.zeros(bs, dtype=torch.int64, device=self.device)
            if prepared.cpu_missing_track:
                if seq_lens is None:
                    seq_lens = forward_batch.seq_lens[:bs].to(torch.int64)
                track_lens = self._compute_track_lens(
                    forward_batch, bs=bs, seq_lens=seq_lens
                )
                need_gpu_track = (track_tags == 0) & mask_bs & (track_lens > 0)
                if prepared.track_kv_slots is not None and full_band_labels is not None:
                    if domain_dev is None:
                        domain_dev = info.domain_hashes_cpu[:bs].to(
                            device=self.device, non_blocking=True
                        )
                    gpu_track_tags = self._derive_tags_from_slots(
                        kv_slots=prepared.track_kv_slots,
                        boundary_lens=track_lens,
                        domain_hashes=domain_dev,
                        active_mask=need_gpu_track,
                        full_band_labels=full_band_labels,
                    )
                    track_tags = torch.where(need_gpu_track, gpu_track_tags, track_tags)
                else:
                    track_tags = torch.where(
                        need_gpu_track, STATE_TAG_MISSING_EVIDENCE, track_tags
                    )
            track_tags = torch.where(mask_bs, track_tags, 0)
            self.seal_slots(track_phys, track_tags, source="forward_track")

    def snapshot_stats(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "wire_key": self.wire_key,
            "num_entries": len(self.entries),
            "sealed_by_source": dict(self.submitted_seals_by_source),
            "verified_by_source": dict(self.submitted_verifies_by_source),
            "unverifiable_count": self.unverifiable_count,
            "failure_count": self.failure_count,
        }
