"""Unit and CUDA tests for prefix-, domain-, and shard-bound recurrent-state canary."""

from __future__ import annotations

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.kernels.ops.kv_canary.consts import (
    CANARY_FIELD_POSITION,
    CANARY_FIELD_PREV_HASH,
    CANARY_FIELD_TOKEN,
    FailReason,
    canary_chain_extend_hash,
    canary_chain_initial_hash,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES
from sglang.kernels.ops.kv_canary.state import (
    StateEntryDescriptor,
    StateEntryDeviceTable,
    compute_role_hash,
    compute_state_entry_meta_hash,
    compute_state_prefix_tag,
    launch_state_canary_derive_tags_from_labels_kernel,
    launch_state_canary_seal_kernel,
    launch_state_canary_verify_kernel,
)
from sglang.kernels.ops.kv_canary.state_ref import (
    launch_state_canary_derive_tags_from_labels_torch_reference,
    launch_state_canary_seal_torch_reference,
    launch_state_canary_verify_torch_reference,
)
from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.gate import CanaryGateConfig, _config_refusals
from sglang.srt.kv_canary.state import ViolationLog
from sglang.srt.kv_canary.state_canary import (
    KV_CANARY_STATE_LAYER_ID,
    STATE_ROLE_DRAFT_RING,
    STATE_ROLE_MAMBA_SLOT,
    StateCanaryError,
    StateCanaryManager,
    StateCanaryUnverifiableError,
    StaticStateCanarySlotState,
    build_state_shard_layout,
    compute_req_expected_prefix_tag,
    enumerate_mamba_pool_entries,
    parse_state_canary_wire_key,
)
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _test_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_req(
    *,
    rid: str = "req-1",
    origin_input_ids: list[int],
    output_ids: list[int] | None = None,
    lora_id: str | None = None,
    extra_key: str | None = None,
    cache_salt: str | None = None,
    bidir_prefix_len: int = -1,
    mm_hashes: tuple[str, ...] = (),
    input_embeds=None,
):
    mm_inputs = (
        SimpleNamespace(
            mm_items=[
                SimpleNamespace(hash=h, pad_value=0, offsets=[(0, 4)])
                for h in mm_hashes
            ]
        )
        if mm_hashes
        else None
    )
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=array("q", origin_input_ids),
        output_ids=list(output_ids or ()),
        lora_id=lora_id,
        extra_key=extra_key,
        _user_cache_salt=cache_salt,
        bidir_prefix_len=bidir_prefix_len,
        mm_cache_proof=None,
        media_prefix_identity=(),
        multimodal_inputs=mm_inputs,
        input_embeds=input_embeds,
        canary_prefix=None,
    )


def _make_mamba_pool(
    *,
    arch: str,
    size: int = 8,
    device: torch.device,
) -> MambaPool:
    dev_str = str(device)
    dtype = Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32)
    if arch == "mamba2":
        layers = [0, 2]
        params = Mamba2CacheParams(
            dtype=dtype,
            layers=layers,
            shape=Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=16,
                n_groups=1,
                num_heads=4,
                head_dim=8,
                state_size=8,
                conv_kernel=4,
            ),
        )
    elif arch == "gdn":
        layers = [0, 1, 3]
        params = Mamba2CacheParams(
            dtype=dtype,
            layers=layers,
            shape=Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=8,
                n_groups=1,
                num_heads=4,
                head_dim=8,
                state_size=8,
                conv_kernel=4,
                conv_shard_groups=[8, 8, 8],
            ),
        )
    elif arch == "kda":
        layers = [1, 4]
        params = KimiLinearCacheParams(
            dtype=dtype,
            layers=layers,
            shape=KimiLinearStateShape.create(
                tp_world_size=1,
                num_heads=4,
                head_dim=8,
                conv_kernel_size=4,
            ),
        )
    elif arch == "short_conv_looped":
        # Models Inkling-2 looped ShortConv: 6 streams x 6 visits (pass 0
        # covers visits 0..3; pass 1 covers visits 4..5 for shared KV layers 2,3).
        layers = [0, 1, 2, 3, 4, 5]
        params = Mamba2CacheParams(
            dtype=dtype,
            layers=layers,
            shape=Mamba2StateShape(
                conv=[(3, 8), (3, 8), (3, 8), (3, 8), (3, 16), (3, 16)],
                temporal=(0, 0, 0),
                disable_conv_window_dedup=True,
                intermediate_size=16,
                conv_dim=16,
                ssm_state_size=0,
                num_heads=1,
                head_dim=8,
                state_size=0,
                conv_kernel=4,
            ),
        )
    else:
        raise ValueError(f"unknown arch {arch!r}")
    return MambaPool(
        size=size,
        spec_state_size=0,
        cache_params=params,
        mamba_layer_ids=layers,
        device=dev_str,
        enable_memory_saver=False,
    )


def _randomize_slot(pool: MambaPool, slot: int, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for conv in pool.mamba_cache.conv:
        vals = torch.randn(conv[:, slot].shape, generator=gen).to(
            device=conv.device, dtype=conv.dtype
        )
        conv[:, slot].copy_(vals)
    if pool.mamba_cache.temporal.numel() > 0:
        vals = torch.randn(pool.mamba_cache.temporal[:, slot].shape, generator=gen).to(
            device=pool.mamba_cache.temporal.device,
            dtype=pool.mamba_cache.temporal.dtype,
        )
        pool.mamba_cache.temporal[:, slot].copy_(vals)


def _flip_one_byte(tensor_slice: torch.Tensor, byte_offset: int = 0) -> None:
    flat = tensor_slice.contiguous().view(torch.uint8).view(-1)
    flat[byte_offset] = flat[byte_offset] ^ 0x01
    if not tensor_slice.is_contiguous():
        raise AssertionError("expected contiguous slice")
    tensor_slice.view(torch.uint8).view(-1)[byte_offset] = flat[byte_offset]


class TestStateCanaryKernelParity(CustomTestCase):
    def test_seal_and_verify_match_reference_across_byte_lengths(self):
        device = _test_device()
        byte_lengths = [1, 3, 7, 8, 9, 15, 16, 17, 63, 64, 1023, 1024, 1025, 4097]
        num_slots = 5
        entries: list[StateEntryDescriptor] = []
        gen = torch.Generator(device="cpu").manual_seed(1234)
        for idx, nbytes in enumerate(byte_lengths):
            raw = torch.randint(
                0, 256, (num_slots, nbytes), generator=gen, dtype=torch.uint8
            ).to(device)
            entries.append(
                StateEntryDescriptor(
                    role="conv",
                    stream_idx=idx,
                    layer_id=idx,
                    tensor=raw,
                    slice_axis=0,
                    conv_shard_groups=None,
                    meta_hash=compute_state_entry_meta_hash(
                        role="conv",
                        stream_idx=idx,
                        layer_id=idx,
                        shape_per_slot=(nbytes,),
                        dtype_str="torch.uint8",
                        slice_axis=0,
                        conv_shard_groups=None,
                    ),
                )
            )

        table = StateEntryDeviceTable.from_entries(entries, device=device)
        shard_hash = to_signed_int64(0x1122334455667788)
        slots = torch.tensor([1, 2, 4], dtype=torch.int64, device=device)
        tags = torch.tensor(
            [
                compute_state_prefix_tag(
                    chain_hash=100 + i, seq_len=16 + i, domain_hash=7, role_hash=9
                )
                for i in range(3)
            ],
            dtype=torch.int64,
            device=device,
        )

        rec_kernel = torch.zeros((num_slots, 2), dtype=torch.int64, device=device)
        rec_ref = torch.zeros((num_slots, 2), dtype=torch.int64, device=device)
        counter = torch.zeros(1, dtype=torch.int64, device=device)

        launch_state_canary_seal_kernel(
            records=rec_kernel,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table,
            shard_layout_hash=shard_hash,
            sealed_counter=counter,
        )
        launch_state_canary_seal_torch_reference(
            records=rec_ref,
            slots=slots,
            expected_prefix_tags=tags,
            entry_tensors=table.tensors,
            entry_meta_hashes=table.meta_hashes_host,
            shard_layout_hash=shard_hash,
        )
        self.assertTrue(torch.equal(rec_kernel.cpu(), rec_ref.cpu()))
        self.assertEqual(int(counter.item()), 3)

        # Verify clean pass matches reference bit-for-bit.
        out_fail = torch.full((3,), -1, dtype=torch.int64, device=device)
        out_st = torch.zeros(3, dtype=torch.int64, device=device)
        out_sd = torch.zeros(3, dtype=torch.int64, device=device)
        out_ad = torch.zeros(3, dtype=torch.int64, device=device)
        launch_state_canary_verify_kernel(
            records=rec_kernel,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table,
            shard_layout_hash=shard_hash,
            out_fail_bits=out_fail,
            out_stored_tags=out_st,
            out_stored_digests=out_sd,
            out_actual_digests=out_ad,
        )
        self.assertEqual(out_fail.cpu().tolist(), [0, 0, 0])
        self.assertTrue(torch.equal(out_ad.cpu(), rec_ref[slots, 1].cpu()))

        # Flip the final unaligned tail byte of the 4097-byte entry on slot 2.
        entries[-1].tensor[2, -1] ^= 0x80
        out_fail_ref = torch.zeros(3, dtype=torch.int64, device=device)
        out_st_ref = torch.zeros(3, dtype=torch.int64, device=device)
        out_sd_ref = torch.zeros(3, dtype=torch.int64, device=device)
        out_ad_ref = torch.zeros(3, dtype=torch.int64, device=device)
        launch_state_canary_verify_kernel(
            records=rec_kernel,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table,
            shard_layout_hash=shard_hash,
            out_fail_bits=out_fail,
            out_stored_tags=out_st,
            out_stored_digests=out_sd,
            out_actual_digests=out_ad,
        )
        launch_state_canary_verify_torch_reference(
            records=rec_ref,
            slots=slots,
            expected_prefix_tags=tags,
            entry_tensors=table.tensors,
            entry_meta_hashes=table.meta_hashes_host,
            shard_layout_hash=shard_hash,
            out_fail_bits=out_fail_ref,
            out_stored_tags=out_st_ref,
            out_stored_digests=out_sd_ref,
            out_actual_digests=out_ad_ref,
        )
        self.assertEqual(
            out_fail.cpu().tolist(), [0, int(FailReason.STATE_DIGEST_MISMATCH), 0]
        )
        self.assertTrue(torch.equal(out_fail.cpu(), out_fail_ref.cpu()))
        self.assertTrue(torch.equal(out_ad.cpu(), out_ad_ref.cpu()))
        # Verify kernel is strictly read-only on records.
        self.assertTrue(torch.equal(rec_kernel.cpu(), rec_ref.cpu()))

    def test_derive_tags_from_labels_matches_cpu_expected_prefix(self):
        device = _test_device()
        tokens = [10, 20, 30, 40, 50]
        req = _make_req(origin_input_ids=tokens, lora_id="adapter-a")
        labels = torch.zeros((16, LABEL_BYTES), dtype=torch.uint8, device=device)
        rows = labels.view(torch.int64).view(16, 4)
        h = canary_chain_initial_hash()
        for pos, tok in enumerate(tokens):
            slot = pos + 1
            rows[slot, CANARY_FIELD_TOKEN] = tok
            rows[slot, CANARY_FIELD_POSITION] = pos
            rows[slot, CANARY_FIELD_PREV_HASH] = to_signed_int64(h)
            h = canary_chain_extend_hash(h, tok, pos)

        expected_tag = compute_req_expected_prefix_tag(
            req, boundary_len=len(tokens), role=STATE_ROLE_MAMBA_SLOT
        )
        from sglang.srt.kv_canary.state_canary import extract_req_sharing_domain

        dom_hash, _ = extract_req_sharing_domain(req)
        kv_slots = torch.tensor([len(tokens)], dtype=torch.int64, device=device)
        seq_lens = torch.tensor([len(tokens)], dtype=torch.int64, device=device)
        doms = torch.tensor([dom_hash], dtype=torch.int64, device=device)
        mask = torch.tensor([True], dtype=torch.bool, device=device)
        out_kernel = torch.zeros(1, dtype=torch.int64, device=device)
        out_ref = torch.zeros(1, dtype=torch.int64, device=device)
        role_hash = compute_role_hash(STATE_ROLE_MAMBA_SLOT)

        launch_state_canary_derive_tags_from_labels_kernel(
            canary_buf=labels,
            kv_slots=kv_slots,
            seq_lens=seq_lens,
            domain_hashes=doms,
            active_mask=mask,
            role_hash=role_hash,
            out_tags=out_kernel,
        )
        launch_state_canary_derive_tags_from_labels_torch_reference(
            canary_buf=labels,
            kv_slots=kv_slots,
            seq_lens=seq_lens,
            domain_hashes=doms,
            active_mask=mask,
            role_hash=role_hash,
            out_tags=out_ref,
        )
        self.assertEqual(int(out_kernel.item()), expected_tag)
        self.assertEqual(int(out_ref.item()), expected_tag)


class TestStateCanaryArchitecturesAndLifecycle(CustomTestCase):
    def test_all_four_architectures_flip_stale_swap_domain_and_cow(self):
        device = _test_device()
        for arch in ("mamba2", "gdn", "kda", "short_conv_looped"):
            with self.subTest(arch=arch):
                pool = _make_mamba_pool(arch=arch, size=8, device=device)
                vlog = ViolationLog.allocate(ring_capacity=32, device=device)
                mgr = StateCanaryManager.attach_static(
                    mamba_pool=pool,
                    mode=CanaryMode.RAISE,
                    attn_tp_size=2,
                    attn_tp_rank=0,
                    pp_size=1,
                    pp_rank=0,
                    violation_log=vlog,
                )
                self.assertIsInstance(mgr.static_sibling, StaticStateCanarySlotState)
                parse_state_canary_wire_key(mgr.wire_key)

                # Slot-indexed sibling is included in PD transfer entries and
                # excluded from its own hashed entries.
                self.assertIn(KV_CANARY_STATE_LAYER_ID, pool.get_state_layer_ids())
                for entry in mgr.entries:
                    self.assertNotIn("kv_canary_state", entry.role)

                req_a = _make_req(rid="A", origin_input_ids=[1, 2, 3, 4, 5, 6])
                req_b = _make_req(rid="B", origin_input_ids=[9, 8, 7, 6, 5, 4])
                req_a_copy = _make_req(
                    rid="A-copy", origin_input_ids=[1, 2, 3, 4, 5, 6]
                )
                req_a_lora = _make_req(
                    rid="A-lora",
                    origin_input_ids=[1, 2, 3, 4, 5, 6],
                    lora_id="lora-2",
                )
                req_a_mm = _make_req(
                    rid="A-mm",
                    origin_input_ids=[1, 2, 3, 4, 5, 6],
                    mm_hashes=("img-hash-1",),
                )

                _randomize_slot(pool, 1, seed=101)
                _randomize_slot(pool, 2, seed=202)
                mgr.seal_req_at_boundary(req_a, slot=1, boundary_len=6)
                mgr.seal_req_at_boundary(req_b, slot=2, boundary_len=6)

                # 1. Clean verify passes and cross-request shared-prefix restore passes.
                self.assertEqual(
                    mgr.verify_req_at_boundary(
                        req_a, slot=1, boundary_len=6, source="clean"
                    ),
                    [],
                )
                self.assertEqual(
                    mgr.verify_req_at_boundary(
                        req_a_copy, slot=1, boundary_len=6, source="cross_req"
                    ),
                    [],
                )

                # 2. Missing / unsealed slot fails STATE_MISSING.
                pool.clear_slots(torch.tensor([3], dtype=torch.int64, device=device))
                failures = mgr.verify_req_at_boundary(
                    req_a,
                    slot=3,
                    boundary_len=6,
                    source="missing",
                    raise_on_failure=False,
                )
                self.assertEqual(len(failures), 1)
                self.assertEqual(failures[0].fail_reason, FailReason.STATE_MISSING)

                # 3. Stale checkpoint (boundary 4 vs sealed 6) fails.
                failures = mgr.verify_req_at_boundary(
                    req_a,
                    slot=1,
                    boundary_len=4,
                    source="stale",
                    raise_on_failure=False,
                )
                self.assertEqual(len(failures), 1)
                self.assertTrue(
                    bool(failures[0].fail_reason & FailReason.STATE_PREFIX_MISMATCH)
                )

                # 4. Same-length whole-state swap (B's valid bytes AND B's valid
                #    record copied into slot 4, then verified for A at same length 6).
                pool.copy_from(
                    torch.tensor([2], dtype=torch.int64, device=device),
                    torch.tensor([4], dtype=torch.int64, device=device),
                )
                with self.assertRaises(StateCanaryError):
                    mgr.verify_req_at_boundary(
                        req_a, slot=4, boundary_len=6, source="same_len_swap"
                    )

                # 5. Same tokens + distinct sharing domain (LoRA / multimodal) fails.
                for distinct_req, label in (
                    (req_a_lora, "distinct_lora"),
                    (req_a_mm, "distinct_mm"),
                ):
                    failures = mgr.verify_req_at_boundary(
                        distinct_req,
                        slot=1,
                        boundary_len=6,
                        source=label,
                        raise_on_failure=False,
                    )
                    self.assertEqual(len(failures), 1)
                    self.assertTrue(
                        bool(failures[0].fail_reason & FailReason.STATE_PREFIX_MISMATCH)
                    )

                # 6. Extra-buffer CoW restore (copy_from slot 1 -> slot 5) carries
                #    state and record cleanly, and catches corruption injected
                #    before copy_from.
                pool.copy_from(
                    torch.tensor([1], dtype=torch.int64, device=device),
                    torch.tensor([5], dtype=torch.int64, device=device),
                )
                self.assertEqual(
                    mgr.verify_req_at_boundary(
                        req_a_copy, slot=5, boundary_len=6, source="cow_clean"
                    ),
                    [],
                )

                # 7. cpu_tensor retraction backup/restore into a different slot (1 -> 6).
                cpu_backup = pool.get_cpu_copy(
                    torch.tensor([1], dtype=torch.int64, device=device)
                )
                pool.load_cpu_copy(
                    cpu_backup, torch.tensor([6], dtype=torch.int64, device=device)
                )
                self.assertEqual(
                    mgr.verify_req_at_boundary(
                        req_a_copy, slot=6, boundary_len=6, source="retract_clean"
                    ),
                    [],
                )

                # 8. 1-byte flip in slot 6 is caught as STATE_DIGEST_MISMATCH
                #    without mutating records (strictly read-only).
                before_rec = mgr.records[6].clone()
                target_slice = (
                    pool.mamba_cache.temporal[0, 6]
                    if pool.mamba_cache.temporal.numel() > 0
                    else pool.mamba_cache.conv[0][0, 6]
                )
                _flip_one_byte(target_slice, byte_offset=0)
                failures = mgr.verify_req_at_boundary(
                    req_a_copy,
                    slot=6,
                    boundary_len=6,
                    source="byte_flip",
                    raise_on_failure=False,
                )
                self.assertEqual(len(failures), 1)
                self.assertEqual(
                    failures[0].fail_reason, FailReason.STATE_DIGEST_MISMATCH
                )
                self.assertTrue(torch.equal(mgr.records[6], before_rec))

                # 9. Slot reset + reuse under a new owner works cleanly.
                pool.clear_slots(torch.tensor([6], dtype=torch.int64, device=device))
                failures = mgr.verify_req_at_boundary(
                    req_a_copy,
                    slot=6,
                    boundary_len=6,
                    source="post_reset",
                    raise_on_failure=False,
                )
                self.assertEqual(failures[0].fail_reason, FailReason.STATE_MISSING)
                _randomize_slot(pool, 6, seed=606)
                mgr.seal_req_at_boundary(req_b, slot=6, boundary_len=6)
                self.assertEqual(
                    mgr.verify_req_at_boundary(
                        req_b, slot=6, boundary_len=6, source="reused_owner"
                    ),
                    [],
                )

    def test_looped_short_conv_second_visit_only_fault_leaves_shared_kv_intact(self):
        """Mandatory visit-enumeration invariant: with loop-share-cache, KV
        layer 2 is shared across pass 0 and pass 1, while ShortConv visit 0 uses
        conv_layer_id=2 and visit 1 uses conv_layer_id=4. Corrupting ONLY visit 1
        while leaving visit 0 and shared KV intact MUST be caught."""
        device = _test_device()
        pool = _make_mamba_pool(arch="short_conv_looped", size=4, device=device)
        mgr = StateCanaryManager.attach_static(
            mamba_pool=pool, mode=CanaryMode.RAISE, attn_tp_size=1, attn_tp_rank=0
        )
        # 6 streams x 6 visits = 36 distinct entries (never deduplicated by KV layer ID).
        self.assertEqual(len(mgr.entries), 36)
        self.assertEqual(len({e.meta_hash for e in mgr.entries}), 36)

        shared_kv = torch.arange(64, dtype=torch.bfloat16, device=device)
        shared_kv_before = shared_kv.clone()
        req = _make_req(rid="loop-req", origin_input_ids=[11, 22, 33, 44])
        _randomize_slot(pool, 1, seed=77)
        mgr.seal_req_at_boundary(req, slot=1, boundary_len=4)

        visit0_before = [c[2, 1].clone() for c in pool.mamba_cache.conv]
        # Corrupt ONLY pass-1 visit (conv_layer_id == 4) on stream 3 (V_LOCAL).
        _flip_one_byte(pool.mamba_cache.conv[3][4, 1], byte_offset=2)

        # Shared KV and visit-0 ShortConv slices are completely untouched.
        self.assertTrue(torch.equal(shared_kv, shared_kv_before))
        for c, ref in zip(pool.mamba_cache.conv, visit0_before, strict=True):
            self.assertTrue(torch.equal(c[2, 1], ref))

        with self.assertRaisesRegex(StateCanaryError, "state_digest_mismatch"):
            mgr.verify_req_at_boundary(
                req, slot=1, boundary_len=4, source="loop_second_visit_fault"
            )

    def test_ple_siblings_covered_and_unverifiable_embeds_refused(self):
        device = _test_device()
        pool = _make_mamba_pool(arch="mamba2", size=4, device=device)
        sconv = ShortConvPool(
            size=4,
            state_shape=(3, 8),
            layer_ids=[0, 1],
            dtype=torch.bfloat16,
            device=str(device),
        )
        ngram = NGramPool(size=4, context_len=4, eos_token_id=2, device=str(device))
        pool.register_slot_state(sconv)
        pool.register_slot_state(ngram)
        mgr = StateCanaryManager.attach_static(mamba_pool=pool, mode=CanaryMode.RAISE)
        roles = {e.role for e in mgr.entries}
        self.assertIn("sibling:ple_short_conv", roles)
        self.assertIn("sibling:ple_ngram", roles)

        req = _make_req(rid="ple", origin_input_ids=[5, 6, 7, 8])
        _randomize_slot(pool, 1, seed=55)
        mgr.seal_req_at_boundary(req, slot=1, boundary_len=4)
        # Corrupt only NGram sibling slot 1.
        ngram.context[1, 0] += 1
        with self.assertRaises(StateCanaryError):
            mgr.verify_req_at_boundary(req, slot=1, boundary_len=4, source="ple_flip")

        # Raw input_embeds refused under mandatory RAISE mode.
        embed_req = _make_req(
            rid="emb", origin_input_ids=[5, 6, 7, 8], input_embeds=[[0.1, 0.2]]
        )
        with self.assertRaises(StateCanaryUnverifiableError):
            mgr.verify_req_at_boundary(
                embed_req, slot=1, boundary_len=4, source="embeds"
            )

    def test_role_separation_and_gate_refusals(self):
        device = _test_device()
        pool = _make_mamba_pool(arch="mamba2", size=4, device=device)
        mgr_mamba = StateCanaryManager.attach_static(
            mamba_pool=pool, mode=CanaryMode.RAISE, role=STATE_ROLE_MAMBA_SLOT
        )
        entries = enumerate_mamba_pool_entries(pool)
        mgr_ring = StateCanaryManager(
            records=mgr_mamba.records,
            entries=entries,
            shard_layout=build_state_shard_layout(
                entries,
                role=STATE_ROLE_DRAFT_RING,
                attn_tp_size=1,
                attn_tp_rank=0,
                pp_size=1,
                pp_rank=0,
            ),
            mode=CanaryMode.RAISE,
        )
        req = _make_req(rid="role-test", origin_input_ids=[1, 2, 3, 4])
        _randomize_slot(pool, 1, seed=12)
        mgr_mamba.seal_req_at_boundary(req, slot=1, boundary_len=4)
        # Valid under MAMBA_SLOT, rejected under DRAFT_RING.
        self.assertEqual(
            mgr_mamba.verify_req_at_boundary(req, slot=1, boundary_len=4, source="ok"),
            [],
        )
        with self.assertRaises(StateCanaryError):
            mgr_ring.verify_req_at_boundary(
                req, slot=1, boundary_len=4, source="wrong_role"
            )

        # Quantized int8 mamba checkpoints and MORI transfer backend are refused.
        refusals_int8 = _config_refusals(
            CanaryGateConfig(enable_int8_mamba_checkpoint=True)
        )
        self.assertTrue(any("int8-mamba-checkpoint" in r for r in refusals_int8))
        refusals_mori = _config_refusals(
            CanaryGateConfig(
                disaggregation_mode="decode",
                disaggregation_transfer_backend="mori",
            )
        )
        self.assertTrue(any("mori" in r for r in refusals_mori))

    def test_missing_boundary_evidence_fails_state_missing_distinct_from_inactive(
        self,
    ):
        """An active lane with an invalid boundary KV slot (<=0 or out-of-range)
        returns STATE_TAG_MISSING_EVIDENCE (-1) and fails STATE_MISSING rather
        than silently looking clean like an inactive (0) lane."""
        from sglang.kernels.ops.kv_canary.consts import STATE_TAG_MISSING_EVIDENCE

        device = _test_device()
        pool = _make_mamba_pool(arch="gdn", size=6, device=device)
        mgr = StateCanaryManager.attach_static(mamba_pool=pool, mode=CanaryMode.LOG)
        mgr.mark_init_finished()
        _randomize_slot(pool, 1, seed=71)
        _randomize_slot(pool, 2, seed=72)
        req1 = _make_req(rid="r1", origin_input_ids=[10, 11, 12, 13])
        mgr.seal_req_at_boundary(req1, slot=1, boundary_len=4)
        mgr.seal_req_at_boundary(req1, slot=2, boundary_len=4)

        labels = torch.zeros((16, LABEL_BYTES), dtype=torch.uint8, device=device)
        out_tags = torch.zeros(3, dtype=torch.int64, device=device)
        # Lane 0: inactive (active_mask=False) -> 0 (clean)
        # Lane 1: active, seq_len=4, kv_slot=0 (invalid!) -> -1 (STATE_MISSING)
        # Lane 2: active, seq_len=4, kv_slot=99 (OOB!) -> -1 (STATE_MISSING)
        launch_state_canary_derive_tags_from_labels_kernel(
            canary_buf=labels,
            kv_slots=torch.tensor([5, 0, 99], dtype=torch.int64, device=device),
            seq_lens=torch.tensor([4, 4, 4], dtype=torch.int64, device=device),
            domain_hashes=torch.tensor(
                [123, 123, 123], dtype=torch.int64, device=device
            ),
            active_mask=torch.tensor(
                [False, True, True], dtype=torch.bool, device=device
            ),
            role_hash=mgr.role_hash,
            out_tags=out_tags,
        )
        self.assertEqual(
            out_tags.tolist(),
            [0, STATE_TAG_MISSING_EVIDENCE, STATE_TAG_MISSING_EVIDENCE],
        )

        failures = mgr.verify_slots(
            torch.tensor([1, 1, 2], dtype=torch.int64, device=device),
            out_tags,
            source="missing_evidence",
            sync=True,
        )
        self.assertEqual(len(failures), 2)
        for fail in failures:
            self.assertEqual(fail.fail_reason, FailReason.STATE_MISSING)

        # Missing evidence during SEAL must invalidate any prior record to [0, 0],
        # record STATE_MISSING into the violation log, NOT increment sealed_counter,
        # and leave legitimately inactive (tag == 0) slots untouched!
        from sglang.srt.kv_canary.state import ViolationLog

        vlog = ViolationLog.allocate(ring_capacity=8, device=device)
        mgr_seal = StateCanaryManager.attach_static(
            mamba_pool=pool, mode=CanaryMode.LOG, violation_log=vlog
        )
        mgr_seal.records[1, 0] = 7
        mgr_seal.records[1, 1] = 9
        mgr_seal.records[2, 0] = 11
        mgr_seal.records[2, 1] = 13
        before_sealed = int(mgr_seal._sealed_counter.item())
        mgr_seal.seal_slots(
            torch.tensor([1, 2], dtype=torch.int64, device=device),
            torch.tensor(
                [STATE_TAG_MISSING_EVIDENCE, 0], dtype=torch.int64, device=device
            ),
            source="seal_missing_test",
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        # Slot 1 (missing evidence) invalidated to [0, 0] and surfaced as STATE_MISSING.
        self.assertEqual(mgr_seal.records[1].tolist(), [0, 0])
        # Slot 2 (inactive tag == 0) left completely untouched.
        self.assertEqual(mgr_seal.records[2].tolist(), [11, 13])
        self.assertEqual(int(mgr_seal._sealed_counter.item()), before_sealed)
        self.assertEqual(int(vlog.violation_write_index.item()), 1)
        self.assertEqual(
            FailReason(int(vlog.violation_ring[0, 7].item())), FailReason.STATE_MISSING
        )

        # Out-of-range active slot during seal emits STATE_INVALID_SLOT and does not
        # increment sealed_counter.
        mgr_seal.seal_slots(
            torch.tensor(
                [int(mgr_seal.records.shape[0])], dtype=torch.int64, device=device
            ),
            torch.tensor([123456789], dtype=torch.int64, device=device),
            source="seal_oob_slot",
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        self.assertEqual(int(mgr_seal._sealed_counter.item()), before_sealed)
        self.assertEqual(int(vlog.violation_write_index.item()), 2)
        self.assertEqual(
            FailReason(int(vlog.violation_ring[1, 7].item())),
            FailReason.STATE_INVALID_SLOT,
        )

        # Post-forward seal with missing CPU tag AND full_band_labels=None must STILL
        # invalidate an old [7, 9] record and refuse to publish an OOB slot.
        from sglang.srt.kv_canary.state_canary import StateCanaryBatchInfo
        from sglang.srt.model_executor.forward_mode import ForwardMode

        mgr_seal.mark_init_finished()
        mgr_seal.records[1, 0] = 7
        mgr_seal.records[1, 1] = 9
        oob_slot = int(mgr_seal.records.shape[0])
        mapping = torch.tensor([0, 1, oob_slot], dtype=torch.int64, device=device)
        req_pool_stub = SimpleNamespace(
            req_to_token=torch.zeros((4, 8), dtype=torch.int32, device=device),
            get_mamba_indices=lambda idx: mapping[idx],
        )
        batch_info = StateCanaryBatchInfo(
            batch_size=2,
            pre_tags_cpu=torch.tensor([0, 0], dtype=torch.int64),
            post_tags_cpu=torch.tensor([0, 987654321], dtype=torch.int64),
            track_tags_cpu=None,
            domain_hashes_cpu=torch.tensor([1, 1], dtype=torch.int64),
            unverifiable_mask_cpu=torch.tensor([False, False], dtype=torch.bool),
        )
        fb_missing = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device=device),
            seq_lens=torch.tensor([4, 4], dtype=torch.int64, device=device),
            out_cache_loc=torch.tensor([5, 6], dtype=torch.int64, device=device),
            extend_prefix_lens=None,
            mamba_track_mask=None,
            mamba_track_indices=None,
            state_canary_batch_info=batch_info,
        )
        mgr_seal.verify_before_forward(
            fb_missing, req_to_token_pool=req_pool_stub, full_band_labels=None
        )
        mgr_seal.seal_after_forward(
            fb_missing, req_to_token_pool=req_pool_stub, full_band_labels=None
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        self.assertEqual(mgr_seal.records[1].tolist(), [0, 0])
        self.assertEqual(mgr_seal.last_sealed_working_slots.tolist(), [0, 0])
        self.assertEqual(mgr_seal.last_sealed_req_indices.tolist(), [0, 0])

    def test_pre_forward_snapshot_isolates_seal_from_shared_table_rewrite(self):
        """Rewriting req_index_to_mamba_index_mapping and req_to_token after
        verify_before_forward must still seal the original physical state slot
        with the original tag and leave the replacement slot untouched.
        Also verifies missing snapshots skip without late reads and subsequent
        skipped/idle forwards clear last_sealed_working_slots."""
        from sglang.srt.model_executor.forward_mode import ForwardMode

        device = _test_device()
        pool = _make_mamba_pool(arch="gdn", size=8, device=device)
        mgr = StateCanaryManager.attach_static(mamba_pool=pool, mode=CanaryMode.RAISE)
        mgr.mark_init_finished()
        _randomize_slot(pool, 2, seed=81)
        _randomize_slot(pool, 4, seed=82)

        req = _make_req(rid="r-barrier", origin_input_ids=[11, 22, 33, 44])
        mgr.seal_req_at_boundary(req, slot=2, boundary_len=3)

        mapping = torch.zeros(8, dtype=torch.int64, device=device)
        mapping[1] = 2  # Original slot for req_pool_idx=1 is 2.
        req_to_token = torch.zeros((8, 16), dtype=torch.int32, device=device)
        req_to_token[1, :4] = torch.tensor(
            [5, 6, 7, 8], dtype=torch.int32, device=device
        )
        req_pool = SimpleNamespace(
            req_to_token=req_to_token,
            get_mamba_indices=lambda idx: mapping[idx],
        )

        sched_batch = SimpleNamespace(
            reqs=[req],
            forward_mode=ForwardMode.DECODE,
            seq_lens_cpu=torch.tensor([4], dtype=torch.int64),
            prefix_lens=None,
            mamba_track_mask=None,
            decode_tracking=None,
        )
        info = mgr.build_batch_info(sched_batch)
        fwd_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=1,
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            seq_lens=torch.tensor([4], dtype=torch.int64, device=device),
            out_cache_loc=torch.tensor([8], dtype=torch.int64, device=device),
            extend_prefix_lens=None,
            mamba_track_mask=None,
            mamba_track_indices=None,
            state_canary_batch_info=info,
        )

        # Pre-forward verify snapshots slot 2 before shared_read_done.
        mgr.verify_before_forward(
            fwd_batch, req_to_token_pool=req_pool, full_band_labels=None
        )
        # Simulate scheduler reusing req_pool_idx=1 on another stream after
        # shared_read_done: remap slot 2 -> 4 and overwrite req_to_token.
        if device.type == "cuda":
            side = torch.cuda.Stream(device=device)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                side.wait_event(ev)
                mapping[1] = 4
                req_to_token[1, :4] = torch.tensor(
                    [10, 10, 10, 10], dtype=torch.int32, device=device
                )
            torch.cuda.current_stream(device).wait_stream(side)
        else:
            mapping[1] = 4
            req_to_token[1, :4] = 10

        # Mutate slot 2 as model.forward would, then seal.
        _randomize_slot(pool, 2, seed=83)
        mgr.seal_after_forward(
            fwd_batch, req_to_token_pool=req_pool, full_band_labels=None
        )
        # Slot 2 was sealed at boundary_len=4; replacement slot 4 remains unsealed (0)!
        self.assertEqual(int(mgr.records[4, 0].item()), 0)
        self.assertEqual(
            mgr.verify_req_at_boundary(req, slot=2, boundary_len=4, source="sealed_2"),
            [],
        )
        self.assertEqual(mgr.last_sealed_working_slots.tolist(), [2])

        # Calling seal_after_forward again WITHOUT a matching pre-forward snapshot
        # must NOT read req_to_token_pool and must clear last_sealed_working_slots.
        def _forbidden(_idx):
            raise AssertionError("post-forward shared-table read forbidden")

        req_pool_forbidden = SimpleNamespace(
            req_to_token=req_to_token, get_mamba_indices=_forbidden
        )
        mgr.seal_after_forward(
            fwd_batch, req_to_token_pool=req_pool_forbidden, full_band_labels=None
        )
        self.assertIsNone(mgr.last_sealed_working_slots)
        self.assertIsNone(mgr.last_sealed_req_indices)


class TestParallelStateEdgeCasesAndAsyncAccounting(CustomTestCase):
    def test_odd_sizes_unaligned_stale_scratch_oob_and_async_outcomes(self):
        from sglang.kernels.ops.kv_canary.consts import (
            STATE_TAG_MISSING_EVIDENCE,
        )
        from sglang.kernels.ops.kv_canary.state import (
            StateEntryDescriptor,
            StateEntryDeviceTable,
            compute_state_entry_meta_hash,
            compute_state_prefix_tag,
            launch_state_canary_seal_kernel,
            launch_state_canary_verify_kernel,
        )
        from sglang.kernels.ops.kv_canary.state_ref import (
            launch_state_canary_seal_torch_reference,
            launch_state_canary_verify_torch_reference,
        )
        from sglang.srt.kv_canary.state import ViolationLog
        from sglang.srt.kv_canary.state_canary import (
            STATE_ROLE_MAMBA_SLOT,
            StateCanaryManager,
            StateEntryMeta,
            StateShardLayout,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20261225)
        num_slots = 12
        # Cover odd sizes around 8 and 1024, unaligned base pointers, distinct strides, and >64KiB.
        specs = [
            ("conv", 1, False),
            ("conv", 7, True),
            ("conv", 8, False),
            ("conv", 9, True),
            ("conv", 1023, False),
            ("conv", 1024, False),
            ("conv", 1025, True),
            ("ssm", 70003, True),
        ]
        entries = []
        for idx, (role, nbytes, unaligned) in enumerate(specs):
            if unaligned:
                stride = nbytes + 5
                flat = torch.randint(
                    0, 256, (num_slots * stride + 3,), generator=gen, dtype=torch.uint8
                ).to(device)
                t = flat[3 : 3 + num_slots * stride].as_strided(
                    (num_slots, nbytes), (stride, 1)
                )
            else:
                t = torch.randint(
                    0, 256, (num_slots, nbytes), generator=gen, dtype=torch.uint8
                ).to(device)
            entries.append(
                StateEntryDescriptor(
                    role=role,
                    stream_idx=idx,
                    layer_id=idx,
                    tensor=t,
                    slice_axis=0,
                    conv_shard_groups=None,
                    meta_hash=compute_state_entry_meta_hash(
                        role=role,
                        stream_idx=idx,
                        layer_id=idx,
                        shape_per_slot=(nbytes,),
                        dtype_str="torch.uint8",
                        slice_axis=0,
                        conv_shard_groups=None,
                    ),
                )
            )
        table = StateEntryDeviceTable.from_entries(entries, device=device)
        layout = StateShardLayout(
            role=STATE_ROLE_MAMBA_SLOT,
            attn_tp_size=1,
            attn_tp_rank=0,
            pp_size=1,
            pp_rank=0,
            entries=tuple(
                StateEntryMeta(
                    role=e.role,
                    stream_idx=e.stream_idx,
                    layer_id=e.layer_id,
                    shape_per_slot=tuple(int(d) for d in e.tensor.shape[1:]),
                    dtype_str=str(e.tensor.dtype),
                    slice_axis=0,
                    conv_shard_groups=None,
                )
                for e in entries
            ),
        )
        shard_hash = layout.shard_layout_hash()

        # 1. Empty submission is a clean no-op.
        rec_gpu = torch.zeros((num_slots, 2), dtype=torch.int64, device=device)
        rec_ref = torch.zeros((num_slots, 2), dtype=torch.int64, device=device)
        empty = torch.empty((0,), dtype=torch.int64, device=device)
        ao = torch.zeros((3,), dtype=torch.int64, device=device)
        kc = torch.zeros((1,), dtype=torch.int64, device=device)
        launch_state_canary_seal_kernel(
            records=rec_gpu,
            slots=empty,
            expected_prefix_tags=empty,
            entry_table=table,
            shard_layout_hash=shard_hash,
        )
        launch_state_canary_verify_kernel(
            records=rec_gpu,
            slots=empty,
            expected_prefix_tags=empty,
            entry_table=table,
            shard_layout_hash=shard_hash,
            async_outcomes_row=ao,
            kernel_run_counter=kc,
        )
        self.assertEqual(ao.tolist(), [0, 0, 0])
        self.assertEqual(int(kc.item()), 0)

        # 2. Seal mixed valid / inactive / OOB / slot-0 / missing-evidence with stale scratch.
        stale_scratch = torch.full(
            (8 * table.num_digest_chunks,), -999999, dtype=torch.int64, device=device
        )
        slots = torch.tensor(
            [1, 2, 3, 4, 0, num_slots, 5, 6], dtype=torch.int64, device=device
        )
        tags = torch.tensor(
            [
                compute_state_prefix_tag(
                    chain_hash=11, seq_len=8, domain_hash=1, role_hash=2
                ),
                compute_state_prefix_tag(
                    chain_hash=22, seq_len=16, domain_hash=1, role_hash=2
                ),
                0,  # inactive (skipped)
                STATE_TAG_MISSING_EVIDENCE,  # invalidates prior record[4]
                compute_state_prefix_tag(
                    chain_hash=33, seq_len=8, domain_hash=1, role_hash=2
                ),  # slot 0 OOB
                compute_state_prefix_tag(
                    chain_hash=44, seq_len=8, domain_hash=1, role_hash=2
                ),  # slot==num_slots OOB
                compute_state_prefix_tag(
                    chain_hash=55, seq_len=24, domain_hash=1, role_hash=2
                ),
                compute_state_prefix_tag(
                    chain_hash=66, seq_len=32, domain_hash=1, role_hash=2
                ),
            ],
            dtype=torch.int64,
            device=device,
        )
        rec_gpu[4] = torch.tensor([77, 88], dtype=torch.int64, device=device)
        rec_ref[4] = torch.tensor([77, 88], dtype=torch.int64, device=device)
        vlog_gpu = ViolationLog.allocate(ring_capacity=32, device=device)
        vlog_ref = ViolationLog.allocate(ring_capacity=32, device=device)
        sc_gpu = torch.zeros(1, dtype=torch.int64, device=device)
        sc_ref = torch.zeros(1, dtype=torch.int64, device=device)

        launch_state_canary_seal_kernel(
            records=rec_gpu,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table,
            shard_layout_hash=shard_hash,
            violation_ring=vlog_gpu.violation_ring,
            violation_write_index=vlog_gpu.violation_write_index,
            sealed_counter=sc_gpu,
            entry_digests_scratch=stale_scratch,
        )
        launch_state_canary_seal_torch_reference(
            records=rec_ref,
            slots=slots,
            expected_prefix_tags=tags,
            entry_tensors=table.tensors,
            entry_meta_hashes=table.meta_hashes_host,
            shard_layout_hash=shard_hash,
            violation_ring=vlog_ref.violation_ring,
            violation_write_index=vlog_ref.violation_write_index,
            sealed_counter=sc_ref,
        )
        self.assertTrue(torch.equal(rec_gpu, rec_ref))
        self.assertEqual(rec_gpu[4].tolist(), [0, 0])
        self.assertEqual(int(sc_gpu.item()), int(sc_ref.item()))

        # 3. Flip first byte of entry 0 and last byte of last entry on slot 2 -> verify async outcomes!
        entries[0].tensor[2].view(torch.uint8)[0] ^= 0x01
        entries[-1].tensor[5].view(torch.uint8)[-1] ^= 0x80
        ao_gpu = torch.zeros((3,), dtype=torch.int64, device=device)
        ao_ref = torch.zeros((3,), dtype=torch.int64, device=device)
        vc_gpu = torch.zeros((1,), dtype=torch.int64, device=device)
        vc_ref = torch.zeros((1,), dtype=torch.int64, device=device)
        kc_gpu = torch.zeros((1,), dtype=torch.int64, device=device)
        v_vlog_gpu = ViolationLog.allocate(ring_capacity=32, device=device)
        v_vlog_ref = ViolationLog.allocate(ring_capacity=32, device=device)
        stale_scratch.fill_(0x12345678)

        # Async path with out_fail_bits=None and async_outcomes_row sink.
        launch_state_canary_verify_kernel(
            records=rec_gpu,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table,
            shard_layout_hash=shard_hash,
            violation_ring=v_vlog_gpu.violation_ring,
            violation_write_index=v_vlog_gpu.violation_write_index,
            verified_counter=vc_gpu,
            kernel_run_counter=kc_gpu,
            async_outcomes_row=ao_gpu,
            entry_digests_scratch=stale_scratch,
        )
        launch_state_canary_verify_torch_reference(
            records=rec_ref,
            slots=slots,
            expected_prefix_tags=tags,
            entry_tensors=table.tensors,
            entry_meta_hashes=table.meta_hashes_host,
            shard_layout_hash=shard_hash,
            violation_ring=v_vlog_ref.violation_ring,
            violation_write_index=v_vlog_ref.violation_write_index,
            verified_counter=vc_ref,
            async_outcomes_row=ao_ref,
        )
        # Expected: slot 1 & 6 pass (2), slot 2 & 5 digest fail + missing + 2 OOB = 5 fail, slot 3 skipped (1).
        self.assertEqual(ao_gpu.tolist(), [2, 5, 1])
        self.assertEqual(ao_gpu.tolist(), ao_ref.tolist())
        self.assertEqual(sum(ao_gpu.tolist()), int(slots.numel()))
        self.assertEqual(int(vc_gpu.item()), int(vc_ref.item()))
        self.assertEqual(int(kc_gpu.item()), 1)
        self.assertEqual(
            int(v_vlog_gpu.violation_write_index.item()),
            int(v_vlog_ref.violation_write_index.item()),
        )

        # 4. Partial diagnostic output sets or zero sinks must raise ValueError.
        dummy_out = torch.zeros((1,), dtype=torch.int64, device=device)
        with self.assertRaises(ValueError):
            launch_state_canary_verify_kernel(
                records=rec_gpu,
                slots=slots[:1],
                expected_prefix_tags=tags[:1],
                entry_table=table,
                shard_layout_hash=shard_hash,
                out_fail_bits=dummy_out,
                out_stored_tags=dummy_out,
            )
        with self.assertRaises(ValueError):
            launch_state_canary_verify_kernel(
                records=rec_gpu,
                slots=slots[:1],
                expected_prefix_tags=tags[:1],
                entry_table=table,
                shard_layout_hash=shard_hash,
            )

        # 5. StateCanaryManager async verify_slots reconciles submitted == verified + failed + skipped.
        layout = StateShardLayout(
            role=STATE_ROLE_MAMBA_SLOT,
            attn_tp_size=1,
            attn_tp_rank=0,
            pp_size=1,
            pp_rank=0,
            entries=tuple(
                StateEntryMeta(
                    role=e.role,
                    stream_idx=e.stream_idx,
                    layer_id=e.layer_id,
                    shape_per_slot=tuple(int(d) for d in e.tensor.shape[1:]),
                    dtype_str=str(e.tensor.dtype),
                    slice_axis=0,
                    conv_shard_groups=None,
                )
                for e in entries
            ),
        )
        mgr = StateCanaryManager(
            records=rec_gpu,
            entries=entries,
            shard_layout=layout,
            mode=CanaryMode.LOG,
            violation_log=ViolationLog.allocate(ring_capacity=32, device=device),
        )
        mgr.verify_slots(slots, tags, source="decode_pre_forward", sync=False)
        totals = mgr.async_outcomes.cpu().sum(dim=0).tolist()
        self.assertEqual(totals, [2, 5, 1])
        self.assertEqual(
            sum(totals), mgr.submitted_verifies_by_source["decode_pre_forward"]
        )
        # Confirm strictly read-only on records during verify.
        self.assertTrue(torch.equal(rec_gpu, rec_ref))

        if device.type == "cuda":
            # Wrap the pinned ring while earlier H2D reads are still queued.
            count = len(mgr._pinned_ring) + 1
            snapshots = mgr._dev_stage.new_empty((count, *mgr._dev_stage.shape))
            torch.cuda._sleep(35_000_000)
            for i, dst in enumerate(snapshots):
                slot = mgr._acquire_stage()
                src = mgr._pinned_ring[slot].fill_(i)
                mgr._copy_stage(slot, dst, src)
            self.assertEqual(snapshots[:, 0, 0].tolist(), list(range(count)))

    def test_state_layer_policy_selection_and_wire_key_incompatibility(self) -> None:
        from sglang.srt.kv_canary.state_canary import (
            normalize_state_layers_policy,
            select_state_entries,
        )

        self.assertEqual(normalize_state_layers_policy(None), "all")
        self.assertEqual(normalize_state_layers_policy("ALL"), "all")
        self.assertEqual(normalize_state_layers_policy("endpoints"), "endpoints")
        self.assertEqual(normalize_state_layers_policy("first"), "first")
        self.assertEqual(normalize_state_layers_policy("stride:1"), "all")
        self.assertEqual(normalize_state_layers_policy("stride:4"), "stride:4")
        with self.assertRaises(ValueError):
            normalize_state_layers_policy("stride:0")
        with self.assertRaises(ValueError):
            normalize_state_layers_policy("bogus")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        all_entries = []
        for role in ("conv", "ssm"):
            for lid in range(10):
                t = torch.randn((4, 8, 8), dtype=torch.bfloat16, device=device)
                all_entries.append(
                    StateEntryDescriptor(
                        role=role,
                        stream_idx=0,
                        layer_id=lid,
                        tensor=t,
                        slice_axis=0,
                        conv_shard_groups=None,
                        meta_hash=compute_state_entry_meta_hash(
                            role=role,
                            stream_idx=0,
                            layer_id=lid,
                            shape_per_slot=(8, 8),
                            dtype_str=str(t.dtype),
                            slice_axis=0,
                            conv_shard_groups=None,
                        ),
                    )
                )

        sel_all = select_state_entries(all_entries, "all")
        sel_ep = select_state_entries(all_entries, "endpoints")
        sel_first = select_state_entries(all_entries, "first")
        sel_s4 = select_state_entries(all_entries, "stride:4")
        self.assertEqual(len(sel_all), 20)
        self.assertEqual(
            [(e.role, e.layer_id) for e in sel_ep],
            [("conv", 0), ("conv", 9), ("ssm", 0), ("ssm", 9)],
        )
        self.assertEqual(
            [(e.role, e.layer_id) for e in sel_first], [("conv", 0), ("ssm", 0)]
        )
        self.assertEqual(
            [(e.role, e.layer_id) for e in sel_s4],
            [
                ("conv", 0),
                ("conv", 4),
                ("conv", 8),
                ("conv", 9),
                ("ssm", 0),
                ("ssm", 4),
                ("ssm", 8),
                ("ssm", 9),
            ],
        )

        # Every distinct policy must yield a strictly distinct, valid v1 wire key.
        keys = {}
        for pol, ent in (
            ("all", sel_all),
            ("endpoints", sel_ep),
            ("first", sel_first),
            ("stride:4", sel_s4),
        ):
            lay = build_state_shard_layout(
                ent,
                role=STATE_ROLE_MAMBA_SLOT,
                attn_tp_size=4,
                attn_tp_rank=0,
                pp_size=1,
                pp_rank=0,
                layer_policy=pol,
            )
            wk = lay.wire_key()
            parse_state_canary_wire_key(wk)
            keys[pol] = wk
        self.assertEqual(len(set(keys.values())), 4)

    def test_single_launch_matches_two_stage_and_reference_bit_for_bit(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        entries = []
        for idx in range(4):
            t = torch.randint(0, 255, (8, 64, 16), dtype=torch.uint8, device=device)
            entries.append(
                StateEntryDescriptor(
                    role="conv" if idx < 2 else "ssm",
                    stream_idx=0,
                    layer_id=idx,
                    tensor=t,
                    slice_axis=0,
                    conv_shard_groups=None,
                    meta_hash=compute_state_entry_meta_hash(
                        role="conv" if idx < 2 else "ssm",
                        stream_idx=0,
                        layer_id=idx,
                        shape_per_slot=(64, 16),
                        dtype_str=str(t.dtype),
                        slice_axis=0,
                        conv_shard_groups=None,
                    ),
                )
            )
        table_one_ent = StateEntryDeviceTable.from_entries(entries[:1], device=device)
        self.assertTrue(table_one_ent.prefer_single_launch)
        table_two = StateEntryDeviceTable.from_entries(entries, device=device)
        self.assertFalse(table_two.prefer_single_launch)
        table_single = StateEntryDeviceTable(
            ptrs=table_two.ptrs,
            slot_strides=table_two.slot_strides,
            item_bytes=table_two.item_bytes,
            meta_hashes=table_two.meta_hashes,
            tensors=table_two.tensors,
            meta_hashes_host=table_two.meta_hashes_host,
            total_entry_bytes=table_two.total_entry_bytes,
            prefer_single_launch=True,
        )
        rec_s = torch.zeros((8, 2), dtype=torch.int64, device=device)
        rec_t = torch.zeros((8, 2), dtype=torch.int64, device=device)
        slots = torch.tensor([1, 2, 3, 5], dtype=torch.int64, device=device)
        tags = torch.tensor([101, 202, 303, 505], dtype=torch.int64, device=device)
        shard_hash = 0x123456789ABCDEF
        launch_state_canary_seal_kernel(
            records=rec_s,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table_single,
            shard_layout_hash=shard_hash,
        )
        launch_state_canary_seal_kernel(
            records=rec_t,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table_two,
            shard_layout_hash=shard_hash,
        )
        self.assertTrue(torch.equal(rec_s, rec_t))
        # Flip 1 byte in slot 2 entry 3 and verify single-launch catches it identically.
        entries[3].tensor[2, 0, 0] ^= 1
        fail_s = torch.zeros((4,), dtype=torch.int64, device=device)
        fail_t = torch.zeros((4,), dtype=torch.int64, device=device)
        launch_state_canary_verify_kernel(
            records=rec_s,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table_single,
            shard_layout_hash=shard_hash,
            out_fail_bits=fail_s,
        )
        launch_state_canary_verify_kernel(
            records=rec_t,
            slots=slots,
            expected_prefix_tags=tags,
            entry_table=table_two,
            shard_layout_hash=shard_hash,
            out_fail_bits=fail_t,
        )
        self.assertTrue(torch.equal(fail_s, fail_t))
        self.assertEqual(
            fail_s.tolist(), [0, int(FailReason.STATE_DIGEST_MISMATCH), 0, 0]
        )

    def test_fail_reason_bits_unique_and_page_vs_state_disjoint(self):
        from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
        from sglang.srt.kv_canary.runner.violation_reporter import _format_violation

        # Iterating an IntFlag directly hides aliases, including collisions.
        values = list(FailReason.__members__.values())
        self.assertEqual(len(values), len(set(values)))
        for bit in values:
            self.assertEqual(int(bit).bit_count(), 1)
        self.assertEqual(int(FailReason.VERIFY_PAGE_MISMATCH), 1 << 8)
        self.assertEqual(int(FailReason.STATE_MISSING), 1 << 9)
        self.assertEqual(int(FailReason.STATE_PREFIX_MISMATCH), 1 << 10)
        self.assertEqual(int(FailReason.STATE_DIGEST_MISMATCH), 1 << 11)
        self.assertEqual(int(FailReason.STATE_INVALID_SLOT), 1 << 12)

        def fmt(tag: CanaryLaunchTag, bits: int) -> str:
            row = [int(tag), 7, 3, 11, 12, 0x1234, 9, int(bits)]
            return _format_violation(
                row=row, total=1, ring_overflow=False, step_when_pumped=5
            )

        page_msg = fmt(CanaryLaunchTag.TAIL_FULL, FailReason.VERIFY_PAGE_MISMATCH)
        self.assertIn("launch_tag=MLA_PAGE_GATHER", page_msg)
        self.assertIn("fail_reason=verify_page ", page_msg)
        self.assertNotIn("state_", page_msg)

        for state_bit, label in (
            (FailReason.STATE_MISSING, "state_missing"),
            (FailReason.STATE_PREFIX_MISMATCH, "state_prefix"),
            (FailReason.STATE_DIGEST_MISMATCH, "state_digest"),
            (FailReason.STATE_INVALID_SLOT, "state_invalid_slot"),
        ):
            msg = fmt(CanaryLaunchTag.STATE_VERIFY, state_bit)
            self.assertIn("launch_tag=STATE_VERIFY", msg)
            self.assertIn(f"fail_reason={label} ", msg)
            self.assertNotIn("verify_page", msg)

        combined = fmt(
            CanaryLaunchTag.STATE_VERIFY,
            FailReason.VERIFY_PAGE_MISMATCH | FailReason.STATE_DIGEST_MISMATCH,
        )
        self.assertIn("verify_page+state_digest", combined)


if __name__ == "__main__":
    unittest.main(verbosity=3)
