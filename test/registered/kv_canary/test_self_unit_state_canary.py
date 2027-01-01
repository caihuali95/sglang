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
from sglang.srt.kv_canary.state_canary import (
    STATE_ROLE_MAMBA_SLOT,
    compute_req_expected_prefix_tag,
)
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


if __name__ == "__main__":
    unittest.main(verbosity=3)
