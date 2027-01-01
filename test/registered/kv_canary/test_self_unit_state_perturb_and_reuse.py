"""Tests for post-seal recurrent-state perturbation, decode_prefix_reuse telemetry,
and the three independent hybrid Static state-verification paths (PD prefix hit,
local CoW checkpoint reuse, and cpu_tensor retraction restore) across Inkling
(ShortConv), Qwen3.5 (GDN), and Kimi-Linear (KDA)."""

from __future__ import annotations

import random
import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.kernels.ops.kv_canary.consts import FailReason, RealKvHashMode
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES
from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.perturb import state_post_forward
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.perturb.utils import WarmupGate
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.state import ViolationLog
from sglang.srt.kv_canary.state_canary import (
    StateCanaryError,
    StateCanaryManager,
)
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.mem_cache.decode_prealloc import pre_alloc_fill_len
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.mem_cache.prefill_match import PendingStateInit, take_pending_state_init
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_HYBRID_ARCHS = (
    ("inkling_short_conv", "conv"),
    ("qwen3_5_gdn", "temporal"),
    ("kimi_linear_kda", "temporal"),
)


def _test_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_hybrid_pool(arch: str, *, size: int = 12, device: torch.device) -> MambaPool:
    dev = str(device)
    dtype = Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32)
    if arch == "inkling_short_conv":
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
    elif arch == "qwen3_5_gdn":
        layers = [0, 1, 2]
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
    elif arch == "kimi_linear_kda":
        layers = [0, 2, 4]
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
    else:
        raise ValueError(f"unknown arch {arch!r}")
    return MambaPool(
        size=size,
        spec_state_size=0,
        cache_params=params,
        mamba_layer_ids=layers,
        device=dev,
        enable_memory_saver=False,
    )


def _fill_slot_deterministic(pool: MambaPool, slot: int, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for conv in pool.mamba_cache.conv:
        conv[:, slot].copy_(
            torch.randn(conv[:, slot].shape, generator=gen).to(
                device=conv.device, dtype=conv.dtype
            )
        )
    if pool.mamba_cache.temporal.numel() > 0:
        pool.mamba_cache.temporal[:, slot].copy_(
            torch.randn(pool.mamba_cache.temporal[:, slot].shape, generator=gen).to(
                device=pool.mamba_cache.temporal.device,
                dtype=pool.mamba_cache.temporal.dtype,
            )
        )


def _transfer_mamba_slot_wire_bytes(
    src_pool: MambaPool, src_slot: int, dst_pool: MambaPool, dst_slot: int
) -> int:
    """Copy exact StateType.MAMBA wire entries (including StaticStateCanarySlotState)
    from ``src_pool[src_slot]`` to ``dst_pool[dst_slot]``, matching RDMA transfer."""
    src_entries = list(src_pool._iter_transfer_state_entries())
    dst_entries = list(dst_pool._iter_transfer_state_entries())
    assert len(src_entries) == len(dst_entries)
    total_bytes = 0
    for (s_name, s_tensor, _, s_layer), (d_name, d_tensor, _, d_layer) in zip(
        src_entries, dst_entries, strict=True
    ):
        assert s_name == d_name and s_layer == d_layer
        d_tensor[dst_slot].copy_(s_tensor[src_slot])
        total_bytes += int(s_tensor[src_slot].numel() * s_tensor.element_size())
    return total_bytes


def _make_req(
    *,
    rid: str,
    origin_input_ids: list[int],
    output_ids: list[int] | None = None,
    mamba_slot: int = 1,
    req_pool_idx: int = 1,
    device: torch.device,
):
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=array("q", origin_input_ids),
        output_ids=list(output_ids or ()),
        seqlen=len(origin_input_ids) + len(output_ids or ()),
        lora_id=None,
        extra_key=None,
        _user_cache_salt=None,
        bidir_prefix_len=-1,
        mm_cache_proof=None,
        media_prefix_identity=(),
        multimodal_inputs=None,
        input_embeds=None,
        canary_prefix=None,
        kv=SimpleNamespace(
            req_pool_idx=req_pool_idx,
            mamba_pool_idx=torch.tensor(mamba_slot, dtype=torch.int64, device=device),
            holds_mamba=True,
            mamba_cow_src_index=None,
            mamba_needs_clear=False,
            mamba_last_track_seqlen=None,
            cache_protected_len=0,
        ),
    )


def _make_fake_req_to_token_pool(
    *, mamba_pool: MambaPool, req_to_mamba: list[int], device: torch.device
):
    mapping = torch.tensor(req_to_mamba, dtype=torch.int32, device=device)
    req_to_token = torch.arange(
        len(req_to_mamba) * 64, dtype=torch.int32, device=device
    ).view(len(req_to_mamba), 64)
    return SimpleNamespace(
        size=len(req_to_mamba) - 1,
        row_width=64,
        req_to_token=req_to_token,
        holds_state_slots=True,
        state_sub_pool="mamba",
        req_index_to_mamba_index_mapping=mapping,
        get_mamba_indices=lambda req_idx: mapping[req_idx],
    )


def _make_canary_manager_for_reuse(
    device: torch.device, req_to_token_pool
) -> CanaryManager:
    band = CanaryBand(
        kind=PoolKind.FULL,
        labels=torch.zeros((128, LABEL_BYTES), dtype=torch.uint8, device=device),
        real_kv_sources=(),
        kv_token_id_vs_position_offset=0,
        sub_pool="full",
    )
    config = CanaryConfig(
        mode=CanaryMode.RAISE,
        ring_capacity=32,
        sweep_interval=0,
        real_kv_hash_mode=RealKvHashMode.NONE,
        enable_write_input_assert=False,
        enable_verify_token_assert=False,
        stats_print_every_n_steps=0,
    )
    perturb = PerturbConfig(
        req_to_token_prob=0.0,
        real_kv_used_prob=0.0,
        real_kv_unused_cache_prob=0.0,
        real_kv_post_forward_prob=0.0,
        state_post_forward_prob=0.0,
        target_group_kind=None,
        warmup_steps=0,
    )
    return CanaryManager(
        config=config,
        perturb_config=perturb,
        bands=(band,),
        device=device,
        req_to_token_pool=req_to_token_pool,
        launch_capacities=CanaryLaunchCapacities(
            per_forward_verify_capacity=128,
            per_forward_write_req_capacity=16,
            per_forward_write_entry_capacity=128,
        ),
    )


class TestStatePerturbAndHybridReusePaths(CustomTestCase):
    def test_post_seal_state_perturb_selects_req_component_and_rank(self):
        device = _test_device()
        for arch, component in _HYBRID_ARCHS:
            with self.subTest(arch=arch, component=component):
                pool = _make_hybrid_pool(arch, size=8, device=device)
                mgr_rank0 = StateCanaryManager.attach_static(
                    mamba_pool=pool,
                    mode=CanaryMode.RAISE,
                    attn_tp_size=2,
                    attn_tp_rank=0,
                )
                mgr_rank0.mark_init_finished()
                req = _make_req(
                    rid="p-req",
                    origin_input_ids=[10, 11, 12, 13, 14, 15],
                    mamba_slot=2,
                    req_pool_idx=1,
                    device=device,
                )
                _fill_slot_deterministic(pool, 2, seed=42)
                mgr_rank0.seal_req_at_boundary(req, slot=2, boundary_len=6)
                # Publish the current forward's successfully sealed slot/req pair.
                mgr_rank0._last_sealed_working_slots = torch.tensor(
                    [2], dtype=torch.int64, device=device
                )
                mgr_rank0._last_sealed_req_indices = torch.tensor(
                    [1], dtype=torch.int64, device=device
                )

                def _forbidden_get_mamba(_idx):
                    raise AssertionError(
                        "post-forward perturbation must not read shared req_to_token_pool"
                    )

                req_pool = SimpleNamespace(
                    get_mamba_indices=_forbidden_get_mamba,
                )
                fake_fb = SimpleNamespace(
                    batch_size=1,
                    req_pool_indices=torch.tensor(
                        [1], dtype=torch.int64, device=device
                    ),
                )

                # Non-matching rank filter skips perturbation cleanly.
                cfg_rank1 = PerturbConfig(
                    req_to_token_prob=0.0,
                    real_kv_used_prob=0.0,
                    real_kv_unused_cache_prob=0.0,
                    real_kv_post_forward_prob=0.0,
                    state_post_forward_prob=1.0,
                    state_component=component,
                    state_rank=1,
                    target_group_kind=None,
                    warmup_steps=0,
                )
                ev_skip = state_post_forward.run(
                    maybe_inaccurate_forward_batch=fake_fb,
                    config=cfg_rank1,
                    state_canary=mgr_rank0,
                    warmup_gate=WarmupGate(
                        config=cfg_rank1, outer_step_counter_getter=lambda: 10
                    ),
                    rng=random.Random(7),
                )
                self.assertIsNone(ev_skip)
                self.assertEqual(
                    mgr_rank0.verify_req_at_boundary(
                        req, slot=2, boundary_len=6, source="untouched_rank"
                    ),
                    [],
                )

                # Matching rank + component flips strictly after seal and is
                # caught by the next read-only consumer.
                cfg_rank0 = PerturbConfig(
                    req_to_token_prob=0.0,
                    real_kv_used_prob=0.0,
                    real_kv_unused_cache_prob=0.0,
                    real_kv_post_forward_prob=0.0,
                    state_post_forward_prob=1.0,
                    state_component=component,
                    state_rank=0,
                    target_group_kind=None,
                    warmup_steps=0,
                )
                ev = state_post_forward.run(
                    maybe_inaccurate_forward_batch=fake_fb,
                    config=cfg_rank0,
                    state_canary=mgr_rank0,
                    warmup_gate=WarmupGate(
                        config=cfg_rank0, outer_step_counter_getter=lambda: 10
                    ),
                    rng=random.Random(7),
                )
                self.assertIsNotNone(ev)
                self.assertEqual(ev.rank, 0)
                self.assertEqual(ev.slot_idx, 2)
                self.assertEqual(ev.role, component)
                with self.assertRaisesRegex(StateCanaryError, "state_digest_mismatch"):
                    mgr_rank0.verify_req_at_boundary(
                        req, slot=2, boundary_len=6, source="post_perturb_consumer"
                    )

                # A skipped/idle forward clears published pairs so perturbation
                # skips cleanly instead of targeting a stale slot from earlier.
                idle_fb = SimpleNamespace(
                    forward_mode=ForwardMode.IDLE,
                    batch_size=0,
                )
                mgr_rank0.seal_after_forward(idle_fb, req_to_token_pool=req_pool)
                self.assertIsNone(mgr_rank0.last_sealed_working_slots)
                ev_after_skip = state_post_forward.run(
                    maybe_inaccurate_forward_batch=fake_fb,
                    config=cfg_rank0,
                    state_canary=mgr_rank0,
                    warmup_gate=WarmupGate(
                        config=cfg_rank0, outer_step_counter_getter=lambda: 11
                    ),
                    rng=random.Random(7),
                )
                self.assertIsNone(ev_after_skip)

    def test_path1_hybrid_static_pd_prefix_hit_and_decode_reuse_telemetry(self):
        """Path 1 across Inkling ShortConv, Qwen3.5 GDN, and Kimi-Linear KDA:
        - Prefill-hit-only negative control keeps decode_prefix_reuse == 0.
        - Real decode prefix hit increments decode_prefix_reuse > 0.
        - Received state verified read-only at pre_alloc_fill_len.
        - Received-state perturbation caught on decode arrival."""
        device = _test_device()
        for arch, component in _HYBRID_ARCHS:
            with self.subTest(arch=arch):
                prefill_pool = _make_hybrid_pool(arch, size=8, device=device)
                decode_pool = _make_hybrid_pool(arch, size=8, device=device)
                prefill_mgr = StateCanaryManager.attach_static(
                    mamba_pool=prefill_pool, mode=CanaryMode.RAISE
                )
                decode_mgr = StateCanaryManager.attach_static(
                    mamba_pool=decode_pool, mode=CanaryMode.RAISE
                )
                self.assertEqual(prefill_mgr.wire_key, decode_mgr.wire_key)

                req_pool = _make_fake_req_to_token_pool(
                    mamba_pool=decode_pool, req_to_mamba=[0, 3, 4], device=device
                )
                decode_canary = _make_canary_manager_for_reuse(device, req_pool)
                decode_canary.attach_state_canary(decode_mgr)

                # Negative control: prefill had cached_tokens=8, decode reused 0.
                req1 = _make_req(
                    rid="pd-cold-decode",
                    origin_input_ids=list(range(100, 116)),
                    output_ids=[999],
                    mamba_slot=3,
                    req_pool_idx=1,
                    device=device,
                )
                req1.cached_tokens = 8
                self.assertEqual(decode_canary.decode_prefix_reuse, 0)
                decode_canary.record_decode_prefix_reuse(0)
                self.assertEqual(decode_canary.decode_prefix_reuse, 0)
                self.assertEqual(decode_canary.decode_prefix_reuse_reqs, 0)

                # Prefill seals state at pre_alloc_fill_len == 16 and transfers over wire.
                fill_len = pre_alloc_fill_len(req1)
                self.assertEqual(fill_len, 16)
                _fill_slot_deterministic(prefill_pool, 1, seed=301)
                prefill_mgr.seal_req_at_boundary(req1, slot=1, boundary_len=fill_len)
                transferred_bytes = _transfer_mamba_slot_wire_bytes(
                    prefill_pool, 1, decode_pool, 3
                )
                self.assertGreater(transferred_bytes, 0)
                # Read-only verification on decode arrival passes without resealing.
                before_decode_rec = decode_mgr.records[3].clone()
                self.assertEqual(
                    decode_mgr.verify_req_at_boundary(
                        req1, slot=3, boundary_len=fill_len, source="pd_decode_arrival"
                    ),
                    [],
                )
                self.assertTrue(torch.equal(decode_mgr.records[3], before_decode_rec))

                # Real decode prefix hit on second request sharing prefix [0..12).
                req2 = _make_req(
                    rid="pd-decode-hit",
                    origin_input_ids=list(range(100, 112)) + [201, 202, 203, 204],
                    output_ids=[888],
                    mamba_slot=4,
                    req_pool_idx=2,
                    device=device,
                )
                decode_canary.record_decode_prefix_reuse(12)
                self.assertEqual(decode_canary.decode_prefix_reuse, 12)
                self.assertEqual(decode_canary.decode_prefix_reuse_reqs, 1)

                fill_len2 = pre_alloc_fill_len(req2)
                _fill_slot_deterministic(prefill_pool, 2, seed=302)
                prefill_mgr.seal_req_at_boundary(req2, slot=2, boundary_len=fill_len2)
                # Post-seal perturbation before transfer hits decode read-only arrival check.
                ev = state_post_forward.perturb_state_slot_once(
                    state_canary=prefill_mgr,
                    slot_idx=2,
                    component=component,
                    byte_offset=0,
                )
                self.assertIsNotNone(ev)
                _transfer_mamba_slot_wire_bytes(prefill_pool, 2, decode_pool, 4)
                with self.assertRaisesRegex(StateCanaryError, "state_digest_mismatch"):
                    decode_mgr.verify_req_at_boundary(
                        req2, slot=4, boundary_len=fill_len2, source="pd_decode_arrival"
                    )

    def test_path2_real_local_cow_checkpoint_reuse_via_deferred_copy(self):
        """Path 2 across Inkling ShortConv, Qwen3.5 GDN, and Kimi-Linear KDA:
        Exercises ScheduleBatch._collect_deferred_mamba_cow_and_clear +
        ModelRunner._maybe_execute_deferred_mamba_cow_and_clear + pre-forward
        read-only verification on local extend (both clean and pre-copy fault)."""
        device = _test_device()
        for arch, component in _HYBRID_ARCHS:
            with self.subTest(arch=arch):
                pool = _make_hybrid_pool(arch, size=8, device=device)
                vlog = ViolationLog.allocate(ring_capacity=16, device=device)
                mgr = StateCanaryManager.attach_static(
                    mamba_pool=pool,
                    mode=CanaryMode.RAISE,
                    violation_log=vlog,
                )
                mgr.mark_init_finished()

                # Request 1 seals a cached prefix checkpoint at boundary 8 in slot 2.
                prefix_tokens = [10, 20, 30, 40, 50, 60, 70, 80]
                req_cached = _make_req(
                    rid="cow-src",
                    origin_input_ids=prefix_tokens,
                    mamba_slot=2,
                    req_pool_idx=1,
                    device=device,
                )
                _fill_slot_deterministic(pool, 2, seed=401)
                mgr.seal_req_at_boundary(req_cached, slot=2, boundary_len=8)

                # Request 2 hits cached prefix [0..8) via real mamba_cow_src_index=2 -> dst=5.
                req_ext = _make_req(
                    rid="cow-dst",
                    origin_input_ids=prefix_tokens + [91, 92, 93, 94],
                    mamba_slot=5,
                    req_pool_idx=2,
                    device=device,
                )
                req_ext.kv.mamba_cow_src_index = torch.tensor(
                    [2], dtype=torch.int64, device=device
                )

                # Collect deferred CoW through real ScheduleBatch method.
                fake_sb = SimpleNamespace(
                    reqs=[req_ext],
                    forward_mode=ForwardMode.EXTEND,
                    seq_lens_cpu=torch.tensor([12], dtype=torch.int64),
                    extend_prefix_lens=[8],
                    mamba_track_mask=None,
                    mamba_prefill_track_mask_cpu=None,
                )
                pending = take_pending_state_init(
                    [req_ext], previous=PendingStateInit()
                )
                fake_sb.mamba_clear_indices = pending.clear_indices
                fake_sb.mamba_cow_src_indices = pending.cow_sources
                fake_sb.mamba_cow_dst_indices = pending.cow_destinations
                self.assertEqual(fake_sb.mamba_cow_src_indices.tolist(), [2])
                self.assertEqual(fake_sb.mamba_cow_dst_indices.tolist(), [5])
                self.assertIsNone(req_ext.kv.mamba_cow_src_index)

                # Execute real ModelRunner._maybe_execute_deferred_mamba_cow_and_clear.
                req_pool = _make_fake_req_to_token_pool(
                    mamba_pool=pool, req_to_mamba=[0, 2, 5], device=device
                )
                state_wrapper = SimpleNamespace(
                    pool=pool,
                    ckpt_pool=None,
                    own_state=None,
                    copy=pool.copy_from,
                )
                fake_runner = SimpleNamespace(
                    is_draft_worker=False,
                    req_to_token_pool=req_pool,
                    token_to_kv_pool_allocator=SimpleNamespace(state=state_wrapper),
                    token_to_kv_pool=SimpleNamespace(
                        layer_router=SimpleNamespace(wait_for_part=lambda _: None)
                    ),
                    runner_ids=SimpleNamespace(
                        state_ids=lambda _: SimpleNamespace(ids=lambda x: x)
                    ),
                )
                batch_info = mgr.build_batch_info(fake_sb)
                fb_clean = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=1,
                    req_pool_indices=torch.tensor(
                        [2], dtype=torch.int64, device=device
                    ),
                    seq_lens=torch.tensor([12], dtype=torch.int64, device=device),
                    extend_prefix_lens=torch.tensor(
                        [8], dtype=torch.int64, device=device
                    ),
                    mamba_clear_indices=fake_sb.mamba_clear_indices,
                    mamba_cow_src_indices=fake_sb.mamba_cow_src_indices,
                    mamba_cow_dst_indices=fake_sb.mamba_cow_dst_indices,
                    mamba_cow_rows=pending.cow_rows,
                    state_canary_batch_info=batch_info,
                )
                ModelRunner._maybe_execute_deferred_mamba_cow_and_clear(
                    fake_runner, fb_clean
                )
                self.assertIsNone(fb_clean.mamba_cow_src_indices)

                # Pre-forward read-only verify consumes dst slot 5 cleanly.
                mgr.verify_before_forward(fb_clean, req_to_token_pool=req_pool)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                self.assertEqual(int(vlog.violation_write_index.item()), 0)

                # Inject corruption into source slot 2 BEFORE a second CoW copy to slot 6.
                ev = state_post_forward.perturb_state_slot_once(
                    state_canary=mgr,
                    slot_idx=2,
                    component=component,
                    byte_offset=0,
                )
                self.assertIsNotNone(ev)
                req_ext2 = _make_req(
                    rid="cow-dst-bad",
                    origin_input_ids=prefix_tokens + [95, 96],
                    mamba_slot=6,
                    req_pool_idx=3,
                    device=device,
                )
                req_ext2.kv.mamba_cow_src_index = torch.tensor(
                    [2], dtype=torch.int64, device=device
                )
                fake_sb2 = SimpleNamespace(
                    reqs=[req_ext2],
                    forward_mode=ForwardMode.EXTEND,
                    seq_lens_cpu=torch.tensor([10], dtype=torch.int64),
                    extend_prefix_lens=[8],
                    mamba_track_mask=None,
                    mamba_prefill_track_mask_cpu=None,
                )
                pending2 = take_pending_state_init(
                    [req_ext2], previous=PendingStateInit()
                )
                fake_sb2.mamba_clear_indices = pending2.clear_indices
                fake_sb2.mamba_cow_src_indices = pending2.cow_sources
                fake_sb2.mamba_cow_dst_indices = pending2.cow_destinations
                req_pool2 = _make_fake_req_to_token_pool(
                    mamba_pool=pool, req_to_mamba=[0, 2, 5, 6], device=device
                )
                fake_runner.req_to_token_pool = req_pool2
                fb_bad = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=1,
                    req_pool_indices=torch.tensor(
                        [3], dtype=torch.int64, device=device
                    ),
                    seq_lens=torch.tensor([10], dtype=torch.int64, device=device),
                    extend_prefix_lens=torch.tensor(
                        [8], dtype=torch.int64, device=device
                    ),
                    mamba_clear_indices=fake_sb2.mamba_clear_indices,
                    mamba_cow_src_indices=fake_sb2.mamba_cow_src_indices,
                    mamba_cow_dst_indices=fake_sb2.mamba_cow_dst_indices,
                    mamba_cow_rows=pending2.cow_rows,
                    state_canary_batch_info=mgr.build_batch_info(fake_sb2),
                )
                ModelRunner._maybe_execute_deferred_mamba_cow_and_clear(
                    fake_runner, fb_bad
                )
                mgr.verify_before_forward(fb_bad, req_to_token_pool=req_pool2)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                self.assertGreaterEqual(int(vlog.violation_write_index.item()), 1)
                self.assertEqual(
                    int(vlog.violation_ring[0, 1].item()),
                    6,
                )
                self.assertEqual(
                    FailReason(int(vlog.violation_ring[0, 7].item())),
                    FailReason.STATE_DIGEST_MISMATCH,
                )

    def test_path3_retraction_restore_into_different_slot_stale_swap_and_cross_req(
        self,
    ):
        """Path 3 across Inkling ShortConv, Qwen3.5 GDN, and Kimi-Linear KDA:
        cpu_tensor retraction backup/restore into a different physical slot
        verifies read-only against saved boundary, allows clean cross-request
        reuse, and rejects stale, corrupted, and same-length swapped state."""
        device = _test_device()
        for arch, _ in _HYBRID_ARCHS:
            with self.subTest(arch=arch):
                pool = _make_hybrid_pool(arch, size=10, device=device)
                mgr = StateCanaryManager.attach_static(
                    mamba_pool=pool, mode=CanaryMode.RAISE
                )

                # Request A sealed at boundary 7 (5 prompt + 2 committed outputs, 3rd pending).
                req_a = _make_req(
                    rid="retract-A",
                    origin_input_ids=[1, 2, 3, 4, 5],
                    output_ids=[6, 7, 8],
                    mamba_slot=1,
                    req_pool_idx=1,
                    device=device,
                )
                saved_boundary = req_a.seqlen - 1
                self.assertEqual(saved_boundary, 7)
                _fill_slot_deterministic(pool, 1, seed=501)
                mgr.seal_req_at_boundary(req_a, slot=1, boundary_len=saved_boundary)

                # Request B sealed at exact same length 7 with distinct tokens.
                req_b = _make_req(
                    rid="retract-B",
                    origin_input_ids=[9, 8, 7, 6, 5],
                    output_ids=[4, 3, 2],
                    mamba_slot=2,
                    req_pool_idx=2,
                    device=device,
                )
                _fill_slot_deterministic(pool, 2, seed=502)
                mgr.seal_req_at_boundary(req_b, slot=2, boundary_len=saved_boundary)

                backup_a = pool.get_cpu_copy(
                    torch.tensor([1], dtype=torch.int64, device=device)
                )
                backup_b = pool.get_cpu_copy(
                    torch.tensor([2], dtype=torch.int64, device=device)
                )

                # Clear original slot 1 to simulate reuse after retraction.
                pool.clear_slots(torch.tensor([1], dtype=torch.int64, device=device))

                # Restore A into a different slot (slot 7) without resealing.
                pool.load_cpu_copy(
                    backup_a, torch.tensor([7], dtype=torch.int64, device=device)
                )
                self.assertEqual(
                    mgr.verify_req_at_boundary(
                        req_a,
                        slot=7,
                        boundary_len=saved_boundary,
                        source="retraction_restore",
                    ),
                    [],
                )

                # Clean cross-request reuse control (different rid, identical prefix).
                req_a_other = _make_req(
                    rid="retract-A-other-rid",
                    origin_input_ids=[1, 2, 3, 4, 5],
                    output_ids=[6, 7, 99],
                    mamba_slot=7,
                    req_pool_idx=3,
                    device=device,
                )
                self.assertEqual(
                    mgr.verify_req_at_boundary(
                        req_a_other,
                        slot=7,
                        boundary_len=saved_boundary,
                        source="retraction_cross_req",
                    ),
                    [],
                )

                # Stale boundary (5 != 7) rejected.
                with self.assertRaises(StateCanaryError):
                    mgr.verify_req_at_boundary(
                        req_a,
                        slot=7,
                        boundary_len=5,
                        source="retraction_stale",
                    )

                # Same-length whole-state swap (B's valid backup restored into slot 8
                # and verified against A at the exact same boundary 7) rejected.
                pool.load_cpu_copy(
                    backup_b, torch.tensor([8], dtype=torch.int64, device=device)
                )
                with self.assertRaisesRegex(StateCanaryError, "state_prefix_mismatch"):
                    mgr.verify_req_at_boundary(
                        req_a,
                        slot=8,
                        boundary_len=saved_boundary,
                        source="retraction_same_len_swap",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=3)
