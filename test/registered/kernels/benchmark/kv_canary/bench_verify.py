from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.testing

from sglang.kernels.jit.benchmark.utils import (
    DEFAULT_DEVICE,
    get_benchmark_range,
    run_benchmark,
)
from sglang.kernels.ops.kv_canary import consts
from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
    CanaryPass,
    ForwardChecks,
    RealKvSource,
    VerifyOrWriteContext,
    VerifyPlan,
    launch_canary_verify_kernel,
)
from sglang.kernels.ops.kv_canary.write import WritePlan, launch_canary_write_kernel
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.srt.kv_canary.plan_input import PlanInput
from sglang.srt.kv_canary.runner.kernel_launcher import invoke_plan
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.kv_canary.bench_cases import (
    RING_CAPACITY,
    SWA_WINDOW,
    BenchCase,
    build_fast_matrix_cases,
    build_full_matrix_cases,
    cases_to_x_vals,
    make_real_kv_sources,
    naive_slot_copy_fn,
)

register_cuda_ci(est_time=20, stage="weekly", runner_config="1-gpu-large")
# AMD mirrors the CUDA nightly registration (nightly-only, no per-PR suite).
# Note: amd_ci_exec.sh sets SGLANG_IS_IN_CI, so this runs the CI-reduced range
# (build_fast_matrix_cases via get_benchmark_range), same as CUDA nightly.
register_amd_ci(est_time=900, suite="nightly-kernel-test-1-gpu-amd", nightly=True)


_X_NAMES = [
    "scenario",
    "bs",
    "prefix_len",
    "mode",
    "extend_len",
    "pool_kind",
    "real_kv_kind",
    "hash_mode",
]
_X_VALS = cases_to_x_vals(
    get_benchmark_range(
        full_range=build_full_matrix_cases(),
        ci_range=build_fast_matrix_cases(),
    )
)

_VERIFY_TAGS = tuple(
    CanaryLaunchTag.of(canary_pass=pass_kind, band=band)
    for band in (0, 1)
    for pass_kind in (CanaryPass.HEAD, CanaryPass.TAIL, CanaryPass.SWEEP)
)
_KERNEL_KIND_X_NAMES = ["kernel_kind_name"]
_KERNEL_KIND_X_VALS = [(tag.name,) for tag in _VERIFY_TAGS]


def _verify_entry_count(case: BenchCase) -> int:
    if case.pool_kind == "swa_window_128":
        per_req = min(case.prefix_len, SWA_WINDOW)
    else:
        per_req = case.prefix_len
    return case.bs * per_req


def _verify_num_slots(case: BenchCase) -> int:
    per_req_slots = max(1, case.prefix_len)
    return max(2, case.bs * per_req_slots + 2)


def _prestamp_valid_labels(
    *,
    canary_buf: torch.Tensor,
    req_to_token: torch.Tensor,
    bs: int,
    prefix_len: int,
    real_kv_sources: tuple[RealKvSource, ...],
    hash_mode: consts.RealKvHashMode,
    device: torch.device,
) -> None:
    """Stamp valid HEAD identities and TAIL real-KV fingerprints outside timing."""
    if bs <= 0 or prefix_len <= 0:
        return
    total = bs * prefix_len
    slots = req_to_token[1 : bs + 1, :prefix_len].reshape(-1).to(torch.int64)
    flat = torch.arange(total, dtype=torch.int64, device=device)
    tokens = (flat % 32768) + 1
    positions = flat % prefix_len
    offsets = torch.arange(0, bs + 1, dtype=torch.int64, device=device) * prefix_len
    seeds = torch.full((bs,), -1, dtype=torch.int64, device=device)
    num_valid = torch.tensor([bs], dtype=torch.int32, device=device)
    plan = WritePlan(
        write_offsets=offsets,
        write_seed_slot_indices=seeds,
        write_num_valid_reqs=num_valid,
    )
    ring = torch.zeros(
        RING_CAPACITY, consts.VIOLATION_FIELDS, dtype=torch.int64, device=device
    )
    vidx = torch.zeros(1, dtype=torch.int32, device=device)
    slot_cnt = torch.zeros(1, dtype=torch.int64, device=device)
    kern_cnt = torch.zeros(1, dtype=torch.int64, device=device)
    pos_assert = torch.ones(1, dtype=torch.int32, device=device)

    head_ctx = VerifyOrWriteContext(
        canary_buf=canary_buf,
        kernel_kind=CanaryLaunchTag.HEAD_FULL,
        violation_ring=ring,
        violation_write_index=vidx,
        slot_run_counter=slot_cnt,
        kernel_run_counter=kern_cnt,
        real_kv_sources=(),
        real_kv_hash_mode=hash_mode,
        enable_chain_position_assert=pos_assert,
    )
    launch_canary_write_kernel(
        context=head_ctx,
        plan=plan,
        input_ids=tokens,
        positions=positions,
        out_cache_loc=slots,
        enable_write_input_assert=False,
        expected_input_tokens=None,
        expected_input_positions=None,
        seal=False,
    )
    tail_ctx = VerifyOrWriteContext(
        canary_buf=canary_buf,
        kernel_kind=CanaryLaunchTag.TAIL_FULL,
        violation_ring=ring,
        violation_write_index=vidx,
        slot_run_counter=slot_cnt,
        kernel_run_counter=kern_cnt,
        real_kv_sources=real_kv_sources,
        real_kv_hash_mode=hash_mode,
        enable_chain_position_assert=pos_assert,
    )
    launch_canary_write_kernel(
        context=tail_ctx,
        plan=plan,
        input_ids=tokens,
        positions=positions,
        out_cache_loc=slots,
        enable_write_input_assert=False,
        expected_input_tokens=None,
        expected_input_positions=None,
        seal=True,
    )
    if int(vidx.item()) != 0:
        raise RuntimeError(
            f"kv-canary bench_verify pre-stamp recorded {int(vidx.item())} violations"
        )


def _build_compact_verify_inputs(
    case: BenchCase, *, device: torch.device
) -> Tuple[
    torch.Tensor,
    ForwardChecks,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[RealKvSource, ...],
]:
    """Build clean pre-stamped compact serving verify inputs via invoke_plan."""
    swa_window_size = SWA_WINDOW if case.pool_kind == "swa_window_128" else 0
    total_entries = _verify_entry_count(case)
    verify_capacity = max(1, total_entries)
    num_slots = _verify_num_slots(case)
    hash_mode = consts.RealKvHashMode[case.hash_mode.upper()]

    canary_buf = torch.zeros(
        num_slots, CANARY_SLOT_BYTES, dtype=torch.uint8, device=device
    )
    real_kv_sources = make_real_kv_sources(
        kind=case.real_kv_kind, num_slots=num_slots, device=device
    )

    max_seq_len = max(case.prefix_len, 1)
    req_to_token = torch.zeros(
        case.bs + 1, max_seq_len, dtype=torch.int32, device=device
    )
    if case.bs > 0:
        row_idx = torch.arange(
            1, case.bs + 1, dtype=torch.int32, device=device
        ).unsqueeze(1)
        col_idx = torch.arange(max_seq_len, dtype=torch.int32, device=device).unsqueeze(
            0
        )
        req_to_token[1 : case.bs + 1] = (row_idx - 1) * max_seq_len + col_idx + 1

    _prestamp_valid_labels(
        canary_buf=canary_buf,
        req_to_token=req_to_token,
        bs=case.bs,
        prefix_len=case.prefix_len,
        real_kv_sources=real_kv_sources,
        hash_mode=hash_mode,
        device=device,
    )

    workspace = ForwardWorkspace.allocate(
        num_bands=1,
        verify_capacity=verify_capacity,
        write_req_capacity=max(1, case.bs),
        write_entry_capacity=1,
        device=device,
    )
    empty_writes = torch.empty(0, dtype=torch.int64, device=device)
    rows = PhysicalRows.table(
        req_to_token[1:].clone(),
        1,
        empty_writes if swa_window_size else None,
    )
    verify_plan = workspace.checks(0, rows, 1)
    plan_input = PlanInput(
        req_pool_indices=torch.arange(1, case.bs + 1, dtype=torch.int64, device=device),
        prefix_lens=torch.full(
            (case.bs,), case.prefix_len, dtype=torch.int64, device=device
        ),
        extend_seq_lens=torch.zeros(case.bs, dtype=torch.int64, device=device),
        input_ids=empty_writes,
        positions=empty_writes,
        out_cache_loc=empty_writes,
    )
    invoke_plan(
        plan_input=plan_input,
        verify_plan=verify_plan,
        write_plan=workspace.write_plans[0],
        write_rows=workspace.write_rows[0][:0],
        num_label_rows=num_slots,
        table_shape=req_to_token.shape,
        swa_window_size=swa_window_size,
    )

    violation_ring = torch.zeros(
        RING_CAPACITY, consts.VIOLATION_FIELDS, dtype=torch.int64, device=device
    )
    violation_write_index = torch.zeros(1, dtype=torch.int32, device=device)
    slot_run_counter = torch.zeros(1, dtype=torch.int64, device=device)
    kernel_run_counter = torch.zeros(1, dtype=torch.int64, device=device)
    enable_chain_position_assert = torch.ones(1, dtype=torch.int32, device=device)

    return (
        canary_buf,
        verify_plan,
        violation_ring,
        violation_write_index,
        slot_run_counter,
        kernel_run_counter,
        enable_chain_position_assert,
        real_kv_sources,
    )


def _build_explicit_verify_inputs(
    case: BenchCase, *, device: torch.device
) -> Tuple[
    torch.Tensor,
    VerifyPlan,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[RealKvSource, ...],
]:
    """Build clean pre-stamped explicit (sweep) VerifyPlan inputs (0 violations)."""
    total_entries = _verify_entry_count(case)
    capacity = max(1, total_entries)
    num_slots = _verify_num_slots(case)
    hash_mode = consts.RealKvHashMode[case.hash_mode.upper()]

    canary_buf = torch.zeros(
        num_slots, CANARY_SLOT_BYTES, dtype=torch.uint8, device=device
    )
    real_kv_sources = make_real_kv_sources(
        kind=case.real_kv_kind, num_slots=num_slots, device=device
    )

    max_seq_len = max(case.prefix_len, 1)
    req_to_token = torch.zeros(
        case.bs + 1, max_seq_len, dtype=torch.int32, device=device
    )
    if case.bs > 0:
        row_idx = torch.arange(
            1, case.bs + 1, dtype=torch.int32, device=device
        ).unsqueeze(1)
        col_idx = torch.arange(max_seq_len, dtype=torch.int32, device=device).unsqueeze(
            0
        )
        req_to_token[1 : case.bs + 1] = (row_idx - 1) * max_seq_len + col_idx + 1

    _prestamp_valid_labels(
        canary_buf=canary_buf,
        req_to_token=req_to_token,
        bs=case.bs,
        prefix_len=case.prefix_len,
        real_kv_sources=real_kv_sources,
        hash_mode=hash_mode,
        device=device,
    )

    slot_indices = torch.zeros(capacity, dtype=torch.int64, device=device)
    positions = torch.zeros(capacity, dtype=torch.int64, device=device)
    prev_slots = torch.full((capacity,), -1, dtype=torch.int64, device=device)
    if total_entries > 0:
        per_req = total_entries // case.bs
        start_col = case.prefix_len - per_req
        live_slots = (
            req_to_token[1 : case.bs + 1, start_col : case.prefix_len]
            .reshape(-1)
            .to(torch.int64)
        )
        slot_indices[:total_entries] = live_slots
        pos_row = torch.arange(
            start_col, case.prefix_len, dtype=torch.int64, device=device
        )
        positions[:total_entries] = pos_row.unsqueeze(0).expand(case.bs, -1).reshape(-1)
        if start_col == 0:
            prev_2d = torch.full(
                (case.bs, per_req), -1, dtype=torch.int64, device=device
            )
            if per_req > 1:
                prev_2d[:, 1:] = req_to_token[1 : case.bs + 1, : per_req - 1].to(
                    torch.int64
                )
        else:
            prev_2d = req_to_token[
                1 : case.bs + 1, start_col - 1 : case.prefix_len - 1
            ].to(torch.int64)
        prev_slots[:total_entries] = prev_2d.reshape(-1)

    num_valid = torch.tensor([total_entries], dtype=torch.int32, device=device)
    enable = torch.ones(1, dtype=torch.int32, device=device)
    expected_input_ids = torch.full((capacity,), -1, dtype=torch.int64, device=device)
    plan = VerifyPlan(
        verify_slot_indices=slot_indices,
        verify_expected_tokens=expected_input_ids,
        verify_expected_positions=positions,
        verify_prev_slot_indices=prev_slots,
        verify_num_valid=num_valid,
        enable=enable,
    )

    violation_ring = torch.zeros(
        RING_CAPACITY, consts.VIOLATION_FIELDS, dtype=torch.int64, device=device
    )
    violation_write_index = torch.zeros(1, dtype=torch.int32, device=device)
    slot_run_counter = torch.zeros(1, dtype=torch.int64, device=device)
    kernel_run_counter = torch.zeros(1, dtype=torch.int64, device=device)
    enable_chain_position_assert = torch.ones(1, dtype=torch.int32, device=device)

    return (
        canary_buf,
        plan,
        violation_ring,
        violation_write_index,
        slot_run_counter,
        kernel_run_counter,
        enable_chain_position_assert,
        real_kv_sources,
    )


def _build_context(
    *,
    canary_buf: torch.Tensor,
    violation_ring: torch.Tensor,
    violation_write_index: torch.Tensor,
    slot_run_counter: torch.Tensor,
    kernel_run_counter: torch.Tensor,
    enable_chain_position_assert: torch.Tensor,
    real_kv_sources: tuple[RealKvSource, ...],
    kernel_kind: CanaryLaunchTag,
    hash_mode: consts.RealKvHashMode,
) -> VerifyOrWriteContext:
    return VerifyOrWriteContext(
        canary_buf=canary_buf,
        kernel_kind=kernel_kind,
        violation_ring=violation_ring,
        violation_write_index=violation_write_index,
        slot_run_counter=slot_run_counter,
        kernel_run_counter=kernel_run_counter,
        real_kv_sources=real_kv_sources,
        real_kv_hash_mode=hash_mode,
        enable_chain_position_assert=enable_chain_position_assert,
    )


def _verify_clean_once(
    *,
    context: VerifyOrWriteContext,
    plan: ForwardChecks | VerifyPlan,
    check_fingerprint: bool,
) -> None:
    """Run one untimed launch and assert zero violations before benchmarking."""
    context.violation_write_index.zero_()
    launch_canary_verify_kernel(
        context=context,
        plan=plan,
        check_verify_expected_token=False,
        check_fingerprint=check_fingerprint,
    )
    if int(context.violation_write_index.item()) != 0:
        raise RuntimeError(
            f"kv-canary bench_verify expected 0 violations on clean pre-stamped "
            f"labels, got {int(context.violation_write_index.item())}"
        )


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=_X_NAMES,
        x_vals=_X_VALS,
        line_arg="provider",
        line_vals=["compact_head", "compact_tail", "explicit_clean", "naive"],
        line_names=[
            "compact_head_verify",
            "compact_tail_verify",
            "explicit_sweep_verify",
            "naive index_copy_",
        ],
        styles=[("blue", "-"), ("green", "-"), ("orange", ":"), ("red", "--")],
        ylabel="us",
        plot_name="kv-canary-verify-perf",
        args={},
    )
)
def benchmark(
    scenario: str,
    bs: int,
    prefix_len: int,
    mode: str,
    extend_len: int,
    pool_kind: str,
    real_kv_kind: str,
    hash_mode: str,
    provider: str,
) -> Tuple[float, float, float]:
    case = BenchCase(
        scenario=scenario,
        bs=bs,
        prefix_len=prefix_len,
        mode=mode,
        extend_len=extend_len,
        pool_kind=pool_kind,
        real_kv_kind=real_kv_kind,
        hash_mode=hash_mode,
    )
    device = torch.device(DEFAULT_DEVICE)
    hash_mode_enum = consts.RealKvHashMode[case.hash_mode.upper()]

    if provider in ("compact_head", "compact_tail"):
        (
            canary_buf,
            plan,
            violation_ring,
            violation_write_index,
            slot_run_counter,
            kernel_run_counter,
            enable_chain_position_assert,
            real_kv_sources,
        ) = _build_compact_verify_inputs(case, device=device)
        is_tail = provider == "compact_tail"
        tag = (
            (
                CanaryLaunchTag.TAIL_SWA
                if case.pool_kind == "swa_window_128"
                else CanaryLaunchTag.TAIL_FULL
            )
            if is_tail
            else (
                CanaryLaunchTag.HEAD_SWA
                if case.pool_kind == "swa_window_128"
                else CanaryLaunchTag.HEAD_FULL
            )
        )
        context = _build_context(
            canary_buf=canary_buf,
            violation_ring=violation_ring,
            violation_write_index=violation_write_index,
            slot_run_counter=slot_run_counter,
            kernel_run_counter=kernel_run_counter,
            enable_chain_position_assert=enable_chain_position_assert,
            real_kv_sources=real_kv_sources if is_tail else (),
            kernel_kind=tag,
            hash_mode=hash_mode_enum,
        )
        _verify_clean_once(context=context, plan=plan, check_fingerprint=is_tail)

        def fn() -> None:
            launch_canary_verify_kernel(
                context=context,
                plan=plan,
                check_verify_expected_token=False,
                check_fingerprint=is_tail,
            )

    elif provider == "explicit_clean":
        (
            canary_buf,
            plan,
            violation_ring,
            violation_write_index,
            slot_run_counter,
            kernel_run_counter,
            enable_chain_position_assert,
            real_kv_sources,
        ) = _build_explicit_verify_inputs(case, device=device)
        context = _build_context(
            canary_buf=canary_buf,
            violation_ring=violation_ring,
            violation_write_index=violation_write_index,
            slot_run_counter=slot_run_counter,
            kernel_run_counter=kernel_run_counter,
            enable_chain_position_assert=enable_chain_position_assert,
            real_kv_sources=real_kv_sources,
            kernel_kind=CanaryLaunchTag.SWEEP_FULL,
            hash_mode=hash_mode_enum,
        )
        _verify_clean_once(context=context, plan=plan, check_fingerprint=True)

        def fn() -> None:
            launch_canary_verify_kernel(
                context=context,
                plan=plan,
                check_verify_expected_token=False,
                check_fingerprint=True,
            )

    else:
        fn = naive_slot_copy_fn(total=_verify_entry_count(case), device=device)

    return run_benchmark(fn)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=_KERNEL_KIND_X_NAMES,
        x_vals=_KERNEL_KIND_X_VALS,
        line_arg="provider",
        line_vals=["canary"],
        line_names=["canary_verify_step"],
        styles=[("blue", "-")],
        ylabel="us",
        plot_name="kv-canary-verify-kernel-kind-perf",
        args={},
    )
)
def benchmark_kernel_kind(
    kernel_kind_name: str,
    provider: str,
) -> Tuple[float, float, float]:
    case = BenchCase(
        scenario="kernel_kind",
        bs=32,
        prefix_len=4096,
        mode="extend",
        extend_len=128,
        pool_kind="full",
        real_kv_kind="none",
        hash_mode="none",
    )
    device = torch.device(DEFAULT_DEVICE)
    kernel_kind = CanaryLaunchTag[kernel_kind_name]
    is_sweep = kernel_kind.canary_pass is CanaryPass.SWEEP
    check_fp = kernel_kind.canary_pass is not CanaryPass.HEAD
    builder = (
        _build_explicit_verify_inputs if is_sweep else _build_compact_verify_inputs
    )
    (
        canary_buf,
        plan,
        violation_ring,
        violation_write_index,
        slot_run_counter,
        kernel_run_counter,
        enable_chain_position_assert,
        real_kv_sources,
    ) = builder(case, device=device)
    hash_mode_enum = consts.RealKvHashMode[case.hash_mode.upper()]
    context = _build_context(
        canary_buf=canary_buf,
        violation_ring=violation_ring,
        violation_write_index=violation_write_index,
        slot_run_counter=slot_run_counter,
        kernel_run_counter=kernel_run_counter,
        enable_chain_position_assert=enable_chain_position_assert,
        real_kv_sources=real_kv_sources if check_fp else (),
        kernel_kind=kernel_kind,
        hash_mode=hash_mode_enum,
    )
    _verify_clean_once(context=context, plan=plan, check_fingerprint=check_fp)

    def fn() -> None:
        launch_canary_verify_kernel(
            context=context,
            plan=plan,
            check_verify_expected_token=False,
            check_fingerprint=check_fp,
        )

    return run_benchmark(fn)


if __name__ == "__main__":
    benchmark.run(print_data=True)
    benchmark_kernel_kind.run(print_data=True)
