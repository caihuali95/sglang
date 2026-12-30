"""KV-cache canary kernels: plan, write and verify canary slots."""

from sglang.kernels.registry import register_op
from sglang.kernels.spec import CUDA_ONLY, KernelBackend

# The launchers fall back to their torch references off CUDA, so no device pin.
for _mod, _fn, _backend in (
    ("plan.offsets_kernel", "launch_plan_offsets_kernel", KernelBackend.TRITON),
    ("plan.offsets_kernel", "snapshot_stores", KernelBackend.TRITON),
    ("page_gather", "gather_mla_pages", KernelBackend.TRITON),
    ("plan.offsets_kernel", "gather_fixed_candidate_hashes", KernelBackend.TRITON),
    ("plan.offsets_kernel", "gather_ragged_candidate_hashes", KernelBackend.TRITON),
    ("write", "launch_canary_write_kernel", KernelBackend.JIT),
    ("write", "extend_prefix_host", KernelBackend.JIT),
    ("verify", "launch_canary_verify_kernel", KernelBackend.JIT),
    ("verify", "launch_canary_verify_terminal_hashes_kernel", KernelBackend.JIT),
    ("canary_info", "launch_canary_info_kernel", KernelBackend.JIT),
    ("state", "launch_state_canary_seal_kernel", KernelBackend.JIT),
    ("state", "launch_state_canary_verify_kernel", KernelBackend.JIT),
    ("state", "launch_state_canary_derive_tags_from_labels_kernel", KernelBackend.JIT),
):
    register_op(f"kv_canary.{_fn}", _backend, module=_mod)
del _mod, _fn, _backend

register_op(
    "kv_canary.launch_canary_snapshot_decode_inputs",
    KernelBackend.JIT,
    CUDA_ONLY,
    module="write",
)

register_op(
    "kv_canary.prepare_admission_rows",
    KernelBackend.TRITON,
    CUDA_ONLY,
    module="plan.admission",
)

register_op(
    "kv_canary.launch_state_canary_prepare_forward_kernel",
    KernelBackend.JIT,
    CUDA_ONLY,
    module="state",
)

register_op(
    "kv_canary.launch_state_canary_prepare_graph_decode_kernel",
    KernelBackend.JIT,
    CUDA_ONLY,
    module="state",
)
