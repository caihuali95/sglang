from __future__ import annotations

from enum import IntEnum

import torch
import triton
import triton.language as tl


# debug=True so tl.device_assert below actually raises. Without it the assert
# is stripped at compile time and only tl.device_print fires (the assert is
# gated on the TRITON_DEBUG env var by default — see tl.device_assert docstring).
@triton.jit(debug=True)
def _phase_check_kernel(
    phase_ptr,
    enable_assert_ptr,
    EXPECT_PHASE: tl.constexpr,
    NEXT_PHASE: tl.constexpr,
    CALLER_TAG: tl.constexpr,
):
    cur = tl.load(phase_ptr)
    enable_assert = tl.load(enable_assert_ptr)
    if enable_assert != 0:
        if cur != EXPECT_PHASE:
            # constexpr values get baked into the prefix string at compile time;
            # only `cur` is runtime.
            tl.device_print(
                f"[SimplePhaseChecker FAIL] caller_tag={CALLER_TAG} "
                f"expect={EXPECT_PHASE} next={NEXT_PHASE} actual=",
                cur,
            )
        tl.device_assert(cur == EXPECT_PHASE, "SimplePhaseChecker: phase mismatch")
    tl.store(phase_ptr, NEXT_PHASE)


class SimplePhaseChecker:
    """GPU-side state machine for any int-keyed phase sequence."""

    @staticmethod
    def allocation_bytes() -> int:
        """The device bytes a checker holds: its phase and its assert flag."""
        return 2 * torch.int32.itemsize

    def __init__(self, *, initial_phase: int | IntEnum, device: torch.device) -> None:
        self._initial_phase = int(initial_phase)
        self._phase = torch.tensor(
            self._initial_phase, dtype=torch.int32, device=device
        )
        self._enable_assert_device = torch.zeros(1, dtype=torch.int32, device=device)
        self._caller_tag_registry: dict[str, int] = {}
        self._use_cuda_jit = self._phase.is_cuda and torch.version.hip is None
        self._cuda_fn = None

    def enable_assert(self) -> None:
        """Reset phase to initial_phase, then enable the device-side assert."""
        self.reset_to_idle()
        self._enable_assert_device.fill_(1)

    def disable_assert(self) -> None:
        """Disable the device-side assert in place without changing phase."""
        self._enable_assert_device.fill_(0)

    def update(
        self,
        *,
        expect_phase: int | IntEnum,
        next_phase: int | IntEnum,
        caller_name: str = "",
    ) -> None:
        tag = self._caller_tag_registry.get(caller_name)
        if tag is None:
            tag = self._resolve_caller_tag(caller_name)
        if self._use_cuda_jit:
            cuda_fn = self._cuda_fn
            if cuda_fn is None:
                from sglang.kernels.ops.kv_canary.verify import (
                    _jit_canary_checks_module,
                )

                cuda_fn = _jit_canary_checks_module().canary_phase_check_cuda
                self._cuda_fn = cuda_fn

            cuda_fn(
                self._phase,
                self._enable_assert_device,
                int(expect_phase),
                int(next_phase),
                tag,
            )
            return
        _phase_check_kernel[(1,)](
            self._phase,
            self._enable_assert_device,
            EXPECT_PHASE=int(expect_phase),
            NEXT_PHASE=int(next_phase),
            CALLER_TAG=tag,
        )

    def reset_to_idle(self) -> None:
        """Reset phase back to initial_phase without changing assertion mode."""
        self._phase.fill_(self._initial_phase)

    def _resolve_caller_tag(self, caller_name: str) -> int:
        registry = self._caller_tag_registry
        if caller_name not in registry:
            registry[caller_name] = len(registry) + 1
        return registry[caller_name]
