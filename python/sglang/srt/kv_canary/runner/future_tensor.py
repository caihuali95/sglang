from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import torch

from sglang.srt.utils import is_device_stream_capturing

_PayloadDict = dict[str, Any]
_TensorOrDict = Union[torch.Tensor, _PayloadDict]

_DUMMY_DICT_KEY = "__dummy_key__"


class DelayedHostInts:
    """Snapshot a persistent vector of device integers on its producing stream.

    With ``ring_size=1`` (default), ``step()`` drains the previous slot before
    issuing the next copy. With ``ring_size > 1``, ``step_nonblocking()`` uses
    a ring of pinned host slots and only drains events that have already
    completed (``.query()``), avoiding per-step CPU stalls under overlap
    scheduling while ``drain_all()`` synchronously flushes every pending slot.
    """

    def __init__(self, source: torch.Tensor, *, ring_size: int = 1) -> None:
        if ring_size < 1:
            raise ValueError(f"ring_size must be >= 1, got {ring_size}")
        self._source = source
        self._module = torch.get_device_module(source.device)
        self._ring_size = int(ring_size)
        pin = source.device.type != "cpu"
        self._hosts = [
            torch.empty_like(source, device="cpu", pin_memory=pin)
            for _ in range(self._ring_size)
        ]
        self._events = [self._module.Event() for _ in range(self._ring_size)]
        self._pending: list[tuple[torch.Tensor, torch.Event, Any] | None] = [
            None
        ] * self._ring_size
        self._head = 0
        self._count = 0

    def _front(self) -> tuple[torch.Tensor, torch.Event, Any]:
        item = self._pending[self._head]
        assert item is not None
        return item

    def _pop(self) -> tuple[list[int], Any]:
        host, _, meta = self._front()
        self._pending[self._head] = None
        self._head = (self._head + 1) % self._ring_size
        self._count -= 1
        return host.tolist(), meta

    def _enqueue(
        self, meta: Any, snapshot: tuple[torch.Tensor, torch.Event] | None = None
    ) -> None:
        slot = (self._head + self._count) % self._ring_size
        if snapshot is None:
            host, event = self._hosts[slot], self._events[slot]
            host.copy_(self._source, non_blocking=True)
            event.record(self._module.current_stream(self._source.device))
        else:
            host, event = snapshot
        self._pending[slot] = host, event, meta
        self._count += 1

    def drain(self) -> list[int] | None:
        if not self._count:
            return None
        self._front()[1].synchronize()
        return self._pop()[0]

    def drain_all(self) -> list[tuple[list[int], Any]]:
        out = []
        while self._count:
            self._front()[1].synchronize()
            out.append(self._pop())
        return out

    def step(self) -> list[int] | None:
        value = self.drain()
        self._enqueue(None)
        return value

    def step_nonblocking(
        self,
        meta: Any = None,
        *,
        snapshot: tuple[torch.Tensor, torch.Event] | None = None,
    ) -> list[tuple[list[int], Any]]:
        ready = []
        while self._count:
            event = self._front()[1]
            if not event.query():
                if self._count < self._ring_size:
                    break
                event.synchronize()
            ready.append(self._pop())
        self._enqueue(meta, snapshot)
        return ready


@dataclass(slots=True, kw_only=True)
class FutureTensors:
    _data: Optional[_PayloadDict]
    _event: Optional[torch.Event]
    # Device-source clones must outlive the async d2h copy.
    _retained_device_clones: Optional[dict[str, torch.Tensor]] = None

    @classmethod
    def device_to_host(
        cls,
        xs_device: _TensorOrDict,
        *,
        d2h_stream: torch.Stream,
        host_pool: Optional[dict[str, torch.Tensor]] = None,
    ) -> FutureTensors:
        if not isinstance(xs_device, dict):
            xs_device = {_DUMMY_DICT_KEY: xs_device}

        first_tensor = next(
            (x for x in xs_device.values() if isinstance(x, torch.Tensor)), None
        )
        if first_tensor is None:
            raise ValueError(
                f"FutureTensors.device_to_host requires at least one tensor entry; "
                f"got dict with keys={list(xs_device)} containing no Tensor"
            )
        device = first_tensor.device
        del first_tensor

        assert not is_device_stream_capturing(device), (
            "FutureTensors.device_to_host must not be called during cuda-graph "
            "capture: the d2h side-stream copy + pinned-host alloc cannot be "
            "captured. Upper-layer callers are responsible for placing the d2h "
            "staging OUTSIDE the cuda graph (not inside it)."
        )

        tensors_device = {
            k: v for k, v in xs_device.items() if isinstance(v, torch.Tensor)
        }
        non_tensors_device = {
            k: v for k, v in xs_device.items() if not isinstance(v, torch.Tensor)
        }
        del xs_device

        # Must happen in current stream, not d2h stream
        tensors_device_cloned = {
            key: x.detach().clone() for key, x in tensors_device.items()
        }

        tensors_host: dict[str, torch.Tensor] = {}
        pin = device.type != "cpu"
        for key, x in tensors_device.items():
            cached = host_pool.get(key) if host_pool is not None else None
            if (
                cached is not None
                and cached.shape == x.shape
                and cached.dtype == x.dtype
            ):
                tensors_host[key] = cached
            else:
                buf = torch.empty(x.shape, dtype=x.dtype, pin_memory=pin)
                if host_pool is not None:
                    host_pool[key] = buf
                tensors_host[key] = buf

        device_module = torch.get_device_module(device)
        d2h_stream.wait_stream(device_module.current_stream(device))
        with device_module.stream(d2h_stream):
            for key in tensors_device_cloned:
                tensors_host[key].copy_(tensors_device_cloned[key], non_blocking=True)
            event = device_module.Event()
            event.record()

        return cls(
            _data=tensors_host | non_tensors_device,
            _event=event,
            _retained_device_clones=tensors_device_cloned,
        )

    def is_ready(self) -> bool:
        return self._event is None or bool(self._event.query())

    def wait(self, *, already_ready: bool = False) -> _TensorOrDict:
        data = self._data
        event = self._event
        retained_device_clones = self._retained_device_clones
        self._data = None
        self._event = None
        self._retained_device_clones = None

        if data is None or event is None:
            raise RuntimeError("FutureTensors.wait() was called more than once")

        # Releasing clones AFTER event completion so the d2h copy finishes
        # reading from them before they become free-able.
        if not already_ready:
            event.synchronize()
        del retained_device_clones

        if _DUMMY_DICT_KEY in data:
            data = data[_DUMMY_DICT_KEY]

        return data


@dataclass(slots=True, kw_only=True)
class DelayedDeviceHostHandler:
    """Stage device-side compute at step T, drain + postprocess host copy at step T+1."""

    d2h_stream: torch.Stream
    _future: Optional[FutureTensors] = field(default=None)
    _host_pool: dict[str, torch.Tensor] = field(default_factory=dict)

    def drain(self, postprocess_on_host: Callable[[_TensorOrDict], None]) -> None:
        pending, self._future = self._future, None
        if pending is not None:
            postprocess_on_host(pending.wait())

    def step(
        self,
        *,
        compute_on_device: Callable[[], Optional[_TensorOrDict]],
        postprocess_on_host: Callable[[_TensorOrDict], None],
        blocking: bool = True,
    ) -> None:
        pending = self._future
        ready = pending is not None and pending.is_ready()
        if pending is not None and not blocking and not ready:
            # Only wait for the pinned pool if another snapshot is due.
            device_data = compute_on_device()
            if device_data is None:
                return
            self.drain(postprocess_on_host)
        else:
            if pending is not None:
                self._future = None
                postprocess_on_host(pending.wait(already_ready=ready))
            device_data = compute_on_device()

        if device_data is not None:
            self._future = FutureTensors.device_to_host(
                device_data,
                d2h_stream=self.d2h_stream,
                host_pool=self._host_pool,
            )
