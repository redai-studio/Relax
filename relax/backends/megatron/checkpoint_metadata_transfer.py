# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Batched zero-copy GPU-kernel D2H for MoEAlltoAllTokenDispatcher metadata.

Bypasses the D2H DMA copy engine so tiny routing-split tensors do not stall
behind in-flight activation offload transfers queued on the copy engine.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from torch import nn


logger = get_logger(__name__)
_MAX_ITEMS = 6
_MAX_ITEM_BYTES = 2048  # Up to 256 int64 elements per tensor (512 int32 words).
_BLOCK_I32 = _MAX_ITEM_BYTES // 4
_SLOT_BYTES = 8192
_RING_SLOTS = 128  # 1 MiB pinned host ring per GPU.
_KERNEL: Any = None
_RINGS: dict[int, _PinnedRing] = {}


def _get_kernel() -> Any:
    """Lazily define the fixed-specialization Triton copy kernel."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit(
        do_not_specialize=[
            "dst_addr",
            "o0",
            "n0",
            "o1",
            "n1",
            "o2",
            "n2",
            "o3",
            "n3",
            "o4",
            "n4",
            "o5",
            "n5",
        ]
    )
    def _copy_6_i32(
        dst_addr,
        s0,
        o0,
        n0,
        s1,
        o1,
        n1,
        s2,
        o2,
        n2,
        s3,
        o3,
        n3,
        s4,
        o4,
        n4,
        s5,
        o5,
        n5,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = tl.arange(0, BLOCK)
        base = dst_addr.to(tl.uint64).to(tl.pointer_type(tl.int32))
        if pid == 0:
            mask = idx < n0
            tl.store(base + o0 + idx, tl.load(s0 + idx, mask=mask, other=0), mask=mask)
        elif pid == 1:
            mask = idx < n1
            tl.store(base + o1 + idx, tl.load(s1 + idx, mask=mask, other=0), mask=mask)
        elif pid == 2:
            mask = idx < n2
            tl.store(base + o2 + idx, tl.load(s2 + idx, mask=mask, other=0), mask=mask)
        elif pid == 3:
            mask = idx < n3
            tl.store(base + o3 + idx, tl.load(s3 + idx, mask=mask, other=0), mask=mask)
        elif pid == 4:
            mask = idx < n4
            tl.store(base + o4 + idx, tl.load(s4 + idx, mask=mask, other=0), mask=mask)
        else:
            mask = idx < n5
            tl.store(base + o5 + idx, tl.load(s5 + idx, mask=mask, other=0), mask=mask)

    _KERNEL = _copy_6_i32
    return _KERNEL


def _load_cudart() -> ctypes.CDLL:
    with Path("/proc/self/maps").open() as maps:
        runtime = next(row.split(maxsplit=5)[-1].strip() for row in maps if "/libcudart.so" in row)
    return ctypes.CDLL(runtime)


class _PinnedRing:
    """Mapped pinned host ring written by a single high-priority SM kernel."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.kernel = _get_kernel()
        self.buf = torch.empty((_RING_SLOTS, _SLOT_BYTES // 4), dtype=torch.int32, device="cpu", pin_memory=True)
        cudart = _load_cudart()
        fn = cudart.cudaHostGetDevicePointer
        fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        dptr = ctypes.c_void_p()
        if fn(ctypes.byref(dptr), ctypes.c_void_p(self.buf.data_ptr()), 0) != 0 or not dptr.value:
            raise OSError("cudaHostGetDevicePointer failed for pinned metadata ring")
        self.dptr = int(dptr.value)
        self.dummy = torch.zeros(1, dtype=torch.int32, device=device)
        self.cursor = 0
        self.stream = torch.cuda.Stream(device=device, priority=-1)
        # Warm up the single unspecialized Triton binary once so training steps do not compile.
        with torch.cuda.stream(self.stream):
            self.kernel[(1,)](
                self.dptr,
                self.dummy,
                0,
                1,
                self.dummy,
                0,
                0,
                self.dummy,
                0,
                0,
                self.dummy,
                0,
                0,
                self.dummy,
                0,
                0,
                self.dummy,
                0,
                0,
                BLOCK=_BLOCK_I32,
                num_warps=2,
            )
        self.stream.synchronize()

    def copy_batch(
        self,
        items: list[tuple[Any, bool]],
        record_stream: bool,
        fallback: Callable[..., Any],
    ) -> tuple[list[Any], set[int]]:
        """Copy up to six small contiguous int32/int64 CUDA tensors into the
        next ring slot."""
        slot = self.cursor % _RING_SLOTS
        self.cursor += 1
        row_u8 = self.buf[slot].view(torch.uint8)
        slot_dptr = self.dptr + slot * _SLOT_BYTES
        offset_u32 = 0
        max_u32 = _SLOT_BYTES // 4
        srcs = [self.dummy] * _MAX_ITEMS
        offs = [0] * _MAX_ITEMS
        lens = [0] * _MAX_ITEMS
        results: list[Any] = [None] * len(items)
        ring_indices: set[int] = set()
        k = 0
        stream = self.stream
        for i, (tensor, as_numpy) in enumerate(items):
            if (
                k < _MAX_ITEMS
                and isinstance(tensor, torch.Tensor)
                and tensor.is_cuda
                and tensor.device == self.device
                and tensor.is_contiguous()
                and tensor.dtype in (torch.int32, torch.int64)
                and 0 < tensor.nbytes <= _MAX_ITEM_BYTES
                and not tensor.requires_grad
            ):
                n_u32 = tensor.nbytes // 4
                # Keep 8-byte alignment for int64 views.
                if tensor.dtype == torch.int64 and (offset_u32 & 1):
                    offset_u32 += 1
                if offset_u32 + n_u32 <= max_u32:
                    if record_stream:
                        tensor.record_stream(stream)
                    srcs[k] = tensor.detach().reshape(-1).view(torch.int32)
                    offs[k] = offset_u32
                    lens[k] = n_u32
                    cpu_t = row_u8[offset_u32 * 4 : (offset_u32 + n_u32) * 4].view(tensor.dtype).view(tensor.shape)
                    results[i] = cpu_t.numpy() if as_numpy else cpu_t
                    ring_indices.add(i)
                    offset_u32 += n_u32
                    k += 1
                    continue
            results[i] = fallback(tensor, as_numpy=as_numpy, record_stream=record_stream)
        if k > 0:
            self.kernel[(k,)](
                slot_dptr,
                srcs[0],
                offs[0],
                lens[0],
                srcs[1],
                offs[1],
                lens[1],
                srcs[2],
                offs[2],
                lens[2],
                srcs[3],
                offs[3],
                lens[3],
                srcs[4],
                offs[4],
                lens[4],
                srcs[5],
                offs[5],
                lens[5],
                BLOCK=_BLOCK_I32,
                num_warps=2,
            )
        return results, ring_indices


def _get_ring(device: torch.device) -> _PinnedRing:
    index = device.index if device.index is not None else torch.cuda.current_device()
    ring = _RINGS.get(index)
    if ring is None:
        ring = _RINGS[index] = _PinnedRing(torch.device("cuda", index))
    return ring


def _detach_ring_value(value: Any) -> Any:
    """Copy a tiny synced CPU view out of the ring so callers can retain it
    across wrap-around."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    return value.copy()


def _has_alltoall_dispatcher(model: nn.Module, dispatcher_cls: type) -> bool:
    return any(isinstance(getattr(module, "token_dispatcher", None), dispatcher_cls) for module in model.modules())


def install(device: torch.device | None = None, model: nn.Module | None = None) -> bool:
    """Patch MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize to use
    zero-copy kernel D2H."""
    try:
        from megatron.core.transformer.moe import token_dispatcher as td
    except ImportError:
        return False

    cls = getattr(td, "MoEAlltoAllTokenDispatcher", None)
    fallback = getattr(td, "maybe_move_tensor_to_cpu", None)
    if cls is None or fallback is None or not hasattr(cls, "_maybe_dtoh_and_synchronize"):
        return False
    if model is not None and not _has_alltoall_dispatcher(model, cls):
        return False

    dev = device or torch.device("cuda", torch.cuda.current_device())
    try:
        _get_ring(dev)
    except (AttributeError, ImportError, OSError, RuntimeError, StopIteration) as exc:
        logger.info("Skipping zero-copy MoE metadata transfer: %s", exc)
        return False

    if getattr(cls, "_relax_meta_direct", False):
        return True

    field_names = ("input_splits", "output_splits", "output_splits_tp", "num_out_tokens")

    def _maybe_dtoh_and_synchronize(self: Any, point: str, tokens_per_expert: Any = None) -> Any:
        if not self.drop_and_pad:
            if point == self.cuda_dtoh_point:
                cur = torch.cuda.current_stream()
                ring = _get_ring(cur.device)
                stream = ring.stream
                on_side = cur != stream
                if on_side:
                    stream.wait_stream(cur)
                include_ng = self.num_local_experts > 1 and not self.config.moe_permute_fusion
                items = [
                    (tokens_per_expert, False),
                    (self.input_splits, True),
                    (self.output_splits, True),
                    (self.output_splits_tp, True),
                    (self.num_out_tokens, False),
                ]
                if include_ng:
                    items.append((self.num_global_tokens_per_local_expert, False))
                with torch.cuda.stream(stream):
                    out, ring_indices = ring.copy_batch(items, on_side, fallback)
                tokens_per_expert = out[0]
                for offset, name in enumerate(field_names, start=1):
                    setattr(self, name, out[offset])
                if include_ng:
                    self.num_global_tokens_per_local_expert = out[5]
                pending_fields = [name for offset, name in enumerate(field_names, start=1) if offset in ring_indices]
                if include_ng and 5 in ring_indices:
                    pending_fields.append("num_global_tokens_per_local_expert")
                self._relax_meta_ring_pending = (out[0] if 0 in ring_indices else None, pending_fields)
                self.d2h_event = stream.record_event()
            if point == self.cuda_sync_point:
                self.d2h_event.synchronize()
                pending = getattr(self, "_relax_meta_ring_pending", None)
                if pending is not None:
                    self._relax_meta_ring_pending = None
                    ring_tpe, pending_fields = pending
                    if ring_tpe is not None:
                        cloned_tpe = _detach_ring_value(ring_tpe)
                        if getattr(self, "tokens_per_expert", None) is ring_tpe:
                            self.tokens_per_expert = cloned_tpe
                        if tokens_per_expert is ring_tpe:
                            tokens_per_expert = cloned_tpe
                    for name in pending_fields:
                        setattr(self, name, _detach_ring_value(getattr(self, name)))
        return tokens_per_expert

    cls._maybe_dtoh_and_synchronize = _maybe_dtoh_and_synchronize
    cls._relax_meta_direct = True
    return True
