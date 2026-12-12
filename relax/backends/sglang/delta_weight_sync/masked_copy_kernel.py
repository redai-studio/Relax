# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Masked writes into native SGLang weight slices."""

import torch
import triton
import triton.language as tl


_WORD_FORMATS = {
    torch.float16: (tl.uint16, 0x7FFF, 0x7C00),
    torch.bfloat16: (tl.uint16, 0x7FFF, 0x7F80),
    torch.float32: (tl.uint32, 0x7FFFFFFF, 0x7F800000),
}
_has_names = getattr(torch.Tensor, "has_names", None)


@triton.jit(do_not_specialize=["size"], do_not_specialize_on_alignment=["src"])
def _copy_present(
    dst, src, size, WORD: tl.constexpr, MAGNITUDE: tl.constexpr, INFINITY: tl.constexpr, BLOCK: tl.constexpr
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    present = offset < size
    bits = tl.load(src.to(tl.pointer_type(WORD)) + offset, mask=present, other=0)
    # Mask the store itself so a placeholder never reads or rewrites the installed word.
    present &= (bits & MAGNITUDE) <= INFINITY
    tl.store(dst.to(tl.pointer_type(WORD)) + offset, bits, mask=present)


@triton.jit(
    do_not_specialize=["size", "columns", "dst_stride", "src_stride"],
    do_not_specialize_on_alignment=["dst", "src"],
)
def _copy_present_rows(
    dst,
    src,
    size,
    columns,
    dst_stride,
    src_stride,
    WORD: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    INFINITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, column = offset // columns, offset % columns
    present = offset < size
    bits = tl.load(src.to(tl.pointer_type(WORD)) + row * src_stride + column, mask=present, other=0)
    present &= (bits & MAGNITUDE) <= INFINITY
    tl.store(dst.to(tl.pointer_type(WORD)) + row * dst_stride + column, bits, mask=present)


def warmup_copy_present(tensor: torch.Tensor) -> None:
    """Compile the common copy during seed publication, without launching or
    writing."""
    word_format = _WORD_FORMATS.get(tensor.dtype)
    if (
        word_format is not None
        and tensor.is_cuda
        and tensor.is_contiguous()
        and tensor.numel()
        and tensor.data_ptr() % 16 == 0
    ):
        with torch.cuda.device(tensor.device):
            _copy_present.warmup(tensor, tensor, 1, *word_format, BLOCK=256, grid=(1,))
            _copy_present_rows.warmup(tensor, tensor, 1, 1, 1, 1, *word_format, BLOCK=256, grid=(1,))


def copy_present(dst: torch.Tensor, src: torch.Tensor) -> bool:
    """Apply the common native copy in place.

    Return False for general PyTorch copy semantics.
    """
    word_format = _WORD_FORMATS.get(src.dtype)
    if (
        word_format is None
        or not dst.is_cuda
        or src.device != dst.device
        or src.dtype != dst.dtype
        or type(src) not in (torch.Tensor, torch.nn.Parameter)
        or type(dst) not in (torch.Tensor, torch.nn.Parameter)
        or src.layout != torch.strided
        or dst.layout != torch.strided
        or src.shape != dst.shape
        or src.is_neg()
        or dst.is_neg()
        or (_has_names is not None and (_has_names(src) or _has_names(dst)))
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
        or torch._is_functional_tensor(src)
        or torch._is_functional_tensor(dst)
        or (torch.is_grad_enabled() and (src.requires_grad or dst.requires_grad))
        or (dst.is_inference() and not torch.is_inference_mode_enabled())
    ):
        return False
    size = src.numel()
    dst_ptr, src_ptr = dst.data_ptr(), src.data_ptr()
    if not size or not dst_ptr or not src_ptr:
        return False
    contiguous = src.is_contiguous() and dst.is_contiguous()
    if contiguous:
        if abs(dst_ptr - src_ptr) < src.nbytes:
            return False
    else:
        # Native TP column slices retain the full matrix's row stride.
        if (
            src.ndim != 2
            or src.stride(1) != 1
            or dst.stride(1) != 1
            or src.stride(0) < src.shape[1]
            or dst.stride(0) < dst.shape[1]
        ):
            return False
        src_bytes = ((src.shape[0] - 1) * src.stride(0) + src.shape[1]) * src.element_size()
        dst_bytes = ((dst.shape[0] - 1) * dst.stride(0) + dst.shape[1]) * dst.element_size()
        if dst_ptr < src_ptr + src_bytes and src_ptr < dst_ptr + dst_bytes:
            return False
    block = 256
    with torch.cuda.device(dst.device):
        if contiguous:
            _copy_present[(triton.cdiv(size, block),)](dst, src, size, *word_format, BLOCK=block)
        else:
            _copy_present_rows[(triton.cdiv(size, block),)](
                dst, src, size, src.shape[1], dst.stride(0), src.stride(0), *word_format, BLOCK=block
            )
    torch.autograd.graph.increment_version(dst)
    return True
