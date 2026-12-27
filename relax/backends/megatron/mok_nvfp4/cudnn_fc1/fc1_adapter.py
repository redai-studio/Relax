# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Isolated byte-plane adapter for canonical routed NVFP4 FC1.

Only the caller allocates/owns GPU buffers. There is no routing, quantization,
weight cache, communication or optimizer modification here. row_amax must be
zeroed on the launch stream before every call. write_gu=False removes the GU
descriptor/store at compile time, retaining BF16 rounding before SwiGLU.
"""

import cuda.bindings.driver as cuda
import cutlass
from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode
from cutlass import cute
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import make_fake_tensor

from .kernel import BlockScaledMoEGroupedGemmGluHadamardKernel


@cute.jit
def from_byte_planes(
    kernel: cutlass.Constexpr,
    a_bytes: cute.Tensor,
    b_ptrs: cute.Tensor,
    sfa_bytes: cute.Tensor,
    sfb_ptrs: cute.Tensor,
    workspace: cute.Tensor,
    gu: cute.Tensor,
    hidden: cute.Tensor,
    row_amax: cute.Tensor,
    offsets: cute.Tensor,
    alpha: cute.Tensor,
    unit_probability: cute.Tensor,
    max_active_clusters: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    m = a_bytes.shape[0]
    h, f = 2 * a_bytes.shape[1], hidden.shape[1]
    # Tensor strides can span more than 2**32 elements at 128K and top-8.
    rows = cutlass.Int64(m)
    a = cute.make_tensor(
        cute.recast_ptr(a_bytes.iterator, dtype=cutlass.Float4E2M1FN),
        cute.make_layout((m, h, 1), stride=(h, 1, rows * h)),
    )
    sfa = cute.make_tensor(
        cute.recast_ptr(sfa_bytes.iterator, dtype=cutlass.Float8E4M3FN),
        cute.make_layout(sfa_bytes.shape, stride=sfa_bytes.stride),
    )
    c = None
    if cutlass.const_expr(kernel.write_gu):
        c = cute.make_tensor(gu.iterator, cute.make_layout((m, 2 * f, 1), stride=(2 * f, 1, rows * 2 * f)))
    d = cute.make_tensor(hidden.iterator, cute.make_layout((m, f, 1), stride=(f, 1, rows * f)))
    maxima = cute.make_tensor(
        row_amax.iterator, cute.make_layout((kernel.expert_cnt, 1), stride=(1, kernel.expert_cnt))
    )
    # FC1 never applies router probabilities. A scalar one avoids allocating a
    # cap-sized immutable plane; this view is independent of expert row offsets.
    prob = cute.make_tensor(unit_probability.iterator, cute.make_layout((m, 1, 1), stride=(0, 0, 0)))
    kernel(
        a,
        b_ptrs.iterator,
        sfa,
        sfb_ptrs.iterator,
        cutlass.Int32(2 * f),
        cutlass.Int32(h),
        cutlass.Int64(h),
        OperandMajorMode.K,
        workspace.iterator,
        c,
        d,
        maxima,
        None,
        offsets,
        alpha,
        prob,
        None,
        None,
        max_active_clusters,
        stream,
    )


def make_kernel(experts: int, *, write_gu: bool = True):
    if not 0 < experts <= 1024:
        raise ValueError("Invalid expert count")
    return BlockScaledMoEGroupedGemmGluHadamardKernel(
        sf_vec_size=16,
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DISCRETE,
        use_dynamic_sched=False,
        act_func="swiglu",
        enable_bias=False,
        use_tmem_post_rht_amax=False,
        write_gu=write_gu,
    )


def fake_signature(
    rows: int, experts: int, workspace_bytes: int, *, h: int = 2560, f: int = 640, write_gu: bool = True
):
    if rows <= 0 or rows % 256:
        raise ValueError("Capacity must be positive and 256-aligned")
    if (h, f) not in ((2560, 640), (2048, 512)):
        raise ValueError("Unsupported routed FC1 projection shape")

    def fake(dtype, shape, stride):
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    return (
        fake(cutlass.Uint8, (rows, h // 2), (h // 2, 1)),
        fake(cutlass.Int64, (experts,), (1,)),
        fake(cutlass.Uint8, (rows * (h // 16),), (1,)),
        fake(cutlass.Int64, (experts,), (1,)),
        fake(cutlass.Uint8, (max(workspace_bytes, 16),), (1,)),
        fake(cutlass.BFloat16, (rows, 2 * f), (2 * f, 1)) if write_gu else None,
        fake(cutlass.BFloat16, (rows, f), (f, 1)),
        fake(cutlass.Float32, (experts,), (1,)),
        fake(cutlass.Int32, (experts,), (1,)),
        fake(cutlass.Float32, (experts,), (1,)),
        fake(cutlass.Float32, (1,), (1,)),
    )


def compile_adapter(
    rows: int,
    experts: int,
    max_active_clusters: int,
    *,
    options: str,
    h: int = 2560,
    f: int = 640,
    write_gu: bool = True,
):
    """No CUDA query/launch: works with fake descriptors on a CPU-only host."""
    if max_active_clusters <= 0:
        raise ValueError("At least one active cluster is required")
    kernel = make_kernel(experts, write_gu=write_gu)
    signature = fake_signature(rows, experts, kernel.get_workspace_bytes(), h=h, f=f, write_gu=write_gu)
    compiled = cute.compile(
        from_byte_planes,
        kernel,
        *signature,
        max_active_clusters,
        cuda.CUstream(0),
        options=options,
    )
    return kernel, compiled
