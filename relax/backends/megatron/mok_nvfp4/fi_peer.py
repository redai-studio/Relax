# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Write FC2 outputs and dX directly to the peer MoK buffer."""

import torch
import triton
import triton.language as tl


@triton.jit
def _metadata(
    Ends,
    Wmax,
    Amax,
    Expert,
    Limit,
    Tiles,
    Alpha,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    CAP: tl.constexpr,
    B: tl.constexpr,
):
    index = tl.program_id(0) * B + tl.arange(0, B)
    starts = index * 256
    e = tl.arange(0, EPAD)
    ends = tl.load(Ends + e, e < E, other=2147483647)
    expert = tl.minimum(tl.sum((starts[:, None] >= ends[None, :]).to(tl.int32), 1), E - 1)
    limit = tl.minimum(starts + 256, tl.load(Ends + expert))
    tl.store(Expert + index, expert, index < CAP // 256)
    tl.store(Limit + index, limit, index < CAP // 256)
    if tl.program_id(0) == 0:
        tl.store(Tiles, tl.load(Ends + E - 1) // 256)
        a, w = tl.load(Amax + e, e < E, other=0), tl.load(Wmax + e, e < E, other=0)
        tl.store(Alpha + e, (w * a) * (1.0 / (2688.0 * 2688.0)), e < E)


_compiled = {}


def planes(weights):
    """Owned packed planes; released with the existing per-update weight
    cache."""
    result = getattr(weights, "_fi_peer_planes", None)
    if result is None:
        result = (
            torch.stack([value.packed for value in weights.operands]),
            torch.stack([value.block_scales for value in weights.operands]),
            torch.stack([value.amax.reshape(()) for value in weights.operands]),
        )
        weights._fi_peer_planes = result
    return result


def metadata(run, activation, weight_amax):
    expert = torch.empty(run.cap // 256, device=run.device, dtype=torch.int32)
    limit = torch.empty_like(expert)
    tiles = torch.empty(1, device=run.device, dtype=torch.int32)
    alpha = torch.empty(run.e, device=run.device, dtype=torch.float32)
    _metadata[(triton.cdiv(run.cap // 256, 128),)](
        run.ends,
        weight_amax,
        activation[2],
        expert,
        limit,
        tiles,
        alpha,
        E=run.e,
        EPAD=triton.next_power_of_2(run.e),
        CAP=run.cap,
        B=128,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return expert, limit, tiles, alpha


def launch(
    run, activation, contiguous_weights, routing_metadata, n, k, *, peer_rank, peer_slot, peer_ptrs, local_output, topk
):
    """Launch on the caller's compute stream; every remote bulk write is
    drained."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import cute
    from flashinfer.cute_dsl.utils import make_ptr

    from .peer_gemm import MoKNVFP4PeerGemm

    if torch.cuda.get_device_capability(run.device) != (10, 3):
        raise ValueError("Peer GEMM requires SM103")
    if (n, k) not in ((2560, 640), (2560, 1280), (2048, 512), (2048, 1024)) or run.cap % 256:
        raise ValueError("Peer GEMM requires a supported routed projection shape and 256-aligned capacity")
    if peer_rank.dtype != torch.int32 or peer_slot.dtype != torch.int32 or peer_ptrs.dtype != torch.int64:
        raise ValueError("MoK peer metadata must be int32 ranks/slots and int64 pointers")
    if any(t.device != run.device or t.shape != (run.cap,) or not t.is_contiguous() for t in (peer_rank, peer_slot)):
        raise ValueError("Peer rank and slot require contiguous same-device vectors of cap rows")
    if peer_ptrs.device != run.device or peer_ptrs.ndim != 1 or not peer_ptrs.is_contiguous() or not peer_ptrs.numel():
        raise ValueError("Peer pointers require a contiguous same-device nonempty vector")
    if (
        local_output.dtype != torch.bfloat16
        or local_output.device != run.device
        or local_output.ndim != 2
        or local_output.shape[1] != n
        or not local_output.is_contiguous()
        or local_output.data_ptr() % 32
        or topk <= 0
    ):
        raise ValueError("MoK peer destinations must be contiguous BF16")
    local_rows = local_output.numel() // n
    if local_rows % topk or local_output.numel() != local_rows * n:
        raise ValueError("Invalid peer output shape")
    expert, limit, tiles, alpha = routing_metadata
    b, bs, _ = contiguous_weights
    tensors = (
        activation[0],
        b,
        activation[1],
        bs,
        local_output,
        alpha,
        expert,
        limit,
        peer_slot,
        tiles,
        run.w.router_weight_buffer,
    )
    mode = run._wire_mode
    if mode not in ("row16", "row32", "bf16"):
        raise ValueError("Unexpected MoK peer format")
    row_mode = mode != "bf16"

    dtypes = (
        cutlass.Float4E2M1FN,
        cutlass.Float4E2M1FN,
        cutlass.Float8E4M3FN,
        cutlass.Float8E4M3FN,
        cutlass.BFloat16 if mode == "bf16" else cutlass.Float8E4M3FN,
        cutlass.Float32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Float32,
    )
    pointers = [
        make_ptr(
            dtype,
            tensor.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16 if i in (2, 3, 10) else (32 if i < 5 else 4),
        )
        for i, (dtype, tensor) in enumerate(zip(dtypes, tensors, strict=True))
    ]
    if row_mode:
        from .row_scale import factors

        gain_tensor = factors(
            run, activation[1], alpha, expert, tiles, peer_rank, peer_slot, peer_ptrs, k, int(mode[3:])
        )
        pointers += [make_ptr(cutlass.Float32, gain_tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)]
    else:
        pointers += [None]
    pointers += [
        make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=8 if i == 2 else 4)
        for i, (dtype, tensor) in enumerate(
            zip((cutlass.Int32, cutlass.Int32, cutlass.Int64), (peer_rank, peer_slot, peer_ptrs), strict=True)
        )
    ]
    peers = peer_ptrs.numel()
    dimensions = (run.cap, n, k, run.e, local_rows // topk, topk, peers)
    stream = cuda.CUstream(torch.cuda.current_stream(run.device).cuda_stream)
    from flashinfer.cute_dsl.utils import get_max_active_clusters

    tile_n, cluster_n, raster_m = 256, 1, False
    max_clusters = get_max_active_clusters(2 * cluster_n)
    if hasattr(run, "dx_percent"):
        max_clusters = max_clusters * run.dx_percent // 100
    if max_clusters < 1:
        raise ValueError("Peer GEMM requires at least one SM cluster")
    key = (run.device.index, n, k, run.e, peers, topk, tile_n, cluster_n, raster_m, max_clusters, mode)
    if key not in _compiled:
        kernel = MoKNVFP4PeerGemm(
            sf_vec_size=16,
            mma_tiler_mn=(256, tile_n),
            cluster_shape_mn=(2, cluster_n),
            raster_along_m=raster_m,
            enable_pdl=False,
            use_a_per_token_scale=False,
            use_fused_finalize=False,
        )
        kernel.q38_row = row_mode
        _compiled[key] = cute.compile(
            kernel.wrapper,
            *pointers,
            *dimensions,
            tile_size=256,
            scaling_vector_size=16,
            max_active_clusters=max_clusters,
            stream=stream,
        )
    _compiled[key](*pointers, *dimensions, stream=stream)


def project(run, activation, weights, n, k, scatter):
    if scatter not in (3, 4):
        raise ValueError("Only FC2 forward and FC1 dgrad scatter can use the peer projection")
    if not run.peer_aligned16[scatter]:
        raise ValueError("Peer bulk output requires every rendezvous address to be 16-byte aligned")
    contiguous = planes(weights)
    routing = metadata(run, activation, contiguous[2])
    destination = run.w.combine_buffer if scatter == 3 else run.w.d_x_routed_buffer
    launch(
        run,
        activation,
        contiguous,
        routing,
        n,
        k,
        peer_rank=run.s.peer_rank[: run.cap],
        peer_slot=run.s.peer_token_idx[: run.cap],
        peer_ptrs=run.peer[scatter],
        local_output=destination.view(-1, n),
        topk=run.w.topk,
    )
    return run.placeholder
