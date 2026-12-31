# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Native graph-safe TE NVFP4 grouping for raw, staged MoK BF16 activations."""

import torch
import triton


def cast(run, source, width, *, values, column, stochastic):
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    from . import kernels
    from .dy_dispatch import _dg_amax, _dy_amax, dispatch_metadata, stage_scales
    from .te_chunk import cast_chunks

    if (
        source not in (0, 1, 2)
        or not column
        or stochastic != (source != 1)
        or width != (2 * run.f if source == 0 else run.h)
    ):
        raise ValueError("Expected dual-layout dGU, X or dY for this MoK recipe")
    chunk_rows = min(524288, (2147483647 // width // 256) * 256)
    if run.cap <= chunk_rows or chunk_rows % 256 or chunk_rows < 256:
        raise ValueError("Expected chunked 128K MoK execution")
    maximum = tuple(torch.zeros(run.e, device=run.device, dtype=torch.float32) for _ in range(2))
    direct_column = True
    if not getattr(run, "_te_cast_extent_checked", False):
        active = run.ends[-1].to(torch.int64)
        torch._assert_async(
            (active >= 0) & (active <= run.cap), "MoK active rows exceed allocated capacity before NVFP4 casting"
        )
        run._te_cast_extent_checked = True
    if source in (1, 2):
        values = torch.empty((run.cap, width), device=run.device, dtype=torch.bfloat16)

        # The first update additionally executes an uncompressed X reference.
        wire = run._wire_dy if source == 2 else getattr(run, "_wire_x", 0)
        direct_column = bool(wire)
        dispatch = _dy_amax if wire else kernels.dispatch_amax
        if source == 2:
            dispatch_metadata[(run.comm * 32,)](
                run.s.peer_rank,
                run.s.peer_token_idx,
                run.peer[1],
                run.peer[2],
                run.ends,
                run.s.peer_rank,
                run.prob,
                E=run.e,
                TOP=run.w.topk,
                WIDTH=width,
                WEIGHTED=True,
                POINTERS=False,
                B=256,
                num_warps=4,
                num_stages=1,
            )

        peers = run.peer[1 if source == 2 else 0]
        options = {}
        if wire:
            cache = stage_scales(run.w, peers, wire, weighted=source == 2)
            options = {"Cache": cache, "WIRE": wire, "PREPARED": int(source == 2), "TOKENS": run.w.num_local_tokens}
        blocks = 8192 if wire else run.comm * 32
        dispatch_peer = run.s.peer_rank
        tile_rows, tile_columns, warps, stages = 16, 512, 4, 1
        aligned_source = run.peer_aligned16[int(source == 2)]
        dispatch[(blocks,)](
            dispatch_peer,
            run.s.peer_token_idx,
            peers,
            run.peer[2],
            run.ends,
            values,
            run.prob,
            *maximum,
            E=run.e,
            EPAD=triton.next_power_of_2(run.e),
            TOP=run.w.topk,
            WIDTH=width,
            WEIGHTED=source == 2,
            ROW=True,
            COLUMN=column,
            SIGN_MASK=0xD7E8,
            BR=tile_rows,
            BC=tile_columns,
            ALIGNED_SOURCE=aligned_source,
            num_warps=warps,
            num_stages=stages,
            **options,
        )

    else:
        _dg_amax[(run.sm * 8,)](
            values,
            run.ends,
            *maximum,
            E=run.e,
            EPAD=triton.next_power_of_2(run.e),
            WIDTH=width,
            BC=256,
            num_warps=4,
            num_stages=1,
        )
    if values is None or values.dtype != torch.bfloat16 or not values.is_contiguous():
        raise ValueError("TE MoK cast requires contiguous BF16 storage")
    quantizers = getattr(run.module, "_nvfp4_te_cast_quantizers", None)
    if quantizers is None:
        quantizers = {}
        run.module._nvfp4_te_cast_quantizers = quantizers
    key = (run.device, True, column, stochastic)
    if key not in quantizers:
        quantizer = NVFP4Quantizer(
            rowwise=True,
            columnwise=column,
            with_2d_quantization=False,
            with_rht=True,
            with_post_rht_amax=True,
            stochastic_rounding=stochastic,
        )
        quantizer.internal = True
        quantizer.optimize_for_gemm = True
        quantizers[key] = quantizer

    result = cast_chunks(run, values, width, quantizers[key], chunk_rows, maximum, direct_column=direct_column)
    if source == 2:
        run.module._direct_dy_count = getattr(run.module, "_direct_dy_count", 0) + 1
    return result
