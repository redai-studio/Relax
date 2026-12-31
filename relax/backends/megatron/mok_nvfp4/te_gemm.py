# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Use TE grouped GEMM on already packed MoK NVFP4 operands and GPU splits."""

import torch
import triton


def _group(run, plane, width, *, column=False, output=None):
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
    from transformer_engine.pytorch.tensor.storage.grouped_tensor_storage import GroupedTensorStorage

    if not hasattr(run, "_te_counts"):
        run._te_counts = run.s.tokens_per_expert.to(torch.int64)
        run._te_offsets = {}
        run._te_quantizer = NVFP4Quantizer(
            rowwise=True, columnwise=True, with_2d_quantization=False, with_rht=False, stochastic_rounding=False
        )
    if width not in run._te_offsets:
        run._te_offsets[width] = GroupedTensorStorage.make_tensor_offsets(run._te_counts, width)
    options = dict(
        shape=(run.cap, width),
        dtype=torch.bfloat16,
        num_tensors=run.e,
        first_dims=run._te_counts,
        tensor_offsets=run._te_offsets[width],
    )
    if output is not None:
        return GroupedTensorStorage(**options, data=output.flatten())
    if column:
        options.update(columnwise_data=plane[0], columnwise_scale_inv=plane[1], columnwise_amax=plane[2])
    else:
        options.update(data=plane[0], scale_inv=plane[1], amax=plane[2])
    return GroupedTensorStorage(**options, quantizer=run._te_quantizer, with_gemm_swizzled_scales=True)


def _discrete(weights):
    from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage
    from transformer_engine_torch import DType

    cached = getattr(weights, "_te_operands", None)
    if cached is None:
        cached = []
        for value in weights.operands:
            rows, packed_k = value.packed.shape
            cached.append(
                NVFP4TensorStorage(
                    rowwise_data=value.packed,
                    rowwise_scale_inv=value.block_scales.view(
                        triton.cdiv(rows, 128) * 128, triton.cdiv(2 * packed_k, 64) * 4
                    ),
                    columnwise_data=None,
                    columnwise_scale_inv=None,
                    amax_rowwise=value.amax,
                    amax_columnwise=None,
                    fp4_dtype=DType.kFloat4E2M1,
                    quantizer=None,
                    with_gemm_swizzled_scales=True,
                    fake_dtype=torch.bfloat16,
                )
            )
        weights._te_operands = cached
    return cached


def project(run, activation, weights, n, k):
    from transformer_engine.pytorch.cpp_extensions.gemm import general_grouped_gemm_for_grouped_tensor

    out = torch.empty((run.cap, n), device=run.device, dtype=torch.bfloat16)
    general_grouped_gemm_for_grouped_tensor(
        _discrete(weights), _group(run, activation, k), _group(run, None, n, output=out), layout="TN"
    )
    return out


def accum(run, a, b, m, n, gradients):
    from transformer_engine.pytorch.cpp_extensions.gemm import general_grouped_gemm_for_grouped_tensor

    # Fresh BF16 MFSDP views are accepted directly by TE. No intermediate
    # pageable host-to-device pointer table (and stream synchronize) is needed.
    options = {"sm_margin": run.sm * run.dx_percent // 100} if hasattr(run, "dx_percent") else {}
    general_grouped_gemm_for_grouped_tensor(
        _group(run, b, n, column=True),
        _group(run, a, m, column=True),
        list(gradients),
        layout="NT",
        accumulate=True,
        **options,
    )
