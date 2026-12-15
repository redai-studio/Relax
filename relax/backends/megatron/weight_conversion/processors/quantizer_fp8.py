# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import re
from typing import Any, Optional, Sequence

import torch

from relax.backends.megatron.kernels.fp8_kernel import blockwise_cast_to_fp8_triton

from ...sglang import quant_weight_ue8m0, should_deepgemm_weight_requant_ue8m0, transform_scale_ue8m0


_BF16_SENDER_PRESERVE_UE8M0_GRID_ENV = "RELAX_FP8_BF16_SENDER_PRESERVE_UE8M0_GRID"


def _resolve_online_weight_scale_fmt(
    args: Any,
    configured_scale_fmt: Optional[str],
    weight_block_size: Optional[Sequence[int]],
    *,
    pack_ue8m0: bool = False,
) -> Optional[str]:
    """Resolve the online sender's weight scale grid from the trainer
    policy."""
    if configured_scale_fmt != "ue8m0":
        return configured_scale_fmt

    # BF16 training has no trainer-side FP8 weight grid. Preserve the public
    # pre-5392 behavior by default: ordinary FP32 scales on Hopper, while
    # the receiver can still require packed UE8M0 for eligible layers.
    # Reproducing the checkpoint's UE8M0 grid is an explicit DSV4-style opt-in.
    if getattr(args, "fp8", None) is None:
        preserve_ue8m0_grid = os.environ.get(_BF16_SENDER_PRESERVE_UE8M0_GRID_ENV, "0")
        if preserve_ue8m0_grid not in ("0", "1"):
            raise ValueError(f"{_BF16_SENDER_PRESERVE_UE8M0_GRID_ENV} must be 0 or 1, got {preserve_ue8m0_grid!r}")
        return configured_scale_fmt if preserve_ue8m0_grid == "1" else None

    fp8_recipe = getattr(args, "fp8_recipe", None)
    fp8_recipe = getattr(fp8_recipe, "value", fp8_recipe)
    use_fp32_scales = os.environ.get("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "0") == "1"
    if fp8_recipe != "blockwise" or not use_fp32_scales:
        return configured_scale_fmt

    if list(weight_block_size or []) != [128, 128]:
        raise RuntimeError(
            "stock FP8 blockwise training with FP32 scales requires a 128x128 online weight block, "
            f"got {weight_block_size!r}"
        )
    if should_deepgemm_weight_requant_ue8m0 is None:
        raise RuntimeError(
            "cannot validate ordinary FP32 online weight scales because SGLang's "
            "UE8M0 runtime capability check is unavailable"
        )
    if pack_ue8m0:
        raise RuntimeError(
            "stock FP8 blockwise training uses ordinary FP32 weight scales, but the rollout runtime "
            "requires packed UE8M0 scales"
        )

    # ``None`` selects the existing amax/448 FP32-scale quantizer below. Keep the
    # checkpoint's configured scale format untouched for SGLang activation paths.
    return None


def _requires_packed_ue8m0(name, weight, block, args, receiver) -> bool:
    """Match SGLang's per-layer scale layout on reload."""
    if block != [128, 128] or should_deepgemm_weight_requant_ue8m0 is None:
        return False

    if ".experts." in name:
        # Match SGLang fp8.py: expert scales follow the MoE runner, independent of dense GEMM.
        runner = receiver.get("moe_runner_backend", args.sglang_moe_runner_backend)
        a2a = receiver.get("moe_a2a_backend", args.sglang_moe_a2a_backend)
        if runner != "deep_gemm" and not (runner == "auto" and a2a in {"deepep", "mooncake", "nixl"}):
            return False
        output_dtype = torch.bfloat16
    else:
        runner = receiver.get("fp8_gemm_runner_backend", args.sglang_fp8_gemm_runner_backend)
        if runner not in {"auto", "deep_gemm"}:
            return False
        dtype = receiver.get("dtype", args.sglang_dtype)
        output_dtype = weight.dtype if dtype == "auto" else getattr(torch, dtype)

    return should_deepgemm_weight_requant_ue8m0(
        weight_block_size=block, output_dtype=output_dtype, weight_shape=weight.shape[-2:]
    )


def quantize_params_fp8(args, megatron_name, converted_named_params, quantization_config):
    assert quantization_config["quant_method"] == "fp8"
    fmt = quantization_config.get("fmt", "e4m3")
    assert fmt == "e4m3", f"Unsupported FP8 format: {fmt}"
    assert quantization_config["activation_scheme"] == "dynamic"
    weight_block_size = quantization_config.get("weight_block_size", None)
    scale_fmt = quantization_config.get("scale_fmt", None)
    assert scale_fmt in (None, "ue8m0"), f"Unsupported FP8 scale format: {scale_fmt}"
    receivers = quantization_config.get("_sglang_receivers", ({},))

    def quantize(name, weight):
        # One payload serves all engine groups. Different runners can still
        # agree on ordinary FP32 scales (e.g. on Hopper).
        layouts = {_requires_packed_ue8m0(name, weight, weight_block_size, args, r) for r in receivers}
        if len(layouts) != 1:
            raise ValueError(f"Rollout receivers require different FP8 scale layouts for {name}")
        pack = layouts.pop()
        grid = _resolve_online_weight_scale_fmt(args, scale_fmt, weight_block_size, pack_ue8m0=pack)
        return _quantize_param(name, weight, weight_block_size, grid, pack_ue8m0=pack)

    modules_to_not_convert = quantization_config.get("modules_to_not_convert", None)
    if modules_to_not_convert:
        return _quantize_params_fp8_by_ignore_list(converted_named_params, set(modules_to_not_convert), quantize)

    decoder_layers_pattern = r"module\.module\.decoder\.layers\.(\d+)\.(.+)"
    match = re.match(decoder_layers_pattern, megatron_name)

    if not match:
        # check mtp layers
        mtp_layer_pattern = r"module\.module\.mtp\.layers\.(\d+)\.(.+)"
        match = re.match(mtp_layer_pattern, megatron_name)
        if not match:
            return converted_named_params
        layer_idx, rest = match.groups()
        rest = rest.replace("transformer_layer.", "")
    else:
        layer_idx, rest = match.groups()

    # experts
    expert_pattern = r"mlp.experts\.(.+)\.weight(\d+)"
    match = re.match(expert_pattern, rest)
    if match:
        rest, expert_idx = match.groups()
        if rest in [
            "linear_fc1",
            "linear_fc2",
        ]:
            quantize_named_params = []
            for converted_name, param in converted_named_params:
                # skip bf16 weight_scale and input_scale
                # TODO: find a clearer way.
                if converted_name.endswith("_scale"):
                    continue
                quantize_named_params.extend(quantize(converted_name, param))

            return quantize_named_params

    # shared expert
    shared_expert_pattern = r"mlp.shared_experts\.(.+)"
    match = re.match(shared_expert_pattern, rest)
    if match:
        rest = match.groups()[0]
        if rest in [
            "linear_fc1.weight",
            "linear_fc2.weight",
        ]:
            quantize_named_params = []
            for converted_name, param in converted_named_params:
                quantize_named_params.extend(quantize(converted_name, param))

            return quantize_named_params

    if rest in [
        "self_attention.linear_proj.weight",
        "self_attention.linear_qkv.weight",
        "mlp.linear_fc1.weight",
        "mlp.linear_fc2.weight",
        # mla
        "self_attention.linear_q_proj.weight",
        "self_attention.linear_q_down_proj.weight",
        "self_attention.linear_q_up_proj.weight",
        "self_attention.linear_kv_down_proj.weight",
        "self_attention.linear_kv_up_proj.weight",
        # indexer
        "self_attention.wq_b.weight",
        "self_attention.wk.weight",
        # DeepSeek-V4 (experimental_attention_variant="dsv4_hybrid"). Both names are
        # created only by transformer/experimental_attention_variant/
        # deepseek_v4_hybrid_attention.py, so they cannot collide with the V3-style
        # MLA names above (which split KV into down/up) or with GLM5's DSA indexer
        # (self_attention.wq_b, already listed).
        #   linear_kv_proj -> attn.wkv, one fused KV down-projection
        #   indexer.linear_wq_b -> attn.indexer.wq_b, the only FP8 tensor in the indexer
        # Deliberately absent, because DeepSeek-V4-Flash keeps them BF16/F32 on disk
        # and quantizing them would silently corrupt the pushed weights:
        #   linear_o_group_proj (attn.wo_a) - a bare nn.Parameter with no ".weight"
        #       suffix, so it matches nothing here; its partner linear_proj
        #       (attn.wo_b) IS fp8 and is already covered above,
        #   core_attention[.indexer].compressor.linear_wkv / linear_wgate,
        #   *_hyper_connection.mapping_proj.weight (fp32 hc_*_fn).
        "self_attention.linear_kv_proj.weight",
        "self_attention.core_attention.indexer.linear_wq_b.weight",
    ]:
        quantize_named_params = []
        for converted_name, param in converted_named_params:
            quantize_named_params.extend(quantize(converted_name, param))

        return quantize_named_params

    # for other parameters, we just return the original converted_named_params
    return converted_named_params


def _checkpoint_module_name(hf_name):
    module = hf_name[: -len(".weight")] if hf_name.endswith(".weight") else hf_name
    match = re.match(r"(.*\.experts)\.\d+\.(gate_proj|up_proj|down_proj)$", module)
    if match:
        base, proj = match.groups()
        fused = "down_proj" if proj == "down_proj" else "gate_up_proj"
        return f"{base}.{fused}"
    return module


def _quantize_params_fp8_by_ignore_list(converted_named_params, modules_to_not_convert, quantize):
    quantize_named_params = []
    for name, param in converted_named_params:
        module_name = _checkpoint_module_name(name)
        ignored = False
        while module_name:
            if module_name in modules_to_not_convert:
                ignored = True
                break
            module_name = module_name.rpartition(".")[0]
        is_quantizable = (
            name.endswith(".weight")
            and param.dim() == 2
            and param.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and not ignored
        )
        if is_quantizable:
            quantize_named_params.extend(quantize(name, param))
        else:
            quantize_named_params.append((name, param))
    return quantize_named_params


def _quantize_param(name, weight, weight_block_size, scale_fmt=None, *, pack_ue8m0=False):
    assert name.endswith(".weight"), f"Expected weight parameter, got {name}"
    FP8_MIN = torch.finfo(torch.float8_e4m3fn).min
    FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
    if weight_block_size is not None:
        if scale_fmt == "ue8m0" or pack_ue8m0:
            if quant_weight_ue8m0 is None:
                raise RuntimeError("SGLang's UE8M0 FP8 quantizer is unavailable")
            qweight, scale = quant_weight_ue8m0(weight, weight_block_size=weight_block_size)
            if pack_ue8m0:
                # DCS broadcasts contiguous tensors. DeepGEMM packs scales in MN-major order.
                scale = transform_scale_ue8m0(scale, mn=qweight.shape[-2]).contiguous()
        else:
            qweight, scale = blockwise_cast_to_fp8_triton(weight, weight_block_size)
        scale_name = name.replace(".weight", ".weight_scale_inv")
    else:
        # per tensor quant
        scale = weight.abs().max().clamp(min=1e-12).to(torch.float32) / FP8_MAX
        qweight = (weight / scale).clamp(min=FP8_MIN, max=FP8_MAX).to(torch.float8_e4m3fn)
        scale = scale.view(1)
        scale_name = name.replace(".weight", ".weight_scale")
    return [(name, qweight), (scale_name, scale)]
