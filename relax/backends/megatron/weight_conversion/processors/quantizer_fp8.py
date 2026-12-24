# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import re
from typing import Any, Optional, Sequence

import torch

from relax.utils.quant_cast.routed_fp8 import (
    ROUTED_EXPERT_TENSOR,
    is_routed_blockwise_fp8,
    is_routed_expert_projection,
    validate_routed_blockwise_fp8_ignore_list,
)


try:
    from relax.backends.megatron.kernels.fp8_kernel import blockwise_cast_to_fp8_triton
except ImportError:
    blockwise_cast_to_fp8_triton = None

try:
    from ...sglang import quant_weight_ue8m0, should_deepgemm_weight_requant_ue8m0, transform_scale_ue8m0
except ImportError:
    quant_weight_ue8m0 = None
    should_deepgemm_weight_requant_ue8m0 = None
    transform_scale_ue8m0 = None


_BF16_SENDER_PRESERVE_UE8M0_GRID_ENV = "RELAX_FP8_BF16_SENDER_PRESERVE_UE8M0_GRID"


def _resolve_online_weight_scale_fmt(
    args: Any,
    configured_scale_fmt: Optional[str],
    weight_block_size: Optional[Sequence[int]],
    *,
    pack_ue8m0: bool,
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


_FP8_DECODER_LINEAR_REST = frozenset(
    {
        "self_attention.linear_proj.weight",
        "self_attention.linear_qkv.weight",
        "mlp.linear_fc1.weight",
        "mlp.linear_fc2.weight",
        "mlp.shared_experts.linear_fc1.weight",
        "mlp.shared_experts.linear_fc2.weight",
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
    }
)


def _requires_packed_ue8m0(name, weight, block, args, receiver) -> bool:
    """Match SGLang's per-layer scale layout on reload."""
    if block != [128, 128] or should_deepgemm_weight_requant_ue8m0 is None:
        return False

    if ".experts." in name:
        # Match SGLang fp8.py: expert scales follow the MoE runner, independent of dense GEMM.
        runner = receiver.get("moe_runner_backend", getattr(args, "sglang_moe_runner_backend", "auto"))
        a2a = receiver.get("moe_a2a_backend", getattr(args, "sglang_moe_a2a_backend", "none"))
        if runner != "deep_gemm" and not (runner == "auto" and a2a in {"deepep", "mooncake", "nixl"}):
            return False
        output_dtype = torch.bfloat16
    else:
        runner = receiver.get("fp8_gemm_runner_backend", getattr(args, "sglang_fp8_gemm_runner_backend", "auto"))
        if runner not in {"auto", "deep_gemm"}:
            return False
        dtype = receiver.get("dtype", getattr(args, "sglang_dtype", "auto"))
        output_dtype = weight.dtype if dtype == "auto" else getattr(torch, dtype)

    return should_deepgemm_weight_requant_ue8m0(
        weight_block_size=block, output_dtype=output_dtype, weight_shape=weight.shape[-2:]
    )


def resolve_fp8_block_quant_policy(
    args: Any, quantization_config: Optional[dict[str, Any]]
) -> Optional[tuple[tuple[int, int], Optional[str]]]:
    """Return ``((block_m, block_n), resolved_scale_fmt)`` when online
    blockwise FP8 direct sync is supported on this runtime, else ``None``."""
    if not quantization_config or quantization_config.get("quant_method") != "fp8":
        return None
    if quantization_config.get("routed_experts_only"):
        validate_routed_blockwise_fp8_ignore_list(quantization_config)
        if not is_routed_blockwise_fp8(quantization_config):
            return None
    if quantization_config.get("fmt", "e4m3") != "e4m3":
        return None
    if quantization_config.get("activation_scheme") != "dynamic":
        return None
    weight_block_size = quantization_config.get("weight_block_size", None)
    if (
        not isinstance(weight_block_size, (list, tuple))
        or len(weight_block_size) != 2
        or any(type(v) is not int or v <= 0 for v in weight_block_size)
    ):
        return None
    scale_fmt = quantization_config.get("scale_fmt", None)
    if scale_fmt not in (None, "ue8m0"):
        return None
    block = [int(weight_block_size[0]), int(weight_block_size[1])]
    receivers = quantization_config.get("_sglang_receivers", ({},))
    probe = type("_Probe", (), {"dtype": torch.bfloat16, "shape": (block[0], block[1])})()
    probes = (
        ("mlp.experts.0.weight",)
        if quantization_config.get("routed_experts_only")
        else ("dense.weight", "mlp.experts.0.weight")
    )
    if any(
        _requires_packed_ue8m0(probe_name, probe, block, args, receiver)
        for receiver in receivers
        for probe_name in probes
    ):
        # Blackwell packed int32 UE8M0 scale layout stays on native fallback.
        return None
    resolved_scale_fmt = _resolve_online_weight_scale_fmt(args, scale_fmt, block, pack_ue8m0=False)
    return (block[0], block[1]), resolved_scale_fmt


def _megatron_name_matches_fp8_allowlist(megatron_name: str) -> bool:
    decoder_layers_pattern = r"module\.module\.(?:language_model\.)?decoder\.layers\.(\d+)\.(.+)"
    match = re.match(decoder_layers_pattern, megatron_name)
    if not match:
        mtp_layer_pattern = r"module\.module\.(?:language_model\.)?mtp\.layers\.(\d+)\.(.+)"
        match = re.match(mtp_layer_pattern, megatron_name)
        if not match:
            return False
        _, rest = match.groups()
        rest = re.sub(r"^(?:transformer_layer|mtp_model_layer(?:\.layers\.\d+)?)\.", "", rest)
    else:
        _, rest = match.groups()

    if rest.startswith("inner_layer."):
        rest = rest[len("inner_layer.") :]

    if re.fullmatch(r"mlp\.experts\.linear_fc[12]\.weight\d+", rest):
        return True

    return rest in _FP8_DECODER_LINEAR_REST


def _is_quantizable_by_ignore_list(
    hf_name: str,
    ndim: int,
    dtype: torch.dtype,
    ignore_set: set[str] | frozenset[str],
) -> bool:
    if not hf_name.endswith(".weight") or ndim != 2 or dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    module_name = _checkpoint_module_name(hf_name)
    while module_name:
        if module_name in ignore_set:
            return False
        module_name = module_name.rpartition(".")[0]
    return True


def should_fp8_quantize_param(
    megatron_name: str,
    hf_name: str,
    quantization_config: Optional[dict[str, Any]],
    *,
    ndim: int = 2,
    dtype: torch.dtype = torch.bfloat16,
) -> bool:
    """Return True iff native ``quantize_params_fp8`` quantizes
    ``(megatron_name, hf_name)``."""
    if not quantization_config or quantization_config.get("quant_method") != "fp8":
        return False
    if quantization_config.get("routed_experts_only"):
        module, _, param = megatron_name.replace(".to_wrap.", ".").rpartition(".")
        if not is_routed_expert_projection(module) or not re.fullmatch(r"weight\d+", param):
            return False
        if not is_routed_blockwise_fp8(quantization_config):
            raise ValueError("Routed experts require E4M3 128x128 blocks with continuous FP32 scales")
        match = ROUTED_EXPERT_TENSOR.fullmatch(hf_name)
        if match is None or match[4] != "weight" or ndim != 2 or dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"Expected an unquantized routed expert matrix, got {hf_name} {ndim=} {dtype=}")
        validate_routed_blockwise_fp8_ignore_list(quantization_config, hf_name)
        return True
    if not hf_name.endswith(".weight") or hf_name.endswith("_scale"):
        return False
    modules_to_not_convert = quantization_config.get("modules_to_not_convert", None)
    if modules_to_not_convert:
        return _is_quantizable_by_ignore_list(hf_name, ndim, dtype, set(modules_to_not_convert))
    return _megatron_name_matches_fp8_allowlist(megatron_name)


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
        if pack and quantization_config.get("routed_experts_only"):
            raise ValueError("Routed expert FP8 requires continuous FP32 scales, not packed UE8M0")
        grid = _resolve_online_weight_scale_fmt(args, scale_fmt, weight_block_size, pack_ue8m0=pack)
        return _quantize_param(name, weight, weight_block_size, grid, pack_ue8m0=pack)

    if quantization_config.get("routed_experts_only"):
        result = []
        for name, tensor in converted_named_params:
            if should_fp8_quantize_param(
                megatron_name, name, quantization_config, ndim=tensor.ndim, dtype=tensor.dtype
            ):
                result.extend(quantize(name, tensor))
            else:
                result.append((name, tensor))
        return result

    modules_to_not_convert = quantization_config.get("modules_to_not_convert", None)
    if modules_to_not_convert:
        return _quantize_params_fp8_by_ignore_list(converted_named_params, set(modules_to_not_convert), quantize)

    if not _megatron_name_matches_fp8_allowlist(megatron_name):
        return converted_named_params

    quantize_named_params = []
    for converted_name, param in converted_named_params:
        # skip bf16 weight_scale and input_scale
        if converted_name.endswith("_scale"):
            continue
        quantize_named_params.extend(quantize(converted_name, param))
    return quantize_named_params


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
        if _is_quantizable_by_ignore_list(name, param.dim(), param.dtype, modules_to_not_convert):
            quantize_named_params.extend(quantize(name, param))
        else:
            quantize_named_params.append((name, param))
    return quantize_named_params


def _quantize_param(name, weight, weight_block_size, scale_fmt=None, *, pack_ue8m0: bool):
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
            if blockwise_cast_to_fp8_triton is None:
                raise RuntimeError("Triton blockwise FP8 kernel is unavailable")
            qweight, scale = blockwise_cast_to_fp8_triton(weight, weight_block_size)
        scale_name = name.replace(".weight", ".weight_scale_inv")
    else:
        # per tensor quant
        scale = weight.abs().max().clamp(min=1e-12).to(torch.float32) / FP8_MAX
        qweight = (weight / scale).clamp(min=FP8_MIN, max=FP8_MAX).to(torch.float8_e4m3fn)
        scale = scale.view(1)
        scale_name = name.replace(".weight", ".weight_scale")
    return [(name, qweight), (scale_name, scale)]
