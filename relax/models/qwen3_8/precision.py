# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Selective FP8 and NVFP4 compute and parameter storage for Qwen3.8 and Qwen4.

Blockwise FP8 can target only routed experts. NVFP4 uses its own expert and
attention projection policies during forward and activation recomputation.
"""

import os
from argparse import Namespace
from collections.abc import Callable, Sequence
from typing import Any

import torch

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.quant_cast import get_hf_quantization_config, resolve_push_quantization_config
from relax.utils.quant_cast.routed_fp8 import (
    is_decoder_layer,
    is_routed_blockwise_fp8,
    is_routed_expert_projection,
    validate_routed_blockwise_fp8_ignore_list,
)


logger = get_logger(__name__)


def is_qwen_fp8_source(bridge: Any) -> bool:
    config = getattr(getattr(bridge, "hf_pretrained", None), "config", None)
    return (
        getattr(config, "model_type", None) in {"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"}
        and (get_hf_quantization_config(config) or {}).get("quant_method") == "fp8"
    )


def get_bf16_reference_loader(bridge: Any) -> Callable[[str], torch.Tensor] | None:
    """Use the HF import scales for MTP or vision weights copied during plain
    export."""
    if not is_qwen_fp8_source(bridge):
        return None
    model_bridge = bridge._model_bridge

    def load(name: str) -> torch.Tensor:
        tensor = model_bridge._load_fp8_hf_weight(name, bridge.hf_pretrained.state)
        return tensor.bfloat16() if tensor.is_floating_point() else tensor

    return load


def validate_fp8_hf_import(bridge: Any, optimizer: Any = None) -> bool:
    """Require scale-aware loading for Qwen FP8 sources before copying any
    weights."""
    if not is_qwen_fp8_source(bridge):
        return False
    if not getattr(bridge._model_bridge, "supports_fp8_hf_import", False):
        raise RuntimeError(
            "Qwen3.8 FP8 HF checkpoints require the scale-aware Megatron Bridge from the Relax image "
            "on every training node to load the original scales"
        )
    if optimizer is not None:
        for child in getattr(optimizer, "chained_optimizers", (optimizer,)):
            config = child.config
            if (
                not config.use_distributed_optimizer
                or config.main_params_dtype != torch.float32
                or config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
                or getattr(config, "optimizer_cpu_offload", False)
                or getattr(getattr(child, "ddp_config", None), "use_megatron_fsdp", False)
            ):
                raise ValueError(
                    "Qwen3.8 FP8 HF import requires Megatron-managed distributed FP32 masters. "
                    "Use the MXFP8 recipe without optimizer CPU offload, or disable "
                    "--use-precision-aware-optimizer for a pure BF16 reference run. Megatron FSDP is unsupported."
                )
    logger.info("Qwen3.8 FP8 HF import: preserve original scales and FP32 dequantized optimizer initial values")
    return True


@torch.no_grad()
def _store_quantized_weights(module: torch.nn.Module, recipe: str) -> None:
    """Convert before DDP/optimizer construction, retaining Megatron
    metadata."""
    from transformer_engine import pytorch as te

    if getattr(module, "primary_weights_in_fp8", False):
        return
    if module._fp8_workspaces:
        raise RuntimeError("Configure Qwen3.8 quantized parameter storage before the first forward")
    if recipe == "nvfp4":
        from transformer_engine.common.recipe import NVFP4BlockScaling
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Tensor

        scaling, tensor_type = NVFP4BlockScaling(), NVFP4Tensor
    else:
        from transformer_engine.common.recipe import Format, MXFP8BlockScaling
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor

        scaling, tensor_type = MXFP8BlockScaling(fp8_format=Format.E4M3), MXFP8Tensor
    module.primary_weights_in_fp8 = True
    with te.fp8_model_init(enabled=True, recipe=scaling):
        module.init_fp8_metadata(num_gemms=getattr(module, "num_gemms", 1))
    for name, parameter in list(module.named_parameters(recurse=False)):
        if not name.startswith("weight"):
            continue
        quantizer = module.quantizers["scaling_fwd"][module.param_init_meta[name].fp8_meta_index]
        quantizer.set_usage(rowwise=True, columnwise=True)
        quantizer.internal = False
        quantized = torch.nn.Parameter(quantizer(parameter.detach()), requires_grad=parameter.requires_grad)
        if not isinstance(quantized, tensor_type):
            raise TypeError(f"Expected {tensor_type.__name__} for {name}, got {type(quantized).__name__}")
        quantized.__dict__.update(parameter.__dict__)
        module.register_parameter(name, quantized)


def is_qwen4_moe(model: torch.nn.Module) -> bool:
    """Identify the language model even inside a multimodal Bridge wrapper."""
    config = getattr(getattr(model, "language_model", model), "config", None)
    return getattr(getattr(config, "hf_text_config", None), "model_type", None) == "qwen4_moe_text"


def install_fp8_packing(
    args: Namespace,
    layers: Sequence[torch.nn.Module],
    modules: dict[str, torch.nn.Module],
    targets: dict[str, torch.nn.Module],
) -> None:
    """Validate the packed GDN/QSA layout for the selected Qwen family."""
    qwen4 = is_qwen4_moe(modules[""])
    if qwen4:
        if (
            args.sequence_parallel
            or args.tensor_model_parallel_size != 1
            or args.context_parallel_size != 1
            or args.micro_batch_size != 1
            or args.hidden_size != 2048
        ):
            raise ValueError("Qwen4 FP8 projections require BF16, hidden size 2048, TP1 without SP, CP1 and MBS 1")
        if args.use_megatron_fsdp:
            # Qwen4 MFSDP uses TE's native projection path.
            return
    else:
        if (
            not args.sequence_parallel
            or args.tensor_model_parallel_size != 2
            or args.context_parallel_size != 1
            or args.micro_batch_size != 1
            or args.hidden_size != 2560
        ):
            raise ValueError(
                "Qwen3.8 packed FP8 projections require BF16, TP2 with sequence parallelism, CP1 and MBS 1"
            )
        if any(hasattr(layer.self_attention, "in_proj") != (layer.layer_number % 4 != 0) for layer in layers):
            raise ValueError("Qwen3.8 packed FP8 requires QSA every fourth decoder layer")
    if not targets:
        return

    from transformer_engine import pytorch as te

    from .ops.projection_join import install

    if not all(isinstance(layer, te.Linear) for layer in targets.values()):
        raise TypeError("Packed FP8 projections require TE Linear")
    install(modules, targets, qwen4=qwen4)


def _validate_blockwise_recipe(config: Any) -> None:
    """Check the effective TE recipe, including import-time scale defaults."""
    from megatron.core.fp8_utils import get_fp8_recipe
    from transformer_engine.common.recipe import Float8BlockScaling, Format

    recipe = get_fp8_recipe(config)
    if not isinstance(recipe, Float8BlockScaling) or recipe.fp8_format != Format.E4M3:
        raise ValueError("Qwen blockwise experts require the TE E4M3 blockwise recipe")
    if (recipe.x_block_scaling_dim, recipe.w_block_scaling_dim) != (1, 2):
        raise ValueError("Expected 1x128 activations and 128x128 weights")
    if any(
        q.power_2_scale for q in (recipe.fp8_quant_fwd_inp, recipe.fp8_quant_fwd_weight, recipe.fp8_quant_bwd_grad)
    ):
        raise ValueError("Set NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1 before importing Transformer Engine")


def _validate_nvfp4(model: torch.nn.Module, args: Namespace, recipe: str) -> None:
    if recipe != "nvfp4" or getattr(args, "moe_megakernel_backend", None) == "mok":
        raise ValueError("Qwen3.8 FP4 requires the nvfp4 recipe and TE grouped experts")
    if int(os.environ.get("NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM", "0")):
        import transformer_engine_torch as tex
        from megatron.core.utils import get_te_version
        from transformer_engine.common.recipe import NVFP4BlockScaling

        version = tex.get_cublasLt_version()
        if version < 130400:
            raise RuntimeError(f"Fused NVFP4 grouped GEMM requires cuBLASLt 13.4+ (loaded {version})")
        scaling = NVFP4BlockScaling()
        # TE 2.18's grouped GEMM uses 448 to decode both operands even when 4over6 encoded weights with 256.
        if (
            get_te_version().release[:2] == (2, 18)
            and not scaling.disable_rht
            and getattr(scaling, "nvfp4_4over6", None) in ("weights", "all")
            and scaling.nvfp4_4over6_e4m3_use_256 in ("weights", "all")
        ):
            raise ValueError("Fused TE 2.18 NVFP4 4over6 weights require NVTE_NVFP4_4OVER6_E4M3_USE_256=none")
    if getattr(model, "language_model", None) is not None:
        from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import Qwen3VLTransformerBlock

        decoder = model.language_model.decoder
        if isinstance(decoder, Qwen3VLTransformerBlock) and not hasattr(decoder, "_layer_quantization_context"):
            raise RuntimeError("Qwen3.8 VL NVFP4 requires the Relax Bridge FP4 forward and recompute patch")


def _nvfp4_qkvo_projections(model: torch.nn.Module) -> set[torch.nn.Module]:
    """Select the full-attention projections owned by the language decoder."""
    from transformer_engine.pytorch import Linear

    decoder = getattr(getattr(model, "language_model", model), "decoder", None)
    projections = set()
    for layer in getattr(decoder, "layers", ()):
        attention = getattr(layer, "self_attention", None)
        if not hasattr(attention, "linear_qkv"):  # GDN uses in_proj and out_proj.
            continue
        for name in ("linear_qkv", "linear_proj"):
            projection = getattr(attention, name, None)
            if not isinstance(projection, Linear):
                raise ValueError(f"Qwen3.8 NVFP4 QKVO requires TE Linear at self_attention.{name}")
            projections.add(projection)
    return projections


def _nvfp4_storage_projections(model: torch.nn.Module, args: Namespace) -> set[torch.nn.Module]:
    """Select routed weights outside BF16-protected layers."""
    from transformer_engine.common.recipe import NVFP4BlockScaling

    if not getattr(args, "use_distributed_optimizer", False):
        raise ValueError("Qwen3.8 FP4 parameter gather requires --use-distributed-optimizer")
    if (
        getattr(args, "use_precision_aware_optimizer", False)
        or getattr(args, "use_megatron_fsdp", False)
        or getattr(args, "optimizer_cpu_offload", False)
    ):
        raise ValueError(
            "Qwen3.8 FP4 parameter gather requires DDP with GPU masters and --no-use-precision-aware-optimizer"
        )
    scaling = NVFP4BlockScaling()
    if scaling.disable_2d_quantization or getattr(scaling, "nvfp4_4over6", "none") in ("weights", "all"):
        raise ValueError("Qwen3.8 FP4 parameter gather requires the native 2D NVFP4 weight quantizer")
    decoder = getattr(getattr(model, "language_model", model), "decoder", None)
    projections = set()
    for layer in getattr(decoder, "layers", ()):
        if getattr(args, "first_last_layers_bf16", False) and (
            layer.layer_number <= args.num_layers_at_start_in_bf16
            or layer.layer_number > args.num_layers - args.num_layers_at_end_in_bf16
        ):
            continue
        experts = getattr(getattr(layer, "mlp", None), "experts", None)
        if experts is not None:
            projections.update((experts.linear_fc1, experts.linear_fc2))
    return projections


def validate_grouped_weight_gradients(model: torch.nn.Module) -> None:
    """Check the shared gradient requirement of TE grouped weights."""
    from transformer_engine.pytorch import GroupedLinear

    for name, module in model.named_modules():
        if isinstance(module, GroupedLinear) and module.primary_weights_in_fp8:
            flags = {p.requires_grad for n, p in module.named_parameters(recurse=False) if n.startswith("weight")}
            if len(flags) > 1:
                raise ValueError(f"Qwen3.8 NVFP4 requires the same requires_grad for all expert weights in {name}")


def configure_precision(model: torch.nn.Module, args: Namespace) -> dict[str, str]:
    """Configure module precision before DDP builds its parameter buffers.

    The returned plan marks projections eligible for the recipe. Their
    enclosing decoder layer selects the execution precision during forward and
    recomputation.
    """
    if any(name.startswith("qwen38_fp8_") for name in vars(args)):
        raise ValueError("Remove qwen38_fp8_* options. The MoK NVFP4 recipe configures FP8 projections directly.")
    if (getattr(args, "moe_megakernel_backend_config", None) or {}).get("fsdp_nvfp4_compute") is True:
        from .mok.precision import configure

        return configure(model, args)

    fp4 = getattr(args, "fp4", None)
    if not fp4 and not getattr(args, "fp8", None):
        return {}
    if not getattr(args, "bf16", False):
        raise ValueError("Qwen3.8 expert quantization requires --bf16 for high-precision modules")
    if getattr(args, "use_transformer_engine_op_fuser", False):
        raise ValueError("Qwen3.8 module precision overrides require the TE Linear/GroupedLinear forward path")
    if getattr(args, "te_precision_config_file", None):
        raise ValueError("Qwen3.8 expert quantization cannot be combined with a separate TE precision config")

    recipe = args.fp4_recipe if fp4 else args.fp8_recipe
    recipe = getattr(recipe, "value", recipe)
    primary_fp8 = getattr(args, "fp8_param_gather", False)
    primary_fp4 = getattr(args, "fp4_param_gather", False)
    if primary_fp4 and (not fp4 or recipe != "nvfp4"):
        raise ValueError("Qwen3.8 FP4 parameter gather requires the NVFP4 recipe")
    fp4_storage = _nvfp4_storage_projections(model, args) if primary_fp4 else set()
    mok_muon = (
        primary_fp8
        and recipe == "mxfp8"
        and getattr(args, "moe_megakernel_backend", None) == "mok"
        and getattr(args, "optimizer", None) == "muon"
        and getattr(args, "use_layer_wise_distributed_optimizer", False)
    )
    if primary_fp8 and (
        recipe != "mxfp8"
        or not (mok_muon or getattr(args, "use_distributed_optimizer", False))
        or not getattr(args, "reuse_grad_buf_for_mxfp8_param_ag", False)
    ):
        raise ValueError(
            "Qwen3.8 FP8 parameters require MXFP8, --use-distributed-optimizer and --reuse-grad-buf-for-mxfp8-param-ag"
        )
    if mok_muon:
        # Native TE projections inherit global MXFP8 and MoK owns its expert weights.
        logger.info("Qwen3.8 MoK uses native MXFP8 weights with layer-wise distributed Muon")
        return {}
    if primary_fp8 and getattr(args, "overlap_param_gather", False):
        raise ValueError("Qwen3.8 FP8 parameter storage currently requires synchronous parameter gather")
    # Weight dimensions use the GEMM alignment. MCore handles token-row padding separately.
    alignment = {"mxfp8": 32, "blockwise": 128, "tensorwise": 16, "nvfp4": 32}.get(recipe)
    if alignment is None:
        raise ValueError(f"Qwen3.8 MoE does not support recipe {recipe!r}")

    from megatron.core.quantization.quant_config import MatchContext, QuantizationConfig
    from transformer_engine import pytorch as te

    quantization = resolve_push_quantization_config(args) if recipe == "blockwise" else None
    routed_only = is_routed_blockwise_fp8(quantization or {})
    if routed_only:
        validate_routed_blockwise_fp8_ignore_list(quantization)
        _validate_blockwise_recipe(model.config)

    if fp4:
        _validate_nvfp4(model, args, recipe)
    qkvo = _nvfp4_qkvo_projections(model) if fp4 and Envs.RELAX_QWEN38_NVFP4_QKVO else set()
    qkvo_bf16_eval = bool(qkvo) and Envs.RELAX_QWEN38_NVFP4_QKVO_BF16_EVAL
    plan: dict[str, str] = {}
    pending = []
    expert_types = {"experts"}
    if not fp4 or Envs.RELAX_QWEN38_NVFP4_SHARED_EXPERT:
        expert_types.add("shared_experts")
    for name, module in model.named_modules():
        parts = name.split(".")
        backbone = "mtp" not in parts and "vision_model" not in parts
        if fp4 and backbone and parts[-1] == "mlp" and hasattr(module, "router"):
            experts = getattr(module, "experts", None)
            for projection in ("linear_fc1", "linear_fc2"):
                if not isinstance(getattr(experts, projection, None), te.GroupedLinear):
                    raise ValueError(f"Qwen3.8 NVFP4 requires TE GroupedLinear at {name}.experts.{projection}")
        if not isinstance(module, (te.Linear, te.LayerNormLinear, te.GroupedLinear)):
            continue
        if not callable(getattr(module, "finish_init", None)):
            raise RuntimeError(f"Qwen3.8 requires MCore per-module precision support for {name}")
        if routed_only:
            expert = is_routed_expert_projection(name)
        else:
            expert = backbone and bool(expert_types.intersection(parts)) and parts[-1] in ("linear_fc1", "linear_fc2")
        quantized = expert or module in qkvo
        store_weights = (primary_fp8 and expert) or module in fp4_storage
        quant_config = None  # Inherit the decoder layer's precision, including during recomputation.
        if quantized:
            if store_weights and getattr(module, "single_grouped_weight", False):
                raise ValueError("Qwen3.8 quantized parameter storage requires individual expert weights")
            for param_name, param in module.named_parameters(recurse=False):
                if param_name.startswith("weight") and param.ndim >= 2:
                    if store_weights and (param.ndim != 2 or hasattr(param, "main_grad")):
                        raise ValueError(f"Convert {name}.{param_name} before DDP, with a 2D weight")
                    if any(size % alignment for size in param.shape[-2:]):
                        raise ValueError(
                            f"{name}.{param_name} shape {tuple(param.shape)} is not aligned to {alignment} for {recipe}"
                        )
        if not quantized or (qkvo_bf16_eval and module in qkvo):
            quant_config = QuantizationConfig(
                {
                    "transformer_engine_config_type": "TEQuantizationParams",
                    "training_recipe": {"override_quantized_autocast": False} if quantized else {},
                    "evaluation_recipe": {},
                },
                match_input=MatchContext(module_path=name, layer_number=None),
                config_key="bf16_eval" if quantized else "qwen38_bf16",
            )
        plan[name] = recipe if quantized else "bf16"
        pending.append((module, quant_config, store_weights))

    quantized_count = sum(value == recipe for value in plan.values())
    if routed_only and not quantized_count and any(is_decoder_layer(name) for name, _ in model.named_modules()):
        raise ValueError("routed_experts_only matched no grouped expert projections. Enable --moe-grouped-gemm.")

    # Validate the whole stage before applying any overrides.
    for module, quant_config, store_weights in pending:
        module.finish_init(quant_config)
        if store_weights:
            _store_quantized_weights(module, recipe)
    logger.info(
        "Qwen3.8 precision: %d backbone projections (including %d QKVO) inherit the per-layer %s policy, "
        "%d TE modules retain BF16, %s storage selected for %d expert projections",
        quantized_count,
        len(qkvo),
        recipe,
        len(plan) - quantized_count,
        recipe if primary_fp8 or primary_fp4 else "BF16",
        sum(store_weights for _, _, store_weights in pending),
    )
    logger.debug("Qwen3.8 module precision: %s", plan)
    return plan


# Existing callers use this entry point for FP8 parameter setup.
configure_fp8 = configure_precision
