# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""GLM-5.3-Flash multimodal SFT on native FSDPTurbo."""

import importlib.util
import sys
import types
from argparse import Namespace
from collections.abc import Sequence
from typing import Any

import torch

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_CE_CHUNK_ROWS = 4096


def resolve_glm5_ce_chunk_rows(args: Any) -> int:
    """Return supervised-token FP32 CE chunk size, keeping 4096 unless opted
    in.

    Note: ``--sft-logits-chunk-size`` defaults to 1024 in the argument parser even
    when omitted, so we honor it only when ``--sft-chunked-logits`` is explicitly
    enabled.
    """
    if bool(getattr(args, "sft_chunked_logits", False)):
        raw = getattr(args, "sft_logits_chunk_size", None)
        if raw is not None and int(raw) > 0:
            return int(raw)
    return _CE_CHUNK_ROWS


def is_glm5_next(config: Any) -> bool:
    return getattr(config, "model_type", None) == "glm5_next"


def normalize_glm5_next_layer_types(layer_types: Sequence[str]) -> list[str]:
    """Map HF full/indexed attention markers to FSDPTurbo's DSA dispatch
    tag."""
    return [
        "deepseek_sparse_attention" if layer_type in ("full_attention", "indexed_attention") else layer_type
        for layer_type in layer_types
    ]


def ensure_glm5_kda_backend(*, prefer_ascendc: bool = True) -> str:
    """Bridge FSDPTurbo's NPU KDA dispatch to the image's FLA/AscendC kernels.

    The 910C Torch 2.13 image ships ``fla`` and ``fla_npu`` without the legacy
    ``triton_ascend_kernels`` package name, causing FSDPTurbo's default import
    to fall back to eager CPU KDA. Alias the module namespace in-process so
    AscendC KDA (or Triton FLA fallback) runs without patching the image.
    Remove this alias once all supported FSDPTurbo ``ops.npu.chunk_kda`` builds
    import ``fla.ops.kda.*`` directly instead of ``triton_ascend_kernels.*``.
    """
    if importlib.util.find_spec("triton_ascend_kernels") is None:
        import fla.ops.kda.chunk as fla_kda_chunk
        import fla.ops.kda.gate as fla_kda_gate
        import fla.ops.kda.wy_fast as fla_kda_wy
        import fla.ops.utils as fla_ops_utils

        for module_name in (
            "triton_ascend_kernels",
            "triton_ascend_kernels.attention",
            "triton_ascend_kernels.attention.fla",
            "triton_ascend_kernels.attention.fla.kda",
        ):
            sys.modules.setdefault(module_name, types.ModuleType(module_name))
        sys.modules["triton_ascend_kernels.attention.fla.kda.chunk"] = fla_kda_chunk
        sys.modules["triton_ascend_kernels.attention.fla.kda.gate"] = fla_kda_gate
        sys.modules["triton_ascend_kernels.attention.fla.kda.wy_fast"] = fla_kda_wy
        sys.modules["triton_ascend_kernels.attention.fla.kda.cumsum_kda"] = fla_ops_utils

    import fsdp_turbo.ops.npu.chunk_kda as ft_npu_kda

    if prefer_ascendc:
        try:
            import fla_npu  # noqa: F401
            from fsdp_turbo.ops.npu.chunk_kda_ascendc import chunk_kda_ascendc

            def _ascendc_kda_wrapper(q, k, v, g, beta, *args, **kwargs):
                skip_recompute = kwargs.pop("skip_recompute", None)
                if skip_recompute is not None and "disable_recompute" not in kwargs:
                    kwargs["disable_recompute"] = bool(skip_recompute)
                if kwargs.get("A_log") is not None and kwargs["A_log"].dtype != torch.float32:
                    kwargs["A_log"] = kwargs["A_log"].float()
                if kwargs.get("dt_bias") is not None and kwargs["dt_bias"].dtype != torch.float32:
                    kwargs["dt_bias"] = kwargs["dt_bias"].float()
                return chunk_kda_ascendc(q=q, k=k, v=v, g=g, beta=beta, *args, **kwargs)

            ft_npu_kda._chunk_kda_impl = _ascendc_kda_wrapper
            ft_npu_kda._CHUNK_KDA_BACKEND = "ascendc"
            return "ascendc"
        except Exception as exc:  # noqa: BLE001 - fall back to FLA Triton kernel if AscendC is absent
            logger.warning(f"[glm5_next] AscendC chunk_kda unavailable ({exc}); falling back to FLA Triton KDA")

    from fla.ops.kda import chunk_kda as fla_chunk_kda

    def _fla_kda_wrapper(q, k, v, g, beta, *args, **kwargs):
        kwargs.pop("skip_recompute", None)
        if kwargs.get("A_log") is not None and kwargs["A_log"].dtype != torch.float32:
            kwargs["A_log"] = kwargs["A_log"].float()
        if kwargs.get("dt_bias") is not None and kwargs["dt_bias"].dtype != torch.float32:
            kwargs["dt_bias"] = kwargs["dt_bias"].float()
        return fla_chunk_kda(q=q, k=k, v=v, g=g, beta=beta, disable_recompute=False, **kwargs)

    ft_npu_kda._chunk_kda_impl = _fla_kda_wrapper
    ft_npu_kda._CHUNK_KDA_BACKEND = "fla_triton_ascend"
    return "fla_triton_ascend"


def glm5_next_token_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    targets: torch.Tensor,
    multimodal: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    """Run Glm5Next forward while projecting only supervised positions through
    lm_head."""
    inner = model.model if hasattr(getattr(model, "model", None), "lm_head") else model
    visual_dtype = getattr(inner, "_relax_visual_dtype", None)
    if visual_dtype is None:
        visual = getattr(getattr(inner, "model", None), "visual", None)
        if visual is not None:
            first_param = next(visual.parameters(), None)
            if first_param is not None and first_param.is_floating_point():
                visual_dtype = first_param.dtype

    forward_kwargs: dict[str, Any] = {
        "input_ids": input_ids.to(device=device),
        "attention_mask": attention_mask.to(device=device),
        "use_cache": False,
        "return_dict": True,
    }
    for key, value in multimodal.items():
        if not isinstance(value, torch.Tensor):
            forward_kwargs[key] = value
            continue
        if key in ("pixel_values", "pixel_values_videos") and visual_dtype is not None:
            forward_kwargs[key] = value.to(device=device, dtype=visual_dtype)
        else:
            forward_kwargs[key] = value.to(device=device)

    flat_targets = targets.reshape(-1)
    flat_positions = torch.nonzero(flat_targets != -100, as_tuple=False).squeeze(-1)
    has_supervised = flat_positions.numel() > 0
    if has_supervised:
        labels = flat_targets.index_select(0, flat_positions).to(device=device)
        select_positions = flat_positions.to(device=device)
    else:
        labels = None
        select_positions = None

    expected_shape = tuple(input_ids.shape)

    def select_hidden(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
        hidden = inputs[0]
        if tuple(hidden.shape[:2]) != expected_shape:
            raise ValueError(
                f"GLM-5.3-Flash hidden shape {tuple(hidden.shape[:2])} does not match input_ids shape {expected_shape}"
            )
        if not has_supervised:
            # Keep one token flowing through lm_head so FSDP2 hooks stay synchronized across ranks.
            return (hidden[:1, :1, :],)
        shift_hidden = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        return (shift_hidden.index_select(0, select_positions).unsqueeze(0),)

    handle = inner.lm_head.register_forward_pre_hook(select_hidden)
    try:
        logits = model(**forward_kwargs).logits
    finally:
        handle.remove()

    if not has_supervised:
        return (logits.float().sum() * 0.0).expand(targets.shape)

    from relax.backends.fsdp_turbo.model_utils import _fp32_token_cross_entropy

    chunk_rows = int(getattr(inner, "_relax_sft_logits_chunk_size", _CE_CHUNK_ROWS) or _CE_CHUNK_ROWS)
    if chunk_rows <= 0:
        chunk_rows = _CE_CHUNK_ROWS
    selected_logits = logits[0]
    if selected_logits.shape[0] <= chunk_rows:
        losses = _fp32_token_cross_entropy(selected_logits, labels)
    else:
        chunks = [
            _fp32_token_cross_entropy(
                selected_logits[start : start + chunk_rows],
                labels[start : start + chunk_rows],
            )
            for start in range(0, selected_logits.shape[0], chunk_rows)
        ]
        losses = torch.cat(chunks, dim=0)
    flat_nll = losses.new_zeros(flat_targets.shape).index_copy(0, select_positions, losses)
    return flat_nll.reshape(targets.shape)


def is_glm5_next_no_decay_param(name: str, unsharded_shape: Sequence[int]) -> bool:
    """Match Megatron standard weight-decay skipping on the unsharded
    parameter."""
    return len(unsharded_shape) == 1 or name.endswith(".bias")


def _lookup_unsharded_shape(
    name: str, param: torch.Tensor, unsharded_shapes: dict[str, tuple[int, ...]]
) -> tuple[int, ...]:
    shape = unsharded_shapes.get(name)
    if shape is None and name.startswith("model."):
        shape = unsharded_shapes.get(name[len("model.") :])
    if shape is None:
        return tuple(param.shape)
    return shape


def build_glm5_next_optimizer_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build Megatron-aligned AdamW parameter groups for GLM-5.3-Flash SFT.

    Uses original unsharded shapes so 1D parameters and ``*.bias`` skip weight
    decay (``weight_decay=0.0``), remaining trainable parameters receive
    ``weight_decay``, and frozen parameters are excluded from the optimizer.
    """
    inner = getattr(model, "model", model)
    unsharded_shapes: dict[str, tuple[int, ...]] = getattr(inner, "_relax_unsharded_param_shapes", {})
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    frozen_count = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            frozen_count += 1
            continue
        shape = _lookup_unsharded_shape(name, param, unsharded_shapes)
        if is_glm5_next_no_decay_param(name, shape):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups: list[dict[str, Any]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
    stats = {
        "decay": len(decay_params),
        "no_decay": len(no_decay_params),
        "excluded_frozen": frozen_count,
    }
    return param_groups, stats


def resolve_fsdp_turbo_optimizer_params(
    turbo: Any,
    *,
    is_glm5_next_sft: bool,
    weight_decay: float,
) -> tuple[Any, dict[str, int] | None]:
    """Keep default single-group params for all models except GLM-5.3-Flash
    SFT."""
    if not is_glm5_next_sft:
        return turbo.parameters(), None
    return build_glm5_next_optimizer_param_groups(turbo, weight_decay)


def build_glm5_next_turbo(args: Namespace, config: Any, dtype: torch.dtype) -> torch.nn.Module:
    from relax.engine.sft.runtime import is_sft_mode

    parallel = config.distributed
    if not is_sft_mode(args):
        raise ValueError("GLM-5.3-Flash on FSDPTurbo currently supports SFT only")
    if parallel.ulysses_parallel_size != 1 or parallel.tensor_parallel_size != 1:
        raise ValueError("GLM-5.3-Flash on FSDPTurbo requires CP=TP=1")
    options = config.model
    if options.skip_weight_load or getattr(options, "mtp_num_layers", 0):
        raise ValueError("GLM-5.3-Flash SFT requires pretrained weights and MTP disabled")

    efsdp = parallel.expert_fully_shard_parallel_size
    if efsdp < 1:
        raise ValueError("GLM-5.3-Flash expert_fully_shard_parallel_size must be positive")
    if efsdp > 1 and parallel.expert_parallel_size <= 1:
        raise ValueError("GLM-5.3-Flash Expert FSDP requires expert_parallel_size > 1")

    kda_backend = ensure_glm5_kda_backend(prefer_ascendc=True)

    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.models.glm5_next import register_glm5_next
    from fsdp_turbo.models.glm5_next.configuration_glm5_next import Glm5NextConfig
    from fsdp_turbo.models.glm5_next.modeling_glm5_next import (
        Glm5NextForConditionalGeneration,
        Glm5NextTextExperts,
        Glm5NextVisionRotaryEmbedding,
    )
    from fsdp_turbo.utils.dtype import get_dtype

    from relax.backends.fsdp_turbo.model_utils import _apply_param_freeze, _exclude_frozen_visual_from_fsdp
    from relax.utils.device import make_current_torch_device

    from .weights import load_glm5_next_shards

    register_glm5_next()
    architecture = Glm5NextConfig.from_pretrained(args.hf_checkpoint)
    text = architecture.text_config
    if options.num_hidden_layers not in (None, text.num_hidden_layers):
        raise ValueError(
            f"GLM-5.3-Flash checkpoint has {text.num_hidden_layers} layers, "
            f"but turbo config requested num_hidden_layers={options.num_hidden_layers}"
        )
    if parallel.expert_parallel_size > 1 and text.n_routed_experts % parallel.expert_parallel_size:
        raise ValueError(
            f"GLM-5.3-Flash expert_parallel_size {parallel.expert_parallel_size} "
            f"must divide n_routed_experts={text.n_routed_experts}"
        )
    if efsdp > 1 and ((2 * text.moe_intermediate_size) % efsdp or text.hidden_size % efsdp):
        raise ValueError(
            f"Expert FSDP {efsdp} must divide both {2 * text.moe_intermediate_size} and {text.hidden_size}"
        )

    text.layer_types = normalize_glm5_next_layer_types(text.layer_types)
    # Disable MTP draft layers and auxiliary router loss for SFT (no draft, aux_loss=0).
    text.num_nextn_predict_layers = 0
    text.index_share_for_mtp_iteration = False
    text.output_router_logits = False
    text.router_aux_loss_coef = 0.0
    for component in (architecture, text):
        component.use_cache = False
    architecture._attn_implementation = "eager"
    text._attn_implementation = "eager"
    text.dsa_implementation = getattr(options, "dsa_implementation", "sfa")
    text.indexer_implementation = getattr(options, "indexer_implementation", "triton")
    text.kda_implementation = "triton"
    text.causal_conv1d_implementation = "triton"
    npu_fused_attn = bool(getattr(options, "npu_fused_attention", True))
    text.use_npu_fused_attention = npu_fused_attn
    if getattr(architecture, "vision_config", None) is not None:
        architecture.vision_config.use_npu_fused_attention = npu_fused_attn

    with torch.device("meta"):
        model = Glm5NextForConditionalGeneration(architecture)

    _apply_param_freeze(model, args)
    fsdp_plan = parallel.fsdp_plan
    visual_excluded = _exclude_frozen_visual_from_fsdp(model, fsdp_plan)
    param_dtype_cfg = getattr(fsdp_plan, "param_dtype", None)
    compute_dtype = get_dtype(param_dtype_cfg) if param_dtype_cfg else dtype

    for name, param in model.named_parameters():
        if visual_excluded and name.startswith("model.visual."):
            param.data = param.data.to(compute_dtype)
        else:
            param.data = param.data.to(dtype)
    for name, buf in model.named_buffers():
        if name.endswith("inv_freq") or name.endswith("e_score_correction_bias"):
            buf.data = buf.data.to(torch.float32)
        elif buf.is_floating_point():
            buf.data = buf.data.to(compute_dtype)

    # Relax projects only supervised positions via glm5_next_token_nll.
    model.enable_chunk_loss = False

    use_clipped_swiglu = bool(getattr(options, "use_fused_clipped_swiglu", False))
    if use_clipped_swiglu:
        try:
            import cann_ops_nn  # noqa: F401
        except ImportError:
            logger.warning("[glm5_next] cann_ops_nn not found on PYTHONPATH; disabling use_fused_clipped_swiglu")
            use_clipped_swiglu = False
    patched_experts = 0
    if use_clipped_swiglu:
        for module in model.modules():
            if isinstance(module, Glm5NextTextExperts):
                module.use_fused_clipped_swiglu = True
                patched_experts += 1

    unsharded_param_shapes = {name: tuple(param.shape) for name, param in model.named_parameters()}
    turbo = FSDPTurbo(config=config, model=model)
    turbo.model._relax_unsharded_param_shapes = unsharded_param_shapes
    device = make_current_torch_device()
    mat_device = "cpu" if fsdp_plan.cpu_offload else device
    orig_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        turbo.model._apply(lambda t: torch.empty_like(t, device=mat_device) if t.is_meta else t)
        load_glm5_next_shards(turbo.model, args.hf_checkpoint)
    finally:
        torch.set_num_threads(orig_threads)

    # Materializing meta tensors discards non-persistent vision RoPE inv_freq buffers.
    for module in turbo.model.modules():
        if isinstance(module, Glm5NextVisionRotaryEmbedding):
            inv_freq = 1.0 / (module.theta ** (torch.arange(0, module.dim, 2, dtype=torch.float32) / module.dim))
            module.inv_freq = torch.nn.Buffer(inv_freq.to(device=device, dtype=torch.float32), persistent=False)

    visual = getattr(getattr(turbo.model, "model", None), "visual", None)
    if visual_excluded and visual is not None:
        for param in visual.parameters():
            param.data = param.data.to(device=device, dtype=compute_dtype)
            param.requires_grad_(False)
        for name, buf in visual.named_buffers():
            if name.endswith("inv_freq"):
                buf.data = buf.data.to(device=device, dtype=torch.float32)
            elif buf.is_floating_point():
                buf.data = buf.data.to(device=device, dtype=compute_dtype)
            else:
                buf.data = buf.data.to(device=device)
        visual.eval()
        turbo.model._relax_visual_dtype = compute_dtype

    language_model = getattr(getattr(turbo.model, "model", None), "language_model", None)
    if language_model is not None:
        for name, buf in language_model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buf.data = buf.data.to(device=device, dtype=torch.float32)
            else:
                buf.data = buf.data.to(device=device)

    leftover_meta = [
        name for name, tensor in (*turbo.model.named_parameters(), *turbo.model.named_buffers()) if tensor.is_meta
    ]
    if leftover_meta:
        raise RuntimeError(f"Unmaterialized GLM-5.3-Flash meta tensors: {leftover_meta[:10]}")

    mtp_draft_names = [
        name
        for name, _ in turbo.model.named_parameters()
        if f".layers.{text.num_hidden_layers}." in name or "mtp" in name.lower()
    ]
    if mtp_draft_names:
        raise RuntimeError(f"Unexpected MTP draft parameters in GLM-5.3-Flash model: {mtp_draft_names[:5]}")
    trainable_text_tensors = 0
    trainable_visual_tensors = 0
    frozen_visual_tensors = 0
    for name, param in turbo.model.named_parameters():
        is_vis = name.startswith("model.visual.") or ".visual." in name
        if is_vis:
            if param.requires_grad:
                trainable_visual_tensors += 1
            else:
                frozen_visual_tensors += 1
        elif param.requires_grad:
            trainable_text_tensors += 1
    ce_chunk_rows = resolve_glm5_ce_chunk_rows(args)
    turbo.model._relax_sft_logits_chunk_size = ce_chunk_rows
    turbo.model._relax_glm5_next_sft = True
    recompute_plan = getattr(getattr(config, "memory", None), "recompute_plan", None)
    swap_inputs_enabled = bool(getattr(recompute_plan, "swap_inputs", False))
    flatten_inputs_enabled = bool(getattr(recompute_plan, "flatten_inputs", False))
    swap_manager_active = getattr(turbo, "swap_manager", None) is not None
    if swap_inputs_enabled and not swap_manager_active:
        raise RuntimeError("recompute_plan.swap_inputs=True was configured but turbo.swap_manager was not initialized")
    logger.info(
        f"[glm5_next] ready: layers={text.num_hidden_layers} ep={parallel.expert_parallel_size} "
        f"efsdp={efsdp} kda_backend={kda_backend} fused_clipped_swiglu={patched_experts} "
        f"visual_excluded={visual_excluded} trainable_text={trainable_text_tensors} "
        f"trainable_visual={trainable_visual_tensors} frozen_visual={frozen_visual_tensors} "
        f"mtp_draft=0 cpu_offload={fsdp_plan.cpu_offload} swap_inputs={swap_inputs_enabled} "
        f"flatten_inputs={flatten_inputs_enabled} swap_manager={swap_manager_active} "
        f"master_dtype={dtype} compute_dtype={compute_dtype} aux_loss=0.0 ce_chunk={ce_chunk_rows}"
    )
    return turbo
