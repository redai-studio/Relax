# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""GLM-5.3-Flash multimodal SFT on native FSDPTurbo."""

import importlib
from argparse import Namespace
from collections.abc import Sequence
from typing import Any

import torch

from relax.backends.fsdp_turbo.sft_options import SFTModelOptions, get_sft_model_options, set_sft_model_options
from relax.utils.logging_utils import get_logger

from .kda import ensure_glm5_kda_backend


logger = get_logger(__name__)

_CE_CHUNK_ROWS = 4096
_KNOWN_GLM5_LAYER_TYPES = frozenset(
    {"linear_attention", "full_attention", "indexed_attention", "deepseek_sparse_attention"}
)


def resolve_glm5_ce_chunk_rows(args: Any) -> int:
    """Return supervised-token FP32 CE chunk size, keeping 4096 unless opted
    in.

    Note: ``--sft-logits-chunk-size`` defaults to 1024 in the argument parser even
    when omitted, so we honor it only when ``--sft-chunked-logits`` is explicitly
    enabled.
    """
    if bool(getattr(args, "sft_chunked_logits", False)):
        raw = getattr(args, "sft_logits_chunk_size", None)
        if raw is not None:
            chunk_rows = int(raw)
            if chunk_rows <= 0:
                raise ValueError(
                    f"GLM-5.3-Flash --sft-logits-chunk-size must be positive when --sft-chunked-logits is set, got {raw}"
                )
            return chunk_rows
    return _CE_CHUNK_ROWS


def is_glm5_next(config: Any) -> bool:
    return getattr(config, "model_type", None) == "glm5_next"


def normalize_glm5_next_layer_types(layer_types: Sequence[str]) -> list[str]:
    """Map HF full/indexed attention markers to FSDPTurbo's DSA dispatch
    tag."""
    unknown = [layer_type for layer_type in layer_types if layer_type not in _KNOWN_GLM5_LAYER_TYPES]
    if unknown:
        raise ValueError(f"Unsupported GLM-5.3-Flash layer_types: {unknown}")
    return [
        "deepseek_sparse_attention" if layer_type in ("full_attention", "indexed_attention") else layer_type
        for layer_type in layer_types
    ]


def glm5_next_token_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    targets: torch.Tensor,
    multimodal: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    """Run Glm5Next forward while projecting only supervised positions through
    lm_head.

    Note: All supervised positions in the microbatch are projected in one
    ``lm_head`` call, then FP32 cross-entropy is chunked by ``ce_chunk_rows``.
    """
    inner = model.model if hasattr(getattr(model, "model", None), "lm_head") else model
    options = get_sft_model_options(inner)
    visual_dtype = options.visual_dtype
    if visual_dtype is None:
        visual = getattr(getattr(inner, "model", None), "visual", None)
        if visual is not None:
            first_param = next(visual.parameters(), None)
            if first_param is not None and first_param.is_floating_point():
                visual_dtype = first_param.dtype

    forward_kwargs: dict[str, Any] = {
        "input_ids": input_ids if input_ids.device == device else input_ids.to(device=device),
        "attention_mask": attention_mask if attention_mask.device == device else attention_mask.to(device=device),
        "use_cache": False,
        "return_dict": True,
    }
    for key, value in multimodal.items():
        if not isinstance(value, torch.Tensor):
            forward_kwargs[key] = value
            continue
        if key in ("pixel_values", "pixel_values_videos") and visual_dtype is not None:
            if value.device == device and value.dtype == visual_dtype:
                forward_kwargs[key] = value
            else:
                forward_kwargs[key] = value.to(device=device, dtype=visual_dtype)
        elif value.device == device:
            forward_kwargs[key] = value
        else:
            forward_kwargs[key] = value.to(device=device)

    flat_targets = targets.reshape(-1)
    flat_positions = torch.nonzero(flat_targets != -100, as_tuple=False).squeeze(-1)
    has_supervised = flat_positions.numel() > 0
    if has_supervised:
        labels = flat_targets.index_select(0, flat_positions).to(device=device)
        select_positions = flat_positions.to(device=device)
        expected_projected = int(flat_positions.numel())
    else:
        labels = None
        select_positions = None
        expected_projected = 1

    expected_shape = tuple(input_ids.shape)
    hook_calls = 0

    def select_hidden(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
        nonlocal hook_calls
        hook_calls += 1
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

    if hook_calls != 1:
        raise RuntimeError(f"Expected GLM-5.3-Flash lm_head pre-hook to execute once per forward, got {hook_calls}")
    if tuple(logits.shape[:2]) != (1, expected_projected):
        raise ValueError(
            f"Unexpected GLM-5.3-Flash lm_head output shape {tuple(logits.shape[:2])}, "
            f"expected (1, {expected_projected})"
        )

    if not has_supervised:
        return (logits.float().sum() * 0.0).expand(targets.shape)

    from relax.backends.fsdp_turbo.model_utils import _fp32_token_cross_entropy

    ce_chunk_rows = options.ce_chunk_rows if options.ce_chunk_rows is not None else _CE_CHUNK_ROWS
    if ce_chunk_rows <= 0:
        raise ValueError(f"GLM-5.3-Flash ce_chunk_rows must be positive, got {ce_chunk_rows}")
    selected_logits = logits[0]
    if selected_logits.shape[0] <= ce_chunk_rows:
        losses = _fp32_token_cross_entropy(selected_logits, labels)
    else:
        chunks = [
            _fp32_token_cross_entropy(
                selected_logits[start : start + ce_chunk_rows],
                labels[start : start + ce_chunk_rows],
            )
            for start in range(0, selected_logits.shape[0], ce_chunk_rows)
        ]
        losses = torch.cat(chunks, dim=0)
    flat_nll = losses.new_zeros(flat_targets.shape).index_copy(0, select_positions, losses)
    return flat_nll.reshape(targets.shape)


def _validate_glm5_next_config(args: Namespace, config: Any) -> int:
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
    return efsdp


def _configure_glm5_next_architecture(architecture: Any, config: Any, efsdp: int) -> Any:
    parallel = config.distributed
    options = config.model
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
    if len(text.layer_types) != text.num_hidden_layers:
        raise ValueError(
            f"GLM-5.3-Flash layer_types length ({len(text.layer_types)}) "
            f"does not match num_hidden_layers ({text.num_hidden_layers})"
        )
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
    return text


def _read_optional_attr(module_name: str, attr: str, default: str) -> str:
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return default
    return str(getattr(module, attr, default))


def _resolve_glm5_indexer_backend(implementation: str) -> str:
    if implementation != "triton":
        return "eager"
    try:
        from fsdp_turbo.ops.triton.utils import is_arch35
    except ImportError:
        return "triton_ascend"
    return "eager(arch35)" if is_arch35() else "triton_ascend"


def _resolve_glm5_attention_backend(npu_fused_attention: bool, dsa_implementation: str) -> str:
    if not npu_fused_attention:
        return "eager"
    try:
        module = importlib.import_module("fsdp_turbo.ops.npu.fused_attention")
    except ImportError:
        return "eager"
    if getattr(module, "torch_npu", None) is None:
        return "eager"
    return "npu_fused+sfa_sparse" if dsa_implementation == "sfa" else "npu_fused"


def _restore_glm5_next_buffers(
    turbo: torch.nn.Module,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    visual_excluded: bool,
    vision_rope_cls: type,
) -> None:
    # Materializing meta tensors discards non-persistent vision RoPE inv_freq buffers.
    for module in turbo.model.modules():
        if isinstance(module, vision_rope_cls):
            inv_freq = 1.0 / (module.theta ** (torch.arange(0, module.dim, 2, dtype=torch.float32) / module.dim))
            module.inv_freq = torch.nn.Buffer(inv_freq.to(device=device, dtype=torch.float32), persistent=False)

    for name, buf in turbo.model.named_buffers():
        if name.endswith("inv_freq") or name.endswith("e_score_correction_bias"):
            buf.data = buf.data.to(device=device, dtype=torch.float32)
        elif buf.is_floating_point():
            buf.data = buf.data.to(device=device, dtype=compute_dtype)
        else:
            buf.data = buf.data.to(device=device)

    visual = getattr(getattr(turbo.model, "model", None), "visual", None)
    if visual_excluded and visual is not None:
        for param in visual.parameters():
            param.data = param.data.to(device=device, dtype=compute_dtype)
            param.requires_grad_(False)
        visual.eval()


def build_glm5_next_turbo(args: Namespace, config: Any, dtype: torch.dtype) -> torch.nn.Module:
    efsdp = _validate_glm5_next_config(args, config)
    parallel = config.distributed
    options = config.model
    ce_chunk_rows = resolve_glm5_ce_chunk_rows(args)
    kda_backend = ensure_glm5_kda_backend(prefer_ascendc=True)

    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.models.glm5_next import register_glm5_next
    from fsdp_turbo.models.glm5_next.configuration_glm5_next import Glm5NextConfig
    from fsdp_turbo.models.glm5_next.modeling_glm5_next import (
        Glm5NextForConditionalGeneration,
        Glm5NextTextExperts,
        Glm5NextTextMLP,
        Glm5NextVisionMLP,
        Glm5NextVisionPatchMerger,
        Glm5NextVisionRotaryEmbedding,
    )
    from fsdp_turbo.utils.dtype import get_dtype

    from relax.backends.fsdp_turbo.model_utils import _apply_param_freeze, _exclude_frozen_visual_from_fsdp
    from relax.utils.device import make_current_torch_device

    from .weights import load_glm5_next_shards

    register_glm5_next()
    architecture = Glm5NextConfig.from_pretrained(args.hf_checkpoint)
    text = _configure_glm5_next_architecture(architecture, config, efsdp)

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
            importlib.import_module("cann_ops_nn")
        except ImportError:
            logger.warning("[glm5_next] cann_ops_nn not found on PYTHONPATH; disabling use_fused_clipped_swiglu")
            use_clipped_swiglu = False
    patched_swiglu = 0
    if use_clipped_swiglu:
        fused_swiglu_types = (
            Glm5NextTextMLP,
            Glm5NextTextExperts,
            Glm5NextVisionMLP,
            Glm5NextVisionPatchMerger,
        )
        for module in model.modules():
            if isinstance(module, fused_swiglu_types):
                module.use_fused_clipped_swiglu = True
                patched_swiglu += 1

    unsharded_param_shapes = {name: tuple(param.shape) for name, param in model.named_parameters()}
    turbo = FSDPTurbo(config=config, model=model)
    turbo.model._relax_unsharded_param_shapes = unsharded_param_shapes

    recompute_plan = getattr(getattr(config, "memory", None), "recompute_plan", None)
    swap_inputs_enabled = bool(getattr(recompute_plan, "swap_inputs", False))
    flatten_inputs_enabled = bool(getattr(recompute_plan, "flatten_inputs", False))
    swap_manager = getattr(turbo, "swap_manager", None)
    swap_manager_active = swap_manager is not None
    if swap_inputs_enabled and (not swap_manager_active or not callable(getattr(swap_manager, "step_end", None))):
        raise RuntimeError(
            "recompute_plan.swap_inputs=True was configured but turbo.swap_manager with step_end() was not initialized"
        )

    device = make_current_torch_device()
    mat_device = "cpu" if fsdp_plan.cpu_offload else device
    orig_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        turbo.model._apply(lambda t: torch.empty_like(t, device=mat_device) if t.is_meta else t)
        load_glm5_next_shards(turbo.model, args.hf_checkpoint)
    finally:
        torch.set_num_threads(orig_threads)

    _restore_glm5_next_buffers(
        turbo,
        device=device,
        compute_dtype=compute_dtype,
        visual_excluded=visual_excluded,
        vision_rope_cls=Glm5NextVisionRotaryEmbedding,
    )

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

    set_sft_model_options(
        turbo.model,
        SFTModelOptions(
            enable_hf_checkpointing=False,
            frozen_visual_eval=True,
            megatron_weight_decay=True,
            use_supervised_projection=True,
            ce_chunk_rows=ce_chunk_rows,
            visual_dtype=compute_dtype if visual_excluded else None,
        ),
    )
    conv_backend = _read_optional_attr("fsdp_turbo.ops.npu.causal_conv1d", "_CAUSAL_CONV1D_BACKEND", "unknown")
    indexer_backend = _resolve_glm5_indexer_backend(str(getattr(text, "indexer_implementation", "eager")))
    attn_backend = _resolve_glm5_attention_backend(
        bool(getattr(text, "use_npu_fused_attention", False)),
        str(getattr(text, "dsa_implementation", "eager")),
    )
    if kda_backend != "ascendc":
        logger.warning(f"[glm5_next] KDA backend is {kda_backend}, expected ascendc")
    if conv_backend != "ascendc":
        logger.warning(f"[glm5_next] causal_conv1d backend is {conv_backend}, expected ascendc")
    if indexer_backend != "triton_ascend":
        logger.warning(f"[glm5_next] indexer backend is {indexer_backend}, expected triton_ascend")
    if attn_backend == "eager":
        logger.warning("[glm5_next] NPU fused attention is not active; attention will run eager")
    logger.info(
        f"[glm5_next] ready: layers={text.num_hidden_layers} ep={parallel.expert_parallel_size} "
        f"efsdp={efsdp} kda_backend={kda_backend} conv_backend={conv_backend} "
        f"indexer_backend={indexer_backend} attn_backend={attn_backend} "
        f"fused_clipped_swiglu={patched_swiglu} "
        f"visual_excluded={visual_excluded} trainable_text={trainable_text_tensors} "
        f"trainable_visual={trainable_visual_tensors} frozen_visual={frozen_visual_tensors} "
        f"mtp_draft=0 cpu_offload={fsdp_plan.cpu_offload} swap_inputs={swap_inputs_enabled} "
        f"flatten_inputs={flatten_inputs_enabled} swap_manager={swap_manager_active} "
        f"master_dtype={dtype} compute_dtype={compute_dtype} aux_loss=0.0 ce_chunk={ce_chunk_rows}"
    )
    return turbo
