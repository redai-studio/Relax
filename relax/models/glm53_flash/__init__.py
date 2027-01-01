# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import itertools
from argparse import Namespace
from collections.abc import Callable, Iterator
from functools import wraps
from typing import Any

import torch

from relax.engine.sft.runtime import is_sft_mode
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


_KPOOL_SCORE_CHUNK_LIMIT_BYTES = 128 * 1024**2


def configure_runtime(provider: Any, args: Namespace) -> None:
    """Configure the Flash Bridge input layout without changing CLI
    defaults."""
    pattern = args.hybrid_layer_pattern
    if pattern and "|" in pattern:
        if pattern.replace("|", "") != provider.hybrid_layer_pattern:
            raise ValueError("GLM Flash pipeline cuts must preserve the source model's physical layer pattern.")
        provider.hybrid_layer_pattern = pattern

    is_sft = is_sft_mode(args)
    packed_cp = provider.context_parallel_size > 1
    packed = args.qkv_format == "thd"
    args.needs_cpu_image_grid = provider.vision_dp_when_tp and provider.tensor_model_parallel_size > 1
    if (packed_cp or is_sft) and not packed:
        raise ValueError("GLM-5.3-Flash SFT and CP require packed THD batches.")
    if args.dynamic_context_parallel:
        raise ValueError("GLM-5.3-Flash Bridge requires static context parallelism.")
    if args.enable_mtp_training:
        raise ValueError("GLM-5.3-Flash Bridge requires MTP training to be disabled.")
    if packed_cp:
        if args.allgather_cp or args.cp_partition_mode != "zigzag":
            raise ValueError("GLM-5.3-Flash Bridge requires per-document zigzag CP packing.")
        if provider.cp_comm_type != "allgather":
            raise ValueError("GLM-5.3-Flash DSA requires --cp-comm-type allgather with CP > 1.")
        args.global_packed_thd_cp = True
        args.uses_unsplit_forward = True

    if is_sft or not args.enable_mtp_training:
        # The HF checkpoint contains a draft block, but ordinary SFT / RL
        # consumes only the main model logits and supplies no MTP labels.
        provider.mtp_num_layers = None
        provider.mtp_hybrid_override_pattern = None
        provider.mtp_use_repeated_layer = False
        _configure_sft_optimizations(provider, args)


def _configure_sft_optimizations(provider: Any, args: Namespace) -> None:
    """Apply explicit GLM Flash training options."""
    selector = Envs.RELAX_GLM53_DSA_SELECTOR_BACKEND
    if selector not in ("native", "dosa", "mixed", "mixed_dosa"):
        raise ValueError("RELAX_GLM53_DSA_SELECTOR_BACKEND must be native, dosa, mixed or mixed_dosa")
    provider._relax_dsa_selector = selector
    provider._relax_tp_weight_gather = Envs.RELAX_GLM53_TP_WEIGHT_GATHER
    provider._relax_kda_overlap = Envs.RELAX_GLM53_KDA_OVERLAP
    provider._relax_retain_activations = Envs.RELAX_GLM53_RETAIN_ACTIVATIONS
    provider._relax_moe_reuse = Envs.RELAX_GLM53_MOE_REUSE
    provider._relax_p2p_shapes = Envs.RELAX_GLM53_P2P_SHAPES
    provider._relax_pipeline_adam = Envs.RELAX_GLM53_PIPELINE_ADAM
    if provider._relax_retain_activations:
        provider.deallocate_pipeline_outputs = False

    # These projections bypass the module forward and accumulate into DDP's main_grad.
    if (
        provider._relax_tp_weight_gather
        or provider._relax_kda_overlap
        or provider._relax_retain_activations
        or provider._relax_moe_reuse
    ):
        if args.lora_rank or args.use_megatron_fsdp or args.use_torch_fsdp2:
            raise ValueError("GLM Flash fused projections require local DDP weights without LoRA or FSDP")
        if args.overlap_grad_reduce or args.overlap_param_gather or args.tp_comm_overlap:
            raise ValueError("GLM Flash fused projections require DDP and TP communication overlap to be disabled")
        if (
            args.transformer_impl != "transformer_engine"
            or args.add_bias_linear
            or not args.gradient_accumulation_fusion
        ):
            raise ValueError("GLM Flash fused projections require bias-free TE with fused gradient accumulation")
        if args.main_grads_dtype != torch.float32 or not args.bf16 or args.fp8 or args.fp4:
            raise ValueError("GLM Flash fused projections require BF16 weights and FP32 main gradients")

    if provider._relax_retain_activations or provider._relax_moe_reuse or provider._relax_pipeline_adam:
        if args.recompute_granularity != "full" or args.recompute_method != "uniform":
            raise ValueError("GLM Flash replay and pipelined Adam require full uniform recomputation")

    if provider._relax_tp_weight_gather:
        if provider.dsa_kernel_backend != "tilelang" or provider.dsa_indexer_loss_coeff:
            raise ValueError("GLM Flash DSA TP split requires TileLang without an indexer loss")
    if provider._relax_tp_weight_gather or provider._relax_kda_overlap or provider._relax_retain_activations:
        if provider.context_parallel_size != 1 or (
            provider.tensor_model_parallel_size > 1 and not provider.sequence_parallel
        ):
            raise ValueError("GLM Flash attention optimizations require CP1 and sequence parallelism for TP > 1")
    if provider._relax_moe_reuse:
        if args.moe_token_dispatcher_type != "flex" or args.moe_flex_dispatcher_backend != "deepep":
            raise ValueError("GLM Flash combine reuse requires the DeepEP flex dispatcher")
        if not args.moe_grouped_gemm or not args.moe_permute_fusion:
            raise ValueError("GLM Flash combine reuse requires grouped GEMM and fused permutation")
        if (
            args.moe_use_grouped_tensor
            or args.moe_virtual_expert_load_balance
            or provider.expert_tensor_parallel_size != 1
        ):
            raise ValueError("GLM Flash combine reuse requires standard TE grouped experts with ETP1")


def supplement_draft_weights(
    bridge: Any, bf16_weight: Callable[[str], torch.Tensor] | None
) -> Callable[[], None] | None:
    """Supply untrained Flash draft layers while keeping Bridge's strict
    save."""
    hf_pretrained = bridge.hf_pretrained
    config = hf_pretrained.config.text_config
    count = getattr(config, "num_nextn_predict_layers", 0) or 0
    if not count:
        return None
    state = hf_pretrained.state
    source = state.source
    prefixes = tuple(
        f"model.language_model.layers.{index}."
        for index in range(config.num_hidden_layers, config.num_hidden_layers + count)
    )
    keys = sorted(
        key
        for key in source.get_all_keys()
        if key.startswith(prefixes) and not (bf16_weight and key.endswith("_scale_inv"))
    )
    if not keys:
        raise ValueError("The GLM-5.3-Flash reference declares draft layers but has no draft weights.")
    original_save_generator = source.save_generator

    def reference_draft() -> Iterator[tuple[str, torch.Tensor]]:
        if torch.distributed.is_initialized() and torch.distributed.get_rank(group=torch.distributed.group.WORLD) != 0:
            return
        for key in keys:
            yield key, bf16_weight(key) if bf16_weight else state[key]

    def save_generator(generator, *args, **kwargs):
        return original_save_generator(itertools.chain(generator, reference_draft()), *args, **kwargs)

    source.save_generator = save_generator

    def restore() -> None:
        source.save_generator = original_save_generator

    return restore


def configure_dsa_selection_reuse(model: torch.nn.Module) -> None:
    """Install KPool selection reuse on the local GLM Flash language stack."""
    from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention

    from relax.models.common.dsa_recompute import configure_indexer_recompute_reuse, with_selection_scope

    stack = model.language_model.decoder
    attentions = [module for module in stack.modules() if isinstance(module, DSAttention)]
    if not attentions:
        # A physical pipeline stage can contain only KDA layers.
        return
    config = stack.config
    if (
        config.recompute_granularity != "full"
        or config.recompute_method != "uniform"
        or config.params_dtype != torch.bfloat16
        or config.fp8
        or config.fp4
        or config.cuda_graph_impl != "none"
        or getattr(stack._cp_layout_manager, "requires_conversion", False)
    ):
        raise ValueError(
            "GLM Flash DSA selection reuse requires BF16 full/uniform checkpointing with static CP layout"
        )
    for attention in attentions:
        indexer = attention.indexer
        if indexer is None or indexer.index_kpool <= 1:
            raise ValueError("GLM Flash DSA selection reuse requires an independent KPool indexer")
        configure_indexer_recompute_reuse(attention, pool_size=indexer.index_kpool)

    original = stack.forward

    @wraps(original)
    def forward(*args: Any, packed_seq_params: Any = None, **kwargs: Any) -> torch.Tensor:
        if stack.training and torch.is_grad_enabled() and getattr(packed_seq_params, "qkv_format", None) == "thd":
            packed_seq_params = with_selection_scope(packed_seq_params)
        return original(*args, packed_seq_params=packed_seq_params, **kwargs)

    stack.forward = forward
    get_logger(__name__).info("Enabled GLM Flash DSA selection reuse for %s local layers.", len(attentions))


def limit_indexer_workspace() -> None:
    """Bound the query-axis score block used by GLM KPool top-k indexing."""
    from megatron.core.transformer.experimental_attention_variant import dsa

    # KPool scores and ranks each query independently; newer Megatron builds
    # may pick the temporary buffer size inside a fused kernel instead.
    budget = getattr(dsa, "_KPOOL_SCORE_CHUNK_BYTES", None)
    if budget is not None:
        dsa._KPOOL_SCORE_CHUNK_BYTES = min(budget, _KPOOL_SCORE_CHUNK_LIMIT_BYTES)


def enable_vision_gradient_checkpointing(model: torch.nn.Module) -> None:
    """Enable non-reentrant checkpointing on GLM-5.3 vision towers."""
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel

    for module in model.modules():
        if isinstance(module, Glm5NextVisionModel) and not module.is_gradient_checkpointing:
            module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
