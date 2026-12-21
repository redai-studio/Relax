# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import itertools
from argparse import Namespace
from collections.abc import Callable, Iterator
from functools import wraps
from typing import Any

import torch

from relax.engine.sft.runtime import is_sft_mode
from relax.utils.logging_utils import get_logger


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

    # The fused projections use trainable local weights and write FP32 main_grad
    # directly. Enable the coupled replay paths only for this training layout.
    provider._relax_glm53_sft = (
        is_sft
        and not packed_cp
        and provider.tensor_model_parallel_size == 4
        and provider.sequence_parallel
        and provider.expert_tensor_parallel_size == 1
        and args.task_type == "causal_lm"
        and not args.lora_rank
        and not args.freeze_language_model
        and not args.freeze_all_layers
        and not args.freeze_params_name_list
        and not args.only_train_params_name_list
        and not args.use_megatron_fsdp
        and not args.use_torch_fsdp2
        and args.bf16
        and not args.fp8
        and not args.fp4
        and args.main_grads_dtype == torch.float32
        and args.gradient_accumulation_fusion
        and not args.add_bias_linear
        and not args.tp_comm_overlap
        and not args.overlap_grad_reduce
        and not args.overlap_param_gather
        and args.transformer_impl == "transformer_engine"
        and args.cuda_graph_impl == "none"
        and args.recompute_granularity == "full"
        and args.recompute_method == "uniform"
        and provider.dsa_kernel_backend == "tilelang"
        and provider.hidden_size == 4096
        and provider.mhc_num_residual_streams == 4
        and provider.num_attention_heads == 64
        and provider.qk_head_dim == provider.v_head_dim == 256
        and provider.kv_lora_rank == 512
        and not provider.qk_pos_emb_head_dim
        and not provider.dsa_indexer_loss_coeff
        and args.moe_token_dispatcher_type == "flex"
        and args.moe_flex_dispatcher_backend == "deepep"
        and not args.moe_enable_ultraep
        and args.moe_grouped_gemm
        and args.moe_permute_fusion
        and args.moe_shared_expert_overlap
        and not args.use_grouped_gemm_for_shared_expert
        and args.moe_shared_expert_glu_interleave_size is None
        and not args.moe_use_grouped_tensor
        and not args.moe_virtual_expert_load_balance
    )

    if is_sft:
        # The HF checkpoint contains a draft block, but ordinary SFT
        # consumes only the main model logits and supplies no MTP labels.
        provider.mtp_num_layers = None
        provider.mtp_hybrid_override_pattern = None
        provider.mtp_use_repeated_layer = False
        if provider._relax_glm53_sft and provider.virtual_pipeline_model_parallel_size == 2:
            provider.deallocate_pipeline_outputs = False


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
