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


def configure_runtime(provider: Any, args: Namespace) -> None:
    """Configure the Flash Bridge input layout without changing CLI
    defaults."""
    pattern = args.hybrid_layer_pattern
    if pattern and "|" in pattern:
        if pattern.replace("|", "") != provider.hybrid_layer_pattern:
            raise ValueError("GLM Flash pipeline cuts must preserve the source model's physical layer pattern.")
        provider.hybrid_layer_pattern = pattern

    is_sft = is_sft_mode(args)
    if Envs.RELAX_GLM53_DSA_HEAD_EXCHANGE and not (is_sft and Envs.RELAX_GLM53_DSA_SELECTION_REUSE):
        raise ValueError("GLM Flash head exchange requires SFT with DSA selection reuse")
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

    if Envs.RELAX_GLM53_SHARED_WEIGHT_GATHER:
        # The shared projections address local weights and accumulate directly into main_grad.
        if not is_sft or args.overlap_grad_reduce or args.overlap_param_gather:
            raise ValueError("GLM Flash shared weight gather requires SFT without overlapped DDP collectives")
        provider._relax_shared_weight_gather = True

    if Envs.RELAX_GLM53_KDA_GATHER:
        if not is_sft or packed_cp or args.transformer_impl != "transformer_engine" or args.tp_comm_overlap:
            raise ValueError("GLM Flash KDA gather requires TE SFT with CP1 and no TP communication overlap")
        provider._relax_kda_gather = True

    if Envs.RELAX_GLM53_KDA_OVERLAP:
        if (
            not Envs.RELAX_GLM53_KDA_GATHER
            or not args.bf16
            or args.fp8
            or args.fp4
            or args.lora_rank
            or args.overlap_grad_reduce
            or args.overlap_param_gather
        ):
            raise ValueError("GLM Flash KDA overlap requires BF16 KDA gather without LoRA or DDP overlap")
        provider._relax_kda_overlap = True

    if Envs.RELAX_GLM53_ATTENTION_REUSE:
        if (
            not Envs.RELAX_GLM53_DSA_HEAD_EXCHANGE
            or not Envs.RELAX_GLM53_KDA_GATHER
            or args.lora_rank
            or args.overlap_grad_reduce
            or args.overlap_param_gather
        ):
            raise ValueError(
                "GLM Flash attention reuse requires head exchange and KDA gather without LoRA or DDP overlap"
            )
        provider._relax_attention_reuse = True

    if Envs.RELAX_GLM53_COMBINE_REUSE:
        if (
            not is_sft
            or packed_cp
            or not args.bf16
            or args.recompute_granularity != "full"
            or args.recompute_method != "uniform"
            or args.moe_token_dispatcher_type != "flex"
            or args.moe_flex_dispatcher_backend != "deepep"
            or getattr(args, "moe_enable_ultraep", False)
        ):
            raise ValueError(
                "GLM Flash combine reuse requires BF16 DeepEP SFT with CP1 and full uniform recomputation"
            )
        provider._relax_combine_reuse = True

    if Envs.RELAX_GLM53_MHC_PROJECTION:
        if not Envs.RELAX_GLM53_MHC_POST or not Envs.RELAX_GLM53_COMBINE_REUSE:
            raise ValueError("GLM Flash mHC projection reuse requires mHC post and BF16 SFT combine reuse")
        provider._relax_mhc_projection = True

    if Envs.RELAX_GLM53_SKIP_REPLAY_FC2:
        if (
            not Envs.RELAX_GLM53_COMBINE_REUSE
            or args.transformer_impl != "transformer_engine"
            or not args.moe_grouped_gemm
            or not args.moe_permute_fusion
            or not args.gradient_accumulation_fusion
            or args.add_bias_linear
            or args.fp8
            or args.fp4
            or args.moe_use_grouped_tensor
            or args.moe_virtual_expert_load_balance
            or args.lora_rank
            or args.overlap_grad_reduce
            or args.overlap_param_gather
        ):
            raise ValueError(
                "GLM Flash FC2 replay requires combine reuse and standard bias-free BF16 TE grouped experts"
            )
        provider._relax_skip_replay_fc2 = True

    if is_sft:
        # The HF checkpoint contains a draft block, but ordinary SFT
        # consumes only the main model logits and supplies no MTP labels.
        provider.mtp_num_layers = None
        provider.mtp_hybrid_override_pattern = None
        provider.mtp_use_repeated_layer = False
        if Envs.RELAX_GLM53_RETAIN_PP_OUTPUTS:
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
        attention._relax_kpool_tp_split = Envs.RELAX_GLM53_DSA_TP_SPLIT
        if Envs.RELAX_GLM53_DSA_HEAD_EXCHANGE:
            if (
                not attention._relax_kpool_tp_split
                or not Envs.RELAX_GLM53_DSA_CUDNN_BWD
                or config.tensor_model_parallel_size != 4
                or config.context_parallel_size != 1
                or not config.sequence_parallel
                or config.qk_pos_emb_head_dim
                or config.dsa_kernel_backend != "tilelang"
            ):
                raise ValueError("GLM Flash head exchange requires TP4 SP, CP1, NoPE, KPool split and TileLang/cuDNN")
            attention._relax_exchange_heads = True

    original = stack.forward

    @wraps(original)
    def forward(*args: Any, packed_seq_params: Any = None, **kwargs: Any) -> torch.Tensor:
        if stack.training and torch.is_grad_enabled() and getattr(packed_seq_params, "qkv_format", None) == "thd":
            packed_seq_params = with_selection_scope(packed_seq_params)
        return original(*args, packed_seq_params=packed_seq_params, **kwargs)

    stack.forward = forward
    get_logger(__name__).info("Enabled GLM Flash DSA selection reuse for %s local layers.", len(attentions))
