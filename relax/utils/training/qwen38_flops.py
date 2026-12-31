# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen3.8 useful FLOPs, preserving the pre-refactor measurement contract."""

import re
from typing import Any

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _qwen38_selected_pairs(length: int, budget: int, ratio: int) -> int:
    """Causal token pairs after compressed-block top-k and the local tail."""
    if length <= budget:
        return length * (length + 1) // 2
    cycles, tail = divmod(length - budget, ratio)
    return (
        budget * (budget + 1) // 2
        + budget * (length - budget)
        + cycles * ratio * (ratio - 1) // 2
        + tail * (tail + 1) // 2
    )


def _qwen38_indexer_pairs(length: int, budget: int, ratio: int) -> int:
    def floor_sum(value: int) -> int:
        blocks, tail = divmod(value, ratio)
        return ratio * blocks * (blocks - 1) // 2 + blocks * (tail + 1)

    cutoff = budget + ratio - 1
    return 0 if length <= cutoff else floor_sum(length) - floor_sum(cutoff)


def _qwen38_ple_probes(layer: int, name: str, backend: str | None) -> tuple[str, ...]:
    """One backend's spellings of a PLE parameter for freeze auditing.

    Freeze regexes are written against the parameter names of the backend that
    applies them. Megatron uses ``decoder.layers.*.per_layer_embedding.*``,
    while MindSpeed-Bridge uses ``decoder.layers.*.ple.*`` with the lookup
    weight at ``ple.ple_embedding.weight``. Both allow a ``language_model``
    prefix. HF/fsdp_turbo matches
    ``model.language_model.layers.*.ple.*`` with a nested ``ple_embedding`` for
    the n-gram lookup table. A regex from one backend never matches the other's
    names, so auditing both spellings at once would certify freezes that never
    take effect; an unknown backend cannot certify anything, so the estimator
    refuses rather than score frozen weights as trainable.
    """
    if backend in ("fsdp", "fsdp_turbo"):
        return (f"model.language_model.layers.{layer}.ple.{name}",)
    if backend in ("megatron", "mindspeed_bridge"):
        module = "per_layer_embedding"
        if backend == "mindspeed_bridge":
            # The Ascend bridge stores the lookup weight directly under ple_embedding.
            module = "ple"
            name = name.replace("ple_embedding.ngram_embedding.", "ple_embedding.")
        return (
            f"decoder.layers.{layer}.{module}.{name}",
            f"language_model.decoder.layers.{layer}.{module}.{name}",
        )
    return ()


def _qwen38_vision_probes(depth: int, backend: str | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """One backend's real vision parameter names, as (tower, projection).

    Used to detect whether freeze regexes touch the vision tree at all:
    fsdp/fsdp_turbo patterns are written against ``model.visual.*`` (the
    transformers Qwen3-VL modules), Megatron patterns against
    ``vision_model.*`` (the spelling its freeze loop sees and the Qwen3.5
    weight conversion maps to the HF names). A regex from one backend never
    matches the other's names. Whole-scope freezes are NOT certified from these
    probes — regex semantics such as negative lookaheads cannot be
    reconstructed — so only the resolved post-freeze parameter state or the
    explicit Megatron freeze flags can certify a frozen scope. The tower probes
    cover every block for sensitivity.
    """
    if backend in ("fsdp", "fsdp_turbo"):
        tower = tuple(
            f"model.visual.blocks.{block}.{leaf}"
            for block in range(depth)
            for leaf in ("attn.qkv.weight", "mlp.linear_fc1.weight")
        )
        projection = (
            "model.visual.patch_embed.proj.weight",
            "model.visual.merger.linear_fc1.weight",
            "model.visual.merger.linear_fc2.weight",
        )
    elif backend == "megatron":
        tower = tuple(
            f"vision_model.decoder.layers.{block}.{leaf}"
            for block in range(depth)
            for leaf in ("self_attention.linear_qkv.weight", "mlp.linear_fc1.weight")
        )
        projection = (
            "vision_model.patch_embed.proj.weight",
            "vision_model.merger.linear_fc1.weight",
            "vision_model.merger.linear_fc2.weight",
        )
    else:
        return (), ()
    return tower, projection


def _estimate_qwen38_flops(
    config: Any,
    tokens_sum: int,
    batch_seqlens: list[int],
    delta_time: float,
    *,
    forward_only: bool = False,
    **kwargs: Any,
) -> float:
    """Useful FLOPs for Qwen3.8/Qwen4 with a forward-only QSA indexer.

    Includes language fwd/bwd, frozen auxiliary forwards and PLE conv input
    gradients. PLE projections/norms/conv may be all frozen or all trainable.
    The vision tower and its projection can be frozen independently. GDN
    recurrence uses the conventional 22-FLOP approximation. Excludes
    recomputation, padding, communication, duplicated CP work and small
    elementwise/top-k operations. Document boundaries remain independent. MTP
    supports the one-QSA-layer recipe with optional detachment: its MoE/QSA/HC
    block, stream-wise input projections and observed output-head rows are
    included. Head rows default to full sequences when the runtime has no
    projection counts. Embedding lookups are not dense vocabulary matmuls;
    their backward scatter-adds are excluded alongside other elementwise
    operations.

    ``forward_only=True`` prices the log-prob recompute pass: one forward per
    matmul and head row, no gradient passes, and no MTP (the recompute runs
    ``packed_response_log_probs`` with ``with_mtp=False``). The QSA indexer
    projection and the indexer pair scan already cost a single forward in
    training and keep their constants, while the GDN recurrence drops from the
    conventional 22-FLOP training count to its 7-FLOP forward share (state
    decay, key read, rank-1 update, query read), which is why the forward-only
    estimate is not exactly one third of training.
    """
    # LoRA adds adapter matmuls to the forward itself, so it stays refused in
    # every mode. A selective trainable-parameter list only flips requires_grad
    # on the training path: the no_grad recompute still runs the full forward
    # (and the perf logger passes the list into the infer branch too), so the
    # refusal prices training passes only.
    if kwargs.get("lora_rank", 0) or (not forward_only and kwargs.get("only_train_params_name_list")):
        logger.warning("Qwen3.8 MFU does not support LoRA or selective trainable-parameter policies.")
        return 0.0
    # Without the auxiliary loss, attention consumes discrete block selections.
    # This cuts the gradient path through both backbone and MTP indexers. The
    # auxiliary loss never runs in a forward-only recompute, so the refusal
    # prices training passes only.
    if not forward_only and kwargs.get("qsa_indexer_loss_coeff", 0.0) != 0:
        logger.warning("QSA indexer auxiliary-loss FLOPs are not included in the Qwen3.8/Qwen4 estimate.")
        return float("nan")
    patterns = kwargs.get("freeze_params_name_list") or []
    # Match real PLE parameter suffixes rather than a nonexistent module weight.
    # Only layer-independent, uniform policies are audited here; partial freezes
    # must not silently inherit the FLOPs of a fully frozen/trainable PLE branch.
    ple_parameters = (
        "ple_embedding.ngram_embedding.weight",
        "key_proj.weight",
        "value_proj.weight",
        "norm_key.weight",
        "norm_query.weight",
        "norm_conv.weight",
        "conv1d.weight",
    )
    backend = kwargs.get("train_backend")
    is_mindspeed_bridge = False
    if (
        backend == "megatron"
        and kwargs.get("megatron_to_hf_mode") == "bridge"
        and config.model_type in ("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text")
    ):
        from relax.utils.device import is_npu_available

        is_mindspeed_bridge = is_npu_available
    ple_backend = "mindspeed_bridge" if is_mindspeed_bridge else backend
    resolved_ple_freeze = kwargs.get("resolved_ple_freeze")
    resolved_vision_freeze = kwargs.get("resolved_vision_freeze")
    if (
        not forward_only
        and patterns
        and backend is None
        and (resolved_ple_freeze is None or resolved_vision_freeze is None)
    ):
        # The regex certification below needs the backend's parameter
        # spellings: with no backend the probes match nothing and every
        # frozen weight would be silently scored as trainable, inflating MFU.
        # Resolved freeze states certify their scope directly and need no
        # backend. Forward-only recomputes charge every weight the same
        # single forward, so the regexes cannot inflate anything there.
        logger.warning(
            "Qwen3.8 MFU cannot audit freeze regexes without the training backend's parameter "
            "spellings; pass train_backend or the resolved freeze states."
        )
        return 0.0
    if forward_only:
        # The log-prob recompute runs under no_grad: frozen and trainable
        # weights cost the same single forward, and the freeze audits below
        # only guard training-pass billing (the PLE factors collapse to 2
        # under forward_only). Treat PLE as trainable and keep partially
        # frozen scopes billable.
        frozen_ple = [False] * len(ple_parameters)
    elif resolved_ple_freeze is not None:
        # Post-build parameter state, authoritative: without VP the build
        # force-freezes the n-gram lookup table, which the freeze regexes do
        # not describe. Each bucket is fully frozen (True), fully trainable
        # (False), or partially frozen (None); whole-bucket scoring cannot
        # price a partial freeze, so refuse instead of over-counting the
        # frozen weights' backward work.
        if resolved_ple_freeze[0] is None or resolved_ple_freeze[1] is None:
            logger.warning(
                f"Qwen3.8 MFU cannot score partially frozen PLE buckets (lookup={resolved_ple_freeze[0]}, projections={resolved_ple_freeze[1]}); "
                "refusing the estimate."
            )
            return 0.0
        frozen_ple = [bool(resolved_ple_freeze[0])] + [bool(resolved_ple_freeze[1])] * (len(ple_parameters) - 1)
    else:
        frozen_ple = [
            any(
                re.search(pattern, probe) for pattern in patterns for probe in _qwen38_ple_probes(0, name, ple_backend)
            )
            for name in ple_parameters
        ]
    train_ple_branch = not any(frozen_ple[1:])
    images = kwargs.get("images_seqlens") or []
    vision = getattr(config, "vision_config", None)
    tower_probes, projection_probes = _qwen38_vision_probes(getattr(vision, "depth", 0), backend)
    if forward_only:
        # Same single-forward pricing for every vision scope (see the PLE
        # branch above): the vision factors below collapse under forward_only,
        # so the freeze audit is training-pass billing only.
        frozen_vision = frozen_vision_projection = False
    elif resolved_vision_freeze is not None:
        # The backend that applied the freeze reports the actual tower and
        # projection scopes; regex semantics (including exclusions) cannot
        # be reconstructed by probing names, so this state is authoritative.
        # Each scope is fully frozen (True), fully trainable (False), or
        # partially frozen (None); whole-scope scoring cannot price a
        # partial scope, so refuse instead of over- or under-counting.
        if images and (resolved_vision_freeze[0] is None or resolved_vision_freeze[1] is None):
            logger.warning(
                "Qwen3.8 MFU cannot score partially frozen vision scopes; pass a whole-scope freeze "
                "policy or split the partial scope into its own estimate."
            )
            return 0.0
        frozen_vision = bool(resolved_vision_freeze[0])
        frozen_vision_projection = bool(resolved_vision_freeze[1])
    else:
        # MindSpeed-Bridge owns the merger under vision_model. Only these exact
        # whole-module selectors certify both scopes, never a partial regex.
        if is_mindspeed_bridge and any(p in ("vision_model", r"(^|\.)vision_model\.") for p in patterns):
            frozen_vision = frozen_vision_projection = True
        elif images and any(
            re.search(pattern, probe) for pattern in patterns for probe in tower_probes + projection_probes
        ):
            logger.warning(
                "Qwen3.8 MFU cannot certify the vision freeze scope of the regexes without the "
                "post-freeze parameter state; pass resolved_vision_freeze or use the split "
                "--freeze-vision-model/--freeze-vision-projection flags."
            )
            return 0.0
        else:
            frozen_vision = bool(kwargs.get("freeze_vision_model", False))
            frozen_vision_projection = bool(kwargs.get("freeze_vision_projection", False))
    text = getattr(config, "text_config", config)
    # Layer indices can be PP-local. Reject prefix/layer-specific exceptions to
    # the suffix policy across the backend's parameter spellings.
    if resolved_ple_freeze is not None:
        # The resolved state already collapses mixed per-layer freeze states
        # into one conservative (lookup, projections) pair; treat it as
        # uniform without re-deriving regex semantics.
        uniform_ple_policy = True
    else:
        uniform_ple_policy = all(
            any(
                re.search(pattern, probe)
                for pattern in patterns
                for probe in _qwen38_ple_probes(layer, name, ple_backend)
            )
            == frozen
            for layer in range(text.num_hidden_layers)
            for name, frozen in zip(ple_parameters, frozen_ple)
        )
    mtp_layers = 0
    mtp_head_factor = 6
    # The log-prob recompute never executes MTP: packed_response_log_probs runs
    # with_mtp=False, so a forward-only estimate must not bill the MTP block,
    # its hyper-connections or its observed head rows.
    if kwargs.get("enable_mtp_training", False) and not forward_only:
        mtp = getattr(text, "mtp", None)
        mtp_types = mtp.get("layer_types") if isinstance(mtp, dict) else getattr(mtp, "layer_types", None)
        mtp_types = getattr(text, "mtp_layer_types", None) or mtp_types
        if mtp_types is None:
            if backend == "fsdp_turbo":
                # fsdp_turbo builds its single MTP depth as full attention
                # (modeling_qwen4_exp) even when the HF config omits the
                # nested mtp dict; score the one-layer recipe.
                mtp_types = ["full_attention"]
            else:
                # Other backends derive the MTP layer type from their own
                # config; assuming full attention would bypass the recipe
                # check below and could mis-score the MTP block.
                logger.warning(
                    f"Qwen3.8 MFU requires mtp.layer_types to score MTP on backend {backend!r}; refusing the estimate."
                )
                return 0.0
        detach_paths = kwargs.get("mtp_detach_paths", ("embedding", "backbone", "lm-head"))
        if detach_paths in ("none", ("none",), ["none"]):
            detach_paths = ()
        valid_detach_paths = isinstance(detach_paths, (tuple, list)) and all(
            path in ("embedding", "backbone", "lm-head") for path in detach_paths
        )
        if (
            kwargs.get("mtp_num_layers") != 1
            or not valid_detach_paths
            or mtp_types not in (["full_attention"], ["qwen_sparse_attention"], ["indexed_attention"])
            or kwargs.get("mtp_only_training", False)
        ):
            logger.warning(
                "Qwen3.8 MFU requires one QSA MTP layer, joint backbone training, "
                "and mtp_detach_paths drawn from embedding/backbone/lm-head (or none)."
            )
            return 0.0
        mtp_layers = 1
        # Detached output weights still propagate gradients into MTP hidden states.
        mtp_head_factor = 4 if "lm-head" in detach_paths else 6
    ple_layers = 0 if kwargs.get("disable_qwen_ple") else len(text.ple_layer_ids)
    if not forward_only and ple_layers and (not (all(frozen_ple) or train_ple_branch) or not uniform_ple_policy):
        logger.warning(
            "Qwen3.8/Qwen4 MFU requires PLE to be fully frozen, fully trainable, or frozen only at its lookup table."
        )
        return 0.0
    hidden, layers = text.hidden_size, text.num_hidden_layers + mtp_layers
    linear_layers = text.layer_types.count("linear_attention")
    qsa_layers = (
        sum(layer in {"full_attention", "qwen_sparse_attention", "indexed_attention"} for layer in text.layer_types)
        + mtp_layers
    )
    budget, ratio = text.indexer_budget, text.indexer_compress_ratio
    if budget <= 0 or ratio <= 0 or budget % ratio:
        raise ValueError(
            "Qwen3.8 FLOPs estimator requires positive indexer_budget divisible by positive compress_ratio"
        )
    key_width = text.linear_num_key_heads * text.linear_key_head_dim
    value_width = text.linear_num_value_heads * text.linear_value_head_dim
    channels, hc_rank = text.hc_count, text.hc_lowrank
    # Per-matmul FLOPs: one forward (2), or forward plus dInput and dWeight
    # passes (6). The QSA indexer projection below costs a single forward even
    # in training; the GDN recurrence is billed separately and follows its own
    # 22-FLOP training / 7-FLOP forward-only counting.
    text_factor = 2 if forward_only else 6
    # Routed/shared expert MLPs and both routing gates.
    linear = (
        text_factor
        * layers
        * 3
        * hidden
        * (text.num_experts_per_tok * text.moe_intermediate_size + text.shared_expert_intermediate_size)
    )
    linear += text_factor * layers * hidden * (text.num_experts + 1)
    # GDN Q/K/V, output gate/projection, beta/decay and convolution.
    linear += (
        text_factor * linear_layers * hidden * (2 * key_width + 3 * value_width + 2 * text.linear_num_value_heads)
    )
    linear += text_factor * linear_layers * (2 * key_width + value_width) * text.linear_conv_kernel_dim
    # GDN recurrence: 7 dominant forward FLOPs per state element (decay, key
    # read, rank-1 update, query read, cf. the reference recurrence in
    # tests/backends/sglang/test_qwen38_gdn_qk_norm.py); the conventional 22
    # charged in training also covers the backward scan, so forward-only
    # recomputes bill 7.
    linear += (
        (7 if forward_only else 22)
        * linear_layers
        * text.linear_num_value_heads
        * text.linear_key_head_dim
        * text.linear_value_head_dim
    )
    # QSA attention projections/gate and forward-only indexer projection.
    linear += (
        text_factor
        * qsa_layers
        * hidden
        * (3 * text.num_attention_heads + 2 * text.num_key_value_heads)
        * text.head_dim
    )
    linear += 2 * qsa_layers * hidden * (text.indexer_n_heads + text.indexer_kv_heads) * text.indexer_head_dim
    # Hyper-connections include the final output reduction and both sublayers.
    linear += text_factor * (2 * layers + 1 + mtp_layers) * 2 * channels * hidden * hc_rank
    linear += text_factor * (2 * layers) * channels**2 * hidden
    # MTP e_proj sees one stream; h_proj sees all hc_count residual streams.
    # Detachment precedes trainable enorm/hnorm, so both projections still need
    # dInput as well as dWeight. Joint training already backprops the main model.
    linear += text_factor * mtp_layers * (channels + 1) * hidden**2
    # Frozen lookup outputs need no dInput: trainable key/value projections cost
    # forward + dWeight (4), not the usual forward + dInput + dWeight (6).
    # Forward-only passes carry no gradients at all, so every PLE factor
    # collapses to its single forward (2).
    projection_factor = 2 if forward_only else (4 if train_ple_branch else 2)
    if not forward_only and not frozen_ple[0]:
        # A trainable lookup table also needs both projections' dInput matmuls.
        projection_factor = 6
    # Conv inputs depend on trainable hidden states even when all PLE is frozen.
    conv_factor = 2 if forward_only else (6 if train_ple_branch else 4)
    linear += projection_factor * ple_layers * text.ple_embed_dim * hidden * (channels + 1)
    linear += conv_factor * ple_layers * channels * hidden * text.ple_conv_kernel_size
    # Forward-only recomputes read logits for every position: an explicit
    # lm_head_tokens must not shrink the recompute's head-row bill.
    head_tokens = tokens_sum if forward_only else kwargs.get("lm_head_tokens", tokens_sum)
    # Observed MTP projection rows sum all prediction depths. The decoder still
    # processes complete sequences even when the loss heads select fewer rows.
    # Forward-only recomputes read logits for every position and never run MTP.
    mtp_head_tokens = 0 if forward_only else kwargs.get("mtp_head_tokens", mtp_layers * tokens_sum)
    total = linear * tokens_sum + hidden * text.vocab_size * (
        text_factor * head_tokens + mtp_head_factor * mtp_head_tokens
    )
    # Attention QK^T and AV cost 4 FLOPs per head pair per forward; training adds
    # the 8-FLOP backward for Q, K and V.
    total += (
        (4 if forward_only else 12)
        * qsa_layers
        * text.num_attention_heads
        * text.head_dim
        * sum(_qwen38_selected_pairs(length, budget, ratio) for length in batch_seqlens)
    )
    total += (
        2
        * qsa_layers
        * text.indexer_n_heads
        * text.indexer_head_dim
        * sum(_qwen38_indexer_pairs(length, budget, ratio) for length in batch_seqlens)
    )
    images = kwargs.get("images_seqlens")
    if images:
        vision = config.vision_config
        width, depth, intermediate = vision.hidden_size, vision.depth, vision.intermediate_size
        merge = vision.spatial_merge_size**2
        # The tower and merger scopes above are already resolved (actual
        # post-freeze state when the backend reported one, split flags
        # otherwise); derive the independent training states from them.
        train_vision = not frozen_vision
        train_merger = not frozen_vision_projection
        # The patch embedding never needs pixel gradients. Forward-only
        # collapses every scope to its single forward, frozen or not.
        patch_factor = 2 if forward_only or not train_vision else 4
        linear_factor = 2 if forward_only or not train_vision else 6
        attention_factor = 4 if forward_only or not train_vision else 12
        # Both merger linears need dInput for a trainable ViT or merger input norm.
        # Only a trainable merger needs dWeight.
        merger_factor = 2 if forward_only else 2 * (1 + int(train_vision or train_merger) + int(train_merger))
        projection = patch_factor * width * vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        blocks = linear_factor * depth * (4 * width**2 + 2 * width * intermediate)
        merger = merger_factor * ((merge * width) ** 2 + merge * width * vision.out_hidden_size)
        merger *= 1 + len(getattr(vision, "deepstack_visual_indexes", []))
        total += (projection + blocks) * sum(images)
        total += attention_factor * depth * width * sum(length**2 for length in images)
        total += merger * sum(images) / merge
    return total / delta_time / 1e12
