# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Opt-in implementations for the consolidated Qwen4-Exp Turbo model."""

import importlib
import inspect
from contextlib import contextmanager
from dataclasses import replace
from types import MethodType

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _gated_norm(self, hidden_states, gate):
    from .performance_ops.rmsnorm_gated_triton import _fast_forward_available, _Qwen4RMSNormGatedFunction

    if self.activation not in ("silu", "sigmoid") or not _fast_forward_available(hidden_states, gate, self.weight):
        raise RuntimeError("Selected Triton RMSNormGated does not support this dtype, layout or activation")
    return _Qwen4RMSNormGatedFunction.apply(
        hidden_states, gate, self.weight, self.variance_epsilon, self.activation, 32, 40, 32, True
    )


def _qhc(self, hyper_input):
    from .performance_ops.qhc_triton import _QHCFusedFunction

    if hyper_input.device.type not in ("npu", "privateuseone"):
        raise RuntimeError("Selected Triton QHC requires NPU tensors")
    injection = self.block_inject_weight
    result = _QHCFusedFunction.apply(
        hyper_input,
        self.hc_norm.weight,
        self.input_mix_weight_down.weight,
        self.input_mix_weight_up.weight,
        injection.weight if injection is not None else None,
        self.hc_count,
        self.hidden_size,
        self.hc_norm.eps,
    )
    if injection is None:
        return result
    mixed, weights = result
    return mixed, hyper_input, weights


def _grouped_norm(self, hidden_states):
    from .performance_ops.grouped_rmsnorm import grouped_rmsnorm

    return grouped_rmsnorm(hidden_states, self.weight, self.group_size or self.weight.numel(), self.eps)


def attention_block_mask(mask, query, key):
    """Translate HF allow/additive masks to the NPU blocked-mask convention."""
    import torch

    if mask is None:
        q_len, k_len = query.size(-2), key.size(-2)
        return torch.ones((q_len, k_len), dtype=torch.bool, device=query.device).triu(1 + k_len - q_len)
    if mask.dtype == torch.bool:
        return ~mask
    return mask < 0


def validate_lightning_mask(mask, query_length, kv_length):
    """Lightning routing supports causal right-padded prefixes and empty
    queries."""
    import torch

    if mask is None or mask.ndim != 4 or mask.shape[-2:] != (query_length, kv_length):
        raise ValueError("LightningIndexer requires a complete four-dimensional causal mask")
    allowed = mask if mask.dtype == torch.bool else mask >= 0
    causal = torch.ones((query_length, kv_length), dtype=torch.bool, device=mask.device).tril(kv_length - query_length)
    visible_keys = allowed.any(-2)
    key_prefix = torch.arange(kv_length, device=mask.device) < visible_keys.sum(-1, keepdim=True)
    expected = causal & visible_keys.unsqueeze(-2)
    valid = ((allowed == expected).all(-1) | ~allowed.any(-1)) & (visible_keys == key_prefix).all(-1, keepdim=True)
    # This opt-in validation has the same synchronization cost as Turbo's
    # prefix validation. Disable only for an already validated input pipeline.
    if not torch.equal(valid, torch.ones_like(valid)):
        raise ValueError("LightningIndexer supports causal-prefix masks with fully padded query rows only")


def npu_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    import torch_npu

    if kwargs.get("output_attentions"):
        raise ValueError("Explicit NPU attention does not return attention weights")
    if module._relax_skip_attention_recompute and dropout:
        raise ValueError("Attention recompute caching requires dropout=0")
    heads, kv_heads = query.size(1), key.size(1)
    if heads % kv_heads:
        raise ValueError("Query head count must be divisible by KV head count")
    if heads != kv_heads:
        key = key.repeat_interleave(heads // kv_heads, dim=1)
        value = value.repeat_interleave(heads // kv_heads, dim=1)
    blocked = attention_block_mask(attention_mask, query, key).contiguous()
    output = torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        heads,
        "BNSD",
        atten_mask=blocked,
        scale=scaling if scaling is not None else query.size(-1) ** -0.5,
        keep_prob=1.0 - dropout,
        sparse_mode=0,
        inner_precise=2,
    )[0]
    return output.transpose(1, 2).contiguous(), None


def configure_model(config, text_config):
    """Resolve explicit backends before constructing the model skeleton."""
    options = config.relax_performance
    distributed = config.distributed
    if options.attention_implementation == "ascendc_grouped":
        if distributed.tensor_parallel_size != 1:
            raise ValueError("Grouped QSA currently requires TP=1")
        if any(getattr(distributed, name, 1) != 1 for name in ("kv_allgather_parallel_size", "kcp_parallel_size")):
            raise ValueError("Grouped QSA supports Ulysses only")
        from .performance_ops.qsa_grouped_ascendc import binding

        binding()
    if options.qhc_implementation == "ascendc":
        from .performance_ops.qhc_ascendc import load_qhc

        load_qhc()
    if distributed.ulysses_parallel_size > 1 and (
        options.qsa_indexer_implementation == "ascendc" or options.attention_implementation == "npu"
    ):
        if any(getattr(distributed, name, 1) != 1 for name in ("kv_allgather_parallel_size", "kcp_parallel_size")):
            raise ValueError("Explicit QSA backends support Ulysses CP only")
    if options.token_chunk_size or options.vision_load_balance:
        if distributed.tensor_parallel_size != 1:
            raise ValueError("Token chunks and vision balancing require TP=1")
        if any(getattr(distributed, name, 1) != 1 for name in ("kv_allgather_parallel_size", "kcp_parallel_size")):
            raise ValueError("Token chunks and vision balancing support Ulysses CP only")
    if options.moe_implementation == "megamoe":
        from hyper_multicore import MegaMoeExperts  # noqa: F401

        if not distributed.ep_plan.apply_modules or not distributed.ep_plan.use_swiglu:
            raise ValueError("MegaMoE requires routed experts and SwiGLU")
        quantization_plan = config.quantization.quantization_plan
        if quantization_plan is not None and (quantization_plan.converters or quantization_plan.quant_recipe):
            raise ValueError("MegaMoE does not support the quantization plan")
        distributed.ep_plan.dispatcher = "custom_megamoe_forward"
    cp_plan = getattr(distributed, "cp_plan", None)
    for name in ("qsa_sparse_gather", "qsa_cp_query_chunk_size"):
        value = getattr(cp_plan, name, None)
        if value is not None:
            setattr(text_config, name, value)
    text_config.skip_gdn_recompute = options.skip_gdn_recompute
    if options.attention_implementation in ("npu", "ascendc_grouped"):
        import torch_npu  # noqa: F401
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register("relax_qsa_npu", npu_attention)
        # QSA consumes an explicit causal mask, including when there is no padding.
        ALL_MASK_ATTENTION_FUNCTIONS.register("relax_qsa_npu", ALL_MASK_ATTENTION_FUNCTIONS["eager"])
        text_config._attn_implementation = "relax_qsa_npu"
    if options.causal_conv1d_implementation == "triton":
        # Turbo's plain 'triton' name auto-selects AscendC. This name forces Triton.
        text_config.causal_conv1d_implementation = "triton_fp32"
    elif options.causal_conv1d_implementation == "ascendc":
        conv = importlib.import_module("fsdp_turbo.ops.npu.causal_conv1d")
        if conv._CAUSAL_CONV1D_BACKEND != "ascendc":
            raise RuntimeError("AscendC causal_conv1d is not available in this runtime")
        text_config.causal_conv1d_implementation = "triton"
    if options.gdn_implementation != "auto":
        from fsdp_turbo.ops.config import OpsConfig
        from fsdp_turbo.ops.registry import get_ops_backend_config, set_ops_backend_config

        if options.gdn_implementation == "ascendc":
            # Fail fast when the AscendC backend is unavailable in this runtime.
            implementation = importlib.import_module(
                "fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule_ascendc"
            ).chunk_gated_delta_rule_ascendc
        else:
            from fsdp_turbo.ops.fla_compat import stock_chunk_gated_delta_rule

            implementation = stock_chunk_gated_delta_rule()
        parameters = inspect.signature(implementation).parameters
        if "skip_recompute" not in parameters and options.skip_gdn_recompute:
            raise ValueError("Selected GDN does not explicitly support skip_recompute; disable skip_gdn_recompute")

        # Turbo replaces the process-wide configuration on each call. Keep
        # any other operator selections when pinning the GDN backend.
        ops = get_ops_backend_config() or OpsConfig()
        set_ops_backend_config(replace(ops, chunk_gated_delta_rule=options.gdn_implementation))
    return options


def _independent_shard_units(config):
    """Resolve the selectors of FSDP/E-FSDP axes that actually split modules.

    Dense selectors and their ignore list belong together; E-FSDP has its own
    selectors and ignores nothing from the dense plan. The backend matcher is
    returned as-is, so ``*``/``{*}`` keep their sharding meaning for both the
    unit selectors and the dense ignore patterns.
    """
    from fsdp_turbo.distributed.fully_shard_parallel import fully_shard_parallel as _fsp

    distributed = config.distributed
    dense, ignored, efsdp = [], (), ()
    if int(getattr(distributed, "fully_shard_parallel_size", 1) or 1) > 1:
        fsdp_plan = getattr(distributed, "fsdp_plan", None)
        dense = list(getattr(fsdp_plan, "apply_modules", None) or ())
        ignored = tuple(getattr(fsdp_plan, "ignored_modules", None) or ())
    if (
        int(getattr(distributed, "expert_parallel_size", 1) or 1) > 1
        and int(getattr(distributed, "expert_fully_shard_parallel_size", 1) or 1) > 1
    ):
        ep_plan = getattr(distributed, "ep_plan", None)
        efsdp = list(getattr(ep_plan, "apply_efsdp_modules", None) or ())
    return _fsp.module_name_match, dense, ignored, efsdp


def _covered_by_ignored_ancestor(name, ignored, matches):
    """Whether a dense ignore pattern covers this module or one of its parents.

    Turbo drops an ignored dense subtree recursively, so a selected descendant
    has no FSDP parameter group and runs no collective; rejecting it would only
    block a safe configuration.
    """
    parts = name.split(".")
    return any(matches(pattern, ".".join(parts[:depth])) for depth in range(1, len(parts) + 1) for pattern in ignored)


def validate_repeated_forward_sharding(model, config, options):
    """Reject independently sharded modules that adapters enter per element.

    Token chunks and frame-local vision call these modules through ``__call__``
    a rank-dependent number of times, so a separate FSDP unit would run a rank-
    dependent number of collectives per forward. Sharding the enclosing layer
    or block keeps one collective per forward instead.
    """
    markers = []
    if options.token_chunk_size:
        markers.append("_relax_repeated_token_call")
    if options.vision_load_balance or options.vision_frame_chunk_size:
        markers.append("_relax_repeated_vision_call")
    if not markers:
        return
    matches, dense, ignored, efsdp = _independent_shard_units(config)
    for name, module in model.named_modules():
        if not any(getattr(module, marker, False) for marker in markers):
            continue
        dense_hit = any(matches(pattern, name) for pattern in dense)
        if dense_hit and not _covered_by_ignored_ancestor(name, ignored, matches):
            raise ValueError(
                f"dense FSDP shards {name!r} independently, but the enabled performance adapters "
                "enter it a rank-dependent number of times per forward; shard the enclosing layer "
                "or block instead"
            )
        if any(matches(pattern, name) for pattern in efsdp):
            raise ValueError(
                f"E-FSDP shards {name!r} independently, but the enabled performance adapters "
                "enter it a rank-dependent number of times per forward; shard the enclosing layer "
                "or block instead"
            )


def install_model_optimizations(model, config, options):
    counts = {"rmsnorm": 0, "rmsnormgated": 0, "grouped_rmsnorm": 0, "qhc": 0, "qsa_indexer": 0, "megamoe": 0}
    if "triton" in (
        options.rmsnormgated_implementation,
        options.grouped_rmsnorm_implementation,
        options.qhc_implementation,
        options.rmsnorm_implementation,
    ):
        import triton  # noqa: F401

    for module in model.modules():
        name = type(module).__name__
        if name == "Qwen4ExpTextGatedDeltaNet":
            module.gdn_grouped_qk = options.gdn_grouped_qk
            if config.distributed.ulysses_parallel_size > 1 and options.causal_conv1d_implementation != "auto":
                from .performance_ops.context_parallel import causal_conv1d

                module.causal_conv1d_fn = MethodType(causal_conv1d, module)
        if (
            name == "Qwen4ExpTextAttention"
            and config.distributed.ulysses_parallel_size == 1
            and options.attention_implementation == "ascendc_grouped"
        ):
            from .performance_ops.qsa_grouped_local import qsa_grouped_local_forward

            module.forward = MethodType(qsa_grouped_local_forward, module)
        if name == "Qwen4ExpTextAttention" and config.distributed.ulysses_parallel_size > 1:
            if options.qsa_indexer_implementation == "ascendc" or options.attention_implementation in (
                "npu",
                "ascendc_grouped",
            ):
                from .performance_ops.context_parallel import qsa_forward

                if options.attention_implementation == "ascendc_grouped":
                    from .performance_ops.context_parallel import qsa_grouped_forward

                    qsa_forward = qsa_grouped_forward
                module.context_parallel_forward = MethodType(qsa_forward, module)
                module._relax_cp_npu_attention = options.attention_implementation == "npu"
        if name == "Qwen4ExpTextExperts" and options.moe_implementation == "megamoe":
            from .performance_ops.megamoe import megamoe_forward

            module.megamoe_forward = MethodType(megamoe_forward, module)
            counts["megamoe"] += 1
        if name == "Qwen4ExpTextRMSNorm" and module.group_size is None and options.rmsnorm_implementation == "triton":
            module.forward = MethodType(_grouped_norm, module)
            counts["rmsnorm"] += 1
        elif name == "Qwen4ExpTextRMSNormGated" and options.rmsnormgated_implementation == "triton":
            module.forward = MethodType(_gated_norm, module)
            counts["rmsnormgated"] += 1
        elif name == "Qwen4ExpTextGatedResidual" and options.qhc_implementation in ("triton", "ascendc"):
            forward = _qhc
            if options.qhc_implementation == "ascendc":
                from .performance_ops.qhc_ascendc import qhc_forward

                forward = qhc_forward
            module.forward = MethodType(forward, module)
            counts["qhc"] += 1
        elif (
            name == "Qwen4ExpTextRMSNorm"
            and module.group_size is not None
            and options.grouped_rmsnorm_implementation == "triton"
        ):
            module.forward = MethodType(_grouped_norm, module)
            counts["grouped_rmsnorm"] += 1
        elif name == "Qwen4ExpTextQSAIndexer":
            module.qsa_triton_validate_prefix_mask = options.qsa_triton_validate_prefix_mask
            if options.qsa_triton_query_chunk_size:
                module.qsa_triton_query_chunk_size = options.qsa_triton_query_chunk_size
            if options.qsa_indexer_implementation == "ascendc":
                from .performance_ops.qsa_indexer import qwen4_exp_qsa_indexer_forward_lightning

                if options.qsa_id2mask_implementation == "triton":
                    from .performance_ops import id2mask  # noqa: F401

                module.qsa_id2mask_implementation = options.qsa_id2mask_implementation
                module.forward = MethodType(qwen4_exp_qsa_indexer_forward_lightning, module)
                counts["qsa_indexer"] += 1
        module._relax_skip_attention_recompute = options.skip_flash_attn_recompute
    for key, selected in (
        ("rmsnorm", options.rmsnorm_implementation == "triton"),
        ("megamoe", options.moe_implementation == "megamoe"),
        ("rmsnormgated", options.rmsnormgated_implementation == "triton"),
        ("grouped_rmsnorm", options.grouped_rmsnorm_implementation == "triton"),
        ("qhc", options.qhc_implementation in ("triton", "ascendc")),
        ("qsa_indexer", options.qsa_indexer_implementation == "ascendc"),
    ):
        if selected and not counts[key]:
            raise ValueError(f"Selected {key} optimization matched no model modules")
    if options.token_chunk_size:
        from .performance_ops.token_chunks import install_token_chunks

        counts.update({"token_" + k: v for k, v in install_token_chunks(model, options.token_chunk_size).items()})
    if options.vision_load_balance or options.vision_frame_chunk_size:
        from .performance_ops.vision import install_vision_adapters

        install_vision_adapters(model, options.vision_frame_chunk_size or 4096, options.vision_load_balance)
        counts["frame_vision"] = len(model.model.visual.blocks)
    validate_repeated_forward_sharding(model, config, options)
    logger.info(f"[qwen4_exp] performance options={options}; patched modules={counts}")


@contextmanager
def attention_recompute_policy(config, options):
    """Save NPU attention results while recomputing other layer operations."""
    if not options.skip_flash_attn_recompute:
        yield
        return
    if not config.memory.recompute:
        raise ValueError("skip_flash_attn_recompute requires memory.recompute=true")
    quantization_plan = config.quantization.quantization_plan
    if quantization_plan is not None and (quantization_plan.converters or quantization_plan.quant_recipe):
        raise ValueError("Selective attention recompute is not yet integrated with quantization contexts")
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    recompute = importlib.import_module("fsdp_turbo.memory.recompute.recompute")
    original = recompute.recompute_wrapper

    def policy(ctx, op, *args, **kwargs):
        schema = getattr(op, "_schema", None)
        if schema is not None and schema.name.split("::")[-1] == "npu_fusion_attention":
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def selective_wrapper(function, context_fn_factory=None, *args, **kwargs):
        def factory(module):
            contexts = [lambda: create_selective_checkpoint_contexts(policy)]
            base = context_fn_factory(module) if context_fn_factory is not None else None
            if base is not None:
                contexts.insert(0, base)
            return recompute.compose_checkpoint_contexts(contexts)

        return original(function, factory, *args, **kwargs)

    recompute.recompute_wrapper = selective_wrapper
    try:
        yield
    finally:
        recompute.recompute_wrapper = original
