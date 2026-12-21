# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Validated, opt-in FSDPTurbo performance options owned by Relax."""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class PerformanceConfig:
    rmsnorm_implementation: str = "native"
    rmsnormgated_implementation: str = "native"
    grouped_rmsnorm_implementation: str = "native"
    qhc_implementation: str = "native"
    gdn_implementation: str = "auto"
    gdn_grouped_qk: bool = False
    causal_conv1d_implementation: str = "auto"
    qsa_indexer_implementation: str = "triton"
    qsa_id2mask_implementation: str = "eager"
    attention_implementation: str = "native"
    skip_flash_attn_recompute: bool = False
    skip_gdn_recompute: bool = True
    qsa_triton_validate_prefix_mask: bool = True
    qsa_triton_query_chunk_size: int = 0
    kimi_offload_expert_layers: int = 0
    kimi_pairwise_fsdp: bool = False
    adamw_fused: bool = False
    adamw_foreach: bool | None = None
    moe_implementation: str = "native"
    token_chunk_size: int = 0
    vision_frame_chunk_size: int = 0
    vision_load_balance: bool = False

    @classmethod
    def from_dict(cls, payload):
        if payload is None:
            return cls()
        if not isinstance(payload, dict):
            raise ValueError("relax_performance must be a mapping")
        unknown = set(payload) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown relax_performance options: {sorted(unknown)}")
        options = cls(**payload)
        choices = {
            "rmsnorm_implementation": ("native", "triton"),
            "moe_implementation": ("native", "megamoe"),
            "rmsnormgated_implementation": ("native", "triton"),
            "grouped_rmsnorm_implementation": ("native", "triton"),
            "qhc_implementation": ("native", "triton"),
            "gdn_implementation": ("auto", "triton", "ascendc"),
            "causal_conv1d_implementation": ("auto", "triton", "ascendc"),
            "qsa_indexer_implementation": ("triton", "ascendc"),
            "qsa_id2mask_implementation": ("eager", "triton"),
            "attention_implementation": ("native", "npu"),
        }
        for name, values in choices.items():
            if getattr(options, name) not in values:
                raise ValueError(f"{name} must be one of {values}")
        for name in (
            "skip_flash_attn_recompute",
            "skip_gdn_recompute",
            "qsa_triton_validate_prefix_mask",
            "adamw_fused",
            "kimi_pairwise_fsdp",
            "vision_load_balance",
            "gdn_grouped_qk",
        ):
            if type(getattr(options, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if options.adamw_foreach is not None and type(options.adamw_foreach) is not bool:
            raise ValueError("adamw_foreach must be null or a boolean")
        for name in (
            "qsa_triton_query_chunk_size",
            "token_chunk_size",
            "vision_frame_chunk_size",
            "kimi_offload_expert_layers",
        ):
            if type(getattr(options, name)) is not int or getattr(options, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if options.qsa_id2mask_implementation == "triton" and options.qsa_indexer_implementation != "ascendc":
            raise ValueError("Triton id2mask requires the AscendC LightningIndexer")
        if options.skip_flash_attn_recompute and options.attention_implementation != "npu":
            raise ValueError("skip_flash_attn_recompute requires attention_implementation=npu")
        if options.adamw_fused and options.adamw_foreach:
            raise ValueError("AdamW fused and foreach cannot both be enabled")
        if options.gdn_grouped_qk and options.gdn_implementation != "ascendc":
            raise ValueError("gdn_grouped_qk requires gdn_implementation=ascendc")
        if options.qhc_implementation == "triton" and options.grouped_rmsnorm_implementation == "triton":
            raise ValueError(
                "Triton QHC already includes grouped RMSNorm; select either QHC or standalone grouped RMSNorm"
            )
        return options


def optimizer_options(config):
    result = {}
    options = config.relax_performance
    if options.adamw_fused or options.adamw_foreach is not None:
        if config.optimizer.optimizer_type.lower() != "adamw":
            raise ValueError("relax_performance optimizer options require AdamW")
        # Torch 2.10 also provides fused AdamW on CPU. With FSDP offload,
        # optimizer parameters remain on CPU and select that kernel directly.
        result["fused"] = options.adamw_fused
        if options.adamw_foreach is not None:
            result["foreach"] = options.adamw_foreach
    if config.optimizer.optimizer_type == "AdamWSwap":
        state_keys = getattr(config.optimizer, "state_keys", None)
        if state_keys is not None:
            result["state_keys"] = state_keys
    return result


def build_optimizer(turbo, turbo_config, *, configured_swap: bool):
    """Pass the complete swap budget to runtimes with a config-aware
    factory."""
    from fsdp_turbo.training.factories import OptimizerFactory

    optimizer_config = turbo_config.optimizer
    if configured_swap:
        from fsdp_turbo.training.factories.optimizer_factory import create_optimizer

        # The config-aware factory owns swap budgets, state placement and the fused kernel.
        if turbo_config.relax_performance.adamw_foreach:
            raise ValueError("AdamWSwap does not support adamw_foreach")
        if optimizer_config.prefetch_states_at_backward:
            raise ValueError("Configured AdamWSwap requires prefetch_states_at_backward: null")
        return create_optimizer(
            turbo,
            config=optimizer_config,
            ep_size=turbo_config.distributed.expert_parallel_size,
            dram_pool=turbo_config.dram_pool,
        )

    params = turbo.parameters()
    if optimizer_config.optimizer_type == "AdamWSwap":
        # AdamWSwap allocates state eagerly, including for frozen CPU embeddings.
        params = [param for param in params if param.requires_grad]

    return OptimizerFactory.create(
        optimizer_config.optimizer_type,
        params,
        lr=optimizer_config.lr,
        weight_decay=optimizer_config.weight_decay,
        betas=(optimizer_config.adam_beta1, optimizer_config.adam_beta2),
        eps=optimizer_config.adam_epsilon,
        **optimizer_options(turbo_config),
    )
