# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
from collections.abc import Sequence

from torch import nn
from torch.nn import functional as F

from relax.hot_tune.sft.protocol import PreparedUpdate, UpdatePlan


TARGET = "megatron.fusions"
ROPE = "apply_rope_fusion"
BDA = "bias_dropout_fusion"
SWIGLU = "bias_swiglu_fusion"
OPTIONS = (ROPE, BDA, SWIGLU)


class MegatronFusions:
    """Control native fusion flags on the live modules that consume them."""

    def __init__(self, model: Sequence[nn.Module], *, unfused_bda_baseline: bool = False) -> None:
        from megatron.core.transformer.attention import SelfAttention
        from megatron.core.transformer.mlp import MLP
        from megatron.core.transformer.transformer_layer import TransformerLayer

        attentions = [module for chunk in model for module in chunk.modules() if isinstance(module, SelfAttention)]
        self.absolute_rope = any(
            "qwen_vl.modelling_qwen3_vl" in type(module).__module__
            or getattr(module.config, "position_embedding_type", None) == "mrope"
            or "qwen_vl.modelling_qwen3_vl" in type(module.config).__module__
            for module in attentions
        )
        mlps = [module for chunk in model for module in chunk.modules() if isinstance(module, MLP)]
        swiglu = {}
        incompatible = set()
        for module in mlps:
            config = module.config
            if (
                getattr(module.forward, "__func__", None) is MLP.forward
                and getattr(module, "activation_func", None) is F.silu
                and config.gated_linear_unit
                and getattr(config, "glu_linear_offset", 0.0) == 0.0
                and not getattr(config, "use_te_activation_func", False)
                and not getattr(config, "num_moe_experts", None)
            ):
                swiglu[id(config)] = config
            else:
                incompatible.add(id(config))
        self.configs = {
            ROPE: {id(module.config): module.config for module in attentions},
            SWIGLU: {key: config for key, config in swiglu.items() if key not in incompatible},
            BDA: {
                id(module.config): module.config
                for chunk in model
                for module in chunk.modules()
                if isinstance(module, TransformerLayer)
            },
        }
        if unfused_bda_baseline:
            for config in self.configs[BDA].values():
                config.bias_dropout_fusion = False

    def plan(self, candidate: dict) -> UpdatePlan:
        if not isinstance(candidate, dict) or len(candidate) != 1:
            raise ValueError("Expected one native Megatron fusion option")
        option, enabled = next(iter(candidate.items()))
        if option not in OPTIONS or enabled is not True:
            raise ValueError(f"Expected one of {OPTIONS} set to true")
        if option == ROPE and self.absolute_rope:
            raise ValueError("Megatron fused RoPE is incompatible with Qwen-VL absolute rotary embeddings")
        configs = self.configs[option]
        if option == SWIGLU and not configs:
            raise ValueError("Native SwiGLU fusion requires a compatible dense Megatron gated SiLU MLP")
        flag = "bias_activation_fusion" if option == SWIGLU else option
        if not configs or any(getattr(config, flag) for config in configs.values()):
            raise ValueError(f"Expected live modules with {option} disabled")
        owner, names = self._kernels(option)
        if not any(callable(getattr(owner, name, None)) for name in names):
            raise ValueError(f"No supported Megatron implementation for {option}")
        reason = "Megatron native dense gated-SiLU fusion" if option == SWIGLU else ""
        return UpdatePlan(1, (option,), reason=reason, requires_trial=True)

    @staticmethod
    def _kernels(option: str):
        if option == BDA:
            from megatron.core.fusions import fused_bias_dropout

            return fused_bias_dropout, ("bias_dropout_add_fused_train",)
        if option == SWIGLU:
            from megatron.core.transformer import mlp

            return mlp, ("bias_swiglu_impl",)
        from megatron.core.models.common.embeddings import rope_utils

        return rope_utils, MegatronFusions.kernel_names

    kernel_names = (
        "fused_apply_mrope",
        "fused_apply_mrope_thd",
        "fused_apply_rotary_pos_emb",
        "fused_apply_rotary_pos_emb_thd",
    )

    def prepare(self, candidate: dict) -> PreparedUpdate:
        option = next(iter(candidate))
        owner, names = self._kernels(option)
        kernels = {name: implementation for name in names if callable(implementation := getattr(owner, name, None))}
        calls = dict.fromkeys(kernels, 0)
        flag = "bias_activation_fusion" if option == SWIGLU else option

        def compile_counts() -> dict[str, int]:
            counters = getattr(sys.modules.get("torch._dynamo.utils"), "counters", {})
            return {
                "unique_graphs": counters.get("stats", {}).get("unique_graphs", 0),
                "inductor_cache_misses": counters.get("inductor", {}).get("fxgraph_cache_miss", 0),
                "inductor_cache_hits": counters.get("inductor", {}).get("fxgraph_cache_hit", 0),
            }

        before = compile_counts() if option == SWIGLU else {}
        first_execution_delta = None
        reported_calls = 0

        def witness() -> dict:
            nonlocal first_execution_delta, reported_calls
            total_calls = sum(calls.values())
            executed = total_calls > reported_calls
            reported_calls = total_calls
            result = {"executed": executed, "fused_calls": dict(calls)}
            if before:
                delta = {name: count - before[name] for name, count in compile_counts().items()}
                if executed and first_execution_delta is None:
                    first_execution_delta = delta
                result.update(
                    executed=executed, compile_delta=delta, first_execution_compile_delta=first_execution_delta
                )
            return result

        def instrument(name, implementation):
            def execute(*args, **kwargs):
                result = implementation(*args, **kwargs)
                calls[name] += 1
                return result

            return execute

        def bind(enabled: bool) -> None:
            for config in self.configs[option].values():
                setattr(config, flag, enabled)
            for name, original in kernels.items():
                setattr(owner, name, instrument(name, original) if enabled else original)

        return PreparedUpdate(
            option,
            lambda: bind(candidate[option]),
            lambda: bind(False),
            witness,
        )
