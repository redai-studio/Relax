# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Per-config expanded DeepEP v2 dispatch for Qwen3.8 / Qwen4 BF16 MoE."""

from __future__ import annotations

import os
from functools import cache
from typing import Any

import torch

from relax.models.common.deepep_expanded import ExpandedCombine, ExpandedDispatch
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_EXPANDED_LOGGED = False


def derive_deepep_v2_max_tokens_per_rank(args: Any, provider: Any) -> int | None:
    """Derive a uniform dispatch bound before seeing any rank's packed tokens."""
    tp_size = int(getattr(provider, "tensor_model_parallel_size", getattr(args, "tensor_model_parallel_size", 1)) or 1)
    if getattr(args, "use_dynamic_batch_size", False):
        if getattr(args, "loss_type", None) == "sft" and getattr(args, "sft_oversize_strategy", "keep") == "keep":
            return None
        budget = max(
            int(getattr(args, "max_tokens_per_gpu", 0) or 0),
            int(getattr(args, "log_probs_max_tokens_per_gpu", 0) or 0),
        )
        if budget <= 0:
            return None
        pad_unit = tp_size * max(1, int(getattr(args, "data_pad_size_multiplier", 1) or 1))
        per_cp_cap = (budget + pad_unit - 1) // pad_unit * pad_unit
    else:
        batch = int(getattr(args, "micro_batch_size", 0) or 0)
        length = int(getattr(args, "seq_length", 0) or 0)
        if batch <= 0 or length <= 0:
            return None
        cp_size = int(getattr(provider, "context_parallel_size", getattr(args, "context_parallel_size", 1)) or 1)
        per_cp_cap = (batch * length + cp_size - 1) // cp_size
    if tp_size > 1 and getattr(provider, "sequence_parallel", getattr(args, "sequence_parallel", False)):
        return (per_cp_cap + tp_size - 1) // tp_size
    return per_cp_cap


@cache
def _log_gin_fallback() -> None:
    logger.info("Expanded DeepEP v2 requires EP_DISABLE_GIN=1. Using standard DeepEP v2.")


@cache
def _log_capacity_fallback() -> None:
    logger.warning(
        "Using standard DeepEP v2 for unbounded batches. Set DEEPEP_V2_MAX_TOKENS_PER_RANK "
        "to a uniform upper bound across the EP group to enable expanded dispatch."
    )


def _parse_optional_capacity(raw: str | None) -> int | None:
    """Parse optional `DEEPEP_V2_MAX_TOKENS_PER_RANK`, treating blank as
    unset."""
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    value = int(stripped)
    if value <= 0:
        raise ValueError("DEEPEP_V2_MAX_TOKENS_PER_RANK must be positive")
    return value


def install_deepep_v2_expanded() -> bool:
    """Select expanded dispatch only for providers that opted in on their config."""
    from megatron.core.transformer.moe import fused_a2a as fa
    from megatron.core.transformer.moe import token_dispatcher as mcore_td

    if not getattr(fa, "HAVE_DEEP_EP_V2", False) or not callable(getattr(fa, "get_elastic_buffer", None)):
        logger.warning("Expanded dispatch requested, but DeepEP v2 is unavailable.")
        return False

    orig_cls = getattr(mcore_td, "_DeepepV2Manager", None)
    if orig_cls is None:
        return False
    if getattr(orig_cls, "_relax_qwen38_expanded", False):
        return True

    class Qwen38ExpandedDeepepV2Manager(orig_cls):
        _relax_qwen38_expanded = True

        def __new__(cls, group, num_local_experts, router_topk, num_experts, config):
            # Preserve subclasses such as Qwen3.5's lazily imported ExpandedManager.
            if cls is Qwen38ExpandedDeepepV2Manager and not getattr(config, "_relax_deepep_v2_expanded", False):
                return orig_cls(group, num_local_experts, router_topk, num_experts, config)
            return super().__new__(cls)

        def __init__(self, group, num_local_experts, router_topk, num_experts, config):
            super().__init__(group, num_local_experts, router_topk, num_experts, config)
            requested = bool(getattr(config, "_relax_deepep_v2_expanded", False))
            gin_disabled = os.environ.get("EP_DISABLE_GIN") == "1"
            if requested and not gin_disabled:
                _log_gin_fallback()
            self._qwen38_deterministic = bool(getattr(config, "deterministic_mode", False))
            self._qwen38_expand_enabled = (
                requested
                and gin_disabled
                and not getattr(config, "fp8", None)
                and not getattr(config, "fp4", None)
                and not getattr(config, "moe_router_padding_for_quantization", False)
                and not getattr(config, "moe_combine_in_fp32", False)
                and not getattr(config, "moe_apply_probs_on_input", False)
                and getattr(config, "moe_expert_capacity_factor", None) is None
                and getattr(config, "moe_router_dtype", None) == "fp32"
                and group.size() <= 8
                and getattr(config, "expert_tensor_parallel_size", 1) == 1
                and num_experts == group.size() * num_local_experts
            )
            if hasattr(self, "max_tokens_per_rank"):
                static_capacity = self.max_tokens_per_rank
            else:
                static_capacity = _parse_optional_capacity(os.environ.get("DEEPEP_V2_MAX_TOKENS_PER_RANK"))
            if static_capacity is None:
                static_capacity = getattr(config, "_relax_deepep_v2_max_tokens_per_rank", None)
            if self._qwen38_expand_enabled and group.size() > 1 and static_capacity is None:
                self._qwen38_expand_enabled = False
                _log_capacity_fallback()
            self._qwen38_static_capacity = static_capacity
            self._qwen38_step_expanded = False
            self.dispatched_probs = None

        def _get_buffer(self, hidden_states: torch.Tensor):
            if not self._qwen38_expand_enabled or hidden_states.dtype != torch.bfloat16:
                return super()._get_buffer(hidden_states)
            local_tokens = hidden_states.shape[0]
            cap = self._qwen38_static_capacity or max(local_tokens, 1)
            if local_tokens > cap:
                raise ValueError(
                    f"Expanded DeepEP v2 input has {local_tokens} rows, exceeding capacity {cap}. "
                    "Increase DEEPEP_V2_MAX_TOKENS_PER_RANK."
                )
            self.buffer = fa.get_elastic_buffer(
                self.group,
                num_max_tokens_per_rank=cap,
                hidden=hidden_states.shape[1],
                num_topk=self.token_indices.shape[1],
            )
            get_domain = getattr(self.buffer, "get_physical_domain_size", None)
            if callable(get_domain):
                physical = tuple(get_domain())
                if len(physical) >= 1 and physical[0] > 1:
                    logger.warning(
                        "Qwen3.8 DeepEP v2 expanded path requires an intra-node NVLink EP domain "
                        "(got physical domain %s); falling back to standard DeepEP v2.",
                        physical,
                    )
                    self._qwen38_expand_enabled = False
                    return self.buffer
            buf_cap = getattr(self.buffer, "num_max_tokens_per_rank", None)
            self._qwen38_active_capacity = int(buf_cap) if isinstance(buf_cap, int) and buf_cap > 0 else cap
            return self.buffer

        def dispatch(
            self,
            hidden_states: torch.Tensor,
            async_finish: bool = False,
            allocate_on_comm_stream: bool = False,
        ) -> torch.Tensor:
            global _EXPANDED_LOGGED
            self._qwen38_step_expanded = False
            if not self._qwen38_expand_enabled or hidden_states.dtype != torch.bfloat16:
                return super().dispatch(
                    hidden_states,
                    async_finish=async_finish,
                    allocate_on_comm_stream=allocate_on_comm_stream,
                )
            probs = self.token_probs if self.token_probs.dtype == torch.float32 else self.token_probs.float()
            buf = self._get_buffer(hidden_states)
            if not self._qwen38_expand_enabled:
                return super().dispatch(
                    hidden_states,
                    async_finish=async_finish,
                    allocate_on_comm_stream=allocate_on_comm_stream,
                )
            cap = self._qwen38_active_capacity
            if not _EXPANDED_LOGGED:
                _EXPANDED_LOGGED = True
                logger.info(
                    "Qwen3.8 DeepEP v2 do_expand=True active (capacity=%d, ep=%d, local_experts=%d, num_sms=%d, deterministic=%s).",
                    cap,
                    self.group.size(),
                    self.num_local_experts,
                    self.num_sms,
                    self._qwen38_deterministic,
                )
            hidden, self.dispatched_probs, self.handle = ExpandedDispatch.apply(
                buf,
                hidden_states,
                self.token_indices,
                probs,
                self.num_experts,
                self.num_sms,
                None,
                (cap, async_finish, allocate_on_comm_stream),
                self._qwen38_deterministic,
            )
            self._qwen38_step_expanded = True
            self.tokens_per_expert = torch.tensor(self.handle.num_recv_tokens_per_expert_list, dtype=torch.long)
            return hidden

        def get_permuted_hidden_states_by_experts(self, hidden_states: torch.Tensor):
            if not self._qwen38_step_expanded:
                return super().get_permuted_hidden_states_by_experts(hidden_states)
            return hidden_states, self.dispatched_probs

        def get_restored_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if not self._qwen38_step_expanded:
                return super().get_restored_hidden_states_by_experts(hidden_states)
            return hidden_states

        def combine(
            self,
            hidden_states: torch.Tensor,
            async_finish: bool = False,
            allocate_on_comm_stream: bool = False,
        ) -> torch.Tensor:
            if not self._qwen38_step_expanded:
                return super().combine(
                    hidden_states,
                    async_finish=async_finish,
                    allocate_on_comm_stream=allocate_on_comm_stream,
                )
            out = ExpandedCombine.apply(
                self.buffer,
                hidden_states,
                self.handle,
                async_finish,
                allocate_on_comm_stream,
                self._qwen38_deterministic,
            )
            self._qwen38_step_expanded = False
            self.handle = None
            self.dispatched_probs = None
            return out

    mcore_td._DeepepV2Manager = Qwen38ExpandedDeepepV2Manager
    logger.info("Installed Qwen3.8 expanded DeepEP v2 manager on Megatron _DeepepV2Manager.")
    return True
