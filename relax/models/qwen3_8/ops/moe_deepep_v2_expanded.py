# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Per-config expanded DeepEP v2 dispatch for Qwen3.8 / Qwen4 BF16 MoE."""

from __future__ import annotations

import os
from functools import cache, wraps
from typing import Any

import torch

from relax.models.common.deepep_expanded import ExpandedCombine, ExpandedDispatch
from relax.utils.data.packing import needs_unsplit_forward, padded_document_length, vl_cp_document_alignment
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_EXPANDED_LOGGED = False


def _dynamic_token_bound(args: Any, tp_size: int, cp_size: int) -> int | None:
    # The packer admits oversized singletons. Rollout limits are not enforced
    # on all training inputs, and custom datasets can bypass the SFT policy.
    loss_type = getattr(args, "loss_type", None)
    if loss_type not in ("sft", "dpo", "rm") or getattr(args, "custom_dataset_class_path", None):
        return None
    if getattr(args, "dynamic_context_parallel", False) or getattr(args, "qkv_format", "thd") != "thd":
        return None
    training_budget = int(getattr(args, "max_tokens_per_gpu", 0) or 0)
    if training_budget <= 0:
        return None
    budget = max(training_budget, int(getattr(args, "log_probs_max_tokens_per_gpu", 0) or 0))
    strategy = getattr(args, "sft_oversize_strategy", "keep")
    # Preference budgets cover both branches together. Custom hooks instead
    # operate on each branch independently and cannot guarantee a pair bound.
    if loss_type in ("dpo", "rm") and cp_size != 1:
        return None
    if strategy in ("skip", "truncate_left", "truncate_right"):
        singleton = training_budget * cp_size
    elif (
        loss_type == "sft"
        and strategy == "custom"
        and getattr(args, "sft_oversize_custom_function_path", None)
        == "relax.engine.sft.dataset.oversize.keep_within_sequence_limit"
    ):
        singleton = int(getattr(args, "seq_length", 0) or 0)
        if singleton <= 0:
            return None
        if getattr(args, "task_type", None) == "seq_cls":
            singleton += 1  # The dataset appends a sentinel after the hook.
    else:
        return None

    # Bridge accounts for document-aligned lengths while packing. A single
    # document may still exceed the bin budget after zigzag CP padding.
    if cp_size > 1:
        # Pre-split text batches pack raw lengths and pad every document
        # afterwards, so a full bin can grow by more than one alignment unit.
        if (
            hasattr(args, "is_vl_model")
            and not needs_unsplit_forward(args)
            and not getattr(args, "allgather_cp", False)
        ):
            return None
        singleton = padded_document_length(singleton, vl_cp_document_alignment(args, tp_size, cp_size))
    pad_unit = tp_size * max(1, int(getattr(args, "data_pad_size_multiplier", 1) or 1))
    return padded_document_length(max(budget, singleton // cp_size), pad_unit)


def derive_deepep_v2_max_tokens_per_rank(args: Any, provider: Any) -> int | None:
    """Derive a uniform dispatch bound before seeing any rank's packed tokens."""
    tp_size = int(getattr(provider, "tensor_model_parallel_size", getattr(args, "tensor_model_parallel_size", 1)) or 1)
    cp_size = int(getattr(provider, "context_parallel_size", getattr(args, "context_parallel_size", 1)) or 1)
    if getattr(args, "use_dynamic_batch_size", False):
        per_cp_cap = _dynamic_token_bound(args, tp_size, cp_size)
        if per_cp_cap is None:
            return None
    else:
        batch = int(getattr(args, "micro_batch_size", 0) or 0)
        length = int(getattr(args, "seq_length", 0) or 0)
        if batch <= 0 or length <= 0:
            return None
        per_cp_cap = (batch * length + cp_size - 1) // cp_size
    if tp_size > 1 and getattr(provider, "sequence_parallel", getattr(args, "sequence_parallel", False)):
        return (per_cp_cap + tp_size - 1) // tp_size
    return per_cp_cap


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
    dispatcher = getattr(mcore_td, "MoEFlexTokenDispatcher", None)
    if orig_cls is None or dispatcher is None:
        return False
    orig_init = dispatcher.__init__
    if getattr(orig_init, "_relax_qwen38_expanded", False):
        return True

    class Qwen38ExpandedDeepepV2Manager(orig_cls):
        def __init__(self, group, num_local_experts, router_topk, num_experts, config):
            super().__init__(group, num_local_experts, router_topk, num_experts, config)
            self._qwen38_deterministic = bool(getattr(config, "deterministic_mode", False))
            self._qwen38_expand_enabled = (
                not getattr(config, "fp8", None)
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

    @wraps(orig_init)
    def init_dispatcher(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if (
            getattr(self.config, "_relax_deepep_v2_expanded", False)
            and getattr(self.config, "moe_flex_dispatcher_backend", None) == "deepepv2"
            and type(self._comm_manager) is orig_cls
        ):
            # Keep Megatron's base class stable for Qwen3.5 warmup. Only the
            # manager stores the resolved TP-scaled top-k and physical expert count.
            manager = self._comm_manager
            self._comm_manager = Qwen38ExpandedDeepepV2Manager(
                group=self.tp_ep_group,
                num_local_experts=self.num_local_experts,
                router_topk=manager.router_topk,
                num_experts=manager.num_experts,
                config=self.config,
            )

    init_dispatcher._relax_qwen38_expanded = True
    dispatcher.__init__ = init_dispatcher
    logger.info("Installed Qwen3.8 expanded DeepEP v2 selection on Megatron MoEFlexTokenDispatcher.")
    return True
