# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Expanded DeepEP v2 manager for Qwen3.8 / Qwen4 BF16 MoE without
permute/unpermute.

When DeepEP v2 (`--moe-flex-dispatcher-backend deepepv2`) is selected on an
intra-node NVLink EP domain (recipes set `EP_DISABLE_GIN=1`),
`buffer.dispatch(..., do_expand=True)` directly outputs expert-permuted tokens
and 1D aligned probabilities, eliminating `_indices_to_multihot`, `permute`, and
`unpermute` while remaining strictly computation-equivalent. Sets
`buffer.deterministic` from
`RELAX_QWEN38_DEEPEP_V2_DETERMINISTIC or config.deterministic_mode` (default
`False`, matching DeepEP v1's non-sorted receive semantics) to avoid Megatron's
extra bucketize + stable sort + double-copy overhead.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_EXPANDED_LOGGED = False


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


def _event_args(buffer: Any, asynchronous: bool, allocate: bool) -> dict[str, Any]:
    return {
        "previous_event": buffer.capture() if asynchronous and allocate else None,
        "async_with_compute_stream": asynchronous,
        "allocate_on_comm_stream": allocate,
    }


class _Qwen38ExpandedDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, buffer, x, indices, probs, experts, capacity, sms, asynchronous, allocate):
        out, _, out_probs, handle, event = buffer.dispatch(
            x.contiguous(),
            topk_idx=indices,
            topk_weights=probs,
            num_experts=experts,
            num_max_tokens_per_rank=capacity,
            expert_alignment=1,
            num_sms=sms,
            do_expand=True,
            do_cpu_sync=True,
            **_event_args(buffer, asynchronous, allocate),
        )
        if asynchronous:
            event.current_stream_wait()
        counts = tuple(handle.num_recv_tokens_per_expert_list)
        ctx.buffer = buffer
        ctx.handle = handle
        ctx.asynchronous = asynchronous
        ctx.allocate = allocate
        ctx.set_materialize_grads(False)
        return out, out_probs, handle, counts

    @staticmethod
    def backward(ctx, dx, dp, _handle, _counts):
        if dx is None or dp is None:
            raise RuntimeError("Qwen38ExpandedDispatch.backward requires both dx and dp")
        gx, gp, event = ctx.buffer.combine(
            dx.contiguous(),
            ctx.handle,
            topk_weights=dp.float().contiguous(),
            num_sms=ctx.handle.num_sms,
            **_event_args(ctx.buffer, ctx.asynchronous, ctx.allocate),
        )
        if ctx.asynchronous:
            event.current_stream_wait()
        return None, gx, None, gp, None, None, None, None, None


class _Qwen38ExpandedCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, buffer, x, handle, asynchronous, allocate):
        def _run_combine() -> tuple[torch.Tensor]:
            combined_out, _, event = buffer.combine(
                x.contiguous(),
                handle,
                num_sms=handle.num_sms,
                **_event_args(buffer, asynchronous, allocate),
            )
            if asynchronous:
                event.current_stream_wait()
            return (combined_out.detach(),)

        replay_fn = None
        if Envs.RELAX_QWEN38_QSA_RECOMPUTE_REPLAY:
            from relax.models.qwen3_8 import qsa_cp

            # Forward-compatibility guard while `qsa_cp.replay_output` is not
            # yet on main; switch to a direct call once that PR merges.
            replay_fn = getattr(qsa_cp, "replay_output", None)
        if replay_fn is not None:
            (out,) = replay_fn("moe_combine", _Qwen38ExpandedCombine, _run_combine)
            # Clone to isolate the replay cache from downstream in-place
            # `hidden_states += shared_output` (same contract as PR #1168).
            out = out.detach().clone()
        else:
            (out,) = _run_combine()
        ctx.buffer = buffer
        ctx.handle = handle
        ctx.asynchronous = asynchronous
        ctx.allocate = allocate
        return out

    @staticmethod
    def backward(ctx, grad):
        out, _, _, _, event = ctx.buffer.dispatch(
            grad.contiguous(),
            handle=ctx.handle,
            do_expand=True,
            num_sms=ctx.handle.num_sms,
            **_event_args(ctx.buffer, ctx.asynchronous, ctx.allocate),
        )
        if ctx.asynchronous:
            event.current_stream_wait()
        return None, out, None, None, None


def install_deepep_v2_expanded() -> bool:
    """Install Qwen3.8/Qwen4 expanded DeepEP v2 manager on Megatron's
    `_DeepepV2Manager` when `RELAX_QWEN38_DEEPEP_V2_EXPANDED=1`."""
    if not Envs.RELAX_QWEN38_DEEPEP_V2_EXPANDED:
        return False
    from megatron.core.transformer.moe import fused_a2a as fa
    from megatron.core.transformer.moe import token_dispatcher as mcore_td

    if not getattr(fa, "HAVE_DEEP_EP_V2", False) or not callable(getattr(fa, "get_elastic_buffer", None)):
        logger.warning("RELAX_QWEN38_DEEPEP_V2_EXPANDED requested, but DeepEP v2 is unavailable.")
        return False

    orig_cls = getattr(mcore_td, "_DeepepV2Manager", None)
    if orig_cls is None:
        return False
    if getattr(orig_cls, "_relax_qwen38_expanded", False):
        return True

    class Qwen38ExpandedDeepepV2Manager(orig_cls):
        _relax_qwen38_expanded = True

        def __init__(self, group, num_local_experts, router_topk, num_experts, config):
            super().__init__(group, num_local_experts, router_topk, num_experts, config)
            self._qwen38_expand_enabled = (
                Envs.RELAX_QWEN38_DEEPEP_V2_EXPANDED
                and not getattr(config, "fp8", None)
                and not getattr(config, "fp4", None)
                and not getattr(config, "moe_router_padding_for_quantization", False)
                and not getattr(config, "moe_combine_in_fp32", False)
                and not getattr(config, "moe_apply_probs_on_input", False)
                and getattr(config, "moe_expert_capacity_factor", None) is None
                and getattr(config, "moe_router_dtype", None) == "fp32"
                and group.size() <= 8
                and num_experts == group.size() * num_local_experts
            )
            if hasattr(self, "max_tokens_per_rank"):
                self._qwen38_configured_capacity = self.max_tokens_per_rank
            else:
                self._qwen38_configured_capacity = _parse_optional_capacity(
                    os.environ.get("DEEPEP_V2_MAX_TOKENS_PER_RANK")
                )
            self._qwen38_dynamic_capacity = 0
            self._qwen38_active_capacity = self._qwen38_configured_capacity or 0
            self._qwen38_step_expanded = False
            self.dispatched_probs = None

        def _resolve_capacity(self, hidden_states: torch.Tensor) -> int:
            local_tokens = int(hidden_states.shape[0])
            configured = self._qwen38_configured_capacity
            if configured is not None:
                if local_tokens > configured:
                    raise ValueError(
                        f"Qwen38ExpandedDeepepV2Manager input has {local_tokens} rows > "
                        f"DEEPEP_V2_MAX_TOKENS_PER_RANK={configured}"
                    )
                return configured
            # When DEEPEP_V2_MAX_TOKENS_PER_RANK is unset, agree on a shared
            # high-water capacity across the EP group so packed ranks never
            # diverge or hit a silent hardcoded cap.
            local_target = max(local_tokens, self._qwen38_dynamic_capacity, 1)
            if self.group is not None and self.group.size() > 1:
                cap_tensor = torch.tensor([local_target], dtype=torch.int64, device=hidden_states.device)
                dist.all_reduce(cap_tensor, op=dist.ReduceOp.MAX, group=self.group)
                cap = int(cap_tensor.item())
            else:
                cap = local_target
            self._qwen38_dynamic_capacity = cap
            return cap

        def _get_buffer(self, hidden_states: torch.Tensor):
            if not self._qwen38_expand_enabled:
                return super()._get_buffer(hidden_states)
            cap = self._resolve_capacity(hidden_states)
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
            if hasattr(self.buffer, "deterministic"):
                self.buffer.deterministic = bool(
                    Envs.RELAX_QWEN38_DEEPEP_V2_DETERMINISTIC or getattr(self.config, "deterministic_mode", False)
                )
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
                    getattr(buf, "deterministic", None),
                )
            hidden, self.dispatched_probs, self.handle, counts = _Qwen38ExpandedDispatch.apply(
                buf,
                hidden_states,
                self.token_indices,
                probs,
                self.num_experts,
                cap,
                self.num_sms,
                async_finish,
                allocate_on_comm_stream,
            )
            self._qwen38_step_expanded = True
            self.tokens_per_expert = torch.tensor(counts, dtype=torch.long)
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
            out = _Qwen38ExpandedCombine.apply(
                self.buffer,
                hidden_states,
                self.handle,
                async_finish,
                allocate_on_comm_stream,
            )
            self._qwen38_step_expanded = False
            self.handle = None
            self.dispatched_probs = None
            return out

    mcore_td._DeepepV2Manager = Qwen38ExpandedDeepepV2Manager
    logger.info("Installed Qwen3.8 expanded DeepEP v2 manager on Megatron _DeepepV2Manager.")
    return True
