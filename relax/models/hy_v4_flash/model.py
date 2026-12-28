# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Hy4-flash-base text decoder with global HF layer numbers on each pipeline
stage."""

from contextlib import nullcontext
from itertools import accumulate
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from transformers.models.hy_v4.modeling_hy_v4 import HYV4MLP

from .attention import PACKED_TOKEN_LIMIT, Attention, Norm, SequencePacking
from .images import image_positions
from .offload import StagedTensor
from .routing import Engram, Experts, route_experts


class HyperConnection(nn.Module):
    def __init__(self, cfg: Any, head: bool = False, *, packed: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.fuse = packed and cfg.hc_mult == 4 and cfg.hidden_size == 3072
        n = cfg.hc_mult
        if head:
            self.hc_head_fn = nn.Parameter(torch.empty(n, n * cfg.hidden_size, dtype=torch.float32))
            self.hc_head_base = nn.Parameter(torch.zeros(n, dtype=torch.float32))
            self.hc_head_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        else:
            self.hc_pre = nn.Module()
            self.hc_pre.hc_fn = nn.Parameter(torch.empty(2 * n, n * cfg.hidden_size, dtype=torch.float32))
            self.hc_pre.hc_base = nn.Parameter(torch.zeros(2 * n, dtype=torch.float32))
            self.hc_pre.hc_scale = nn.Parameter(torch.ones(2, dtype=torch.float32))

    def forward(self, streams: Tensor) -> tuple[Tensor, Tensor | None]:
        weight = self.hc_pre.hc_fn if hasattr(self, "hc_pre") else self.hc_head_fn
        fused = self.fuse and streams.is_cuda and streams.dtype == torch.bfloat16 and weight.dtype == torch.float32
        if fused:
            from .streams import StreamMix, StreamProjection

            logits = StreamProjection.apply(streams, weight, self.cfg.rms_norm_eps)
        else:
            x = streams.float().flatten(1)
            inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.cfg.rms_norm_eps)
            logits = F.linear(x, weight) * inv
        post = None
        if hasattr(self, "hc_pre"):
            p = self.hc_pre
            a, b = logits.chunk(2, -1)
            pre_base, post_base = p.hc_base.chunk(2)
            pre = torch.sigmoid(a * p.hc_scale[0] + pre_base)
            post = torch.sigmoid(b * p.hc_scale[1] + post_base) * self.cfg.hc_magnitude + self.cfg.hc_eps
        else:
            pre = torch.sigmoid(logits * self.hc_head_scale + self.hc_head_base)
        if fused:
            return StreamMix.apply(streams, pre + self.cfg.hc_eps, None), post
        value = ((pre + self.cfg.hc_eps).unsqueeze(-1) * streams.float()).sum(1)
        return value.to(streams.dtype), post

    def residual(self, x: Tensor, branch: Tensor, post: Tensor) -> Tensor:
        if self.fuse and x.is_cuda and x.dtype == branch.dtype == torch.bfloat16:
            from .streams import StreamMix

            return StreamMix.apply(x, post, branch)
        return (x.float() + branch[:, None].float() * post[..., None]).to(x.dtype)


class Dense(HYV4MLP):
    """Flash normalizes the dense branch after the native HY4 projections."""

    def __init__(self, cfg: Any, *, packed: bool = False) -> None:
        super().__init__(cfg)
        self.post_fc2_norm = Norm(cfg.hidden_size, cfg.rms_norm_eps, packed)

    def forward(self, x: Tensor) -> Tensor:
        return self.post_fc2_norm(super().forward(x))


class LatentMoE(nn.Module):
    def __init__(self, cfg: Any, group: dist.ProcessGroup | None, *, packed: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        h, d = cfg.hidden_size, cfg.routed_expert_hidden_size
        self.gate = nn.Linear(h, cfg.n_routed_experts, bias=False)
        self.gate.register_buffer("e_score_correction_bias", torch.zeros(cfg.n_routed_experts, dtype=torch.float32))
        self.shared_experts = HYV4MLP(cfg, cfg.moe_intermediate_size * cfg.n_shared_experts)
        self.shared_stream: torch.cuda.Stream | None = None
        self.routed_expert_down_proj = nn.Linear(h, d, bias=False)
        self.routed_expert_up_proj = nn.Linear(d, h, bias=False)
        self.experts = Experts(cfg, group)
        self.combine_output_norm = Norm(h, cfg.rms_norm_eps, packed)

    def forward(self, x: Tensor, replay: dict | None = None) -> Tensor:
        stream = self.shared_stream
        if stream is None:
            return self.combine_output_norm(self._routed(x, replay) + self.shared_experts(x))
        main = torch.cuda.current_stream(x.device)
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            x.record_stream(stream)
            shared = self.shared_experts(x)
        routed = self._routed(x, replay)
        main.wait_stream(stream)
        shared.record_stream(main)
        return self.combine_output_norm(routed + shared)

    def _routed(self, x: Tensor, replay: dict | None) -> Tensor:
        from megatron.core.transformer.moe.moe_utils import router_gating_linear

        weight = self.gate.weight
        if replay is not None and "router" in replay:
            logits = _CachedRouter.apply(x, weight, replay.pop("router"))
        else:
            logits = router_gating_linear(x, weight, None, torch.float32)
            if (
                replay is not None
                and replay.get("recompute", True)
                and x.is_cuda
                and x.dtype == weight.dtype == torch.bfloat16
                and len(x) <= PACKED_TOKEN_LIMIT
            ):
                replay["router"] = logits
        weights, chosen = route_experts(
            logits,
            self.gate.e_score_correction_bias,
            self.cfg.num_experts_per_tok,
            self.cfg.routed_scaling_factor,
            replay.get("ids") if replay is not None else None,
        )
        if replay is not None and (replay.get("recompute", True) or replay.get("record_routes")):
            replay["ids"] = chosen
        out = self.experts(self.routed_expert_down_proj(x), chosen, weights, replay)
        return self.routed_expert_up_proj(out)


class Block(nn.Module):
    def __init__(
        self, cfg: Any, index: int, ep: dist.ProcessGroup | None, dp: dist.ProcessGroup | None, *, packed: bool = False
    ) -> None:
        super().__init__()
        if index + 1 in cfg.engram_layer_ids:
            self.engram_layer = Engram(cfg, index + 1, dp)
        self.recompute_attention = False
        self.hc_attn_layer = HyperConnection(cfg, packed=packed)
        self.hc_mlp_layer = HyperConnection(cfg, packed=packed)
        self.input_layernorm = Norm(cfg.hidden_size, cfg.rms_norm_eps, packed)
        self.post_attention_layernorm = Norm(cfg.hidden_size, cfg.rms_norm_eps, packed)
        self.self_attn = Attention(cfg, index, packed)
        self.mlp = (
            Dense(cfg, packed=packed) if cfg.mlp_layer_types[index] == "dense" else LatentMoE(cfg, ep, packed=packed)
        )

    def forward(
        self,
        x: Tensor,
        ids: Tensor,
        pos: Tensor,
        lengths: tuple[int, ...],
        coordinates: Tensor | None = None,
        packing=None,
        replay=None,
    ) -> Tensor:
        if hasattr(self, "engram_layer"):
            history = packing.history if isinstance(packing, SequencePacking) else ids
            x = x + self.engram_layer(x, history, pos, replay)
        a, post = self.hc_attn_layer(x)
        a = self.input_layernorm(a)
        if self.recompute_attention and self.training and torch.is_grad_enabled():
            # Only the attention path is replayed. Never issue MoE collectives twice.
            a = checkpoint(
                self.self_attn,
                a,
                lengths,
                coordinates,
                packing,
                {} if packing is not None else None,
                use_reentrant=a.requires_grad,
                preserve_rng_state=False,
            )
        else:
            attn_replay = replay if replay is not None and replay.get("recompute", True) else None
            a = self.self_attn(a, lengths, coordinates, packing, attn_replay)
        x = self.hc_attn_layer.residual(x, a, post)
        b, post = self.hc_mlp_layer(x)
        b = self.post_attention_layernorm(b)
        b = self.mlp(b, replay) if isinstance(self.mlp, LatentMoE) else self.mlp(b)
        return self.hc_mlp_layer.residual(x, b, post)


class _PackedProjection(torch.autograd.Function):
    """BF16 operands, FP32 logits and accumulators for the chunked head."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return torch.mm(x, w.T, out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad):
        return _projection_grads(ctx, grad)


def _projection_grads(ctx, grad):
    x, w = ctx.saved_tensors
    # Keep the low bits of the FP32 gradient. A single BF16 rounding
    # here would lose small contributions before reduction over the vocabulary.
    dx = dw = None
    for i in range(3):
        part = grad.bfloat16()
        if ctx.needs_input_grad[0]:
            update = torch.mm(part, w, out_dtype=torch.float32)
            dx = update if dx is None else dx.add_(update)
        if ctx.needs_input_grad[1]:
            update = torch.mm(part.T, x, out_dtype=torch.float32)
            dw = update if dw is None else dw.add_(update)
        if i < 2:
            grad = grad - part
    return dx, dw


class _CachedRouter(torch.autograd.Function):
    """Reconnect unchanged FP32 router logits on checkpoint replay."""

    @staticmethod
    def forward(ctx, x, w, logits):
        ctx.save_for_backward(x, w)
        return logits

    @staticmethod
    def backward(ctx, grad):
        dx, dw = _projection_grads(ctx, grad)
        return dx, dw, None


class OutputHead(nn.Linear):
    """Expose the FP32 projection through Relax's chunked SFT head
    interface."""

    packed = False
    sequence_parallel = False
    gradient_accumulation_fusion = False

    def forward(
        self, input_: Tensor, weight: Tensor | None = None, runtime_gather_output: bool | None = None
    ) -> tuple[Tensor, None]:
        w = self.weight if weight is None else weight
        # A single-row tail can exceed the gradient tolerance with BF16 reduction.
        if self.packed and input_.is_cuda and input_.dtype == w.dtype == torch.bfloat16 and input_.numel() > w.size(1):
            logits = _PackedProjection.apply(input_.reshape(-1, w.size(1)), w)
            return logits.view(*input_.shape[:-1], w.size(0)), None
        return F.linear(input_.float(), w.float()), None


class Stage(nn.Module):
    def __init__(
        self,
        cfg: Any,
        start: int,
        stop: int,
        ep: dist.ProcessGroup | None = None,
        dp: dist.ProcessGroup | None = None,
        *,
        dispatch_sms: int | None = None,
        record_routes: str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = nn.Module()
        self.ep = ep
        self.dispatch_sms = dispatch_sms
        self._copy_stream = None
        self.record_routes = record_routes
        packed = dispatch_sms is not None
        if start == 0:
            self.model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.model.layers = nn.ModuleDict({str(i): Block(cfg, i, ep, dp, packed=packed) for i in range(start, stop)})
        if stop == cfg.num_hidden_layers:
            self.model.hc_head = HyperConnection(cfg, head=True, packed=packed)
            self.model.norm = Norm(cfg.hidden_size, cfg.rms_norm_eps, packed)
            self.lm_head = OutputHead(cfg.hidden_size, cfg.vocab_size, bias=False)
            self.lm_head.packed = packed

    def forward(
        self,
        ids: Tensor,
        lengths: tuple[int, ...],
        incoming: Tensor | None = None,
        recompute: bool = False,
        image_layout: tuple = (),
        image_features: Tensor | None = None,
        restore=None,
    ) -> Tensor:
        if ids.ndim != 2 or ids.size(0) != 1 or sum(lengths) != ids.numel() or any(n <= 0 for n in lengths):
            raise ValueError("Hy4 requires one packed row with complete, positive document lengths")
        ids = ids[0]
        pos = torch.cat([torch.arange(n, device=ids.device) for n in lengths])
        coordinates = indices = None
        if image_layout:
            coordinates, indices = image_positions(lengths, image_layout, ids.device)
        image_id = getattr(self.cfg, "image_token_id", None)
        if image_id is not None:
            # Check every PP stage, including batches where all image fields went missing.
            expected = torch.zeros_like(ids, dtype=torch.bool)
            if indices is not None:
                expected.index_fill_(0, indices, True)
            torch._assert_async(
                (expected == ids.eq(image_id)).all(), "HY4 image placeholders disagree with the packed image layout"
            )
        split = restore is not None and restore.bins is None
        history = None
        if split:
            from .sequence_cp import local_image_features, local_rows

            cp = restore.cp
            rows = local_rows(lengths, cp, ids.device)
            pos = pos[rows]
            if any(hasattr(layer, "engram_layer") for layer in self.model.layers.values()):
                history = torch.stack([ids[rows - i] for i in range(self.cfg.engram_max_ngram_size)])
            ids = ids[rows]
            if coordinates is not None:
                coordinates = coordinates[rows]
                if indices is not None and image_features is not None:
                    if len(image_features) != len(indices):
                        raise ValueError("Misaligned HY4 image features")
                    indices, image_features = local_image_features(lengths, image_layout, cp, image_features)
            lengths = tuple(n // cp.size() for n in lengths)
        if hasattr(self.model, "embed_tokens"):
            embedded = self.model.embed_tokens(ids)
            if indices is not None:
                if image_features is None or image_features.shape != (len(indices), embedded.shape[1]):
                    raise ValueError("Missing or misaligned HY4 image features")
                embedded = embedded.index_copy(0, indices, image_features.to(embedded))
            x = embedded[:, None].expand(-1, self.cfg.hc_mult, -1)
        else:
            if incoming is None or incoming.shape != (len(ids), 1, self.cfg.hidden_size * self.cfg.hc_mult):
                raise ValueError("Missing or malformed four-stream pipeline activation")
            x = incoming.view(len(ids), self.cfg.hc_mult, -1)
        packing = None
        if split:
            packing = SequencePacking(pos, cp, history)
        elif self.dispatch_sms is not None and x.is_cuda and restore is not None:
            cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32, device=x.device)
            packing = pos, cu, max(lengths)
        buffer = owner_tokens = None
        if packing is not None and self.training:
            # Decide on *all* CP lengths before switching collectives. In
            # particular, a single oversized rank must fall back with its peers.
            if x.is_cuda and self.dispatch_sms is not None:
                owner_tokens = restore.owner_tokens(self.ep)
            if owner_tokens is not None and restore.max_tokens <= PACKED_TOKEN_LIMIT:
                from megatron.core.transformer.moe.fused_a2a import get_elastic_buffer

                from relax.utils.env import Envs

                sms = self.dispatch_sms
                if sms and (
                    sms < 4 or sms % 2 or sms > torch.cuda.get_device_properties(x.device).multi_processor_count
                ):
                    raise ValueError("Invalid HY4 DeepEP SM count")
                buffer = get_elastic_buffer(self.ep, PACKED_TOKEN_LIMIT, 1536, 16)
                cache_dispatch = Envs.RELAX_HY4_CACHE_DISPATCH
        profile = self.record_routes if self.training else None
        routes = {}
        # Equal-length mirrored spans within one CP group are the only
        # shards for which input all-gather has a uniform row layout.
        gather_ep = (
            recompute
            and split
            and owner_tokens is not None
            and len(owner_tokens) == 8
            and cp.size() == 16
            and PACKED_TOKEN_LIMIT < len(ids) <= 65536
        )
        spill = restore is not None and x.requires_grad and recompute and self.training and len(ids) > 40960
        copies = None
        if x.is_cuda and (gather_ep or spill):
            # Reuse the CUDA allocator's stream-local blocks across microbatches.
            if self._copy_stream is None or self._copy_stream.device != x.device:
                self._copy_stream = torch.cuda.Stream(device=x.device)
            copies = self._copy_stream
        previous = None
        for key, layer in self.model.layers.items():
            # A selective checkpoint replays only attention. Give MoE and
            # Engram the same device routing plan for their single pass.
            checkpoint_layer = recompute and self.training
            replay = None
            if (checkpoint_layer and restore is not None and x.requires_grad) or (
                not checkpoint_layer and owner_tokens is not None
            ):
                replay = {"recompute": checkpoint_layer}
                if profile:
                    replay["record_routes"] = True
                if owner_tokens is not None and hasattr(layer, "engram_layer"):
                    replay["owner_tokens"] = owner_tokens
                if buffer is not None:
                    replay.update(
                        ep_buffer=buffer,
                        cache_dispatch=checkpoint_layer and not profile and cache_dispatch,
                        ep_sms=sms,
                    )
                if gather_ep:
                    replay.update(gather_ep=True, copies=copies)
            if checkpoint_layer:
                # All peers must replay the same collectives during backward.
                hooks = nullcontext()
                if spill and copies is not None:
                    previous = StagedTensor(x, copies, previous)
                    hooks = previous.hooks(x)
                with hooks:
                    x = checkpoint(
                        layer,
                        x,
                        ids,
                        pos,
                        lengths,
                        coordinates,
                        packing,
                        replay,
                        use_reentrant=replay is not None,
                        preserve_rng_state=replay is None,
                    )
                if previous is not None:
                    torch.cuda.current_stream(x.device).wait_event(previous.written)
            else:
                x = layer(x, ids, pos, lengths, coordinates, packing, replay)
            if profile and replay is not None and "ids" in replay:
                routes[key] = replay["ids"]
            if not checkpoint_layer and replay is not None:
                replay.clear()
        if profile:
            from .route_profile import write_counts

            if not routes or restore is None:
                raise ValueError("HY4 calibration requires packed CP and route replay")
            write_counts(profile, routes, restore.cp, self.cfg.n_routed_experts)
        if not hasattr(self, "lm_head"):
            return x.reshape(len(ids), 1, -1).clone()
        collapsed, _ = self.model.hc_head(x)
        hidden = self.model.norm(collapsed)
        if restore is not None and not split:
            from .doc_cp import zigzag

            hidden = zigzag(hidden, *restore)
        logits, _ = self.lm_head(hidden.unsqueeze(1))
        return logits.transpose(0, 1).contiguous()
