# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GLM-5.4 BF16 rollout on SGLang's TP path."""

import inspect
from typing import Any

import torch
from fast_hadamard_transform import hadamard_transform
from sglang.srt.environ import envs
from sglang.srt.layers.attention import vision_utils
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_req_to_token_pool, get_token_to_kv_pool
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration, Glm5NextVisionModel
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
from sglang.srt.runtime_context import get_mm, get_parallel
from sglang.srt.utils.common import LazyValue
from torch import Tensor, nn

from relax.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig
from relax.models.glm_loop.loop import mrope_axes, routing_columns, run_loop
from relax.models.glm_loop.sglang.attention import attend, decode_slots, rotate, select_prefix, select_slots
from relax.models.glm_loop.sglang.cache import register_loop_pool
from relax.models.glm_loop.sglang.decode import rope_and_cache, sparse_decode


try:
    from sglang.srt.layers.utils.common import add_prefix
except ImportError:  # SGLang 0.5.21
    from sglang.srt.utils.common import add_prefix


class Indexer(nn.Module):
    def __init__(self, config: GlmLoopTextConfig) -> None:
        super().__init__()
        self.heads = config.index_n_heads
        self.dim = config.index_head_dim
        self.wq_b = nn.Linear(config.q_lora_rank, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=1e-6, dtype=torch.float32)
        self.weights_proj = nn.Linear(config.hidden_size, self.heads, bias=False, dtype=torch.float32)

    def forward(self, x: Tensor, q: Tensor, rope: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        def project(t: Tensor) -> Tensor:
            rot, tail = t.split((rope[0].size(-1) * 2, self.dim - rope[0].size(-1) * 2), dim=-1)
            return hadamard_transform(torch.cat((rotate(rot, *rope), tail), dim=-1), scale=self.dim**-0.5)

        query = project(self.wq_b(q).view(-1, self.heads, self.dim))
        key = project(self.k_norm(self.wk(x).float()).to(x.dtype)[:, None, :])
        return query, key.squeeze(1), self.weights_proj(x.float())


class LoopAttention(nn.Module):
    def __init__(self, c: GlmLoopTextConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.config = c
        self.qk_nope_head_dim = c.qk_nope_head_dim
        self.v_head_dim = c.v_head_dim
        self.q_a_proj = nn.Linear(c.hidden_size, c.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(c.q_lora_rank, eps=c.rms_norm_eps)
        # Each attention group sees the same requests. Keep head projections and
        # their reduction local to that group while experts span the full engine.
        if "parallel_group" in inspect.signature(ColumnParallelLinear.__init__).parameters:
            tp = {"parallel_group": "attn_tp"}
        else:  # SGLang 0.5.21
            parallel = get_parallel()
            tp = {"tp_rank": parallel.attn_tp_rank, "tp_size": parallel.attn_tp_size}
        self.q_b_proj = ColumnParallelLinear(c.q_lora_rank, c.num_attention_heads * c.qk_head_dim, bias=False, **tp)
        self.kv_a_proj_with_mqa = nn.Linear(c.hidden_size, c.kv_lora_rank + c.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = RMSNorm(c.kv_lora_rank, eps=c.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            c.kv_lora_rank, c.num_attention_heads * (c.qk_nope_head_dim + c.v_head_dim), bias=False, **tp
        )
        # Refreshed by Glm5Next's post_load_weights, including after a bucketed RL update.
        self.w_kc = self.w_vc = None
        self.o_proj = RowParallelLinear(
            c.num_attention_heads * c.v_head_dim, c.hidden_size, bias=False, use_dp_attention_reduce=True, **tp
        )
        self.indexer = Indexer(c) if c.indexer_types[layer_id] == "full" else None

    def forward(
        self,
        x: Tensor,
        batch: ForwardBatch,
        rope: tuple[Tensor, Tensor],
        requests: list[tuple[slice, Tensor, Tensor]],
        decode: tuple[Tensor, Tensor] | None,
        selected: list[Tensor] | Tensor,
        recurrent: bool,
    ) -> tuple[Tensor, list[Tensor] | Tensor]:
        c = self.config
        low = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(low)[0].view(x.size(0), -1, c.qk_head_dim)
        main, rot = q.split((c.qk_nope_head_dim, c.qk_rope_head_dim), dim=-1)
        query = torch.bmm(main.transpose(0, 1), self.w_kc)
        latent, k_rot = self.kv_a_proj_with_mqa(x).split((c.kv_lora_rank, c.qk_rope_head_dim), dim=-1)
        first, second = get_token_to_kv_pool().get_kv_buffer(self.layer_id)
        first, second = first.flatten(1), second.flatten(1)
        slots = batch.out_cache_loc
        query = rope_and_cache(
            query, rot, self.kv_a_layernorm(latent), k_rot, *rope, second if recurrent else first, slots
        )
        width = query.size(-1)
        if not recurrent and self.indexer is not None:
            iq, ik, weights = self.indexer(x, low, rope)
            first[slots, width:] = ik
            if decode is not None:
                selected = select_slots(iq, first[:, width:], weights, decode[0], c.index_topk, batch.seq_lens)
            else:
                selected = [
                    select_prefix(iq[rows], first[ids, width:], weights[rows], causal, c.index_topk)
                    for rows, ids, causal in requests
                ]

        scale = c.qk_head_dim**-0.5
        if decode is not None:
            latent = sparse_decode(query, first, selected, second, decode[1] if recurrent else None, scale)
        else:
            outputs = []
            for (rows, ids, _), mask in zip(requests, selected, strict=True):
                q = query[:, rows]
                recent = second[ids[1 - c.loop_swa_window - q.size(1) :]] if recurrent else None
                outputs.append(attend(q, first[ids, :width], mask, recent, c.loop_swa_window, c.kv_lora_rank, scale))
            latent = torch.cat(outputs, dim=1)
        output = torch.bmm(latent, self.w_vc).transpose(0, 1).flatten(1)
        return self.o_proj(output)[0], selected


class LoopLayer(nn.Module):
    def __init__(
        self, c: GlmLoopTextConfig, layer_id: int, prefix: str, stream: torch.cuda.Stream | None = None
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.self_attn = LoopAttention(c, layer_id)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        if c.mlp_layer_types[layer_id] == "sparse":
            self.mlp = DeepseekV2MoE(c, layer_id, prefix=prefix, alt_stream=stream)
        else:
            self.mlp = DeepseekV2MLP(c.hidden_size, c.intermediate_size, c.hidden_act, prefix=prefix)


class LoopModel(nn.Module):
    def __init__(self, c: GlmLoopTextConfig, gates: tuple[nn.Linear, nn.Linear], prefix: str) -> None:
        super().__init__()
        self.gates = gates
        self.window = c.loop_swa_window
        self.start_layer, self.end_layer = 0, c.num_hidden_layers
        self.start = c.loop_prelude_layers
        self.end = self.start + c.loop_layers
        self.embed_tokens = VocabParallelEmbedding(c.vocab_size, c.hidden_size)
        # SGLang overlaps the shared expert with routed experts during decode graph capture.
        stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self.layers = nn.ModuleList(LoopLayer(c, i, f"{prefix}.layers.{i}.mlp", stream) for i in range(self.end_layer))
        self.route_columns = [
            routing_columns(i, self.start, c.loop_layers, self.end_layer) for i in range(self.end_layer)
        ]
        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        axes = mrope_axes(c.rope_parameters["mrope_section"])
        self.register_buffer("axes", torch.tensor(axes), persistent=False)
        dims = torch.arange(len(axes), dtype=torch.float32)
        self.register_buffer(
            "inv_freq", 1.0 / (c.rope_parameters["rope_theta"] ** (dims / len(axes))), persistent=False
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        hidden = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        freqs = positions.T.index_select(1, self.axes).float()[:, None, :] * self.inv_freq
        rope = freqs.cos(), freqs.sin()
        lengths = forward_batch.seq_lens_cpu
        # Capture uses dummy lengths. Replay masks the full slot table using live GPU lengths.
        is_decode = forward_batch.forward_mode.is_decode()
        width = None if is_decode and get_is_capture_mode() else int(lengths.max())
        slots = get_req_to_token_pool().req_to_token[forward_batch.req_pool_indices, :width]
        requests = []
        decode = None
        # A complete prompt-cache hit also extends each request by just one token.
        counts = forward_batch.extend_seq_lens_cpu
        if is_decode or (counts and all(n == 1 for n in counts)):
            decode = decode_slots(slots, forward_batch.seq_lens, self.window)
        else:
            counts = counts or [1] * len(lengths)
            offset = 0
            for row, count, length in zip(slots, counts, lengths, strict=True):
                n = int(length)
                causal = torch.ones((count, n), device=hidden.device, dtype=torch.bool).tril_(n - count)
                requests.append((slice(offset, offset + count), row[:n], causal))
                offset += count

        selected: list[Tensor] | Tensor = []

        def block(
            i: int, x: Tensor, prefix: list[Tensor] | Tensor | None = None
        ) -> Tensor | tuple[Tensor, list[Tensor] | Tensor]:
            nonlocal selected
            layer = self.layers[i]
            attn, selected = layer.self_attn(
                layer.input_layernorm(x),
                forward_batch,
                rope,
                requests,
                decode,
                selected if prefix is None else prefix,
                prefix is not None,
            )
            x = x + attn
            if self.start <= i < self.end and isinstance(layer.mlp, DeepseekV2MoE):
                # Only the capture column changes. Expert placement and KV use the physical layer.
                layer.mlp.topk.layer_id = self.route_columns[i][int(prefix is not None)]
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            if self.start <= i < self.end and prefix is None:
                return x, selected
            return x

        for i in range(self.start):
            hidden = block(i, hidden)
        hidden = run_loop(hidden, self.gates, range(self.start, self.end), block)
        for i in range(self.end, self.end_layer):
            hidden = block(i, hidden)
        return self.norm(hidden)


class GlmLoopForConditionalGeneration(Glm5NextForConditionalGeneration):
    """Reuse GLM vision, embedding replacement, logits, and incremental HF weight loading."""

    def __init__(self, config: GlmLoopConfig, quant_config: Any = None, prefix: str = "") -> None:
        nn.Module.__init__(self)
        self.pp_group = get_parallel().pp_group
        self.tp_size = get_parallel().tp_size
        self.mm_config = config
        self.config = c = config.text_config
        self.quant_config = quant_config
        if quant_config is not None or self.pp_group.world_size != 1 or c.loop_cycles != 2:
            raise ValueError("GLM-5.4 rollouts require unquantized weights, PP=1 and two cycles")
        register_loop_pool()
        self.encoder_only = self.language_only = self.capture_aux_hidden_states = False
        self.is_mrope_enabled = True
        self.fuse_qkv_a_proj = False
        if hasattr(self, "determine_num_fused_shared_experts"):  # SGLang 0.5.21
            self.determine_num_fused_shared_experts()
        else:
            from sglang.srt.layers.moe.utils import get_num_fused_shared_experts

            self.num_fused_shared_experts = get_num_fused_shared_experts()
        get_attn_tp_context().init_context(c.q_lora_rank, False, False)
        self.loop_region_gate_1_0 = nn.Linear(c.hidden_size, 1)
        self.loop_region_gate_1_1 = nn.Linear(c.hidden_size, 1)
        self.model = LoopModel(c, (self.loop_region_gate_1_0, self.loop_region_gate_1_1), add_prefix("model", prefix))
        self._routed_experts_weights_of_layer = LazyValue(
            lambda: {
                i: l.mlp.get_moe_weights() for i, l in enumerate(self.model.layers) if isinstance(l.mlp, DeepseekV2MoE)
            }
        )
        self.lm_head = ParallelLMHead(c.vocab_size, c.hidden_size)
        self.logits_processor = LogitsProcessor(c)
        self.use_data_parallel = get_mm().mm_enable_dp_encoder
        vision_utils.update_vit_attn_dummy_heads_config(config)
        if self.use_data_parallel:
            # Each DP encoder keeps every vision head, independent of the language model's TP size.
            config.vision_config.num_dummy_heads = 0
        config.vision_config.swiglu_limit = float("inf")
        self.visual = Glm5NextVisionModel(
            config.vision_config, prefix=add_prefix("visual", prefix), use_data_parallel=self.use_data_parallel
        )
        # SGLang's GLM vision stack uses a fixed 1e-6 for these three norms.
        eps = config.vision_config.rms_norm_eps
        for block in self.visual.blocks:
            block.attn.q_norm.variance_epsilon = block.attn.k_norm.variance_epsilon = eps
        self.visual.merger.post_projection_norm.variance_epsilon = eps


class GlmLoopProcessor(Glm4vImageProcessor):
    models = [GlmLoopForConditionalGeneration]

    async def process_and_combine_mm_data_async(
        self, base_output: Any, mm_tokens: Any, **kwargs: Any
    ) -> tuple[list[Any], Tensor, Any]:
        items, ids, features = await super().process_and_combine_mm_data_async(base_output, mm_tokens, **kwargs)
        # SGLang can expand the original image prompt IDs while keeping the HF retokenization mask.
        mask = getattr(features, "attention_mask", None)
        if (
            envs.SGLANG_MM_AVOID_RETOKENIZE.get()
            and isinstance(base_output.input_ids, list)
            and base_output.images
            and not base_output.videos
            and not base_output.audios
            and mask is not None
            and mask.ndim == 2
            and mask.size(0) == 1
            and mask.size(1) != ids.numel()
        ):
            if not bool((mask == 1).all()):
                raise ValueError("GLM image prompt has a misaligned padded attention mask")
            features["attention_mask"] = mask.new_ones((1, ids.numel()))
        return items, ids, features


EntryClass = GlmLoopForConditionalGeneration
