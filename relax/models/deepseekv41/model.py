# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Modified for Relax integration; see NOTICE.

"""V4.1 text execution with model-instance-owned cross-layer state."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any
from weakref import WeakMethod

import torch
from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    get_transformer_block_with_experimental_attention_variant_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.hyper_connection import BroadcastTensorFused, HyperConnectionModule
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlock, TransformerBlockSubmodules
from megatron.core.transformer.transformer_layer import HyperConnectionTransformerLayer

from .engram import DeepSeekV41Engram
from .runtime import (
    V41CarryPlan,
    V41IdsOnlyPlan,
    V41Runtime,
    v41_aggregate,
    v41_pack_carry,
    v41_unpack_carry,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig

    from .thd.images import HostImagePatches


def _uses_carry(config: TransformerConfig) -> bool:
    return config.pipeline_model_parallel_size > 1 or config.recompute_granularity == "full"


class V41HyperConnection(HyperConnectionModule):
    """Consume the previous sublayer's pre; produce the next sublayer's pre."""

    def __init__(self, config: TransformerConfig, layer_number: int, runtime: V41Runtime) -> None:
        super().__init__(config, layer_number)
        self.v41_runtime = runtime
        # Use the checkpoint's RMS epsilon for projection normalization,
        # and the mHC epsilon for the sigmoid floor and Sinkhorn iterations.
        self.norm_eps = config.layernorm_epsilon
        self.compute_h_eps = config.v41_hc_eps
        self.sinkhorn_eps = config.v41_hc_eps

    def forward(
        self,
        hidden_states: torch.Tensor,
        mhc_recompute_manager: Any = None,
        output_slot: Any = None,
        return_residual: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        if mhc_recompute_manager is not None or output_slot is not None:
            raise NotImplementedError("DeepSeek V4.1 does not support selective mHC recompute.")
        result = self._forward_normal(hidden_states)
        return result if return_residual else result[:3]

    def _forward_normal(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s, b, _ = hidden_states.shape
        mappings, aggregate, residual = BroadcastTensorFused.apply(hidden_states, self._fused_add_3_op)
        stage = self.v41_runtime.stage
        cache = stage.mhc_projections if stage is not None else None
        weight = self.mapping_proj.weight
        if (
            cache is not None
            and (not torch.is_grad_enabled() or id(self) in cache)
            and not self.config.mhc_norm_eps_inside_sqrt
            and mappings.is_cuda
            and mappings.get_device() == torch.cuda.current_device()
            and mappings.dtype == torch.bfloat16
            and weight.dtype == torch.float32
            and mappings.is_contiguous()
            and mappings.shape[-1] % 1024 == 0
            and 0 < mappings.numel() < 2**31
        ):
            from .ops.kernels.mhc import checkpoint_projection

            projection, norm = checkpoint_projection(mappings.flatten(0, 1), weight, self.norm_eps, cache, id(self))
            projection, norm = projection.view(s, b, -1), norm.view(s, b, 1)
        elif (
            self.config.recompute_granularity == "full"
            and self.config.recompute_num_layers == 1
            and torch.is_grad_enabled()
            and getattr(self.config, "v41_qkv_format", None) == "thd"
        ):
            # A full layer is replayed immediately before backward. Avoid
            # checkpointing this FP32 projection a second time inside it.
            projection, norm = self._proj_rms_op(mappings.flatten(0, 1), self.mapping_proj.weight, self.norm_eps)
            projection, norm = projection.view(s, b, -1), norm.view(s, b, 1)
        else:
            projection, norm = self._projection_and_get_norm(mappings)
        next_pre, post, residual_logits = self._compute_h(projection, norm)
        mixing = self._sinkhorn_op(
            residual_logits.view(s, b, self.n, self.n), self.sinkhorn_iterations, self.sinkhorn_eps
        )
        output = v41_aggregate(aggregate, self.v41_runtime.pre, self.n)
        self.v41_runtime.pre = next_pre
        return output, mixing, post, residual

    def fused_h_res_h_post_bda(
        self,
        h_res: torch.Tensor,
        original_residual: torch.Tensor,
        h_post: torch.Tensor,
        layer_output_with_bias: tuple[torch.Tensor, torch.Tensor | None],
        dropout_prob: float,
        training: bool,
        fused: bool,
        manager: Any = None,
    ) -> torch.Tensor:
        output, bias = layer_output_with_bias
        if bias is not None or dropout_prob != 0 or manager is not None:
            raise NotImplementedError("DeepSeek V4.1 mHC supports no bias, zero hidden dropout and no mHC manager.")
        s, b, width = original_residual.shape
        # The four-stream kernel keeps the FP32 mappings and V4.1's post-add rounding.
        if (
            self.n == 4
            and self.hidden_size == 5120
            and width == 4 * self.hidden_size
            and 0 < original_residual.numel() < 2**31
            and output.shape == (s, b, self.hidden_size)
            and h_res.shape == (s, b, 4, 4)
            and h_post.shape == (s, b, 4)
            and original_residual.is_cuda
            and original_residual.device == output.device == h_res.device == h_post.device
            and original_residual.get_device() == torch.cuda.current_device()
            and original_residual.dtype == output.dtype == torch.bfloat16
            and h_res.dtype == h_post.dtype == torch.float32
            and not torch.is_autocast_enabled()
            and torch.get_float32_matmul_precision() == "highest"
        ):
            from .ops.kernels.mhc import PostMix

            return PostMix.apply(
                h_res.contiguous(), original_residual.contiguous(), h_post.contiguous(), output.contiguous()
            )
        residual = original_residual.view(s, b, self.n, self.hidden_size).float()
        mixed = torch.einsum("sbij,sbid->sbjd", h_res.float(), residual)
        output = h_post.float().unsqueeze(-1) * output.float().unsqueeze(2) + mixed
        return output.view(s, b, self.n * self.hidden_size).to(original_residual.dtype)


class _ReplayCombine(torch.autograd.Function):
    """Use the original routed output but differentiate the current expert
    computation."""

    @staticmethod
    def forward(ctx: Any, output, saved, group, handle):
        ctx.group, ctx.handle = group, handle
        ctx.async_finish = ctx.allocate_on_comm_stream = True
        return saved

    @staticmethod
    def backward(ctx: Any, grad):
        from megatron.core.transformer.moe.fused_a2a import FusedCombine

        return FusedCombine.backward(ctx, grad)[0], None, None, None


class V41MoELayer(MoELayer):
    """Skip only the redundant DeepEP combine during single-layer THD
    recomputation."""

    def __init__(self, *args: Any, runtime: V41Runtime, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        from megatron.core.transformer.moe.token_dispatcher import _DeepepManager

        if type(self.token_dispatcher._comm_manager) is not _DeepepManager:
            raise ValueError("V4.1 combine replay requires the original DeepEP dispatcher.")
        self.v41_runtime = runtime

    def combine(self, output: torch.Tensor) -> torch.Tensor:
        stage = self.v41_runtime.stage
        # A checkpoint wrapper can keep eager activations without a no-grad pass.
        if stage is None or (torch.is_grad_enabled() and id(self) not in stage.combined):
            return super().combine(output)
        if not torch.is_grad_enabled():
            result = super().combine(output)
            stage.combined[id(self)] = result.detach().clone()
            return result

        # Match MoEFlexTokenDispatcher.token_combine and _DeepepManager.combine.
        # Dispatch is recomputed, so backward must consume its fresh handle.
        dispatcher = self.token_dispatcher
        if dispatcher.shared_experts is not None:
            dispatcher.shared_experts.wait_current_stream()
        manager = dispatcher._comm_manager
        result = _ReplayCombine.apply(output, stage.combined.pop(id(self)), manager.group, manager.handle)
        manager.handle = manager.dispatched_indices = manager.dispatched_probs = None
        return result


def _finish_ultraep(finish_ref: WeakMethod, slot: int, output: torch.Tensor) -> torch.Tensor:
    """Avoid a second replica sync between single-layer replay and its
    backward."""
    from megatron.core.transformer.moe import ultra_ep

    original = finish_ref()
    if original is None:
        raise RuntimeError("UltraEP layer was released before finishing its forward pass.")
    placement = getattr(ultra_ep, "_checkpoint_placement", None)
    replay = placement.get() if placement is not None else None
    # A reentrant checkpoint immediately backpropagates the replayed layer.
    # Its dispatch already waited for these replicas. Any other MoE in this
    # checkpoint could overwrite them, so keep the original restore there.
    slots = getattr(replay, "slots", ())
    if (
        getattr(replay, "replay", False)
        and len(slots) == 1
        and original.__func__ is ultra_ep.ExpertBalance.finish
        and slots[0][0] is original.__self__
        and slots[0][1] == slot
    ):
        return output
    return original(slot, output)


class V41TransformerLayer(HyperConnectionTransformerLayer):
    def __init__(
        self,
        config: TransformerConfig,
        submodules: Any,
        runtime: V41Runtime,
        layer_number: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(config, submodules, layer_number=layer_number, **kwargs)
        self.v41_runtime = runtime
        balance = getattr(getattr(self, "mlp", None), "ultra_ep", None)
        if (
            hasattr(getattr(balance, "finish", None), "__func__")
            and config.recompute_granularity == "full"
            and config.recompute_method == "uniform"
            and config.recompute_num_layers == 1
            and getattr(config, "v41_qkv_format", None) == "thd"
        ):
            # Scope the optimization to this layer, independently of combine replay.
            balance.finish = partial(_finish_ultraep, WeakMethod(balance.finish))
        layer_id = self.layer_number - 1
        self.v41_engram = None
        if layer_id in config.v41_engram_layer_ids:
            self.v41_engram = DeepSeekV41Engram(
                config, layer_id, self.pg_collection.tp, getattr(self.pg_collection, "cp", None)
            )
        self.v41_is_last = self.layer_number == config.num_layers
        stage_layers = config.num_layers // config.pipeline_model_parallel_size
        self.v41_stage_first = layer_id % stage_layers == 0
        self.v41_stage_last = self.layer_number % stage_layers == 0
        self.v41_carry = _uses_carry(config)
        self.v41_input_plan = V41CarryPlan(config, layer_id - 1) if self.v41_carry else None
        self.v41_output_plan = V41CarryPlan(config, layer_id) if self.v41_carry and not self.v41_is_last else None

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, Any]:
        packed_seq_params = kwargs.get("packed_seq_params")
        if packed_seq_params is None:
            if getattr(self.config, "v41_qkv_format", "bshd") == "thd":
                raise ValueError("DeepSeek V4.1 THD layers require packed sequence metadata.")
            self.v41_runtime.thd_layout = None
        else:
            from .thd.runtime import bind_layout

            if hidden_states.shape[1] != 1:
                raise ValueError("DeepSeek V4.1 THD layers require a singleton batch dimension.")
            local_length = hidden_states.shape[0]
            if self.config.sequence_parallel:
                local_length *= self.config.tensor_model_parallel_size
            # Core's recompute closure retains this forward's PackedSeqParams.
            # Bind before unpacking: another microbatch may have reset runtime.
            self.v41_runtime.thd_layout = bind_layout(
                packed_seq_params, getattr(self.pg_collection, "cp", None), local_length
            )
        stage = getattr(packed_seq_params, "v41_stage", None)
        if stage is not None and not self.v41_stage_first:
            # The decoder has no cross-attention. Core checkpoints its second
            # tensor argument alongside hidden_states, preserving KV gradients.
            hidden_states = stage.restore(
                self.layer_number - 1, hidden_states, kwargs.pop("context"), self.v41_runtime
            )
        elif self.v41_input_plan is not None:
            hidden_states = v41_unpack_carry(hidden_states, self.v41_runtime, self.v41_input_plan)
        if self.v41_engram is not None:
            if self.v41_runtime.thd_layout is None:
                hidden_states = self.v41_engram(hidden_states, self.v41_runtime.input_ids)
            else:
                hidden_states = self.v41_engram(
                    hidden_states, self.v41_runtime.input_ids, thd_layout=self.v41_runtime.thd_layout
                )
        if getattr(packed_seq_params, "v41_has_images", False):
            # Core slices batch-first token metadata alongside the router activations.
            kwargs["input_ids"] = self.v41_runtime.input_ids
        # Each checkpoint closure owns its StageCarry, even with multiple microbatches in flight.
        self.v41_runtime.stage = stage
        try:
            output, context = super().forward(hidden_states, *args, **kwargs)
        finally:
            self.v41_runtime.stage = None
        if self.v41_is_last:
            output = v41_aggregate(output, self.v41_runtime.pre, self.config.num_residual_streams)
        elif stage is not None and not self.v41_stage_last:
            return stage.save(self.layer_number, output, self.v41_runtime, self.v41_output_plan)
        elif self.v41_output_plan is not None:
            output = v41_pack_carry(output, self.v41_runtime, self.v41_output_plan)
        return output, context


class V41TransformerBlock(TransformerBlock):
    """Use Core's layer schedule/offloading, but not V4's learned output
    contraction."""

    def __init__(self, config: TransformerConfig, spec: TransformerBlockSubmodules, **kwargs: Any) -> None:
        if not spec.layer_specs:
            raise ValueError("DeepSeek V4.1 currently requires nonempty, evenly partitioned pipeline stages.")
        runtime = spec.layer_specs[0].params.get("runtime")
        if not isinstance(runtime, V41Runtime) or any(
            layer.params.get("runtime") is not runtime for layer in spec.layer_specs
        ):
            raise ValueError("DeepSeek V4.1 layer specs must share their model instance's runtime.")
        self.v41_runtime = runtime
        self.v41_initial_plan = V41IdsOnlyPlan(config) if _uses_carry(config) else None
        super().__init__(config=config, spec=spec, **kwargs)
        # The extra checkpoint tensor can carry one live KV. Activation
        # sharding requires a viewless input, so keep its original packing.
        self.v41_local_carry = not getattr(config, "distribute_saved_activations", False) and all(
            layer.v41_output_plan is None or len(layer.v41_output_plan.latent_keys) <= 1 for layer in self.layers
        )

    def _build_hyper_connection_output_head(self) -> None:
        # The last layer already contracts using the preceding sublayer's pre.
        # V4.1 has no hc_head_fn/base/scale weights to allocate or load.
        return None

    def _contract_hyper_connection_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] != self.config.hidden_size:
            raise ValueError("DeepSeek V4.1 final layer must contract mHC streams before final normalization.")
        return hidden_states

    def preprocess_for_layer_schedule(self, hidden_states: Any) -> torch.Tensor:
        hidden_states = super().preprocess_for_layer_schedule(hidden_states)
        if self.pre_process and self.v41_initial_plan is not None:
            hidden_states = v41_pack_carry(hidden_states, self.v41_runtime, self.v41_initial_plan)
        return hidden_states


def get_v41_spec(
    config: TransformerConfig, runtime: V41Runtime, vp_stage: int | None = None, pp_rank: int | None = None
) -> TransformerBlockSubmodules:
    from .attention import DeepSeekV41Attention

    if config.experimental_attention_variant is not None:
        raise ValueError("DeepSeek V4.1 needs its own spec, not a native experimental attention variant.")
    block_spec = get_transformer_block_with_experimental_attention_variant_spec(
        config, vp_stage=vp_stage, pp_rank=pp_rank
    )
    for layer_spec in block_spec.layer_specs:
        if getattr(config, "relax_is_multimodal", False):
            from .router import V41VisionRouter

            mlp = layer_spec.submodules.mlp
            submodules = replace(mlp.keywords["submodules"], router=V41VisionRouter)
            layer_spec.submodules.mlp = partial(mlp, submodules=submodules)
        if getattr(config, "v41_reuse_deepep_combine", False):
            mlp = layer_spec.submodules.mlp
            if not isinstance(mlp, partial) or mlp.func is not MoELayer:
                raise ValueError("V4.1 combine replay requires a Megatron MoE layer.")
            layer_spec.submodules.mlp = partial(V41MoELayer, *mlp.args, runtime=runtime, **mlp.keywords)
        layer_spec.module = V41TransformerLayer
        layer_spec.params = {**layer_spec.params, "runtime": runtime}
        layer_spec.submodules.self_attention = ModuleSpec(
            module=DeepSeekV41Attention,
            params={"runtime": runtime},
            metainfo={"fuse_input_layernorm": False},
        )
        layer_spec.submodules.self_attention_hyper_connection = ModuleSpec(
            module=V41HyperConnection, params={"runtime": runtime}
        )
        layer_spec.submodules.mlp_hyper_connection = ModuleSpec(module=V41HyperConnection, params={"runtime": runtime})
    return block_spec


def _freeze_routers(model: GPTModel) -> None:
    """Freeze routing weights while preserving gradients through routing
    inputs."""
    for layer in model.decoder.layers:
        router = getattr(layer.mlp, "router", None)
        if router is not None:
            for name in ("weight", "expert_bias"):
                value = getattr(router, name, None)
                if isinstance(value, torch.Tensor):
                    value.requires_grad_(False)


class DeepSeekV41GPTModel(GPTModel):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        vocab_size: int,
        max_sequence_length: int,
        pre_process: bool = True,
        post_process: bool = True,
        pg_collection: ProcessGroupCollection | None = None,
        vp_stage: int | None = None,
        **kwargs: Any,
    ) -> None:
        if not callable(getattr(GPTModel, "_get_transformer_block_class", None)) or not callable(
            getattr(TransformerBlock, "_contract_hyper_connection_output", None)
        ):
            raise RuntimeError(
                "DeepSeek V4.1 requires the updated Relax Megatron Core patch; rebuild the training image."
            )
        if "transformer_layer_spec" in kwargs:
            raise ValueError(
                "DeepSeek V4.1 constructs its own execution spec; external transformer_layer_spec is invalid."
            )
        if pg_collection is None:
            raise ValueError("DeepSeek V4.1 requires an explicit model process-group collection.")
        runtime = V41Runtime()
        self.v41_runtime = runtime
        self.v41_cp_group = getattr(pg_collection, "cp", None)
        pp_group = getattr(pg_collection, "pp", None)
        pp_rank = pp_group.rank() if pp_group is not None else 0
        block_spec = get_v41_spec(config, runtime, vp_stage=vp_stage, pp_rank=pp_rank)
        super().__init__(
            config=config,
            transformer_layer_spec=block_spec,
            vocab_size=vocab_size,
            max_sequence_length=max_sequence_length,
            pre_process=pre_process,
            post_process=post_process,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
            **kwargs,
        )
        self.v41_frozen_vision = None
        if pre_process and getattr(config, "relax_is_multimodal", False):
            from .vision import FrozenVisionInput

            self.v41_frozen_vision = FrozenVisionInput(
                config.v41_hf_checkpoint, config.v41_hf_config["vision_config"], config.hidden_size
            )
        if getattr(config, "v41_freeze_router", False):
            _freeze_routers(self)

    def _get_transformer_block_class(self) -> type[TransformerBlock]:
        return V41TransformerBlock

    def _vision_group(self) -> torch.distributed.ProcessGroup | None:
        vision_group = None
        if getattr(self.config, "vision_dp_when_tp", False):
            tp_size = self.pg_collection.tp.size()
            if tp_size > 1 and not self.config.sequence_parallel:
                raise ValueError("DeepSeek V4.1 vision DP with TP > 1 requires --sequence-parallel.")
            # TP1 already has one disjoint embedding shard per CP rank.
            vision_group = self.v41_cp_group if tp_size == 1 else getattr(self.pg_collection, "tp_cp", None)
            group_size = (self.v41_cp_group.size() if self.v41_cp_group is not None else 1) * tp_size
            if group_size > 1 and (vision_group is None or vision_group.size() != group_size):
                raise ValueError("DeepSeek V4.1 vision DP requires the full TP x CP group.")
        return vision_group

    def prepare_vision_batches(self, data: Any, count: int) -> dict[int, Any]:
        if self.v41_frozen_vision is None or not any(data.rollout_data.get("multimodal_train_inputs") or ()):
            return {}
        group = self._vision_group()
        if group is None or group.size() <= 1:
            return {}
        from .vision import plan_vision_batches

        return plan_vision_batches(
            data, count, group, self.config.pipeline_model_parallel_size, self.v41_frozen_vision.config.patch_size
        )

    def _release_transient_state(self, *, for_offload: bool = True) -> None:
        """Drop microbatch activation references, retaining frozen host-backed
        Engram tables."""
        self.v41_runtime.reset()
        if for_offload:
            from .ops.position import precompute_freqs_cis

            # The shared cache owns immutable CUDA frequency tables too; they
            # are cheaply rebuilt after wake and must not pin selective-offload memory.
            precompute_freqs_cis.cache_clear()
            if getattr(self, "v41_frozen_vision", None) is not None:
                self.v41_frozen_vision.release()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        decoder_input: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        inference_context: Any = None,
        packed_seq_params: Any = None,
        extra_block_kwargs: dict[str, Any] | None = None,
        runtime_gather_output: bool | None = None,
        *,
        inference_params: Any = None,
        loss_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        output_processor: Any = None,
        output_processor_context: Any = None,
        pixel_values: torch.Tensor | HostImagePatches | None = None,
        image_grid_hws: Sequence[tuple[int, int]] = (),
        image_spans: Sequence[tuple[int, int]] = (),
        vision_batch: Any = None,
    ) -> torch.Tensor:
        qkv_format = getattr(getattr(self, "config", None), "v41_qkv_format", "bshd")
        if (packed_seq_params is not None) != (qkv_format == "thd"):
            raise ValueError("DeepSeek V4.1 THD requires packed sequence metadata; BSHD must not supply it.")
        if inference_context is not None or inference_params is not None:
            raise NotImplementedError(
                "DeepSeek V4.1 Megatron execution currently supports training, not KV-cache inference."
            )
        if attention_mask is not None:
            raise NotImplementedError(
                "DeepSeek V4.1 uses built-in causal attention; explicit attention masks are unsupported."
            )
        if image_spans or image_grid_hws or pixel_values is not None:
            if not getattr(self.config, "relax_is_multimodal", False) or packed_seq_params is None:
                raise ValueError("DeepSeek V4.1 image input requires a vision checkpoint and packed THD execution.")
            if not image_spans or len(image_grid_hws) != len(image_spans):
                raise ValueError("DeepSeek V4.1 image grids and spans must match.")
        self.v41_runtime.reset()
        self.v41_runtime.input_ids = input_ids
        try:
            if packed_seq_params is not None:
                from .thd.runtime import bind_layout

                # Keep layout/device caches alive with this forward's Core
                # checkpoint closure, without attaching them to a reused batch.
                packed_seq_params = copy(packed_seq_params)
                layout = bind_layout(
                    packed_seq_params,
                    self.v41_cp_group,
                    input_ids.shape[-1] if input_ids is not None else None,
                )
                packed_seq_params.v41_thd_layout = layout
                if self.training and self.config.recompute_granularity == "full" and self.decoder.v41_local_carry:
                    from .thd.runtime import StageCarry

                    packed_seq_params.v41_stage = StageCarry(self.config.num_residual_streams)
                self.v41_runtime.thd_layout = layout
                packed_seq_params.v41_has_images = bool(image_spans)
                if image_spans and self.pre_process:
                    from megatron.core import tensor_parallel

                    if pixel_values is None or decoder_input is not None:
                        raise ValueError("The first DeepSeek V4.1 stage needs pixels and token IDs for image spans.")
                    decoder_input = self.embedding(input_ids=input_ids, position_ids=position_ids)
                    global_start = layout.global_start
                    if self.config.sequence_parallel:
                        if not self.embedding.scatter_to_sequence_parallel:
                            decoder_input = tensor_parallel.scatter_to_sequence_parallel_region(
                                decoder_input, group=self.pg_collection.tp
                            )
                        global_start += self.pg_collection.tp.rank() * decoder_input.shape[0]
                        if padding_mask is not None:
                            padding_mask = padding_mask.narrow(
                                1, self.pg_collection.tp.rank() * decoder_input.shape[0], decoder_input.shape[0]
                            ).contiguous()
                    decoder_input = self.v41_frozen_vision.merge(
                        decoder_input,
                        pixel_values,
                        image_grid_hws,
                        image_spans,
                        global_start,
                        group=self._vision_group(),
                        plan=vision_batch,
                    )
            return super().forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                decoder_input=decoder_input,
                labels=labels,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
                extra_block_kwargs=extra_block_kwargs,
                runtime_gather_output=runtime_gather_output,
                inference_params=inference_params,
                loss_mask=loss_mask,
                padding_mask=padding_mask,
                output_processor=output_processor,
                output_processor_context=output_processor_context,
            )
        finally:
            # Full recompute restores state from each layer's carry during
            # backward. Sleep also clears anything left by that recomputation.
            self._release_transient_state(for_offload=False)
