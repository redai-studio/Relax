# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Megatron provider for packed, multimodal Hy4 SFT."""

import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import ReplicatedMapping
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.core import parallel_state as ps
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.enums import ModelType
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
from torch import Tensor

from .assets import check_base
from .model import LatentMoE, Stage
from .vision import VisionTower
from .weights import Weights, gather_hf_weight, stacked_expert_shards


class Hy4Model(MegatronModule):
    model_type = ModelType.encoder_or_decoder
    share_embeddings_and_output_weights = False

    def __init__(self, config: "Hy4Provider", start: int, stop: int) -> None:
        super().__init__(config)
        self.pre_process = start == 0
        self.post_process = stop == config.num_layers
        self.input_tensor = None
        self.ep = ps.get_expert_model_parallel_group()
        self.dp = ps.get_data_parallel_group(with_context_parallel=True)
        self.cp = ps.get_context_parallel_group()
        self.edp = ps.get_expert_data_parallel_group()
        # No global FP32 initialization or full expert copies during construction.
        with torch.device("meta"):
            # Frozen rows can be replicated across expert groups. The trainable
            # Engram projections still use the full data-parallel group.
            owners = self.ep if config.dispatch_sms is not None else self.dp
            stage = Stage(
                config.hy4_text,
                start,
                stop,
                self.ep,
                owners,
                dispatch_sms=config.dispatch_sms,
                record_routes=config.record_routes,
            )
        device = torch.device("cuda", torch.cuda.current_device())
        for path, module in stage.named_modules():
            for name, param in list(module.named_parameters(recurse=False)):
                fp32 = (
                    name.startswith("hc_")
                    or name in ("learnable_sink_param", "intra_group_ape")
                    or path.endswith((".key_gate_projection", ".key_value_projection", ".compressed_indexer.key_norm"))
                )
                dtype = torch.float32 if fp32 else config.params_dtype
                value = torch.nn.Parameter(torch.empty_like(param, device=device, dtype=dtype), param.requires_grad)
                if dtype == torch.float32:
                    mark_keep_in_fp32(value)
                value.allreduce = getattr(param, "allreduce", True)
                if shards := stacked_expert_shards(f"{path}.{name}", self.ep.size()):
                    value.stacked_expert_shards = shards
                setattr(module, name, value)
            for name, buf in list(module.named_buffers(recurse=False)):
                if name == "e_score_correction_bias":
                    setattr(module, name, mark_keep_in_fp32(torch.zeros_like(buf, device=device)))
        if config.recompute_granularity == "selective":
            if set(config.recompute_modules or ["core_attn"]) != {"core_attn"}:
                raise ValueError("HY4 selective recomputation supports core_attn only")
            for layer in stage.model.layers.values():
                layer.recompute_attention = True
        if config.moe_shared_expert_overlap:
            stream = torch.cuda.Stream(device=device)
            for layer in stage.model.layers.values():
                if isinstance(layer.mlp, LatentMoE):
                    layer.mlp.shared_stream = stream
        self.stage = stage
        weights = Weights(Path(config.hy4_path))
        weights.bind_tables(stage)
        # Immutable vision assets are restored from the verified base, outside optimizer/DCP.
        self.frozen_vision = ()
        if self.pre_process and config.relax_is_multimodal:
            with torch.device("meta"):
                tower = VisionTower(config.hy4_vision)
            tower.to_empty(device=device).to(dtype=config.params_dtype).eval()
            weights.load_vision(tower)
            self.frozen_vision = (tower,)

    @property
    def output_layer(self):
        return getattr(self.stage, "lm_head", None)

    def set_input_tensor(self, input_tensor: list[Tensor] | Tensor) -> None:
        self.input_tensor = input_tensor[0] if isinstance(input_tensor, list) else input_tensor

    def forward(self, input_ids: Tensor, packed_seq_params: Any = None, **kwargs: Any) -> Tensor:
        from .doc_cp import local_inputs

        layout = kwargs.get("image_layout", ())
        pixels = kwargs.get("pixel_values")
        restore = None
        if self.cp is not None and self.cp.size() > 1:
            input_ids, lengths, layout, pixels, restore = local_inputs(
                input_ids, packed_seq_params, layout, pixels, self.cp, self.pre_process
            )
        elif packed_seq_params is None:
            lengths = (input_ids.numel(),)
        else:
            cu = packed_seq_params.cu_seqlens_q_padded_cpu
            lengths = tuple(b - a for a, b in zip(cu, cu[1:], strict=False))
        features = None
        if self.pre_process and layout:
            if not self.frozen_vision or pixels is None:
                raise ValueError("HY4 vision tower and pixels are required for image prompts")
            # Whole documents (and their pixels) are already local to one CP rank.
            split = restore is not None and restore.bins is None
            group = self.cp if split and self.config.vision_dp_when_tp else None
            features = self.frozen_vision[0](pixels, layout, group)
        return self.stage(
            input_ids,
            lengths,
            self.input_tensor,
            self.config.recompute_granularity == "full",
            layout,
            features,
            restore,
        )

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None) -> dict:
        result = {}
        for key, tensor in self.state_dict(keep_vars=True).items():
            expert = stacked_expert_shards(key, self.ep.size()) is not None
            offsets = ((0, self.ep.rank(), self.ep.size()),) if expert else ()
            replica = self.edp.rank() if expert else self.dp.rank()
            result[prefix + key] = ShardedTensor.from_rank_offsets(
                prefix + key, tensor, *offsets, replica_id=(0, 0, replica)
            )
        return result


@dataclass
class Hy4Provider(GPTModelProvider):
    hy4_path: str = ""
    hy4_text: Any = None
    hy4_vision: Any = None
    vision_dp_when_tp: bool = False
    relax_is_multimodal: bool = False
    # None selects the reference recipe. Zero lets DeepEP choose its SM count.
    dispatch_sms: int | None = None
    record_routes: str | None = None
    expert_loads: str | None = None

    @property
    def relax_multimodal_input_packer_path(self) -> str | None:
        return "relax.models.hy_v4_flash.images.pack_images" if self.relax_is_multimodal else None

    @property
    def relax_first_stage_only_mm_fields(self) -> tuple[str, ...]:
        return ("pixel_values",) if self.relax_is_multimodal else ()

    def configure_runtime(self, args: Any) -> None:
        keys = getattr(args, "multimodal_keys", None) or {}
        if set(keys) - {"image"}:
            raise ValueError("HY4 SFT supports image inputs only")
        self.relax_is_multimodal = "image" in keys
        # _initialize_model_provider snapshots these fields before configure_runtime.
        # Refresh all three together so train and forward_only use identical packing.
        cp = getattr(args, "context_parallel_size", 1)
        flex = getattr(args, "moe_token_dispatcher_type", None) == "flex"
        if flex and (cp <= 1 or getattr(args, "moe_flex_dispatcher_backend", None) != "deepepv2"):
            raise ValueError("HY4 flex requires context parallelism and DeepEP v2")
        self.dispatch_sms = (getattr(args, "moe_flex_dispatcher_num_sms", None) or 0) if flex else None
        self.record_routes = getattr(args, "hy4_record_routes", None)
        self.expert_loads = getattr(args, "hy4_expert_loads", None)
        if self.record_routes and (self.expert_loads or not flex):
            raise ValueError("HY4 route calibration requires flex and the original expert order")
        args.pack_sft_head = flex
        if cp > 1:
            if getattr(args, "dynamic_context_parallel", False) or getattr(args, "allgather_cp", False):
                raise ValueError("HY4 context parallelism needs static zigzag loss")
            args.global_packed_thd_cp = True
            args.uses_unsplit_forward = True
        args.is_vl_model = self.relax_is_multimodal
        args.multimodal_input_packer_path = self.relax_multimodal_input_packer_path
        args.first_stage_only_mm_fields = self.relax_first_stage_only_mm_fields

    @property
    def relax_checkpoint_base_check(self) -> partial:
        return partial(check_base, base=Path(self.hy4_path))

    def provide(
        self, pre_process: bool | None = None, post_process: bool | None = None, vp_stage: int | None = None
    ) -> Hy4Model:
        if self.tensor_model_parallel_size != 1 or self.expert_tensor_parallel_size != 1:
            raise ValueError("Hy4 SFT requires TP=ETP=1")
        if self.params_dtype != torch.bfloat16 or self.fp8 or self.fp16:
            raise ValueError("Hy4 requires BF16 training")
        if self.num_layers_in_first_pipeline_stage or self.num_layers_in_last_pipeline_stage:
            raise ValueError("Hy4 requires evenly distributed decoder layers")
        pp = self.pipeline_model_parallel_size
        if (
            vp_stage is not None
            or self.virtual_pipeline_model_parallel_size is not None
            or self.num_layers % pp
            or self.pipeline_model_parallel_layout is not None
        ):
            raise ValueError("Hy4 requires uniform pipeline stages without interleaving")
        if self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split:
            raise ValueError("Hy4 requires decoder-only pipeline partitions")
        start = get_transformer_layer_offset(self)
        return Hy4Model(self, start, start + get_num_layers_to_build(self))


class _Hy4Mapping(ReplicatedMapping):
    """Training already uses global HF names and TP1.

    Only experts are EP-sharded.
    """

    @property
    def stacked_expert_shards(self) -> int | None:
        return stacked_expert_shards(str(self.hf_param), self.ep_size)

    def megatron_to_hf(self, megatron_weights, megatron_module):
        name = str(self.hf_param)
        weight = self.broadcast_from_pp_rank(megatron_weights, cache_key=name)
        if weight is None:
            return {}
        return {name: gather_hf_weight(name, weight, self.ep_group)}


@MegatronModelBridge.register_bridge(
    source="HYV4FlashForConditionalGeneration", target=Hy4Model, provider=Hy4Provider, model_type="hy_v4_flash"
)
class Hy4Bridge(MegatronModelBridge):
    USE_MODEL_CONFIG_FOR_CONVERSION = False

    def provider_bridge(self, hf_pretrained: Any) -> Hy4Provider:
        cfg = hf_pretrained.config.text_config
        cfg.image_token_id = hf_pretrained.config.image_token_id
        return Hy4Provider(
            hy4_text=cfg,
            hy4_vision=hf_pretrained.config.vision_config,
            hy4_path=str(hf_pretrained.model_name_or_path),
            num_layers=cfg.num_hidden_layers,
            hidden_size=cfg.hidden_size,
            num_attention_heads=cfg.num_attention_heads,
            ffn_hidden_size=cfg.intermediate_size,
            num_moe_experts=cfg.n_routed_experts,
            moe_ffn_hidden_size=cfg.moe_intermediate_size,
            moe_router_topk=cfg.num_experts_per_tok,
            moe_token_dispatcher_type="alltoall",
            moe_router_dtype="fp32",
            moe_layer_freq=[int(t == "sparse") for t in cfg.mlp_layer_types],
            vocab_size=cfg.vocab_size,
            share_embeddings_and_output_weights=False,
            normalization="RMSNorm",
            layernorm_epsilon=cfg.rms_norm_eps,
            bf16=True,
            params_dtype=torch.bfloat16,
            pipeline_dtype=torch.bfloat16,
            variable_seq_lengths=True,
            enable_hyper_connections=True,
            num_residual_streams=cfg.hc_mult,
        )

    def mapping_registry(self) -> MegatronMappingRegistry:
        return MegatronMappingRegistry(_Hy4Mapping("stage.**", "**"))

    def load_weights_hf_to_megatron(
        self, hf_pretrained: Any, megatron_model: Any, allowed_mismatched_params: list[str] | None = None
    ) -> list:
        models = megatron_model if isinstance(megatron_model, list) else [megatron_model]
        weights = Weights(Path(hf_pretrained.model_name_or_path))
        for model in models:
            while hasattr(model, "module"):
                model = model.module
            if weights.root != Path(model.config.hy4_path).resolve():
                raise ValueError("Hy4 weights and frozen Engram tables must use the same checkpoint")
            path = model.config.expert_loads
            counts = json.loads(Path(path).read_text()) if path else None
            weights.load(model.stage, model.ep.rank(), model.ep.size(), expert_loads=counts)
        return models
