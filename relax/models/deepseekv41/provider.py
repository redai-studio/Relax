# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from copy import copy
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

from megatron.bridge.models.mla_provider import MLAModelProvider
from megatron.core.models.gpt import GPTModel

from .configuration import ARCHITECTURE_KEYS, configure_runtime


@dataclass
class DeepSeekV41ModelProvider(MLAModelProvider):
    """V4.1 text architecture and execution provider."""

    relax_architecture_keys: ClassVar[set[str]] = ARCHITECTURE_KEYS
    experimental_attention_variant: str | None = None
    mtp_num_layers: int | None = None
    moe_n_hash_layers: int = 0
    o_groups: int = 8
    o_lora_rank: int = 1024
    v41_hf_config: dict[str, Any] = field(default_factory=dict)
    v41_kv_source_layer_ids: tuple[int, ...] = ()
    v41_index_source_layer_ids: tuple[int, ...] = ()
    v41_candidate_source_layer_id: int = -1
    v41_candidate_topk_blocks: int = 0
    v41_candidate_block_size: int = 0
    v41_engram_layer_ids: tuple[int, ...] = ()
    v41_engram_num_embeddings: tuple[int, ...] = ()
    v41_engram_max_ngram_size: int = 0
    v41_engram_vocab_size: int = 0
    v41_engram_n_heads: int = 0
    v41_engram_head_dim: int = 0
    v41_engram_pad_token_id: int = 0
    v41_engram_compressed_vocab_size: int = 0
    v41_hc_eps: float = 1e-6
    v41_hf_checkpoint: str | None = None
    v41_qkv_format: str = "bshd"
    v41_allgather_cp: bool = False

    @property
    def relax_is_multimodal(self) -> bool:
        return bool(self.v41_hf_config.get("vision_config"))

    @property
    def relax_multimodal_input_packer_path(self) -> str | None:
        return "relax.models.deepseekv41.thd.images.pack_image_inputs" if self.relax_is_multimodal else None

    @property
    def relax_first_stage_only_mm_fields(self) -> tuple[str, ...]:
        return ("pixel_values",) if self.relax_is_multimodal else ()

    def configure_runtime(self, args: Namespace) -> None:
        configure_runtime(self, args)

    @property
    def v41_image_token_id(self) -> int | None:
        return int(self.v41_hf_config["image_token_id"]) if self.relax_is_multimodal else None

    @property
    def relax_checkpoint_base_check(self) -> partial[None] | None:
        from .assets import check_frozen_base

        if self.relax_is_multimodal:
            return partial(check_frozen_base, base=Path(self.v41_hf_checkpoint))
        return None

    def finalize(self) -> None:
        relax_thd_cp = (
            self.v41_qkv_format == "thd"
            and self.v41_allgather_cp
            and self.context_parallel_size > 1
            and self.cp_partition_mode == "contiguous"
            and not self.dynamic_context_parallel
            and self.sequence_packing_scheduler is None
            and self.experimental_attention_variant is None
            and not self.mtp_num_layers
        )
        if not relax_thd_cp:
            super().finalize()
            return
        # Core's contiguous-CP checks assume its own packing scheduler and
        # native attention variants. V4.1 instead consumes Relax's packed
        # metadata through its custom allgather attention. Run the remaining
        # Core/MLA finalization with the legacy validation mode, then restore
        # the actual layout before any model or batch consumer can use it.
        self.cp_partition_mode = "zigzag"
        try:
            super().finalize()
        finally:
            self.cp_partition_mode = "contiguous"

    def provide(
        self, pre_process: bool | None = None, post_process: bool | None = None, vp_stage: int | None = None
    ) -> GPTModel:
        import torch.distributed as dist
        from megatron.bridge.models.gpt_provider import calculate_padded_vocab_size, logit_dtype_kwarg
        from megatron.core.process_groups_config import ProcessGroupCollection

        from .checkpoint import validate_bf16_checkpoint
        from .execution_config import validate_execution_config
        from .model import DeepSeekV41GPTModel

        validate_execution_config(self)
        if self.init_model_with_meta_device:
            raise NotImplementedError(
                "DeepSeek V4.1 host-backed Engram loading does not support meta-device construction."
            )
        validate_bf16_checkpoint(self.v41_hf_checkpoint, require_v41=True)
        groups = getattr(self, "_pg_collection", None)
        if groups is None:
            groups = ProcessGroupCollection.use_mpu_process_groups()
        pp_rank = dist.get_rank(groups.pp)
        pp_size = dist.get_world_size(groups.pp)
        pre_process = pp_rank == 0 if pre_process is None else pre_process
        post_process = pp_rank == pp_size - 1 if post_process is None else post_process
        vocab_size = self.vocab_size
        if vocab_size is None:
            raise ValueError("DeepSeek V4.1 vocab_size must be configured before model construction.")
        if self.should_pad_vocab:
            vocab_size = calculate_padded_vocab_size(
                vocab_size, self.make_vocab_size_divisible_by, self.tensor_model_parallel_size
            )
        # Separate configuration objects too; actor/reference instances must not
        # share transient model state when a provider is invoked more than once.
        config = copy(self)
        config._vp_stage = vp_stage
        return DeepSeekV41GPTModel(
            config,
            vocab_size=vocab_size,
            max_sequence_length=self.seq_length,
            fp16_lm_cross_entropy=self.fp16_lm_cross_entropy,
            **logit_dtype_kwarg(GPTModel, self.logit_dtype),
            parallel_output=self.parallel_output,
            share_embeddings_and_output_weights=self.share_embeddings_and_output_weights,
            position_embedding_type=self.position_embedding_type,
            rotary_percent=self.rotary_percent,
            rotary_base=self.rotary_base,
            rope_scaling=self.rope_scaling,
            rope_scaling_factor=self.rope_scaling_factor,
            seq_len_interpolation_factor=self.seq_len_interpolation_factor,
            pre_process=pre_process,
            post_process=post_process,
            scatter_embedding_sequence_parallel=self.scatter_embedding_sequence_parallel,
            pg_collection=groups,
            vp_stage=vp_stage,
        )
