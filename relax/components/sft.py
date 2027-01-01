# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SFT data producer component.

Pulls samples from `SFTStreamingDataset`, renders with chat template (lazily),
and pushes a per-sample batch (RolloutBatch shape) to TransferQueue at
`partition_id=f"sft_{step}"`. Sequence packing for the trainer happens online
inside `backends/megatron/data.py:get_batch` — the producer only filters
oversized samples and emits per-sample lists.

When ``--eval-interval`` is set, the producer also pushes an eval batch on
each configured step or epoch boundary. The eval set is split
into ``ceil(n_eval / global_batch_size)`` chunks and pushed serially under
``partition_id=f"sft_eval_{step}_n{N}_{i}"`` (with backpressure between
chunks) so each partition fits within TQ's per-step storage cap. The
Megatron actor parses ``N`` from the partition name to know how many chunks
to consume. The eval source is one of:

- ``--eval-prompt-data NAME PATH`` — load a separate prompt-data dataset.
- ``--eval-size N`` — deterministically shuffle row IDs once and carve out an
  eval subset (``N<1`` is a fraction, ``N>=1`` an absolute count); the held-out
  rows are excluded from every shuffled training epoch.

Mirrors `relax/components/advantages.py` in shape: no FastAPI ingress, plain
`@serve.deployment` + async `run()` loop.
"""

import asyncio
import os
import time
from dataclasses import replace
from functools import partial
from typing import Any

import ray
import torch.nn.functional as F
from ray import serve
from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from relax.components.base import Base
from relax.engine.sft.data_state import restore_data_state, save_data_state
from relax.engine.sft.dataset import streaming as streaming_dataset
from relax.engine.sft.dataset.oversize import keep_within_sequence_limit
from relax.engine.sft.dataset.preference import (
    PreferenceStreamingDataset,
    ProcessedPreferencePair,
    pack_preference_pairs_for_tq,
)
from relax.engine.sft.dataset.streaming import ProcessedSample, SFTStreamingDataset, pack_samples_for_tq
from relax.engine.sft.dataset.tq_payload import compact_sft_text_payload, restore_sft_text_rows
from relax.engine.sft.debug_print import print_first_sample
from relax.engine.sft.runtime import (
    is_preference_mode,
    resolve_sft_split_indices,
    sft_logical_partition_id,
    sft_partition_ids,
    sft_tq_num_shards,
    should_run_sft_eval,
)
from relax.hot_tune.megatron.state import control_directory
from relax.utils.data.processing_utils import load_tokenizer
from relax.utils.data.processor_pool import ProcessorPool
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function
from relax.utils.multimodal.config import MultimodalConfig
from relax.utils.s3_model_loader import prepare_model_maybe_update_args
from relax.utils.tq.lifecycle import attach_tq_client, detach_tq_client
from relax.utils.training.eval_config import build_named_prompt_data_configs
from relax.utils.utils import dict_to_tensordict


_PAD_TOKEN_ID_KEYS = ("image_token_id", "video_token_id", "audio_token_id")

# Image preprocessing on the producer is what the training step ends up waiting
# on: one SFT step runs the full processor over ``global_batch_size`` samples,
# each carrying up to ~20 images, so the pool size sets the producer's cadence.
# ``ProcessorPool``'s own default caps at 16 workers ("min(16, cpu_count)"),
# which can leave the consumer waiting whenever the producer is the pacer.
_PRODUCER_POOL_SIZE = Envs.RELAX_PROCESSOR_POOL_SIZE
if _PRODUCER_POOL_SIZE is None:
    _PRODUCER_POOL_SIZE = min(64, os.cpu_count() or 16)


def _load_custom_dataset_class(path: str | None) -> type | None:
    if path is None:
        return None
    cls = load_function(path)
    if not hasattr(cls, "from_args"):
        raise TypeError(f"--custom-dataset-class {path!r} must point to a class with from_args(...).")
    return cls


def _resolve_pad_token_ids_from_config(model_path: str) -> frozenset[int]:
    """Pull the model's multimodal pad-token ids from its ``config.json`` —
    these are the tokens the HF processor expands into per-image / per-video /
    per-audio runs (and that the model itself uses for ``image_mask =
    (input_ids == self.image_token_id)``).

    Returns an empty set for text-only models or when the keys are absent.
    """
    try:
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    except ValueError:
        # Custom checkpoints may be loadable by a model-specific backend even
        # when this standalone SFT Ray worker has not imported that backend's
        # AutoConfig registration. Pad-token discovery only needs raw config
        # fields, so do not make the data pipeline depend on model recognition.
        config_values, _ = PretrainedConfig.get_config_dict(model_path)
        model_type = config_values.get("model_type")
        auto_map = config_values.get("auto_map")
        has_custom_auto_config = isinstance(auto_map, dict) and "AutoConfig" in auto_map
        if not isinstance(model_type, str) or model_type in CONFIG_MAPPING or has_custom_auto_config:
            raise
    else:
        config_values = {key: getattr(config, key, None) for key in _PAD_TOKEN_ID_KEYS}
    ids: list[int] = []
    for key in _PAD_TOKEN_ID_KEYS:
        v = config_values.get(key)
        if isinstance(v, int) and v >= 0:
            ids.append(v)
    return frozenset(ids)


def _resolve_classification_sentinel_token_id(tokenizer) -> int:
    for attr in ("eos_token_id", "pad_token_id"):
        token_id = getattr(tokenizer, attr, None)
        if isinstance(token_id, int) and token_id >= 0:
            return token_id
    raise ValueError("--task-type seq_cls requires a tokenizer with a valid EOS or PAD token id.")


def _resolve_sft_dataset_options(config: Any, logger: Any | None = None) -> dict[str, Any]:
    oversize_strategy = getattr(config, "sft_oversize_strategy", "keep")
    invalid_multimodal_strategy = getattr(config, "sft_invalid_multimodal_strategy", "error")
    oversize_custom_path = getattr(config, "sft_oversize_custom_function_path", None)
    oversize_custom_fn = None
    if (
        oversize_strategy == "keep"
        and oversize_custom_path == "relax.models.qwen3_5.recipe.keep_within_tp4_dispatch_limit"
    ):
        from relax.models.qwen3_5.recipe import enabled as qwen35_recipe_enabled

        if qwen35_recipe_enabled(config):
            # Keep the checkpoint signature on config; enforce the recipe's dispatch limit in the dataset.
            oversize_strategy = "custom"
    if oversize_strategy == "custom":
        if not oversize_custom_path:
            raise ValueError("--sft-oversize-strategy custom requires --sft-oversize-custom-function-path.")
        oversize_custom_fn = load_function(oversize_custom_path)
        if oversize_custom_fn is keep_within_sequence_limit:
            oversize_custom_fn = partial(oversize_custom_fn, seq_length=config.seq_length)
        if logger is not None:
            logger.info(f"SFT oversize strategy: custom (loaded {oversize_custom_path})")
    elif logger is not None:
        logger.info(f"SFT oversize strategy: {oversize_strategy}")
    if logger is not None:
        logger.info(f"SFT invalid multimodal strategy: {invalid_multimodal_strategy}")
    budget = config.max_tokens_per_gpu * config.context_parallel_size
    return {
        "capacity": getattr(config, "sft_max_sample_length", None) or budget,
        "oversize_strategy": oversize_strategy,
        "invalid_multimodal_strategy": invalid_multimodal_strategy,
        "oversize_custom_fn": oversize_custom_fn,
    }


def _create_sft_train_dataset(
    config: Any,
    *,
    tokenizer: Any,
    processor_pool: ProcessorPool | None,
    capacity: int,
    prefetch_buffer_size: int,
    prefetch_chunk_size: int,
    prefetch_num_workers: int,
    pad_token_ids: frozenset[int],
    oversize_strategy: str,
    oversize_custom_fn: Any,
    invalid_multimodal_strategy: str,
    task_type: str,
    classification_sentinel_token_id: int | None,
    image_preprocess_on_rank: bool = False,
    collect_metric_groups: bool = True,
) -> Any:
    if is_preference_mode(config):
        return PreferenceStreamingDataset(
            path=config.prompt_data,
            tokenizer=tokenizer,
            prompt_key=config.input_key,
            chosen_key=config.preference_chosen_key,
            rejected_key=config.preference_rejected_key,
            metadata_key=config.metadata_key,
            max_length=config.preference_max_length,
            max_completion_length=config.preference_max_completion_length,
            pair_capacity=capacity,
            oversize_strategy=oversize_strategy,
            oversize_custom_fn=oversize_custom_fn,
            seed=getattr(config, "seed", 42),
            prefetch_max_cached=prefetch_buffer_size,
            prefetch_chunk_size=prefetch_chunk_size,
            prefetch_num_workers=prefetch_num_workers,
            apply_chat_template_kwargs=getattr(config, "apply_chat_template_kwargs", None),
        )
    dataset_cls = _load_custom_dataset_class(getattr(config, "custom_dataset_class_path", None))
    if dataset_cls is None:
        return SFTStreamingDataset(
            path=config.prompt_data,
            line_offsets_cache=getattr(config, "_sft_line_offsets_cache", None),
            tokenizer=tokenizer,
            processor_pool=processor_pool,
            capacity=capacity,
            prompt_key=config.input_key,
            label_key=config.label_key,
            multimodal_keys=config.multimodal_keys,
            conversation_key_map=getattr(config, "conversation_key_map", None),
            metadata_key=config.metadata_key,
            tool_key=config.tool_key,
            metric_groups=getattr(config, "sft_metric_groups", None) if collect_metric_groups else None,
            system_prompt=config.system_prompt,
            seed=getattr(config, "seed", 42),
            prefetch_max_cached=prefetch_buffer_size,
            prefetch_chunk_size=prefetch_chunk_size,
            prefetch_num_workers=prefetch_num_workers,
            pad_token_ids=pad_token_ids,
            oversize_strategy=oversize_strategy,
            oversize_custom_fn=oversize_custom_fn,
            invalid_multimodal_strategy=invalid_multimodal_strategy,
            apply_chat_template_kwargs=getattr(config, "apply_chat_template_kwargs", None),
            training_mode=getattr(config, "sft_training_mode", "sft"),
            cpt_template=getattr(config, "sft_cpt_template", "raw"),
            require_response=task_type != "seq_cls",
            task_type=task_type,
            num_labels=getattr(config, "num_labels", None),
            problem_type=getattr(config, "problem_type", "single_label_classification"),
            classification_sentinel_token_id=classification_sentinel_token_id,
            loss_last_turn_only=getattr(config, "sft_loss_last_turn_only", False),
            loss_ignore_empty_think=getattr(config, "sft_ignore_empty_think", False),
            loss_mask_reasoning=getattr(config, "sft_mask_reasoning", False),
            image_preprocess_on_rank=image_preprocess_on_rank,
        )
    return dataset_cls.from_args(
        config,
        tokenizer=tokenizer,
        processor_pool=processor_pool,
        pad_token_ids=pad_token_ids,
    )


def _prepare_sft_tq_payload(
    samples: list[ProcessedSample] | list[ProcessedPreferencePair],
    *,
    force_multimodal_field: bool,
    force_image_refs_field: bool = False,
    storage_manager: Any = None,
) -> dict[str, Any]:
    if samples and isinstance(samples[0], ProcessedPreferencePair):
        backend_batch, custom_meta = pack_preference_pairs_for_tq(samples)
        return {
            "data": dict_to_tensordict(backend_batch, batch_size=len(samples)),
            "custom_meta": custom_meta,
        }
    backend_batch = pack_samples_for_tq(
        samples,
        force_multimodal_field=force_multimodal_field,
        force_image_refs_field=force_image_refs_field,
    )
    assert backend_batch is not None
    custom_meta = [{"total_lengths": int(length)} for length in backend_batch["total_lengths"]]
    return _sft_storage_payload(backend_batch, custom_meta, storage_manager)


def _sft_storage_payload(backend_batch: dict, custom_meta: list[dict], storage_manager: Any) -> dict:
    from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager

    if isinstance(storage_manager, AsyncSimpleStorageManager):
        compact = compact_sft_text_payload(backend_batch)
        if compact is not None:
            return {"data": compact, "custom_meta": custom_meta, "data_parser": restore_sft_text_rows}
    return {
        "data": dict_to_tensordict(backend_batch, batch_size=len(backend_batch["tokens"])),
        "custom_meta": custom_meta,
    }


def _split_sft_samples_for_shards(samples: list[ProcessedSample], num_shards: int) -> list[list[ProcessedSample]]:
    if num_shards <= 1:
        return [samples]
    if len(samples) % num_shards != 0:
        raise ValueError(
            f"RELAX_SFT_TQ_SHARDS={num_shards} requires global_batch_size divisible by shard count; "
            f"got {len(samples)} samples."
        )
    shard_size = len(samples) // num_shards
    return [samples[i * shard_size : (i + 1) * shard_size] for i in range(num_shards)]


def _sft_train_partitions_in_flight(partitions: list[str]) -> int:
    logical_partitions = {
        sft_logical_partition_id(partition)
        for partition in partitions
        if partition.startswith("sft_") and not partition.startswith("sft_eval_")
    }
    return len(logical_partitions)


def _sft_prefetch_workers_per_shard(config: Any, num_shards: int) -> int:
    prefetch_num_workers = max(1, int(getattr(config, "sft_prefetch_num_workers", 4) or 1))
    if num_shards <= 1:
        return prefetch_num_workers
    return max(1, (prefetch_num_workers + num_shards - 1) // num_shards)


def _validate_sft_shard_count(config: Any, num_shards: int) -> None:
    if num_shards <= 1:
        return
    global_batch_size = int(getattr(config, "global_batch_size", 0) or 0)
    if global_batch_size % num_shards != 0:
        raise ValueError(
            f"RELAX_SFT_TQ_SHARDS={num_shards} requires global_batch_size divisible by shard count; "
            f"got global_batch_size={global_batch_size}."
        )


def _sft_batch_producer_actor_options(config: Any, runtime_env: Any | None, num_shards: int) -> dict[str, Any]:
    options: dict[str, Any] = {"num_cpus": _sft_prefetch_workers_per_shard(config, num_shards)}
    if runtime_env is not None:
        options["runtime_env"] = runtime_env
    return options


async def _ray_get_many_async(refs: list[Any]) -> list[Any]:
    if not refs:
        return []
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, ray.get, refs)


def _set_sft_dataset_position(dataset: Any, epoch: int, position: int, prefetch_limit: int | None = None) -> None:
    index_manager = getattr(dataset, "index_manager", None)
    if index_manager is None:
        dataset.shuffle(epoch, position=position)
        return
    total_size = getattr(index_manager, "total_size", None)
    if not isinstance(total_size, int) or total_size <= 0:
        dataset.shuffle(epoch, position=position)
        return
    index_manager.shuffle(epoch)
    target_position = min(position, total_size)
    index_manager.position = target_position
    prefetch = getattr(dataset, "_prefetch", None)
    indices = getattr(index_manager, "indices", None)
    if prefetch is not None and indices is not None:
        end_position = None if prefetch_limit is None else target_position + max(0, prefetch_limit)
        prefetch.set_index_order(list(indices[target_position:end_position]))


def _has_sft_eval_work(config: Any) -> bool:
    return getattr(config, "eval_size", None) is not None or bool(
        build_named_prompt_data_configs(getattr(config, "eval_prompt_data", None))
    )


@ray.remote
class _SFTBatchProducerActor:
    """Own one SFT data shard and write it directly to TransferQueue."""

    def __init__(
        self,
        config: Any,
        shard_id: int,
        num_shards: int,
        prefetch_num_workers: int | None = None,
    ):
        self.config = config
        self._shard_id = shard_id
        self._num_shards = max(1, num_shards)
        self._prefetch_num_workers = prefetch_num_workers
        self._logger = get_logger(__name__)
        self._dataset: Any | None = None
        self.data_system_client: Any | None = None
        self._tokenizer = None
        self._processor_pool: ProcessorPool | None = None
        self._train_size = 0

    def _shard_batch_size(self, global_batch_size: int) -> int:
        if global_batch_size % self._num_shards != 0:
            raise ValueError(
                f"RELAX_SFT_TQ_SHARDS={self._num_shards} requires global_batch_size divisible by shard count; "
                f"got global_batch_size={global_batch_size}."
            )
        return global_batch_size // self._num_shards

    def _seek_shard_for_step(self, step: int, global_batch_size: int) -> None:
        assert self._dataset is not None
        if self._train_size <= 0:
            return
        shard_batch_size = self._shard_batch_size(global_batch_size)
        consumed = step * global_batch_size + self._shard_id * shard_batch_size
        epoch = consumed // self._train_size
        position = consumed % self._train_size
        index_manager = getattr(self._dataset, "index_manager", None)
        if (
            index_manager is not None
            and getattr(index_manager, "current_epoch", None) == epoch
            and getattr(index_manager, "position", None) == position
        ):
            return
        _set_sft_dataset_position(self._dataset, epoch, position, prefetch_limit=shard_batch_size)

    def initialize(self, start_step: int) -> dict[str, Any]:
        if self._dataset is not None:
            return self._state()

        self.data_system_client = attach_tq_client(
            self.config.tq_config,
            role="sft_batch_producer",
        )

        prepare_model_maybe_update_args(self.config, completeness="metadata")
        prefetch_num_workers = (
            self._prefetch_num_workers
            if self._prefetch_num_workers is not None
            else _sft_prefetch_workers_per_shard(self.config, self._num_shards)
        )
        self._tokenizer = load_tokenizer(self.config.hf_checkpoint, trust_remote_code=True)
        try:
            self._processor_pool = ProcessorPool(
                self.config.hf_checkpoint,
                pool_size=prefetch_num_workers,
                trust_remote_code=True,
                multimodal_config=MultimodalConfig.from_args(self.config),
            )
        except Exception as exc:
            self._logger.warning(f"Could not init ProcessorPool ({exc}); multimodal samples will fail at push.")
            self._processor_pool = None

        pad_token_ids = _resolve_pad_token_ids_from_config(self.config.hf_checkpoint)
        dataset_options = _resolve_sft_dataset_options(self.config)
        task_type = getattr(self.config, "task_type", "causal_lm")
        classification_sentinel_token_id = (
            _resolve_classification_sentinel_token_id(self._tokenizer) if task_type == "seq_cls" else None
        )

        self._dataset = _create_sft_train_dataset(
            self.config,
            tokenizer=self._tokenizer,
            processor_pool=self._processor_pool,
            prefetch_buffer_size=getattr(self.config, "sft_prefetch_buffer_size", 256),
            prefetch_chunk_size=getattr(self.config, "sft_prefetch_chunk_size", 32),
            prefetch_num_workers=prefetch_num_workers,
            pad_token_ids=pad_token_ids,
            task_type=task_type,
            classification_sentinel_token_id=classification_sentinel_token_id,
            image_preprocess_on_rank=getattr(self.config, "sft_image_preprocess_on_rank", False),
            **dataset_options,
        )
        n_avail = len(self._dataset)
        self._train_size = n_avail
        eval_size_arg = getattr(self.config, "eval_size", None)
        if eval_size_arg is not None:
            train_indices, eval_indices = resolve_sft_split_indices(
                n_avail,
                eval_size_arg,
                getattr(self.config, "seed", 42),
            )
            self._train_size = len(train_indices)
            if eval_indices:
                restrict_training_indices = getattr(self._dataset, "restrict_training_indices", None)
                if not callable(restrict_training_indices):
                    raise TypeError(
                        "--eval-size requires the SFT dataset to implement restrict_training_indices(indices) "
                        "for a deterministic remote-producer split."
                    )
                restrict_training_indices(train_indices)
                self._logger.info(
                    f"--eval-size randomly held out {len(eval_indices)} samples with seed="
                    f"{getattr(self.config, 'seed', 42)}; remote shard {self._shard_id}/{self._num_shards} "
                    f"train pool size now {self._train_size}."
                )

        shard_batch_size = self._shard_batch_size(self.config.global_batch_size)
        if self._train_size > 0:
            consumed = start_step * self.config.global_batch_size + self._shard_id * shard_batch_size
            start_epoch = consumed // self._train_size
            position = consumed % self._train_size
        else:
            start_epoch, position = 0, 0
        _set_sft_dataset_position(self._dataset, start_epoch, position, prefetch_limit=shard_batch_size)
        self._logger.info(
            f"SFT remote batch producer initialized: train_size={self._train_size} "
            f"prefetch_num_workers={prefetch_num_workers} shard={self._shard_id}/{self._num_shards}"
        )
        return self._state()

    def _state(self) -> dict[str, Any]:
        return {
            "train_size": self._train_size,
            "shard_id": self._shard_id,
            "num_shards": self._num_shards,
            "dataset": f"{self._dataset.__class__.__module__}.{self._dataset.__class__.__name__}"
            if self._dataset is not None
            else None,
        }

    async def produce_partition(
        self,
        step: int,
        partition_id: str,
        global_batch_size: int,
        force_multimodal_field: bool,
    ) -> dict[str, Any]:
        assert self._dataset is not None and self._tokenizer is not None
        assert self.data_system_client is not None
        if self._train_size == 0:
            raise RuntimeError("SFT train pool is empty (check --eval-size relative to dataset size).")

        self._seek_shard_for_step(step, global_batch_size)
        batch_size = self._shard_batch_size(global_batch_size)
        samples, crossed_epoch = await self._dataset.get_batch_async(batch_size)
        if len(samples) != batch_size:
            raise RuntimeError(
                f"SFT step {step} shard {self._shard_id}/{self._num_shards}: "
                f"dataset returned {len(samples)}/{batch_size} samples "
                "after bounded refill attempts. Refusing to push a partial TQ partition because the Megatron "
                "consumer requires a full global batch. Check invalid-multimodal and oversize skip warnings."
            )

        if step == 0 and self._shard_id == 0 and samples:
            s = samples[0]
            try:
                print_first_sample(
                    step=step,
                    sample_idx=s.source_idx,
                    input_ids=s.tokens,
                    loss_mask=s.loss_mask,
                    multimodal_train_inputs=s.multimodal_train_inputs,
                    tokenizer=self._tokenizer,
                )
            except Exception as exc:
                self._logger.warning(f"print_first_sample failed: {exc}")

        payload = _prepare_sft_tq_payload(
            samples,
            force_multimodal_field=force_multimodal_field,
            force_image_refs_field=getattr(self.config, "sft_image_preprocess_on_rank", False),
            storage_manager=getattr(self.data_system_client, "storage_manager", None),
        )
        await self.data_system_client.async_put(partition_id=partition_id, **payload)
        return {
            "status": "ok",
            "partition_id": partition_id,
            "shard_id": self._shard_id,
            "num_shards": self._num_shards,
            "crossed_epoch": crossed_epoch,
            "epoch": getattr(getattr(self._dataset, "index_manager", None), "current_epoch", None),
            "samples": len(samples),
        }

    def _release_tq_client(self) -> None:
        """Detach this shard's TQ client on teardown.

        Release the Mooncake segment without waiting for the master-side TTL.
        """
        if getattr(self, "data_system_client", None) is None:
            return
        try:
            detach_tq_client()
        except Exception as exc:
            self._logger.warning(f"SFT remote batch producer TQ detach failed: {exc}")
            return
        self.data_system_client = None

    def __del__(self) -> None:
        # Forced termination skips destructors; segment cleanup then relies on TTL.
        try:
            self._release_tq_client()
        except Exception:  # destructor must never raise (interpreter shutdown)
            return

    async def stop(self) -> None:
        try:
            if self._dataset is not None:
                self._dataset.stop()
            if self._processor_pool is not None:
                close = getattr(self._processor_pool, "close", None)
                shutdown = getattr(self._processor_pool, "shutdown", None)
                if callable(close):
                    close()
                elif callable(shutdown):
                    shutdown()
        finally:
            # Detach even if local worker cleanup fails.
            self._release_tq_client()


@serve.deployment
class SFT(Base):
    def __init__(self, healthy, pgs, num_gpus, config, role, runtime_env=None):
        super().__init__()
        self.config = config
        self.role = role
        self._runtime_env = runtime_env
        self.healthy = healthy
        self.step = getattr(config, "start_rollout_id", 0)
        self._packing = None

        self.data_system_client = attach_tq_client(
            self.config.tq_config,
            role=self.role,
        )

        self._dataset: Any | None = None
        self._eval_dataset: Any | None = None
        self._eval_indices: tuple[int, ...] | None = None
        self._batch_producers: list[Any] = []
        self._train_size: int = 0
        self._tokenizer = None
        self._processor_pool: ProcessorPool | None = None
        self._stop_event = asyncio.Event()
        self._run_task: asyncio.Task | None = None
        self._init_task: asyncio.Task | None = None

    def _should_use_remote_batch_producer(self) -> bool:
        num_shards = sft_tq_num_shards(self.config)
        _validate_sft_shard_count(self.config, num_shards)
        if num_shards <= 1:
            return False
        if not getattr(self.config, "sft_async_prepack", False):
            return False
        if getattr(self.config, "task_type", "causal_lm") == "seq_cls":
            self._logger.info(
                "SFT remote shard producer disabled: sequence classification uses the local producer path."
            )
            return False
        if not ray.is_initialized():
            self._logger.info("SFT remote shard producer disabled: Ray is not initialized.")
            return False
        if getattr(self.config, "custom_dataset_class_path", None):
            self._logger.info(
                "SFT remote shard producer disabled: custom dataset is configured; using local producer path."
            )
            return False
        oversize_strategy = getattr(self.config, "sft_oversize_strategy", "keep")
        invalid_multimodal_strategy = getattr(self.config, "sft_invalid_multimodal_strategy", "error")
        if oversize_strategy in {"skip", "custom"} or invalid_multimodal_strategy == "skip":
            self._logger.info(
                "SFT remote shard producer disabled: skip-capable data filtering is configured "
                f"(oversize_strategy={oversize_strategy}, invalid_multimodal_strategy={invalid_multimodal_strategy}). "
                "Using local coordinator path to preserve sample order."
            )
            return False
        return True

    def _init_remote_batch_producers(self) -> None:
        if self._batch_producers:
            return
        num_shards = sft_tq_num_shards(self.config)
        prefetch_num_workers = _sft_prefetch_workers_per_shard(self.config, num_shards)
        options = _sft_batch_producer_actor_options(self.config, self._runtime_env, num_shards)
        self._batch_producers = [
            _SFTBatchProducerActor.options(**options).remote(
                self.config,
                shard_id,
                num_shards,
                prefetch_num_workers,
            )
            for shard_id in range(num_shards)
        ]
        states = ray.get([producer.initialize.remote(self.step) for producer in self._batch_producers])
        train_sizes = {int(state.get("train_size") or 0) for state in states}
        if len(train_sizes) != 1:
            raise RuntimeError(f"SFT remote shard producer train-size mismatch: states={states}")
        self._train_size = train_sizes.pop()
        self._logger.info(
            f"SFT remote shard producer enabled: dataset={states[0].get('dataset')} "
            f"train_size={self._train_size} shards={num_shards} "
            f"prefetch_workers_per_shard={prefetch_num_workers}"
        )

    def _init_remote_eval_pipeline(self) -> None:
        eval_prompt_data = build_named_prompt_data_configs(getattr(self.config, "eval_prompt_data", None))
        eval_size_arg = getattr(self.config, "eval_size", None)
        if eval_size_arg is None and not eval_prompt_data:
            return

        prepare_model_maybe_update_args(self.config, completeness="metadata")
        self._tokenizer = load_tokenizer(self.config.hf_checkpoint, trust_remote_code=True)
        try:
            self._processor_pool = ProcessorPool(
                self.config.hf_checkpoint,
                pool_size=_PRODUCER_POOL_SIZE,
                trust_remote_code=True,
                multimodal_config=MultimodalConfig.from_args(self.config),
            )
        except Exception as exc:
            self._logger.warning(f"Could not init ProcessorPool ({exc}); multimodal eval samples will fail at push.")
            self._processor_pool = None
        pad_token_ids = _resolve_pad_token_ids_from_config(self.config.hf_checkpoint)
        self._logger.info(f"Resolved multimodal pad token ids from model config: {sorted(pad_token_ids)}")

        seed = getattr(self.config, "seed", 42)
        task_type = getattr(self.config, "task_type", "causal_lm")
        classification_sentinel_token_id = (
            _resolve_classification_sentinel_token_id(self._tokenizer) if task_type == "seq_cls" else None
        )
        dataset_options = _resolve_sft_dataset_options(self.config, self._logger)

        if eval_size_arg is not None:
            self._dataset = _create_sft_train_dataset(
                self.config,
                tokenizer=self._tokenizer,
                processor_pool=self._processor_pool,
                prefetch_buffer_size=0,
                prefetch_chunk_size=getattr(self.config, "sft_prefetch_chunk_size", 32),
                prefetch_num_workers=1,
                pad_token_ids=pad_token_ids,
                task_type=task_type,
                classification_sentinel_token_id=classification_sentinel_token_id,
                collect_metric_groups=False,
                image_preprocess_on_rank=getattr(self.config, "sft_image_preprocess_on_rank", False),
                **dataset_options,
            )
            n_avail = len(self._dataset)
            train_indices, eval_indices = resolve_sft_split_indices(n_avail, eval_size_arg, seed)
            if self._train_size != len(train_indices):
                raise RuntimeError(
                    "SFT remote eval split mismatch between coordinator and shard producers: "
                    f"coordinator train_size={len(train_indices)}, remote train_size={self._train_size}."
                )
            n_eval = len(eval_indices)
            if n_eval == 0:
                self._logger.warning(
                    f"--eval-size {eval_size_arg} resolves to 0 samples on a dataset of size {n_avail}; "
                    "eval will be skipped."
                )
            else:
                get_batch_by_indices = getattr(self._dataset, "get_batch_by_indices", None)
                if not callable(get_batch_by_indices):
                    raise TypeError(
                        "--eval-size requires the SFT dataset to implement get_batch_by_indices(indices) "
                        "for deterministic remote-producer eval."
                    )
                self._eval_indices = eval_indices
                self._logger.info(f"SFT remote eval split initialized: held out {n_eval} samples with seed={seed}.")
            return

        eval_input_key = getattr(self.config, "eval_input_key", None) or self.config.input_key
        eval_label_key = getattr(self.config, "eval_label_key", None) or self.config.label_key
        eval_tool_key = getattr(self.config, "eval_tool_key", None) or self.config.tool_key
        self._eval_dataset = SFTStreamingDataset(
            path=[d.path for d in eval_prompt_data],
            tokenizer=self._tokenizer,
            processor_pool=self._processor_pool,
            capacity=dataset_options["capacity"],
            prompt_key=eval_input_key,
            label_key=eval_label_key,
            multimodal_keys=self.config.multimodal_keys,
            conversation_key_map=getattr(self.config, "conversation_key_map", None),
            metadata_key=self.config.metadata_key,
            tool_key=eval_tool_key,
            system_prompt=self.config.system_prompt,
            source_name="+".join(d.name for d in eval_prompt_data),
            seed=seed,
            prefetch_max_cached=0,
            pad_token_ids=pad_token_ids,
            oversize_strategy=dataset_options["oversize_strategy"],
            oversize_custom_fn=dataset_options["oversize_custom_fn"],
            invalid_multimodal_strategy=dataset_options["invalid_multimodal_strategy"],
            apply_chat_template_kwargs=getattr(self.config, "apply_chat_template_kwargs", None),
            training_mode=getattr(self.config, "sft_training_mode", "sft"),
            cpt_template=getattr(self.config, "sft_cpt_template", "raw"),
            require_response=task_type != "seq_cls",
            task_type=task_type,
            num_labels=getattr(self.config, "num_labels", None),
            problem_type=getattr(self.config, "problem_type", "single_label_classification"),
            classification_sentinel_token_id=classification_sentinel_token_id,
            loss_last_turn_only=getattr(self.config, "sft_loss_last_turn_only", False),
            loss_ignore_empty_think=getattr(self.config, "sft_ignore_empty_think", False),
            loss_mask_reasoning=getattr(self.config, "sft_mask_reasoning", False),
            image_preprocess_on_rank=getattr(self.config, "sft_image_preprocess_on_rank", False),
        )

    def _init_data_pipeline(self) -> None:
        if self._dataset is not None or getattr(self, "_batch_producers", None):
            return
        if self._should_use_remote_batch_producer():
            self._init_remote_batch_producers()
            self._init_remote_eval_pipeline()
            return
        prepare_model_maybe_update_args(self.config, completeness="metadata")
        self._tokenizer = load_tokenizer(self.config.hf_checkpoint, trust_remote_code=True)
        if not is_preference_mode(self.config):
            try:
                self._processor_pool = ProcessorPool(
                    self.config.hf_checkpoint,
                    pool_size=_PRODUCER_POOL_SIZE,
                    trust_remote_code=True,
                    multimodal_config=MultimodalConfig.from_args(self.config),
                )
            except Exception as exc:
                self._logger.warning(f"Could not init ProcessorPool ({exc}); multimodal samples will fail at push.")
                self._processor_pool = None
        pad_token_ids = _resolve_pad_token_ids_from_config(self.config.hf_checkpoint)
        self._logger.info(f"Resolved multimodal pad token ids from model config: {sorted(pad_token_ids)}")

        prefetch_buffer_size = getattr(self.config, "sft_prefetch_buffer_size", 256)
        prefetch_chunk_size = getattr(self.config, "sft_prefetch_chunk_size", 32)
        prefetch_num_workers = getattr(self.config, "sft_prefetch_num_workers", 4)
        seed = getattr(self.config, "seed", 42)
        task_type = getattr(self.config, "task_type", "causal_lm")
        classification_sentinel_token_id = (
            _resolve_classification_sentinel_token_id(self._tokenizer) if task_type == "seq_cls" else None
        )

        dataset_options = _resolve_sft_dataset_options(self.config, self._logger)
        self._dataset = _create_sft_train_dataset(
            self.config,
            tokenizer=self._tokenizer,
            processor_pool=self._processor_pool,
            prefetch_buffer_size=prefetch_buffer_size,
            prefetch_chunk_size=prefetch_chunk_size,
            prefetch_num_workers=prefetch_num_workers,
            pad_token_ids=pad_token_ids,
            task_type=task_type,
            classification_sentinel_token_id=classification_sentinel_token_id,
            image_preprocess_on_rank=getattr(self.config, "sft_image_preprocess_on_rank", False),
            **dataset_options,
        )
        n_avail = len(self._dataset)
        self._train_size = n_avail

        eval_prompt_data = build_named_prompt_data_configs(getattr(self.config, "eval_prompt_data", None))
        eval_size_arg = getattr(self.config, "eval_size", None)
        if eval_size_arg is not None:
            # Randomize the split once with a fixed seed. Each epoch reshuffles
            # only the resulting train row IDs; eval membership stays fixed.
            train_indices, eval_indices = resolve_sft_split_indices(n_avail, eval_size_arg, seed)
            self._train_size = len(train_indices)
            n_eval = len(eval_indices)
            if n_eval == 0:
                self._logger.warning(
                    f"--eval-size {eval_size_arg} resolves to 0 samples on a dataset of size {n_avail}; "
                    "eval will be skipped."
                )
            else:
                self._eval_indices = eval_indices
                restrict_training_indices = getattr(self._dataset, "restrict_training_indices", None)
                get_batch_by_indices = getattr(self._dataset, "get_batch_by_indices", None)
                if not callable(restrict_training_indices) or not callable(get_batch_by_indices):
                    raise TypeError(
                        "--eval-size requires the SFT dataset to implement restrict_training_indices(indices) "
                        "and get_batch_by_indices(indices) for a deterministic random split."
                    )
                # ms-swift consumes one RandomState draw for train/test split
                # before drawing the persistent train dataset-shuffle seed.
                restrict_training_indices(train_indices, dataset_seed_offset=1)
                self._logger.info(
                    f"--eval-size randomly held out {n_eval} samples with seed={seed}; "
                    f"train pool size now {self._train_size}."
                )
        elif eval_prompt_data:
            eval_input_key = getattr(self.config, "eval_input_key", None) or self.config.input_key
            eval_label_key = getattr(self.config, "eval_label_key", None) or self.config.label_key
            eval_tool_key = getattr(self.config, "eval_tool_key", None) or self.config.tool_key
            # Eval is small + runs every `eval_interval`; disable prefetch so
            # we don't consume worker threads idly between eval rounds.
            if is_preference_mode(self.config):
                self._eval_dataset = PreferenceStreamingDataset(
                    path=[d.path for d in eval_prompt_data],
                    tokenizer=self._tokenizer,
                    prompt_key=eval_input_key,
                    chosen_key=self.config.preference_chosen_key,
                    rejected_key=self.config.preference_rejected_key,
                    metadata_key=self.config.metadata_key,
                    source_name="+".join(d.name for d in eval_prompt_data),
                    max_length=self.config.preference_max_length,
                    max_completion_length=self.config.preference_max_completion_length,
                    pair_capacity=dataset_options["capacity"],
                    oversize_strategy=dataset_options["oversize_strategy"],
                    oversize_custom_fn=dataset_options["oversize_custom_fn"],
                    seed=seed,
                    prefetch_max_cached=0,
                    apply_chat_template_kwargs=getattr(self.config, "apply_chat_template_kwargs", None),
                )
            else:
                self._eval_dataset = SFTStreamingDataset(
                    path=[d.path for d in eval_prompt_data],
                    tokenizer=self._tokenizer,
                    processor_pool=self._processor_pool,
                    capacity=dataset_options["capacity"],
                    prompt_key=eval_input_key,
                    label_key=eval_label_key,
                    multimodal_keys=self.config.multimodal_keys,
                    conversation_key_map=getattr(self.config, "conversation_key_map", None),
                    metadata_key=self.config.metadata_key,
                    tool_key=eval_tool_key,
                    system_prompt=self.config.system_prompt,
                    source_name="+".join(d.name for d in eval_prompt_data),
                    seed=seed,
                    prefetch_max_cached=0,
                    pad_token_ids=pad_token_ids,
                    oversize_strategy=dataset_options["oversize_strategy"],
                    oversize_custom_fn=dataset_options["oversize_custom_fn"],
                    invalid_multimodal_strategy=dataset_options["invalid_multimodal_strategy"],
                    apply_chat_template_kwargs=getattr(self.config, "apply_chat_template_kwargs", None),
                    training_mode=getattr(self.config, "sft_training_mode", "sft"),
                    cpt_template=getattr(self.config, "sft_cpt_template", "raw"),
                    require_response=task_type != "seq_cls",
                    task_type=task_type,
                    num_labels=getattr(self.config, "num_labels", None),
                    problem_type=getattr(self.config, "problem_type", "single_label_classification"),
                    classification_sentinel_token_id=classification_sentinel_token_id,
                    loss_last_turn_only=getattr(self.config, "sft_loss_last_turn_only", False),
                    loss_ignore_empty_think=getattr(self.config, "sft_ignore_empty_think", False),
                    loss_mask_reasoning=getattr(self.config, "sft_mask_reasoning", False),
                    image_preprocess_on_rank=getattr(self.config, "sft_image_preprocess_on_rank", False),
                )

        if getattr(self.config, "greedy_fill", False):
            from relax.engine.sft.packed_producer import PackedSFTProducer

            if not isinstance(self._dataset, streaming_dataset.SFTStreamingDataset):
                raise ValueError("greedy_fill requires SFTStreamingDataset")
            self._packing = PackedSFTProducer.from_config(self.config)
        if isinstance(self._dataset, streaming_dataset.SFTStreamingDataset):
            restore_data_state(self.config, self._dataset, self.step, self._train_size, packing=self._packing)
            return

        # Preserve custom dataset positioning contracts.
        if self._train_size > 0:
            consumed = self.step * self.config.global_batch_size
            start_epoch = consumed // self._train_size
            position = consumed % self._train_size
        else:
            start_epoch, position = 0, 0
        self._dataset.shuffle(start_epoch, position=position)

    async def _wait_for_partition_drained(self, partition_id: str, timeout_sec: float | None = None) -> bool:
        """Backpressure: hold off until the consumer has cleared ``partition_id``
        from TQ. Used both for train-step gating and for serial eval-chunk push.

        TQ storage is sized for one step (max_staleness=0); pushing a new
        partition before the previous one drains overflows the buffer.

        Returns ``True`` if the partition drained, ``False`` if ``timeout_sec``
        elapsed first (only meaningful when a timeout is provided).
        """
        deadline = None if timeout_sec is None else asyncio.get_event_loop().time() + timeout_sec
        while not self._stop_event.is_set():
            partitions = await self.data_system_client.async_get_partition_list()
            if partitions is None and getattr(self, "_packing", None) is not None:
                raise RuntimeError("Cannot confirm packing completion without a partition list")
            if partitions is None or partition_id not in partitions:
                return True
            if deadline is not None and asyncio.get_event_loop().time() >= deadline:
                return False
            await asyncio.sleep(1)
        return False

    async def _wait_for_buffer_capacity(self) -> None:
        """Backpressure for the next train PUT.

        Holds off until the number of in-flight train partitions (``sft_<N>``)
        is strictly less than ``max_staleness + 1``, i.e. there is room for
        one more without overflowing the TQ buffer.  TQ total storage is
        sized as ``rollout_batch_size * (max_staleness + 1) * n_samples_per_prompt``
        in ``controller._initialize_data_system``, so this ceiling and the
        actual storage capacity stay in lockstep.

        With ``max_staleness=0`` the ceiling is 1, which reproduces the
        original "wait for previous partition to drain" behavior.  With
        ``max_staleness>0`` the producer can run up to ``max_staleness``
        steps ahead of the consumer, hiding consumer compute behind the
        producer's audio I/O pipeline.

        Eval partitions (``sft_eval_*``) are excluded from the in-flight
        count: they are pushed and drained synchronously by
        ``_maybe_produce_eval`` and do not consume the train backpressure
        budget.

        Bounded by ``--sft-tq-timeout-minutes`` (falls back to
        ``--distributed-timeout-minutes``): if the consumer dies, the
        producer raises ``TimeoutError`` instead of spinning forever.
        """
        if self.step == 0:
            return
        max_in_flight = self.config.max_staleness + 1
        timeout_sec = float(getattr(self.config, "sft_tq_timeout_minutes", None) or 30) * 60.0
        loop = asyncio.get_event_loop()
        deadline = loop.time() + timeout_sec
        directory = control_directory(self.config)
        marker = directory / "training-paused" if directory else None
        wait_count = 0
        while not self._stop_event.is_set():
            if marker and marker.exists():
                paused = loop.time()
                while marker.exists() and not self._stop_event.is_set():
                    await asyncio.sleep(1)
                deadline += loop.time() - paused
                continue
            partitions = await self.data_system_client.async_get_partition_list()
            if partitions is None:
                return
            in_flight = _sft_train_partitions_in_flight(partitions)
            if in_flight < max_in_flight:
                if wait_count > 0:
                    self._logger.info(
                        f"SFT producer step {self.step}: TQ buffer freed after {wait_count}s "
                        f"(in_flight={in_flight}/{max_in_flight})"
                    )
                return
            if loop.time() >= deadline:
                raise TimeoutError(
                    f"SFT producer step {self.step}: TQ buffer stuck for "
                    f">{timeout_sec:.0f}s (in_flight={in_flight}/{max_in_flight}, "
                    f"partitions={partitions}); consumer likely dead. Raise "
                    f"--sft-tq-timeout-minutes if this is a slow consumer."
                )
            if wait_count % 60 == 0:
                self._logger.info(
                    f"SFT producer step {self.step}: TQ buffer full "
                    f"(in_flight={in_flight}/{max_in_flight}, partitions={partitions}); waited {wait_count}s"
                )
            wait_count += 1
            await asyncio.sleep(1)

    def _maybe_print_first_sample(self, samples: list[ProcessedSample]) -> None:
        if self.step != 0 or not samples:
            return
        s = samples[0]
        if isinstance(s, ProcessedPreferencePair):
            self._logger.info(
                "First preference pair id=%s chosen_length=%s rejected_length=%s",
                s.pair_id,
                s.chosen_total_length,
                s.rejected_total_length,
            )
            return
        try:
            loss_mask = s.loss_mask
            if s.classification_label is not None:
                loss_mask = F.pad(loss_mask, (s.total_length - 2, 1), value=0)
                self._logger.info(f"First classification sample label: {s.classification_label.tolist()}")
            print_first_sample(
                step=self.step,
                sample_idx=s.source_idx,
                input_ids=s.tokens,
                loss_mask=loss_mask,
                multimodal_train_inputs=s.multimodal_train_inputs,
                tokenizer=self._tokenizer,
            )
        except Exception as exc:
            self._logger.warning(f"print_first_sample failed: {exc}")

    async def _produce_packed_step(self, partition_id: str) -> None:
        producer = self._packing
        samples, batch, metadata = await producer.prepare(
            self._dataset,
            self.step,
            force_multimodal_field=self.config.multimodal_keys is not None,
            force_image_refs_field=getattr(self.config, "sft_image_preprocess_on_rank", False),
        )
        save_data_state(self.config, self._dataset, self.step + 1, self._train_size, samples, packing=producer)
        self._maybe_print_first_sample(samples)
        payload = _sft_storage_payload(batch, metadata, getattr(self.data_system_client, "storage_manager", None))
        await self.data_system_client.async_put(partition_id=partition_id, is_last=True, **payload)
        await self._maybe_produce_eval(self.step + 1)
        # Actor clears the partition only after successful training. Sampler fetch is not an ack.
        timeout = float(self.config.sft_tq_timeout_minutes or 30) * 60
        if not await self._wait_for_partition_drained(partition_id, timeout_sec=timeout):
            if self._stop_event.is_set():
                return
            raise TimeoutError(f"Unacknowledged packing step {partition_id}")
        packs = [p for rank in producer.issued.ranks for p in rank]
        sizes = [p.physical_tokens for p in packs]
        producer.acknowledge()
        self._logger.info(
            "[greedy_fill] step=%s window=%s documents=%s packs=%s valid=%s physical=%s min=%s max=%s pending=%s",
            self.step,
            producer.stream.plan.window_docs,
            len(samples),
            len(packs),
            sum(p.valid_tokens for p in packs),
            sum(p.physical_tokens for p in packs),
            min(sizes),
            max(sizes),
            len(producer.stream.pending),
        )
        self.step += 1

    async def _produce_one_step(self) -> None:
        batch_producers = getattr(self, "_batch_producers", [])
        assert batch_producers or (self._dataset is not None and self._tokenizer is not None)
        step_started = time.monotonic()
        await self._wait_for_buffer_capacity()
        waited_s = time.monotonic() - step_started
        if self._train_size == 0:
            raise RuntimeError("SFT train pool is empty (check --eval-size relative to dataset size).")

        partition_ids = sft_partition_ids(self.config, self.step)
        num_shards = len(partition_ids)
        if getattr(self, "_packing", None) is not None:
            if num_shards != 1 or batch_producers:
                raise ValueError("Sealed SFT requires a single producer partition")
            await self._produce_packed_step(partition_ids[0])
            return
        if batch_producers:
            if len(batch_producers) != num_shards:
                raise RuntimeError(
                    f"SFT remote producer shard count mismatch: actors={len(batch_producers)}, "
                    f"partitions={num_shards}."
                )
            payloads = await _ray_get_many_async(
                [
                    producer.produce_partition.remote(
                        self.step,
                        partition_id,
                        self.config.global_batch_size,
                        self.config.multimodal_keys is not None,
                    )
                    for producer, partition_id in zip(batch_producers, partition_ids, strict=True)
                ]
            )
            crossed_epoch = any(bool(payload["crossed_epoch"]) for payload in payloads)
            current_epoch = max(payload.get("epoch") or 0 for payload in payloads)
            if crossed_epoch:
                self._logger.info(f"SFT step {self.step}: epoch boundary crossed (epoch={current_epoch})")
            await self._maybe_produce_eval(self.step + 1)
            self.step += 1
            return

        assert self._dataset is not None
        # When prefetch is on, get_batch_async delegates to the sync prefetch
        # path (already parallel via background threads). When prefetch is off,
        # it parallelises multimodal preprocess via asyncio.gather over the pool.
        batch_started = time.monotonic()
        samples, crossed_epoch = await self._dataset.get_batch_async(self.config.global_batch_size)
        batch_s = time.monotonic() - batch_started
        if len(samples) != self.config.global_batch_size:
            raise RuntimeError(
                f"SFT step {self.step}: dataset returned {len(samples)}/{self.config.global_batch_size} samples "
                "after bounded refill attempts. Refusing to push a partial TQ partition because the Megatron "
                "consumer requires a full global batch. Check invalid-multimodal and oversize skip warnings."
            )
        if isinstance(self._dataset, streaming_dataset.SFTStreamingDataset):
            save_data_state(self.config, self._dataset, self.step + 1, self._train_size, samples)
        self._maybe_print_first_sample(samples)
        put_started = time.monotonic()
        for partition_id, shard_samples in zip(
            partition_ids,
            _split_sft_samples_for_shards(samples, num_shards),
            strict=True,
        ):
            payload = _prepare_sft_tq_payload(
                shard_samples,
                force_multimodal_field=self.config.multimodal_keys is not None,
                force_image_refs_field=getattr(self.config, "sft_image_preprocess_on_rank", False),
                storage_manager=getattr(self.data_system_client, "storage_manager", None),
            )
            await self.data_system_client.async_put(partition_id=partition_id, **payload)
        # The consumer's ``per_rank_fetch_time`` converges to this cadence once the
        # producer is the pacer, so keep the split visible per step.
        self._logger.info(
            f"SFT producer step {self.step}: {len(samples)} samples — wait {waited_s:.1f}s, "
            f"batch {batch_s:.1f}s ({batch_s / max(1, len(samples)) * 1000:.0f} ms/sample, "
            f"pool={_PRODUCER_POOL_SIZE}), put {time.monotonic() - put_started:.1f}s"
        )
        if crossed_epoch:
            self._logger.info(
                f"SFT step {self.step}: epoch boundary crossed (epoch={self._dataset.index_manager.current_epoch})"
            )
        await self._maybe_produce_eval(self.step + 1)
        self.step += 1

    def _build_eval_batches(self) -> list[ProcessedSample] | None:
        """Render the entire eval set in deterministic index order.

        Returns None when eval is not configured.
        """
        if self._eval_indices is not None:
            assert self._dataset is not None
            if type(self._dataset) is streaming_dataset.SFTStreamingDataset:
                return self._dataset.get_batch_by_indices(self._eval_indices, collect_metric_groups=False)
            return self._dataset.get_batch_by_indices(self._eval_indices)
        if self._eval_dataset is not None:
            return self._eval_dataset.get_batch_in_order(0, len(self._eval_dataset))
        return None

    async def _maybe_produce_eval(self, completed_steps: int) -> None:
        """Push eval partitions keyed by completed optimizer-step count when
        due, chunked into ``global_batch_size`` pieces and serially drained.

        TQ per-partition storage is sized for ``global_batch_size`` (one train
        step). Pushing the entire eval set at once overflows the buffer when
        the eval pool is larger than one batch. Instead we slice the rendered
        batch into N chunks, embed N in each partition name so the consumer can
        discover it, and push-then-wait-for-drain serially. Eval blocks the
        producer here, but only on eval steps.
        """
        if not should_run_sft_eval(self.config, completed_steps):
            return
        samples = self._build_eval_batches()
        if samples is None:
            return
        if not samples:
            raise RuntimeError(
                f"Eval @ completed_steps={completed_steps}: source produced 0 valid samples. "
                "Refusing to skip the eval push because "
                "the Megatron consumer is waiting for an eval partition. Check invalid-multimodal and oversize "
                "skip warnings."
            )
        # Causal eval zero-masks padding because its consumer requests a fixed
        # batch size. Preference eval uses actual partial-chunk sizes and
        # must preserve every evaluation pair without padding.
        gbs = self.config.global_batch_size
        n_original = len(samples)
        preference_mode = is_preference_mode(self.config)
        is_classification = getattr(self.config, "task_type", "causal_lm") == "seq_cls"
        sample_weights = None
        if is_classification:
            n_chunks = (n_original + gbs - 1) // gbs
            pad_count = n_chunks * gbs - n_original
            if pad_count:
                samples = list(samples) + [samples[i % n_original] for i in range(pad_count)]
            sample_weights = [1.0] * n_original + [0.0] * pad_count
            self._logger.info(
                f"Classification eval @ step {self.step}: {n_original} real samples, "
                f"{pad_count} zero-weight padding samples, {n_chunks} chunk(s)."
            )
        elif not preference_mode:
            pad_count = (-n_original) % gbs
            if pad_count:
                shortest = min(samples, key=lambda sample: sample.total_length)
                padding = replace(
                    shortest,
                    loss_mask=shortest.loss_mask.new_zeros(shortest.loss_mask.shape),
                    pre_shifted_labels=(
                        shortest.pre_shifted_labels.new_full(shortest.pre_shifted_labels.shape, -100)
                        if shortest.pre_shifted_labels is not None
                        else None
                    ),
                )
                samples = list(samples) + [padding] * pad_count
            self._logger.info(
                f"Causal eval @ completed_steps={completed_steps}: {n_original} real samples, "
                f"{pad_count} zero-mask padding samples."
            )

        if preference_mode:
            backend_batch, preference_custom_meta = pack_preference_pairs_for_tq(samples)
        else:
            backend_batch = pack_samples_for_tq(
                samples,
                force_multimodal_field=self.config.multimodal_keys is not None,
                force_image_refs_field=getattr(self.config, "sft_image_preprocess_on_rank", False),
                sample_weights=sample_weights,
            )
            preference_custom_meta = None
        assert backend_batch is not None
        row_key = "pair_ids" if is_preference_mode(self.config) else "tokens"
        n_samples = len(backend_batch[row_key])

        # Drain all train shards before eval takes the queue capacity.
        if completed_steps > 0:
            for partition_id in sft_partition_ids(self.config, completed_steps - 1):
                await self._wait_for_partition_drained(partition_id)

        chunk_size = self.config.global_batch_size
        # Preference eval uses actual chunk sizes; causal-LM uses full chunks
        # and classification pads with zero-weight rows. The consumer's
        # `_get_data_from_transfer_queue` calls `tq.get_meta(batch_size=...)`
        # which returns size=0 when the partition has fewer than batch_size
        # samples, so a partial last chunk would never be marked consumed and
        # the actor's `while not all_consumed` loop would spin forever (it
        # already burned a full eval round in the wild — see the
        # `[get_data_profile] samples=0` log spam).
        if preference_mode:
            from relax.engine.sft.eval.preference import preference_eval_chunk_sizes, preference_eval_local_batch_sizes

            chunk_sizes = preference_eval_chunk_sizes(n_samples, chunk_size)
            preference_eval_local_batch_sizes(
                chunk_sizes,
                int(getattr(self.config, "data_parallel_size", 1)),
            )
            n_chunks = len(chunk_sizes)
        else:
            n_chunks = n_samples // chunk_size
            chunk_sizes = [chunk_size] * n_chunks
        if n_chunks == 0:
            raise RuntimeError(
                f"Eval @ completed_steps={completed_steps}: eval pool of {n_samples} samples is smaller than "
                f"global_batch_size ({chunk_size}); cannot push the full partition expected by the consumer."
            )
        # Per-chunk drain timeout. If consumers crash mid-eval (the actor's
        # try/except swallows the failure), the producer would otherwise spin
        # on _wait_for_partition_drained forever and starve the next train
        # step. On timeout we clear our own pending chunk and bail.
        chunk_drain_timeout = float(getattr(self.config, "sft_eval_chunk_drain_timeout_sec", 600.0))
        self._logger.info(
            f"Eval @ completed_steps={completed_steps}: pushing {sum(chunk_sizes)} samples "
            f"in {n_chunks} chunk(s) of {chunk_size}."
        )
        offset = 0
        for chunk_idx, current_chunk_size in enumerate(chunk_sizes):
            s = offset
            e = s + current_chunk_size
            offset = e
            chunk = {k: v[s:e] for k, v in backend_batch.items()}
            prefix = f"sft_eval_{completed_steps}_n{n_chunks}"
            if preference_mode:
                prefix += f"_p{n_samples}"
            partition_id = f"{prefix}_{chunk_idx}"
            await self.data_system_client.async_put(
                data=dict_to_tensordict(chunk, batch_size=len(chunk[row_key])),
                partition_id=partition_id,
                custom_meta=(
                    preference_custom_meta[s:e]
                    if preference_custom_meta is not None
                    else [{"total_lengths": int(length)} for length in chunk["total_lengths"]]
                ),
            )
            drained = await self._wait_for_partition_drained(partition_id, timeout_sec=chunk_drain_timeout)
            if not drained:
                self._logger.warning(
                    f"Eval @ completed_steps={completed_steps}: chunk {chunk_idx}/{n_chunks} "
                    f"({partition_id}) did not drain "
                    f"within {chunk_drain_timeout}s; aborting eval push and clearing TQ."
                )
                await self.data_system_client.async_clear_partition(partition_id=partition_id)
                return

    async def run(self) -> None:
        if self._run_task is not None or self._stop_event.is_set():
            return
        if self._init_task is None:
            self._init_task = asyncio.create_task(asyncio.to_thread(self._init_data_pipeline))
        # Requests may overlap or be cancelled while the initialization thread
        # is still running. Share its outcome and keep ownership until stop().
        await asyncio.shield(self._init_task)
        if self._run_task is None and not self._stop_event.is_set():
            self._run_task = asyncio.create_task(self._async_run())

    async def _async_run(self) -> None:
        try:
            while self.step < self.config.num_rollout and not self._stop_event.is_set():
                await self._produce_one_step()
        except Exception as exc:
            error_msg = f"SFT producer crashed at step {self.step}: {type(exc).__name__}: {exc!s}"
            self._logger.exception(error_msg)
            # SFT producer failures are deterministic by nature — data schema
            # mismatches, malformed rows, alignment errors. Restarting the
            # replica reads the same data and crashes again. Mark fatal so
            # the controller exits immediately instead of grinding through
            # ~12 service restarts before _global_restart hits its limit.
            self.healthy.report_error.remote("sft", error_msg, fatal=True)
            raise

    async def stop(self) -> None:
        self._stop_event.set()
        if self._init_task is not None:
            try:
                await asyncio.shield(self._init_task)
            except Exception as exc:
                self._logger.warning(f"SFT initialization failed before shutdown: {exc}")
        for producer in getattr(self, "_batch_producers", []):
            try:
                await _ray_get_many_async([producer.stop.remote()])
            except Exception as exc:
                self._logger.warning(f"SFT remote batch producer stop failed: {exc}")
        self._batch_producers = []
        if self._dataset is not None:
            self._dataset.stop()
        if self._eval_dataset is not None:
            self._eval_dataset.stop()
        if self._run_task:
            await self._run_task
