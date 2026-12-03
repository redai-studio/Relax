# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU rollout generation, evaluation and data transfer."""

from __future__ import annotations

import asyncio
from typing import Any

from relax.engine.rollout.base_types import call_rollout_fn
from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function
from relax.utils.reload_utils import ReloadableMixin
from relax.utils.s3_model_loader import prepare_model_maybe_update_args
from relax.utils.training.train_dump_utils import save_debug_rollout_data


logger = get_logger(__name__)


class RolloutWorkload(ReloadableMixin):
    """Generation, evaluation and data plumbing for one rollout role.

    ``ReloadableMixin`` resolves ``ReloadScope.ROLLOUT_MANAGER`` attributes on
    this object, so the reloadable rollout/eval/reward functions live here
    rather than next to the engine pool.
    """

    def __init__(self, args, data_source: Any, data_system_client: Any) -> None:
        self.args = args
        self.data_source = data_source
        self.data_system_client = data_system_client

        logger.info(f"import {args.rollout_function_path} as generate_rollout function.")
        logger.info(f"import {args.eval_function_path} as eval_generate_rollout function.")
        self.generate_rollout = load_function(args.rollout_function_path)
        self.eval_generate_rollout = load_function(args.eval_function_path)

        self.rollout_id = -1
        self.train_parallel_config: dict | None = None
        self._dynamic_global_batch_size = None
        self._tokenizer = None  # Lazy-initialized tokenizer for debug data saving

    # ----------------------------- data source -----------------------------

    def get_num_rollout_per_epoch(self) -> int:
        import ray

        assert self.args.rollout_global_dataset
        return ray.get(self.data_source.lengths.remote()) // self.args.rollout_batch_size

    async def save(self, rollout_id) -> None:
        await self.data_source.save.remote(rollout_id)

    async def load(self, rollout_id=None) -> None:
        try:
            await self.data_source.load.remote(rollout_id)
        except Exception as e:
            logger.warning(f"Failed to load data source: {e}")

    # ------------------------------ generation -----------------------------

    def get_dynamic_global_batch_size(self):
        """Return the actual sample count from the last rollout step.

        Used by training side to compute correct batch_size for TQ fetch when
        use_dynamic_global_batch_size is enabled.
        """
        assert self._dynamic_global_batch_size is not None, (
            "get_dynamic_global_batch_size called before first generate()"
        )
        return self._dynamic_global_batch_size

    async def generate(self, rollout_id) -> None:
        self.rollout_id = rollout_id
        output = await asyncio.to_thread(
            call_rollout_fn,
            self.generate_rollout,
            self.args,
            rollout_id,
            self.data_source,
            self.data_system_client,
            evaluation=False,
        )
        if self.args.partial_rollout and self.args.use_dynamic_global_batch_size:
            self._dynamic_global_batch_size = len(
                {sample.index for sample_group in output.samples for sample in sample_group}
            )

    async def eval(self, rollout_id) -> None:
        from relax.distributed.ray.rollout import _log_eval_rollout_data

        # TODO: add fault tolerance to eval
        result = await asyncio.to_thread(
            call_rollout_fn,
            self.eval_generate_rollout,
            self.args,
            rollout_id,
            self.data_source,
            self.data_system_client,
            evaluation=True,
        )
        data = result.data
        if self.args.save_debug_rollout_data is not None:
            save_debug_rollout_data(self.args, data, rollout_id, evaluation=True, tokenizer=self.tokenizer)
        _log_eval_rollout_data(rollout_id, self.args, data, result.metrics)

    # ------------------------------ debug dump -----------------------------

    @property
    def tokenizer(self):
        """Lazy-initialized tokenizer for debug data saving."""
        if self._tokenizer is None:
            try:
                from relax.utils.data.processing_utils import load_tokenizer

                prepare_model_maybe_update_args(self.args, completeness="metadata")
                self._tokenizer = load_tokenizer(self.args.hf_checkpoint, trust_remote_code=True)
                logger.info(f"Loaded tokenizer from {self.args.hf_checkpoint}")
            except Exception as e:
                logger.warning(f"Failed to load tokenizer: {e}")
        return self._tokenizer

    def set_train_parallel_config(self, config: dict) -> None:
        self.train_parallel_config = config
