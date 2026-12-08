# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU rollout generation, evaluation and data transfer."""

from __future__ import annotations

import asyncio
import copy
import time
from typing import Any

import ray

from relax.core.node_group_affinity import with_control_plane_affinity
from relax.engine.rewards.async_eval import (
    DeferredReward,
    EvalJudgeError,
    EvalJudgeWorker,
    call_eval_with_deferred_rewards,
    eval_judge_errors,
)
from relax.engine.rollout.base_types import DatasetStateMismatchError, call_rollout_fn
from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function
from relax.utils.reload_utils import ReloadableMixin
from relax.utils.s3_model_loader import prepare_model_maybe_update_args
from relax.utils.training.train_dump_utils import save_debug_rollout_data


logger = get_logger(__name__)


class EvalJudgeMixin:
    async def submit_eval_result(self, rollout_id: int, result: Any, pending: list[DeferredReward]) -> None:
        """Record inline scores or enqueue captured judges from RL or SFT."""
        if pending:
            async with self._eval_judge_init_lock:
                if self._eval_judge is None:
                    self._eval_judge = await asyncio.to_thread(
                        lambda: EvalJudgeWorker.options(**with_control_plane_affinity(self.args)).remote(self.args)
                    )
            # Ray serializes the snapshot before returning the ObjectRef. Keep
            # result + pending together to preserve their shared Sample refs.
            ref = await asyncio.to_thread(self._eval_judge.score.remote, self.args, (result, pending))
            task = asyncio.create_task(self._finish_eval_judge(rollout_id, ref))
            self._eval_judge_tasks.add(task)
            task.add_done_callback(self._eval_judge_tasks.discard)
            logger.info(
                "Queued eval judge for rollout %s (%d pending evaluations)", rollout_id, len(self._eval_judge_tasks)
            )
            return
        self._record_eval_result(rollout_id, result)

    async def _finish_eval_judge(self, rollout_id: int, ref: Any) -> None:
        start = time.monotonic()
        try:
            result = await ref
            result.metrics = dict(result.metrics or {})
            result.metrics.update({"eval/async_judge": 1, "eval/async_judge_seconds": time.monotonic() - start})
            await asyncio.to_thread(self._record_eval_result, rollout_id, result)
        except Exception as exc:
            self._eval_judge_errors.append(f"rollout {rollout_id}: {exc}")
            logger.exception("Background eval judge failed for rollout %s", rollout_id)

    async def drain_eval_judges(
        self,
        eval_refs: list[ray.ObjectRef] | None = None,
        *,
        recovering: bool = False,
        generation_failed: bool = False,
    ) -> None:
        """Drain accepted evaluations and their judges."""
        submissions = {asyncio.ensure_future(ref) for ref in eval_refs or ()}
        generation_error = None
        try:
            while submissions or self._eval_judge_tasks:
                if getattr(self.args, "inference_recovery", False) and self._eval_judge_errors:
                    break
                done, _ = await asyncio.wait(
                    submissions | self._eval_judge_tasks,
                    timeout=0 if generation_failed and not recovering else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in done:
                    if task not in submissions:
                        task.result()
                        continue
                    submissions.remove(task)
                    error = task.exception()
                    if isinstance(error, EvalJudgeError):
                        raise error
                    if generation_error is None:
                        generation_error = error
                # Inspect all ready scores before returning a known generation failure.
                if not recovering and (generation_failed or generation_error is not None):
                    break
            if self._eval_judge_errors:
                raise EvalJudgeError("Eval judge failures: " + "; ".join(self._eval_judge_errors))
            if not recovering and generation_error is not None:
                raise generation_error
        finally:
            # Release this drain's local ObjectRef waiters. The accepted Ray calls keep running.
            for task in submissions:
                task.cancel()
            if submissions:
                await asyncio.gather(*submissions, return_exceptions=True)


class RolloutWorkload(EvalJudgeMixin, ReloadableMixin):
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

        self._eval_judge = None
        self._eval_judge_init_lock = asyncio.Lock()
        self._eval_judge_tasks: set[asyncio.Task] = set()
        self._eval_judge_errors: list[str] = []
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
            if isinstance(e, DatasetStateMismatchError) or (self.args.sampling_config or {}).get("algorithm") == "art":
                raise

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

    async def generate(self, rollout_id) -> bool | None:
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

        return output.partition_complete

    async def eval(self, rollout_id) -> None:
        try:
            result, pending = await asyncio.to_thread(
                call_eval_with_deferred_rewards,
                self.eval_generate_rollout,
                self.args,
                rollout_id,
                self.data_source,
                self.data_system_client,
            )
            with eval_judge_errors(getattr(self.args, "inference_recovery", False)):
                await self.submit_eval_result(rollout_id, result, pending)
        except EvalJudgeError as exc:
            # The drain can run before this submission's ObjectRef delivers the error.
            self._eval_judge_errors.append(f"rollout {rollout_id}: {exc}")
            raise

    def _record_eval_result(self, rollout_id: int, result: Any) -> None:
        from relax.distributed.ray.rollout import _log_eval_rollout_data

        data = result.data
        if self.args.save_debug_rollout_data is not None:
            save_debug_rollout_data(self.args, data, rollout_id, evaluation=True, tokenizer=self.tokenizer)
        args = self.args
        if args.loss_type == "sft":
            # SFT already supplies completed training steps, not RL batch IDs.
            args = copy.copy(args)
            args.wandb_always_use_train_step = False
            args.reward_key = args.eval_reward_key or args.reward_key
            args.n_samples_per_prompt = 1
        _log_eval_rollout_data(rollout_id, args, data, result.metrics)

    def _on_custom_reward_reloaded(self, module_path: str) -> None:
        if self._eval_judge is not None:
            ray.get(self._eval_judge.reload_custom_reward.remote(module_path))

    async def close(self) -> None:
        if self._eval_judge is not None:
            try:
                await asyncio.wait_for(self._eval_judge.close.remote(), timeout=10)
            finally:
                ray.kill(self._eval_judge)
                self._eval_judge = None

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
