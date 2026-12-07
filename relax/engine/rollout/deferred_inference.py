# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Stage rollout batches and publish them after deferred scoring.

After generation drains, each batch runs its configured GenRM and OPD teacher
stages. Token selections that require student scores get a follow-up pass on
the student before publication.
"""

import asyncio
import copy
import math
from typing import Any
from uuid import uuid4

from relax.engine.rollout.deferred import seal_batch, validate_scored_batch
from relax.engine.rollout.scoring_validation import normalize_masked_scoring_fields, validate_scoring_fields
from relax.utils.async_utils import run_sync_to_completion
from relax.utils.logging_utils import get_logger
from relax.utils.types import Sample


logger = get_logger(__name__)


def deferred_opd_active(args: Any) -> bool:
    """Whether this step stages OPD scoring instead of running it inline."""
    from relax.engine.inference.phase_plans import deferred_opd_enabled
    from relax.engine.rollout.on_policy_distillation import is_opd_enabled

    if not is_opd_enabled(args):
        return False
    return deferred_opd_enabled(args)


def _managed_genrm_scoring(args: Any) -> bool:
    from relax.engine.inference.phase_plans import deferred_genrm_enabled

    return getattr(args, "_inference_phase_coordinator", None) is not None and deferred_genrm_enabled(args)


class DeferredInferenceSession:
    """Stage batches during a rollout step, score and publish them after it."""

    def __init__(
        self,
        args: Any,
        rollout_id: int,
        data_system_client: Any,
        opd_manager: Any,
        *,
        publish: Any,
        encode_multimodal_inputs: Any = None,
    ) -> None:
        self.args = args
        self.rollout_id = rollout_id
        self.data_system_client = data_system_client
        self.opd_manager = opd_manager
        self._publish = publish
        self._encode_multimodal_inputs = encode_multimodal_inputs
        self._vocab_size = getattr(args, "vocab_size", None)
        if opd_manager is not None and getattr(opd_manager, "is_topk", False):
            # Use the real output vocabulary, never Megatron's padded size.
            from relax.utils.misc import get_hf_config

            model_config = get_hf_config(args.hf_checkpoint)
            model_config = getattr(model_config, "text_config", model_config)
            self._vocab_size = int(model_config.vocab_size)
            if self._vocab_size <= 0:
                raise ValueError("Deferred OPD requires a positive vocabulary size")
        self._flush_task: asyncio.Task | None = None
        self.attempt_id = uuid4().hex
        self._staged: list[tuple[str, Any, list[Sample], int, int, bool]] = []
        fields = opd_manager.schema_opd_transfer_data() if opd_manager is not None else ()
        # Generation already populated rollout_log_probs.
        self._required = tuple(field for field in fields if field != "rollout_log_probs")

    @classmethod
    def maybe_create(
        cls,
        args: Any,
        rollout_id: int,
        data_system_client: Any,
        opd_manager: Any,
        *,
        publish: Any,
        encode_multimodal_inputs: Any = None,
    ) -> "DeferredInferenceSession | None":
        from relax.engine.inference.phase_plans import manual_genrm_hook_enabled

        if not (
            _managed_genrm_scoring(args)
            or manual_genrm_hook_enabled(args)
            or (opd_manager is not None and deferred_opd_active(args))
        ):
            return None
        logger.info(f"Deferred scoring active for rollout {rollout_id}: batches publish after scoring")
        return cls(
            args,
            rollout_id,
            data_system_client,
            opd_manager,
            publish=publish,
            encode_multimodal_inputs=encode_multimodal_inputs,
        )

    # ------------------------------------------------------------------
    # Staging.
    # ------------------------------------------------------------------
    async def transfer(
        self,
        args: Any,
        batch_samples: Any,
        batch_count: int,
        rollout_id: int,
        data_system_client: Any,
        is_last: bool = False,
        scoring_ids: Any = None,
    ) -> None:
        """Stand in for ``transfer_batch_to_data_system`` and stage instead.

        Keeps the helper's signature so the step's publication points do not
        have to know whether scoring is deferred. ``scoring_ids`` follows the
        flattened sample order when training indices are not unique.
        """
        del args, data_system_client
        flat = _flatten(batch_samples) if batch_samples else []
        if not flat:
            self._stage_empty_batch(batch_count, rollout_id, is_last)
            return
        batch_id = f"{rollout_id}:{batch_count}:{len(self._staged)}"
        self._staged.append((batch_id, batch_samples, flat, batch_count, rollout_id, is_last, scoring_ids))
        logger.info(f"Staged deferred batch {batch_id} with {len(flat)} samples; publication waits for scoring")

    def _stage_empty_batch(self, batch_count: int, rollout_id: int, is_last: bool) -> None:
        """Keep an empty batch's end-of-stream marker; there is nothing else to
        stage.

        A streaming partition only closes on ``is_last``. The last staged batch
        of the same rollout publishes last, so it carries the marker instead.
        """
        if not is_last:
            logger.warning(
                f"Deferred scoring got an empty batch {batch_count} for rollout {rollout_id}; nothing staged"
            )
            return
        for index in range(len(self._staged) - 1, -1, -1):
            staged = self._staged[index]
            if staged[4] == rollout_id:
                self._staged[index] = (*staged[:5], True, *staged[6:])
                logger.warning(
                    f"Deferred scoring got an empty last batch {batch_count} for rollout {rollout_id}; "
                    f"batch {staged[0]} now closes the partition"
                )
                return
        raise RuntimeError(
            f"Deferred scoring got an empty last batch {batch_count} for rollout {rollout_id} with no staged batch "
            f"to close train_{rollout_id}; a streaming trainer will wait for an end-of-stream that never comes"
        )

    # ------------------------------------------------------------------
    # Flush.
    # ------------------------------------------------------------------
    async def cancel(self) -> None:
        self._staged.clear()
        if self._flush_task is not None:
            self._flush_task.cancel()
            await asyncio.gather(self._flush_task, return_exceptions=True)

    async def flush(self) -> None:
        self._flush_task = asyncio.create_task(self._flush())
        try:
            await self._flush_task
        finally:
            self._flush_task = None

    async def _flush(self) -> None:
        """Score and publish every staged batch, in the order it was staged.

        Raises when a batch cannot be published: a rollout step that silently
        dropped part of its data would leave the trainer waiting for rows that
        are never coming.
        """
        staged, self._staged = self._staged, []
        if not staged:
            return
        sealed = [seal_batch(batch[2], batch[6]) for batch in staged]
        try:
            await self._score_round(staged)
        except Exception as exc:
            raise RuntimeError(f"Deferred scoring did not publish: {exc}") from exc
        for batch, refs in zip(staged, sealed, strict=True):
            batch_id, payload, flat, batch_count, rollout_id, is_last, _ = batch
            identities = tuple(ref.identity for ref in refs)
            try:
                validate_scored_batch(refs, flat)
                for sample, identity in zip(flat, identities, strict=True):
                    validate_scoring_fields(
                        sample,
                        batch_id=batch_id,
                        sample_id=identity,
                        required_fields=self._required,
                        vocab_size=self._vocab_size,
                    )
                    normalize_masked_scoring_fields(sample)
            except Exception as exc:
                raise RuntimeError(f"Deferred scoring batch {batch_id} did not publish: {exc}") from exc

            operation_id = f"{len(self.attempt_id)}:{self.attempt_id}:deferred-opd:{batch_id}"
            try:
                confirmed_id = await self._publish(
                    self.args,
                    payload,
                    batch_count,
                    rollout_id,
                    self.data_system_client,
                    is_last=is_last,
                    operation_id=operation_id,
                )
            except Exception as exc:
                raise RuntimeError(f"Deferred batch {batch_id} publication outcome unknown") from exc
            if confirmed_id != operation_id:
                raise RuntimeError(f"Deferred batch {batch_id} publication was not confirmed")
            logger.info(f"Deferred batch {batch_id} published {len(flat)} samples after scoring")

    async def _score_round(self, staged: list[tuple]) -> None:
        """Run each shared scorer once, keeping per-batch scoring semantics."""
        from relax.engine.inference.phase_plans import PHASE_GENRM, PHASE_TEACHER
        from relax.engine.rollout.inference_phase import async_inference_phase

        if _managed_genrm_scoring(self.args):
            from relax.utils.misc import load_function

            path = getattr(self.args, "custom_reward_post_process_path", None)
            if path is None:
                raise RuntimeError("Deferred GenRM requires a reward post-process hook")
            scoring_args = copy.copy(self.args)
            scoring_args._managed_genrm_scoring_phase = True
            hook = load_function(path)
            async with async_inference_phase(self.args, PHASE_GENRM):
                for _, _, samples, *_ in staged:
                    rewards = await run_sync_to_completion(hook, scoring_args, samples)
                    if len(rewards) != len(samples):
                        raise ValueError("Deferred GenRM reward count differs from sealed batch")
                    for sample, reward in zip(samples, rewards, strict=True):
                        if not math.isfinite(float(reward)) or not math.isfinite(
                            float(sample.get_reward_value(self.args))
                        ):
                            raise ValueError(f"Deferred GenRM sample={sample.index} field=reward is not finite")
                        # Publication reads the cached reward without exporting it as training metadata.
                        if sample.metadata is None:
                            sample.metadata = {}
                        sample.metadata["_deferred_genrm_reward"] = reward
        if self.opd_manager is None or not deferred_opd_active(self.args):
            return
        async with async_inference_phase(self.args, PHASE_TEACHER):
            for batch_id, _, samples, *_ in staged:
                await self.opd_manager.prepare_teacher_inputs(samples)
                results = await self.opd_manager.score_teacher(samples)
                missing = sum(
                    not ok and int(sample.response_length or 0) > 0
                    for sample, ok in zip(samples, results, strict=True)
                )
                if missing:
                    raise ValueError(f"Deferred OPD batch {batch_id}: {missing} sample(s) were not scored")
        for _, _, samples, *_ in staged:
            if self.opd_manager.needs_student_prefill:
                await self.opd_manager.score_student_at_teacher(samples, None, self._encode_multimodal_inputs)
            self.opd_manager.assemble_transfer(samples)


def _flatten(batch_samples: Any) -> list[Sample]:
    """Flatten the caller's nesting without changing its order."""
    flat: list[Sample] = []
    stack: list[Any] = list(batch_samples) if isinstance(batch_samples, (list, tuple)) else [batch_samples]
    for item in stack:
        if isinstance(item, (list, tuple)):
            flat.extend(_flatten(item))
        else:
            flat.append(item)
    return flat


__all__ = [
    "DeferredInferenceSession",
    "deferred_opd_active",
]
