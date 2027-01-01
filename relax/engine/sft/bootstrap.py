# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Controller-side offline training wiring helpers.

Extracted from ``relax/core/controller.py`` so the controller stays a thin
orchestrator. Three responsibilities:

* ``resolve_sft_num_rollout(config)`` — fill in ``config.num_rollout`` /
  ``config.num_rollout_per_epoch`` for offline training before any actor is
  launched. RL goes through ``placement_group.py`` after RolloutManager
  init, so it doesn't go through here.
* ``resolve_sft_algo_key(config)`` — single source of truth for the
  ``ALGOS`` lookup key, parallel to ``relax.core.registry.process_role``.
* ``validate_sft_resource(config)`` — fail-fast on a missing ``sft``
  entry in ``--resource``.
"""

from argparse import Namespace
from uuid import uuid4

from relax.engine.sft.runtime import is_i2i_sft, is_offline_mode, is_preference_mode, resolve_sft_eval_split
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def resolve_sft_algo_key(config: Namespace) -> str:
    """Pick the shared offline ``ALGOS`` key or advantage_estimator (RL).

    Same priority order as ``process_role`` in ``relax.core.registry`` so the
    ROLES set and the ALGOS dict stay consistent.
    """
    if is_offline_mode(config):
        return "sft"
    return config.advantage_estimator


def resolve_sft_num_rollout(config: Namespace) -> dict | None:
    """Fill in ``config.num_rollout`` (and ``num_rollout_per_epoch``) from
    offline data.

    Must run before any actor is launched. No-op for online RL.
    """
    if not is_offline_mode(config):
        return

    if is_i2i_sft(config):
        import math

        size = config.i2i_sft_config["dataset_size"]
        config.num_rollout_per_epoch = math.ceil(size / config.global_batch_size)
        if config.num_epoch is not None:
            steps = config.num_rollout_per_epoch * config.num_epoch
            config.num_rollout = min(config.num_rollout, steps) if config.num_rollout is not None else steps
        if config.num_rollout is None or config.num_rollout <= 0:
            raise ValueError("Image SFT requires positive --num-rollout or --num-epoch")
        # Shared by producer and training workers. A checkpoint restore must
        # not reuse unconsumed partitions from a previous Controller attempt.
        config._i2i_sft_attempt_id = uuid4().hex
        return

    custom_dataset_class_path = getattr(config, "custom_dataset_class_path", None)
    if custom_dataset_class_path:
        if config.num_rollout is None:
            raise ValueError("--loss-type sft with --custom-dataset-class requires --num-rollout.")
        if config.num_epoch is not None:
            logger.warning("--num-epoch is ignored with --custom-dataset-class; use --num-rollout instead.")
        config.num_rollout_per_epoch = None
        config.num_rollout_per_epoch_for_metrics = None
        assert config.num_rollout > 0
        return

    line_offsets_cache = {}
    config._sft_dataset_names = ()
    # Lazy import: pulling streaming dataset at module load would drag heavy
    # multimodal deps into every controller import.
    if is_preference_mode(config):
        from relax.engine.sft.dataset.preference import PreferenceStreamingDataset

        sizing_dataset = PreferenceStreamingDataset(
            path=config.prompt_data,
            prefetch_max_cached=0,
        )
    else:
        from relax.engine.sft.dataset.streaming import _build_reader

        sizing_dataset = _build_reader(config.prompt_data, pre_make_index=True, line_offsets_cache=line_offsets_cache)
        if getattr(config, "task_type", "causal_lm") == "causal_lm":
            config._sft_dataset_names = tuple(getattr(sizing_dataset, "names", ()))

    # Sized-only construction: no tokenizer/processor needed because we never
    # call get_batch — we just need len() to derive num_rollout.
    total_size = len(sizing_dataset)
    dataset_size, eval_size = resolve_sft_eval_split(total_size, getattr(config, "eval_size", None))
    if getattr(config, "greedy_fill", False):
        if not config.num_rollout or config.num_rollout <= 0 or not dataset_size:
            raise ValueError("Sealed SFT requires a positive --num-rollout and a nonempty training dataset")
        config.num_rollout_per_epoch = config.num_rollout_per_epoch_for_metrics = None
        config._sft_train_dataset_size = dataset_size
        return line_offsets_cache or None
    assert dataset_size >= config.rollout_batch_size, (
        f"Offline dataset size {dataset_size} < rollout_batch_size {config.rollout_batch_size}"
    )
    num_per_epoch, remainder = divmod(dataset_size, config.rollout_batch_size)
    config.num_rollout_per_epoch = num_per_epoch if remainder == 0 else None
    # Fractional epochs remain meaningful for progress reporting even when
    # there is no integer step interval suitable for epoch-boundary triggers.
    config.num_rollout_per_epoch_for_metrics = dataset_size / config.rollout_batch_size
    config._sft_train_dataset_size = dataset_size
    if config.num_epoch is not None:
        sample_count = dataset_size * config.num_epoch
        epoch_rollout = sample_count // config.rollout_batch_size
        if config.num_rollout is not None:
            limiting_option = (
                "both limits (equal)"
                if epoch_rollout == config.num_rollout
                else "--num-epoch"
                if epoch_rollout < config.num_rollout
                else "--num-rollout"
            )
            logger.warning(
                f"Both --num-epoch={config.num_epoch} and --num-rollout={config.num_rollout} are set for SFT. "
                f"The smaller limit wins: epoch-based limit = {dataset_size} training samples * "
                f"{config.num_epoch} epochs / {config.rollout_batch_size} rollout batch size "
                f"(rounded down) = {epoch_rollout} steps; "
                f"effective training length = {min(config.num_rollout, epoch_rollout)} steps, "
                f"limited by {limiting_option}. Set only one option if this double limit is unintended."
            )
        config.num_rollout = (
            min(config.num_rollout, epoch_rollout) if config.num_rollout is not None else epoch_rollout
        )
    assert config.num_rollout is not None and config.num_rollout > 0
    logger.info(
        f"Offline num_rollout resolved: {config.num_rollout} "
        f"(num_rollout_per_epoch={config.num_rollout_per_epoch}, train_size={dataset_size}, "
        f"eval_size={eval_size}, total_size={total_size})"
    )

    return line_offsets_cache or None


def validate_sft_resource(config: Namespace) -> None:
    """Fail fast when ``--resource`` is missing the SFT producer role.

    Without this, the train workers would silently block on TransferQueue
    forever (the missing role's data never lands).
    """
    if not is_offline_mode(config):
        return
    resource = config.resource or {}
    if "sft" not in resource:
        raise ValueError(
            f"--resource is missing required role 'sft' for loss_type={config.loss_type} "
            f'(SFT producer is CPU-only, e.g. "sft": [1, 0]). '
            f"Got roles: {sorted(resource.keys())}"
        )
