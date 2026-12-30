# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Save and restore the temporary training state used by an Actor-only
restart."""

from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from typing import Any


def save_restart_checkpoint(args: Namespace, save_model: Callable, directory: str, step: int, group: Any) -> None:
    import torch.distributed as dist

    from relax.backends.megatron.checkpoint_metadata import validate_native_checkpoint

    if args.async_save:
        from megatron.training.async_utils import maybe_finalize_async_save

        maybe_finalize_async_save(blocking=True)
    overrides = dict(
        save=directory,
        save_hf=None,
        no_save_optim=False,
        no_save_rng=False,
        save_lora_only=False,
        save_tokenizer_assets=False,
        inference_recovery_state=None,
    )
    previous = {key: getattr(args, key, None) for key in overrides}
    # The checkpoint records the last completed rollout, not the next admission.
    iteration = step - 1
    try:
        vars(args).update(overrides)
        save_model(iteration, force_sync=True)
    finally:
        vars(args).update(previous)
    if dist.get_rank(group=group) == 0:
        tracker = Path(directory) / "latest_checkpointed_iteration.txt"
        if int(tracker.read_text().strip()) != iteration:
            raise RuntimeError("Actor restart checkpoint tracker did not advance to the drained step")
        validate_native_checkpoint(Path(directory) / f"iter_{iteration:07d}")


def configure_restart(config: Namespace, resume: tuple[str, int, int]) -> None:
    config.load, config.start_rollout_id, config._actor_weight_version = resume
    config.ckpt_step = None
    config.override_ckpt_iteration = None
    config.no_load_optim = config.no_load_rng = config.only_load_weight = config.finetune = False
    config.override_opt_param_scheduler = False
    config.use_checkpoint_opt_param_scheduler = True
