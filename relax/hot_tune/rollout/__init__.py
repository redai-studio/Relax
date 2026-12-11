# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from pathlib import Path

from relax.utils.env import Envs


def update_directory() -> Path | None:
    """An explicit, job-local opt-in shared by the rollout and training
    workers."""
    value = Envs.RELAX_ROLLOUT_UPDATE_DIR
    if not value:
        return None
    directory = Path(value)
    if not directory.is_absolute():
        raise ValueError("RELAX_ROLLOUT_UPDATE_DIR must be an absolute path")
    return directory


def read_update_token() -> str:
    from relax.hot_tune.state import read_json

    directory = update_directory()
    if directory is None:
        raise RuntimeError("Scheduler updates require a rollout update directory")
    credentials = read_json(directory / "http-token.json")
    if credentials is None:
        raise RuntimeError("The rollout update token was not initialized")
    return credentials["token"]
