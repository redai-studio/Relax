# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from pathlib import Path

import pytest
import torch
from torch.distributed.checkpoint import save

from examples.models.qwen4.scripts.preflight import validate_resume
from relax.engine.rollout.data_source import _dataset_resume_contract


@pytest.fixture
def recipe(tmp_path: Path) -> tuple[Namespace, Path]:
    data = tmp_path / "prompts.jsonl"
    data.write_text('{"prompt":"math problem","label":"7"}\n', encoding="utf-8")
    model = tmp_path / "hf"
    checkpoint_root = str(tmp_path / "run")
    args = Namespace(
        load=checkpoint_root,
        save=checkpoint_root,
        ckpt_step=None,
        start_rollout_id=None,
        finetune=False,
        no_load_optim=False,
        no_load_rng=False,
        rollout_global_dataset=True,
        use_streaming_dataset=False,
        n_samples_per_prompt=2,
        prompt_data=str(data),
        hf_checkpoint=str(model),
    )
    return args, model


def _save_native_checkpoint(root: Path, iteration: int) -> None:
    save(
        {
            "model": {"weight": torch.zeros(1)},
            "optimizer": {"state": torch.ones(1)},
            "iteration": iteration,
            "opt_param_scheduler": {"num_steps": iteration},
            "rng_state": {"cpu": torch.get_rng_state()},
        },
        checkpoint_id=root / f"iter_{iteration:07d}",
    )
    (root / "latest_checkpointed_iteration.txt").write_text(str(iteration), encoding="utf-8")


def _save_cursor(args: Namespace, iteration: int) -> None:
    path = Path(args.load) / "dataset" / f"global_dataset_state_dict_{iteration}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "sample_offset": 1,
            "epoch_id": 1,
            "sample_group_index": 2,
            "sample_index": 4,
            "metadata": {},
            "use_streaming": False,
            "dataset_contract": _dataset_resume_contract(args),
        },
        path,
    )


def test_qwen4_resume_rejects_model_without_cursor_and_accepts_explicit_complete_pair(
    recipe: tuple[Namespace, Path],
) -> None:
    args, model = recipe
    root = Path(args.load)
    _save_native_checkpoint(root, 1)
    with pytest.raises(ValueError, match="no matching data cursor"):
        validate_resume(args, model)

    _save_cursor(args, 1)
    _save_native_checkpoint(root, 3)
    with pytest.raises(ValueError, match="no matching data cursor"):
        validate_resume(args, model)

    args.ckpt_step = 1
    assert validate_resume(args, model) == 1
    args.start_rollout_id = 3
    with pytest.raises(ValueError, match="must resume at rollout 2"):
        validate_resume(args, model)
    args.start_rollout_id = None
    shard = next((root / "iter_0000001").glob("*.distcp"))
    shard.unlink()
    with pytest.raises(RuntimeError, match="Checkpoint shard is missing"):
        validate_resume(args, model)


def test_qwen4_resume_rejects_cursor_for_changed_dataset(recipe: tuple[Namespace, Path]) -> None:
    args, model = recipe
    _save_native_checkpoint(Path(args.load), 1)
    _save_cursor(args, 1)
    Path(args.prompt_data).write_text('{"prompt":"math problem","label":"4"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="does not match the configured dataset"):
        validate_resume(args, model)


def test_qwen4_resume_distinguishes_fresh_directory_from_incomplete_save(recipe: tuple[Namespace, Path]) -> None:
    args, model = recipe
    root = Path(args.load)
    assert validate_resume(args, model) is None

    (root / "iter_0000001").mkdir(parents=True)
    with pytest.raises(ValueError, match="No committed Qwen4 checkpoint"):
        validate_resume(args, model)
