# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Regression test: eval Dataset receives MultimodalConfig.from_args(args)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from relax.utils.multimodal.config import MultimodalConfig


try:
    from relax.engine.rollout import sglang_rollout
except ModuleNotFoundError as exc:
    if exc.name and exc.name.split(".")[0] not in {"ray", "sglang", "sglang_router", "pybase64"}:
        raise
    pytest.skip(f"Missing inference dependency: {exc.name}", allow_module_level=True)


def test_eval_rollout_dataset_receives_multimodal_config(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def _fake_dataset(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(samples=[])

    monkeypatch.setattr(sglang_rollout, "EVAL_PROMPT_DATASET", {})
    monkeypatch.setattr(sglang_rollout, "prepare_model_maybe_update_args", lambda *a, **k: None)
    monkeypatch.setattr(sglang_rollout, "load_tokenizer", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(sglang_rollout, "load_processor", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(sglang_rollout, "Dataset", _fake_dataset)

    args = SimpleNamespace(
        hf_checkpoint="/fake/ckpt",
        apply_chat_template=True,
        apply_chat_template_kwargs={"reasoning_effort": "low"},
        eval_max_prompt_len=2048,
        multimodal_keys={"image": "image"},
        use_audio_in_video=False,
        system_prompt="answer in <answer> tags",
        image_max_token_num=1024,
        image_min_token_num=16,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=False,
        group_rm=False,
        sglang_enable_deterministic_inference=False,
        rollout_seed=42,
        eval_reward_key=None,
        reward_key=None,
    )
    dataset_cfg = SimpleNamespace(
        name="holdout",
        cache_key=("holdout", "/fake/eval.parquet"),
        path="/fake/eval.parquet",
        input_key="prompt",
        label_key="label",
        metadata_key="metadata",
        tool_key="tools",
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_response_len=6144,
        n_samples_per_eval_prompt=1,
    )

    result = asyncio.run(sglang_rollout.eval_rollout_single_dataset(args, 0, dataset_cfg))
    assert "holdout" in result
    assert captured["multimodal_config"] == MultimodalConfig(image_max_token_num=1024, image_min_token_num=16)
