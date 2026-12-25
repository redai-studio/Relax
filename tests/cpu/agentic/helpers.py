# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared helpers for the agentic observability tests.

:func:`read_jsonl` reads a stream the writer just closed: every line is
expected to parse. The offline audit needs different behaviour — it must
survive a torn tail from a crashed producer — so
``relax.utils.agentic_obs.version_audit`` keeps its own reader instead of
sharing this one.

The rest of the module holds the fixtures shared by the weight-version test
files (args namespaces, forest builders, tokenizer/mpu stand-ins): they are
byte-identical copies that grew across files and are sunk here so each file
keeps only what is unique to it.
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from relax.agentic.session.state import SessionForest, check_messages


if TYPE_CHECKING:
    from pathlib import Path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Parse every non-blank UTF-8 line of ``path`` as one JSON object."""

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def chars(text: str) -> list[int]:
    """Token ids as char codes — the codec every fake tokenizer agrees on."""

    return [ord(ch) for ch in text]


class FakeTokenizer:
    """Encode/decode by char code, with the engine's ``add_special_tokens``
    flag."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return chars(str(text))

    def decode(self, token_ids: Any, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(chr(token_id) for token_id in token_ids)


class FakeMpu:
    """Minimal megatron.core.mpu stand-in for the emit path."""

    def __init__(
        self, *, tp_rank: int = 0, last_stage: bool = True, cp_size: int = 1, cp_rank: int = 0, dp_rank: int = 0
    ) -> None:
        self._tp_rank = tp_rank
        self._last_stage = last_stage
        self._cp_size = cp_size
        self._cp_rank = cp_rank
        self._dp_rank = dp_rank

    def get_tensor_model_parallel_rank(self) -> int:
        return self._tp_rank

    def is_pipeline_last_stage(self, ignore_virtual: bool = False) -> bool:
        return self._last_stage

    def get_context_parallel_world_size(self) -> int:
        return self._cp_size

    def get_context_parallel_rank(self) -> int:
        return self._cp_rank

    def get_data_parallel_rank(self, with_context_parallel: bool = False) -> int:
        return self._dp_rank

    def get_data_parallel_world_size(self, with_context_parallel: bool = False) -> int:
        return 1


def install_fake_mpu(monkeypatch: Any, **kwargs: Any) -> FakeMpu:
    """Install a fake ``megatron.core`` so the emit path runs off-GPU."""

    mpu = FakeMpu(**kwargs)
    megatron = sys.modules.get("megatron") or SimpleNamespace()
    core = SimpleNamespace(mpu=mpu)
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setattr(megatron, "core", core, raising=False)
    return mpu


def obs_args(tmp_path: Path, **overrides: Any) -> Namespace:
    """Session-observation args namespace — the union both fixture copies
    used."""

    args = {
        "dump_agentic_obs": str(tmp_path),
        "agentic_obs_run_id": "run_test",
        "agentic_obs_train_generation_id": "generation",
        "dump_agentic_obs_media": False,
        "agentic_native_replay_dir": None,
        "agentic_prelaunch": False,
        "agentic_program_admission": False,
        "agentic_runtime_groups": None,
        "use_opd": False,
        "reward_key": None,
        "use_rollout_routing_replay": False,
        "use_slime_router": False,
    }
    args.update(overrides)
    return Namespace(**args)


def train_args(tmp_path: Path, **overrides: Any) -> Namespace:
    """Train-emit args namespace — the superset of both fixture copies."""

    args = {
        "dump_agentic_obs": str(tmp_path),
        "agentic_obs_run_id": "run_test",
        "agentic_obs_train_generation_id": "generation",
        "dump_agentic_obs_media": False,
        "dynamic_context_parallel": False,
        "context_parallel_size": 1,
        "n_samples_per_prompt": 1,
        "rollout_batch_size": 1,
        "advantage_estimator": "grpo",
        "agentic_custom_advantage_path": None,
        "reward_key": None,
        "rollout_temperature": 1.0,
        "rollout_top_p": 1.0,
        "rollout_top_k": -1,
        "rollout_max_response_len": None,
        "rollout_stop": None,
        "rollout_stop_token_ids": None,
        "rollout_skip_special_tokens": False,
        "eval_reward_key": None,
        "sglang_enable_deterministic_inference": False,
    }
    args.update(overrides)
    return Namespace(**args)


def rollout_data(export_ids: list[int], **overrides: Any) -> dict[str, Any]:
    """Training-input columns for the given export ids — identical
    responses."""

    import torch

    count = len(export_ids)
    data = {
        "sample_export_ids": [torch.tensor(export_id) for export_id in export_ids],
        "agentic_group_ids": [f"group-{export_id}" for export_id in export_ids],
        "response_lengths": [4] * count,
        "total_lengths": [6] * count,
        "loss_masks": [torch.ones(4, dtype=torch.int) for _ in range(count)],
        "advantages": [torch.full((4,), 0.5) for _ in range(count)],
        "returns": [torch.full((4,), 2.0) for _ in range(count)],
    }
    data.update(overrides)
    return data


def forest_with_initial_obs(
    *,
    session_id: str,
    messages: list[dict[str, Any]],
    train_token_delta: list[int],
    rollout_token_delta: list[int],
    rollout_id: int = 0,
    metadata: dict[str, Any] | None = None,
    group_index: int | None = None,
    index: int | None = None,
    label: str | None = None,
    train_metadata: dict[str, Any] | None = None,
) -> tuple[SessionForest, Any]:
    """A forest holding one committed observation under the root."""

    forest = SessionForest.create_empty(
        session_id=session_id,
        group_index=group_index,
        index=index,
        label=label,
        train_metadata=train_metadata,
        metadata=metadata,
    )
    initial_obs = forest.append_obs(
        parent_state_hash=forest.root_state_hash,
        rollout_id=rollout_id,
        abort_count=0,
        messages_delta=check_messages(messages),
        train_token_delta=list(train_token_delta),
        rollout_token_delta=list(rollout_token_delta),
    )
    return forest, initial_obs


def two_turn_forest() -> tuple[SessionForest, str]:
    """Build a forest whose export lineage is root -> obs -> resp -> obs ->
    resp."""

    forest = SessionForest.create_empty(
        session_id="shard_3.session-abcdef",
        group_index=2,
        index=5,
        label="gold",
        train_metadata={"loss": "grpo"},
        metadata={},
    )
    first_obs = forest.append_obs(
        parent_state_hash=forest.root_state_hash,
        rollout_id=7,
        abort_count=0,
        messages_delta=check_messages([{"role": "user", "content": [{"type": "text", "text": "hi"}]}]),
        train_token_delta=chars("hi"),
        rollout_token_delta=chars("hi"),
    )
    first_resp = forest.append_resp(
        parent_state_hash=first_obs.state_hash,
        rollout_id=7,
        abort_count=0,
        messages_delta=[{"role": "assistant", "content": [{"type": "text", "text": "a"}]}],
        token_delta=chars("a"),
        logprob_delta=[-0.1],
        status="completed",
        export_metadata_patch={"request_id": "req-1"},
    )
    second_obs = forest.append_obs(
        parent_state_hash=first_resp.state_hash,
        rollout_id=8,
        abort_count=0,
        messages_delta=check_messages([{"role": "user", "content": [{"type": "text", "text": "more"}]}]),
        train_token_delta=chars("more"),
        rollout_token_delta=chars("more"),
    )
    leaf = forest.append_resp(
        parent_state_hash=second_obs.state_hash,
        rollout_id=8,
        abort_count=0,
        messages_delta=[{"role": "assistant", "content": [{"type": "text", "text": "bb"}]}],
        token_delta=chars("bb"),
        logprob_delta=[-0.2, -0.3],
        status="completed",
        export_metadata_patch={"request_id": "req-2"},
    )
    return forest, leaf.state_hash
