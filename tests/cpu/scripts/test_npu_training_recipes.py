# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check the NPU skill against real recipe argv without importing the training
stack."""

import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "skills/easy-npu/scripts"
RL = "text/run-qwen35-35B-A3B-{}xnpu-dapo-colocate.sh"
SFT = "sft/run-qwen35-35B-A3B-8xnpu-text-sft.sh"
ASYNC = "text/run-qwen35-35B-A3B-16xnpu-dapo-async.sh"


def dry_run(tmp_path, script, smoke, **overrides):
    env = {
        "PATH": os.environ["PATH"],
        "MODEL_DIR": str(tmp_path / "models"),
        "SAVE_DIR": str(tmp_path / "checkpoints"),
        "DATA_DIR": str(tmp_path / "input data"),
        "DRY_RUN": "1",
        "NPU_SMOKE_TEST": str(int(smoke)),
        **overrides,
    }
    result = subprocess.run(
        ["bash", ROOT / "scripts/training" / script],
        env=env,
        cwd=tmp_path,
        check=True,
        capture_output=True,
        timeout=15,
    )
    assert not list(tmp_path.iterdir())
    return json.loads(result.stdout)["argv"]


def check(argv, total, backend="megatron"):
    return subprocess.run(
        [sys.executable, TOOLS / "check_argv.py", str(total), "--expect-backend", backend],
        input=json.dumps({"argv": argv}),
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize(("script", "total"), [(RL.format(16), 16), (RL.format(8), 8), (SFT, 8), (ASYNC, 16)])
def test_npu_smoke_cannot_resume_or_replace_production(tmp_path, script, total):
    production = dry_run(tmp_path, script, False)
    smoke = dry_run(tmp_path, script, True)
    for argv in (production, smoke):
        result = check(argv, total)
        assert result.returncode == 0, result.stderr

    def checkpoint(argv):
        path = Path(argv[argv.index("--save") + 1])
        assert path == Path(argv[argv.index("--load") + 1])
        return path.resolve()

    prod, test = checkpoint(production), checkpoint(smoke)
    assert prod != test and test not in prod.parents and prod not in test.parents
    if script == SFT:
        mtp = dry_run(tmp_path, script, True, SFT_MTP="1")
        assert checkpoint(mtp) not in (prod, test)


def test_async_needs_producers_and_nonempty_transfers(tmp_path):
    argv = dry_run(tmp_path, ASYNC, True)
    assert "reference" in check(argv + ["--use-kl-loss"], 16).stderr
    argv[argv.index("--num-iters-per-train-update") + 1] = "1"
    argv[argv.index("--global-batch-size") + 1] = "16"
    assert "actor_fwd" in check(argv, 16).stderr
    argv[argv.index("--num-iters-per-train-update") + 1] = "8"
    assert "zero prompt groups" in check(argv, 16).stderr


def test_reject_invalid_layouts(tmp_path):
    argv = dry_run(tmp_path, RL.format(8), True)
    assert "target=16" in check(argv, 16).stderr
    assert "actor layout" in check(argv + ["--actor-num-nodes", "2"], 8).stderr
    argv[argv.index("--micro-batch-size") + 1] = "3"
    assert "static global batch" in check(argv, 8).stderr
    sft = dry_run(tmp_path, SFT, True)
    sft[sft.index("--resource") + 1] = '{"actor": [1, 8]}'
    assert "producer" in check(sft, 8).stderr


def test_dry_run_rejects_commands_that_cannot_start_training(tmp_path):
    argv = dry_run(tmp_path, SFT, False)
    for command in ([*argv, "--help"], ["python3", "-m", "relax.entrypoints.typo", *argv[3:]]):
        result = check(command, 8)
        assert result.returncode != 0, result.stdout
        assert "training" in result.stderr


def test_turbo_sft_checks_config_and_data_group():
    argv = ["--train-backend", "fsdp_turbo", "--colocate", "--loss-type", "sft"]
    argv += ["--resource", '{"actor": [1, 8], "sft": [1, 0]}', "--max-tokens-per-gpu", "4096"]
    argv += ["--turbo-config", '{"distributed": {"fully_shard_parallel_size": 8, "ulysses_parallel_size": 2}}']
    result = check(argv + ["--global-batch-size", "4"], 8, "fsdp_turbo")
    assert result.returncode == 0, result.stderr
    assert "data group size 4" in check(argv + ["--global-batch-size", "2"], 8, "fsdp_turbo").stderr
    assert "expected --train-backend" in check(argv, 8).stderr


def test_turbo_expert_mesh_is_independent_of_dense_sharding():
    # A 32-rank run can shard dense layers over all ranks while using two
    # shards per 16-way expert group. Four shards would require 64 ranks.
    argv = ["--train-backend", "fsdp_turbo", "--colocate", "--loss-type", "sft"]
    argv += ["--resource", '{"actor": [1, 32], "sft": [1, 0]}', "--max-tokens-per-gpu", "2048", "--turbo-config"]
    mesh = {"fully_shard_parallel_size": 32, "expert_parallel_size": 16, "expert_fully_shard_parallel_size": 2}
    valid = check([*argv, json.dumps({"distributed": mesh})], 32, "fsdp_turbo")
    assert valid.returncode == 0, valid.stderr
    mesh["expert_fully_shard_parallel_size"] = 4
    invalid = check([*argv, json.dumps({"distributed": mesh})], 32, "fsdp_turbo")
    assert invalid.returncode != 0
    assert "EP×EFSDP=64" in invalid.stderr


def test_smoke_examples_match_and_never_overwrite(tmp_path):
    data = tmp_path / "smoke"
    command = [sys.executable, TOOLS / "make_smoke_data.py", data]
    subprocess.run(command, check=True, timeout=10)
    raw = (data / "grpo.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    messages = [json.loads(line)["messages"] for line in (data / "sft.jsonl").read_bytes().splitlines()]
    assert len(rows) == len(messages) == 64
    # Run the repository scorer in isolation from the training dependencies.
    score = runpy.run_path(str(ROOT / "relax/engine/rewards/math_dapo_utils.py"))["compute_score"]
    for row, pair in zip(rows, messages, strict=True):
        assert row["prompt"] == pair[:-1]
        a, b = re.findall(r"\d{5}", pair[0]["content"])
        thousands_digit = str(int(a) * int(b))[-4]
        assert int(row["label"]) == int(thousands_digit in "13579")
        assert pair[-1]["role"] == "assistant"
        assert score(pair[-1]["content"], row["label"])["acc"]
        assert not score(pair[-1]["content"], str(int(row["label"]) + 1))["acc"]
    assert subprocess.run(command, capture_output=True, timeout=10).returncode != 0
    assert (data / "grpo.jsonl").read_bytes() == raw


def test_async_backfill_requires_complete_groups_and_valid_reward_variation(tmp_path):
    check_rewards = runpy.run_path(str(TOOLS / "check_smoke.py"))["check_rewards"]
    folder = tmp_path / "rollout_result/train"
    folder.mkdir(parents=True)
    # One generation hands off 12 groups. The final generation backfills the other 4.
    # No file was written during the empty generation.
    for generation, first, count in [(1, 0, 12), (2, 12, 4)]:
        rows = [
            {
                "rollout_id": generation,
                "sample_index": i,
                "group_index": first + i // 4,
                "status": "completed",
                "reward": {"score": 1, "pred": "17"},
            }
            for i in range(count * 4)
        ]
        path = folder / f"{generation}.jsonl"
        path.write_text("".join(json.dumps(item) + "\n" for item in rows))

    rows[-1].update(status="truncated", response_token_count=128, reward={"score": -1, "pred": "[INVALID]"})
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    with pytest.raises(ValueError, match="no mixed valid answers"):
        check_rewards(tmp_path, 1, 128, True)
    rows[-2]["reward"] = {"score": -1, "pred": "12"}
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    report = check_rewards(tmp_path, 1, 128, True)
    assert (report["samples"], report["mixed_valid_groups"], report["truncated"]) == (64, 1, 1)
    rows[-1]["group_index"] = 0
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    with pytest.raises(ValueError, match="groups of 4"):
        check_rewards(tmp_path, 1, 128, True)
