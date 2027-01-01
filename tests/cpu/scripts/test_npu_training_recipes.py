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


def check(argv, total, backend="megatron", runtime_env=None, env=None, *, entrypoint="check_argv.py", model_type=None):
    payload = {"argv": argv}
    if model_type is not None:
        payload["model_type"] = model_type
    if runtime_env is not None:
        payload["runtime_env"] = runtime_env
    return subprocess.run(
        [sys.executable, TOOLS / entrypoint, str(total), "--expect-backend", backend],
        input=json.dumps(payload),
        env=env,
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
    assert "reference" in check([*argv, "--use-kl-loss"], 16).stderr
    argv[argv.index("--num-iters-per-train-update") + 1] = "1"
    argv[argv.index("--global-batch-size") + 1] = "16"
    assert "actor_fwd" in check(argv, 16).stderr
    argv[argv.index("--num-iters-per-train-update") + 1] = "8"
    assert "zero prompt groups" in check(argv, 16).stderr


def test_reject_invalid_layouts(tmp_path):
    argv = dry_run(tmp_path, RL.format(8), True)
    assert "target=16" in check(argv, 16).stderr
    assert "actor layout" in check([*argv, "--actor-num-nodes", "2"], 8).stderr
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
    result = check([*argv, "--global-batch-size", "4"], 8, "fsdp_turbo")
    assert result.returncode == 0, result.stderr
    assert "data group size 4" in check([*argv, "--global-batch-size", "2"], 8, "fsdp_turbo").stderr
    assert "expected --train-backend" in check(argv, 8).stderr


@pytest.fixture
def turbo_v41_recipe(tmp_path):
    recipe = Path("scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh")
    script = tmp_path / recipe
    script.parent.mkdir(parents=True)
    script.write_bytes((ROOT / recipe).read_bytes())
    (tmp_path / "scripts/entrypoint").symlink_to(ROOT / "scripts/entrypoint", target_is_directory=True)
    (tmp_path / "model.safetensors.index.json").touch()
    # A directory of shards is one valid SFT input. Leave expansion to the reader.
    shards = tmp_path / "shards"
    shards.mkdir()
    (shards / "a.jsonl").write_text("{}\n")
    (shards / "b.jsonl").write_text("{}\n")
    ray = tmp_path / "ray"
    ray.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    ray.chmod(0o755)
    (tmp_path / "relax").symlink_to(ROOT / "relax", target_is_directory=True)
    return script, {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "RAY_JOBS_ADDRESS": "unused",
        "TURBO_CONFIG": str(ROOT / "configs/turbo_config/deepseek_v41_flash.yaml"),
        "MODEL_DIR": str(tmp_path),
        "DATA_PATH": str(shards),
        "GLOO_SOCKET_IFNAME": "submit0",
    }


@pytest.mark.parametrize(("mode", "wrapped"), [("external", False), ("ray-job", False), ("ray-job", True)])
def test_turbo_v41_worker_overrides_take_precedence_over_launcher_defaults(tmp_path, turbo_v41_recipe, mode, wrapped):
    # The submit host and workers may use different interfaces. Dry runs exit before the recipe builds the Ray request.
    script, base_env = turbo_v41_recipe
    worker = {"GLOO_SOCKET_IFNAME": "worker0", "HCCL_CONNECT_TIMEOUT": "1800", "HCCL_BUFFSIZE": "192"}
    if mode == "external":
        worker["ASCEND_OPP_PATH"] = str(tmp_path / "worker_opp")
        worker["ASCEND_CUSTOM_OPP_PATH"] = str(tmp_path / "worker_vendor")
        worker["HCCL_SOCKET_IFNAME"] = "rdma0"
    # Ray entrypoints supply generic defaults. External runtimes supply intentional worker settings.
    runtime_vars = {**worker, "OMP_NUM_THREADS": "24", "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True"}
    if wrapped:
        runtime_vars.pop("HCCL_BUFFSIZE")
        runtime_vars["RELAX_PROPAGATE_ENV_VARS"] = "MASTER_ADDR"
        runtime_vars.update(PATH="/launcher/bin", PYTHONPATH="/launcher/python", LD_LIBRARY_PATH="/launcher/torch/lib")
    if mode == "external":
        runtime_vars["PYTHONPATH"] = "/opt/extra"
    allocator = "expandable_segments:False"
    env = {
        **base_env,
        "RELAX_ENTRYPOINT_MODE": mode,
        "FSDP_TURBO_ROOT": "/submit/checkout",
        "PYTHONPATH": "/submit/checkout",
        "LD_LIBRARY_PATH": "/submit/lib",
        "ASCEND_OPP_PATH": "/submit/opp",
        "ASCEND_HOME_PATH": "/submit/cann",
        "ATB_HOME_PATH": "/submit/atb",
        "HCCL_SOCKET_IFNAME": "",
        "TP_SOCKET_IFNAME": "",
        "HCCL_BUFFSIZE": "192" if wrapped else "96",
        **({"ASCEND_CUSTOM_OPP_PATH": str(tmp_path / "submit_vendor")} if wrapped else {}),
        "RUNTIME_ENV_JSON": json.dumps({"env_vars": runtime_vars}),
        "PYTORCH_NPU_ALLOC_CONF": allocator,
        **({"RELAX_REAL_RAY": str(tmp_path / "ray")} if wrapped else {}),
    }
    result = subprocess.run(["bash", script], env=env, capture_output=True, text=True, timeout=15, check=True)
    runtime = next(arg.split("=", 1)[1] for arg in result.stdout.splitlines() if arg.startswith("--runtime-env-json="))
    expected = {k: v for k, v in runtime_vars.items() if k != "PYTHONPATH"}
    if wrapped:
        expected = {**worker, "OMP_NUM_THREADS": "4", "PYTORCH_NPU_ALLOC_CONF": allocator}
    env_vars = json.loads(runtime)["env_vars"]
    assert expected.items() <= env_vars.items()
    paths = env_vars["PYTHONPATH"].split(os.pathsep)
    assert str(tmp_path) in paths
    assert ("/opt/extra" if mode == "external" else "${PYTHONPATH}") in paths
    assert env_vars["HCCL_SOCKET_IFNAME"] == ("rdma0" if mode == "external" else "worker0")
    assert env_vars["TP_SOCKET_IFNAME"] == "worker0"
    # Workers run in a different directory and inherit the CANN paths from their own Ray service.
    assert not {"FSDP_TURBO_ROOT", "PATH", "LD_LIBRARY_PATH", "ASCEND_HOME_PATH", "ATB_HOME_PATH"} & env_vars.keys()
    assert "/submit/" not in env_vars["PYTHONPATH"] and "/launcher/" not in env_vars["PYTHONPATH"]
    # Reusing a detached Serve controller requires explicit forwarding of job overrides.
    forwarded = env_vars["RELAX_PROPAGATE_ENV_VARS"].split(",")
    assert {
        "GLOO_SOCKET_IFNAME",
        "HCCL_BUFFSIZE",
        "PYTORCH_NPU_ALLOC_CONF",
        "SGL_KERNEL_NPU_SKIP_STANDARD_OPP",
    } <= set(forwarded)
    if wrapped:
        assert "MASTER_ADDR" in forwarded
    for name in ("ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH"):
        assert (name in forwarded) == (name in worker)
        assert env_vars.get(name) == worker.get(name)


def test_turbo_kv_cp_counts_shared_samples_only_for_deepseek_v41(tmp_path):
    config = {
        "model": {"engram_storage_backend": "host_offload"},
        "distributed": {"fully_shard_parallel_size": 8, "kv_allgather_parallel_size": 4},
    }
    argv = ["--train-backend", "fsdp_turbo", "--colocate", "--loss-type", "sft"]
    argv += ["--resource", '{"actor": [1, 8], "sft": [1, 0]}', "--max-tokens-per-gpu", "4096"]
    argv += ["--turbo-config", json.dumps(config), "--hf-checkpoint", str(tmp_path), "--global-batch-size"]
    checkpoint = tmp_path / "config.json"
    checkpoint.write_text('{"model_type": "deepseek_v41"}')
    # The producer defaults to CP1. It would filter whole sequences using only one rank's budget.
    for extra in ([], ["--context-parallel-size", "2"]):
        mismatch = check([*argv, "2", *extra], 8, "fsdp_turbo")
        assert mismatch.returncode != 0 and "--context-parallel-size" in mismatch.stderr
    argv = ["--context-parallel-size", "4", *argv]
    # Four ranks share each sample, so two samples fill the eight ranks and one cannot.
    valid = check([*argv, "2"], 8, "fsdp_turbo")
    assert valid.returncode == 0, valid.stderr
    assert "data group size 2" in check([*argv, "1"], 8, "fsdp_turbo").stderr

    # With KV CP1 the actor cannot fit a producer's CP4-sized row, even without a per-sample cap.
    config["distributed"]["kv_allgather_parallel_size"] = 1
    unsharded = argv.copy()
    unsharded[unsharded.index("--turbo-config") + 1] = json.dumps(config)
    mismatch = check([*unsharded, "8"], 8, "fsdp_turbo")
    assert mismatch.returncode != 0 and "--context-parallel-size" in mismatch.stderr

    checkpoint.write_text('{"model_type": "deepseek_v4"}')
    wrong_model = check([*argv, "2"], 8, "fsdp_turbo")
    assert wrong_model.returncode != 0
    assert "KV-allgather CP" in wrong_model.stderr


@pytest.mark.parametrize("entrypoint", ["check_argv.py", "check_runtime.py"])
def test_turbo_v41_rejects_mtp_without_context_parallelism(entrypoint):
    # Reject unsupported V4.1 options before the image check imports the training stack.
    config = {"model": {"engram_storage_backend": "host_offload", "mtp_num_layers": 1}}
    argv = ["--train-backend", "fsdp_turbo", "--colocate", "--loss-type", "sft"]
    argv += ["--resource", '{"actor": [1, 8], "sft": [1, 0]}', "--max-tokens-per-gpu", "4096"]
    argv += ["--turbo-config", json.dumps(config), "--global-batch-size", "8"]
    result = check(argv, 8, "fsdp_turbo", entrypoint=entrypoint, model_type="deepseek_v41")
    assert result.returncode == 2
    assert "MTP disabled" in result.stderr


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


def test_reject_gpu_only_flags_multinode_sglang_pp_and_runtime_env(tmp_path):
    argv = dry_run(tmp_path, RL.format(8), False)
    assert "DeepEP" in check([*argv, "--moe-flex-dispatcher-backend", "deepep"], 8).stderr
    assert "duplicate --moe-token-dispatcher-type" in check([*argv, "--moe-token-dispatcher-type", "flex"], 8).stderr
    flex_only = [arg if arg != "alltoall" else "flex" for arg in argv]
    assert "flex" in check(flex_only, 8).stderr
    shard_p2p = check([*argv, "--use-shard-p2p-weight-sync"], 8)
    assert shard_p2p.returncode == 0 and "Warning: Shard P2P" in shard_p2p.stderr
    bad_sglang = [arg if arg != "ascend" else "fa3" for arg in argv]
    assert "ascend" in check(bad_sglang, 8).stderr
    assert "cluster layout" in check([*argv, "--nnodes", "4", "--num-gpus-per-node", "16"], 8).stderr
    assert "SGLang PP" in check([*argv, "--sglang-pp-size", "3"], 8).stderr
    assert "SGLang PP" in check([*argv, "--sglang-pipeline-parallel-size", "3"], 8).stderr

    # Async must include advantages producer.
    async_argv = dry_run(tmp_path, ASYNC, False)
    no_adv = list(async_argv)
    no_adv[no_adv.index("--resource") + 1] = '{"actor": [1, 8], "rollout": [1, 8]}'
    assert "advantages" in check(no_adv, 16).stderr

    # Explicit RUNTIME_ENV_JSON overrides must survive merge, and secrets must be redacted in dry run.
    env = {
        "PATH": os.environ["PATH"],
        "MODEL_DIR": str(tmp_path / "models"),
        "SAVE_DIR": str(tmp_path / "checkpoints"),
        "DATA_DIR": str(tmp_path / "input data"),
        "DRY_RUN": "1",
        "RUNTIME_ENV_JSON": json.dumps(
            {
                "env_vars": {
                    "HCCL_HOST_SOCKET_PORT_RANGE": "62000-62100",
                    "SGLANG_ADMIN_API_KEY": "secret-token",
                    "WANDB_API_KEY": "wandb-raw-secret",
                }
            }
        ),
    }
    res = subprocess.run(
        ["bash", ROOT / "scripts/training" / ASYNC],
        env=env,
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert "secret-token" not in res.stdout
    assert "wandb-raw-secret" not in res.stdout
    payload = json.loads(res.stdout)
    assert payload["runtime_env"]["env_vars"]["HCCL_HOST_SOCKET_PORT_RANGE"] == "62000-62100"
    assert payload["runtime_env"]["env_vars"]["SGLANG_ADMIN_API_KEY"] == "***"
    assert payload["runtime_env"]["env_vars"]["WANDB_API_KEY"] == "***"
    rt_ok = subprocess.run(
        [sys.executable, TOOLS / "check_argv.py", "16", "--expect-backend", "megatron"],
        input=res.stdout,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert rt_ok.returncode == 0, rt_ok.stderr
    for secret_key in ("SGLANG_ADMIN_API_KEY", "WANDB_API_KEY"):
        rt_bad = check(argv, 8, runtime_env={"env_vars": {secret_key: "raw-secret"}})
        assert rt_bad.returncode != 0 and "redacted" in rt_bad.stderr

    # build_910c_runtime_env preserves setup_910c_env overrides over ray-job-npu.sh defaults.
    build_res = subprocess.run(
        [
            "bash",
            "-c",
            (
                f'source "{ROOT / "scripts/entrypoint/runtime-env-npu.sh"}"; '
                'export PYTORCH_NPU_ALLOC_CONF="expandable_segments:False" '
                'PYTHONPATH="/repo:/root/MindSpeed-Bridge"; '
                'build_910c_runtime_env <<< \'{"env_vars":{"PYTORCH_NPU_ALLOC_CONF":"expandable_segments:True",'
                '"PYTHONPATH":"/repo"}}\''
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    built = json.loads(build_res.stdout)["env_vars"]
    assert built["PYTORCH_NPU_ALLOC_CONF"] == "expandable_segments:False"
    assert "/root/MindSpeed-Bridge" in built["PYTHONPATH"]


def test_turbo_packed_rl_and_backend_validation_parity(tmp_path):
    # Packed GRPO with Ulysses=4 is valid while unpacked is rejected; the
    # sample is inlined so tuning a shipped recipe cannot flip this parity.
    packed_cfg = json.dumps(
        {
            "distributed": {"fully_shard_parallel_size": 256, "ulysses_parallel_size": 4},
            "relax_performance": {"use_packing": True},
        }
    )
    packed_rl = [
        "--train-backend",
        "fsdp_turbo",
        "--colocate",
        "--resource",
        '{"actor": [1, 256], "rollout": [1, 256]}',
        "--rollout-num-gpus-per-engine",
        "16",
        "--sglang-device",
        "npu",
        "--sglang-attention-backend",
        "ascend",
        "--rollout-batch-size",
        "16",
        "--n-samples-per-prompt",
        "8",
        "--global-batch-size",
        "128",
        "--turbo-config",
        packed_cfg,
    ]
    ok = check(packed_rl, 256, "fsdp_turbo")
    assert ok.returncode == 0, ok.stderr
    assert "data group size: 64" in ok.stdout
    # Shared backend validate_fsdp_turbo_args catches --entropy-coef != 0.
    assert "entropy-coef" in check([*packed_rl, "--entropy-coef", "0.01"], 256, "fsdp_turbo").stderr

    # Unpacked RL with Ulysses=4 is rejected.
    unpacked_cfg = json.dumps({"distributed": {"fully_shard_parallel_size": 16, "ulysses_parallel_size": 4}})
    unpacked_rl = [
        "--train-backend",
        "fsdp_turbo",
        "--colocate",
        "--resource",
        '{"actor": [1, 16], "rollout": [1, 16]}',
        "--rollout-num-gpus-per-engine",
        "8",
        "--sglang-device",
        "npu",
        "--sglang-attention-backend",
        "ascend",
        "--rollout-batch-size",
        "2",
        "--n-samples-per-prompt",
        "8",
        "--global-batch-size",
        "16",
        "--turbo-config",
        unpacked_cfg,
    ]
    assert "unpacked RL" in check(unpacked_rl, 16, "fsdp_turbo").stderr

    # String "false" for use_packing is rejected via PerformanceConfig.from_dict.
    str_bool_cfg = json.dumps(
        {
            "distributed": {"fully_shard_parallel_size": 16, "ulysses_parallel_size": 4},
            "relax_performance": {"use_packing": "false"},
        }
    )
    str_bool_rl = [arg if arg != unpacked_cfg else str_bool_cfg for arg in unpacked_rl]
    assert "use_packing must be a boolean" in check(str_bool_rl, 16, "fsdp_turbo").stderr

    # Omitted --rollout-batch-size derives from GBS // n_samples; --num-steps-per-rollout derives GBS.
    omitted_rbs = [
        arg
        for i, arg in enumerate(packed_rl)
        if arg != "--rollout-batch-size" and packed_rl[i - 1] != "--rollout-batch-size"
    ]
    assert check(omitted_rbs, 256, "fsdp_turbo").returncode == 0
    omitted_gbs = [
        arg
        for i, arg in enumerate(packed_rl)
        if arg != "--global-batch-size" and packed_rl[i - 1] != "--global-batch-size"
    ] + ["--num-steps-per-rollout", "2"]
    assert "one optimizer batch per rollout" in check(omitted_gbs, 256, "fsdp_turbo").stderr

    # Payload runtime_env RELAX_SFT_ROUTER_FP32 overrides host env when validating --use-rollout-routing-replay.
    replay_rl = [*packed_rl, "--use-rollout-routing-replay"]
    bad_router = check(replay_rl, 256, "fsdp_turbo", runtime_env={"env_vars": {"RELAX_SFT_ROUTER_FP32": "0"}})
    assert bad_router.returncode != 0 and "RELAX_SFT_ROUTER_FP32=1" in bad_router.stderr
    host_zero = {**os.environ, "RELAX_SFT_ROUTER_FP32": "0"}
    ok_router = check(
        replay_rl, 256, "fsdp_turbo", runtime_env={"env_vars": {"RELAX_SFT_ROUTER_FP32": "1"}}, env=host_zero
    )
    assert ok_router.returncode == 0, ok_router.stderr

    turbo_yaml = tmp_path / "missing-optim.yaml"
    turbo_yaml.write_text("distributed:\n  fully_shard_parallel_size: 8\n", encoding="utf-8")
    turbo_argv = [
        "--train-backend",
        "fsdp_turbo",
        "--colocate",
        "--loss-type",
        "sft",
        "--resource",
        '{"actor": [1, 8], "sft": [1, 0]}',
        "--max-tokens-per-gpu",
        "4096",
        "--global-batch-size",
        "8",
        "--turbo-config",
        str(turbo_yaml),
    ]
    assert "optimizer section" in check(turbo_argv, 8, "fsdp_turbo").stderr


def test_megatron_sft_static_default_actor_derivation_and_hbm_edge_cases(tmp_path):
    # Static SFT with thd (without --use-dynamic-batch-size) must be rejected; valid static BSHD passes.
    sft = dry_run(tmp_path, SFT, False)
    sft_no_dyn = [arg for arg in sft if arg != "--use-dynamic-batch-size"]
    assert "use-dynamic-batch-size" in check(sft_no_dyn, 8).stderr
    sft_bshd = [arg if arg != "thd" else "bshd" for arg in sft_no_dyn] + [
        "--micro-batch-size",
        "1",
        "--sft-oversize-strategy",
        "skip",
    ]
    assert check(sft_bshd, 8).returncode == 0

    # Default 1x8 actor derivation with actor=12 on 8-per-node nodes mismatches world size.
    bad_derive = [
        "--train-backend",
        "megatron",
        "--resource",
        '{"actor": [1, 12], "rollout": [1, 4]}',
        "--num-gpus-per-node",
        "8",
        "--tensor-model-parallel-size",
        "2",
        "--pipeline-model-parallel-size",
        "3",
        "--context-parallel-size",
        "2",
        "--rollout-num-gpus-per-engine",
        "4",
        "--sglang-device",
        "npu",
        "--sglang-attention-backend",
        "ascend",
    ]
    assert "default Megatron actor layout" in check(bad_derive, 16).stderr

    # --moe-layer-freq expression '[0]*1+[1]*46' counts all 46 MoE layers and catches 2-die OOM.
    glm_base = [
        "--train-backend",
        "megatron",
        "--loss-type",
        "sft",
        "--resource",
        '{"sft": [1, 0], "actor": [1, 2]}',
        "--actor-num-nodes",
        "1",
        "--actor-num-gpus-per-node",
        "2",
        "--num-layers",
        "47",
        "--hidden-size",
        "2048",
        "--ffn-hidden-size",
        "6144",
        "--moe-ffn-hidden-size",
        "1536",
        "--num-experts",
        "64",
        "--moe-layer-freq",
        "[0]*1+[1]*46",
        "--swiglu",
        "--num-attention-heads",
        "32",
        "--tensor-model-parallel-size",
        "2",
        "--expert-model-parallel-size",
        "2",
        "--expert-tensor-parallel-size",
        "1",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        "4096",
        "--accumulate-allreduce-grads-in-fp32",
        "--optimizer-cpu-offload",
    ]
    assert "exceeds usable" in check(glm_base, 2).stderr

    # Parameter freezing avoids false full-gradient OOM on weights-only lower bound.
    frozen = [*glm_base, "--freeze-params-name-list", "experts"]
    frozen_res = check(frozen, 2)
    assert frozen_res.returncode == 0, frozen_res.stderr
    assert "weights_only=" in frozen_res.stdout

    # Non-uniform PP split (93 layers across PP=4 with first stage 21) and Adam default dist_opt.
    non_uniform = [
        "--train-backend",
        "megatron",
        "--loss-type",
        "sft",
        "--resource",
        '{"sft": [1, 0], "actor": [1, 8]}',
        "--num-layers",
        "93",
        "--decoder-first-pipeline-num-layers",
        "21",
        "--hidden-size",
        "4096",
        "--ffn-hidden-size",
        "12288",
        "--swiglu",
        "--num-attention-heads",
        "32",
        "--tensor-model-parallel-size",
        "2",
        "--pipeline-model-parallel-size",
        "4",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        "4096",
        "--accumulate-allreduce-grads-in-fp32",
        "--optimizer-cpu-offload",
    ]
    nu_res = check(non_uniform, 8)
    assert nu_res.returncode == 0, nu_res.stderr

    # Adam defaults to DistributedOptimizer=True even without explicit --use-distributed-optimizer.
    qwen8b = [
        "--train-backend",
        "megatron",
        "--loss-type",
        "sft",
        "--resource",
        '{"sft": [1, 0], "actor": [1, 8]}',
        "--num-layers",
        "36",
        "--hidden-size",
        "4096",
        "--ffn-hidden-size",
        "12288",
        "--swiglu",
        "--vocab-size",
        "151936",
        "--untie-embeddings-and-output-weights",
        "--num-attention-heads",
        "32",
        "--num-query-groups",
        "8",
        "--kv-channels",
        "128",
        "--tensor-model-parallel-size",
        "2",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        "4096",
        "--accumulate-allreduce-grads-in-fp32",
    ]
    q8_res = check(qwen8b, 8)
    assert q8_res.returncode == 0, q8_res.stderr
    assert "dist_opt=on" in q8_res.stdout

    # --optimizer-offload-fraction 0 keeps optimizer state on device and triggers HBM OOM on 8xnpu SFT.
    sft_no_offload = [*sft, "--optimizer-offload-fraction", "0"]
    assert "exceeds usable" in check(sft_no_offload, 8).stderr
    assert "[0.0, 1.0]" in check([*sft, "--optimizer-offload-fraction", "1.5"], 8).stderr

    # Fully-async dynamic batching checks build_rollout_minibatch_plan divisibility.
    async_smoke = dry_run(tmp_path, ASYNC, True)
    bad_async = list(async_smoke)
    bad_async[bad_async.index("--resource") + 1] = (
        '{"actor": [1, 8], "rollout": [1, 4], "actor_fwd": [1, 4], "advantages": [1, 0]}'
    )
    bad_async[bad_async.index("--num-iters-per-train-update") + 1] = "1"
    bad_async[bad_async.index("--global-batch-size") + 1] = "24"
    assert "divisible by global_batch_size" in check(bad_async, 16).stderr
    bad_async_steps = [*async_smoke, "--num-steps-per-rollout", "2"]
    assert "must match rollout mini size" in check(bad_async_steps, 16).stderr

    # Embedding/LM-head stays on stage 0 / PP-1 rather than dividing across all PP stages.
    heavy_embed_pp4 = [
        "--train-backend",
        "megatron",
        "--loss-type",
        "sft",
        "--resource",
        '{"sft": [1, 0], "actor": [1, 8]}',
        "--num-layers",
        "4",
        "--hidden-size",
        "8192",
        "--ffn-hidden-size",
        "8192",
        "--vocab-size",
        "2621440",
        "--untie-embeddings-and-output-weights",
        "--num-attention-heads",
        "32",
        "--tensor-model-parallel-size",
        "2",
        "--pipeline-model-parallel-size",
        "4",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        "4096",
        "--accumulate-allreduce-grads-in-fp32",
        "--optimizer-cpu-offload",
    ]
    assert "exceeds usable" in check(heavy_embed_pp4, 8).stderr

    # Rollout HBM accounts for --sglang-attn-dp-size replication and downgrades --sglang-quantization to warning.
    rl_quant = [
        "--train-backend",
        "megatron",
        "--colocate",
        "--resource",
        '{"actor": [1, 8], "rollout": [1, 8]}',
        "--num-layers",
        "48",
        "--hidden-size",
        "8192",
        "--ffn-hidden-size",
        "28672",
        "--swiglu",
        "--num-attention-heads",
        "64",
        "--tensor-model-parallel-size",
        "4",
        "--pipeline-model-parallel-size",
        "2",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        "4096",
        "--optimizer-cpu-offload",
        "--rollout-num-gpus-per-engine",
        "8",
        "--sglang-device",
        "npu",
        "--sglang-attention-backend",
        "ascend",
        "--sglang-attn-dp-size",
        "4",
        "--sglang-mem-fraction-static",
        "0.6",
    ]
    rl_attn_dp1 = [
        "1" if arg == "4" and rl_quant[i - 1] == "--sglang-attn-dp-size" else arg for i, arg in enumerate(rl_quant)
    ]
    assert check(rl_attn_dp1, 8).returncode == 0
    assert "SGLang static pool" in check(rl_quant, 8).stderr
    quant_ok = check([*rl_quant, "--sglang-quantization", "fp8"], 8)
    assert quant_ok.returncode == 0 and "--sglang-quantization=fp8" in quant_ok.stderr


def test_check_smoke_accepts_current_actor_log_prefix(tmp_path):
    mod = runpy.run_path(str(TOOLS / "check_smoke.py"))
    step0_line = (
        "INFO model.py:2588 \x1b[1;37mstep 0: "
        "{'train/loss': 1.2, 'train/grad_norm': 0.5, 'train/global_batch_size': 8}\x1b[0m\n"
    )
    step1_line = (
        "INFO model.py:2588 \x1b[1;37mstep 1: "
        "{'train/loss': 1.1, 'train/grad_norm': 0.4, 'train/global_batch_size': 8}\x1b[0m\n"
    )
    step4_line = (
        "INFO model.py:2588 \x1b[1;37mstep 4: "
        "{'train/loss': 0.3, 'train/grad_norm': 0.2, 'train/global_batch_size': 32}\x1b[0m\n"
    )
    log = tmp_path / "train.log"
    log.write_text(step0_line, encoding="utf-8")
    metrics = mod["check_step"](log, 0, "sft")
    assert metrics["grad_norm"] == 0.5
    resume_log = tmp_path / "resume.log"
    resume_log.write_text(
        "successfully loaded checkpoint at iteration 0\n"
        "Restored SFT data boundary step=1 epoch=0 position=8\n"
        + step1_line
        + "Saved SFT data boundary next_step=2 epoch=0 position=16\n",
        encoding="utf-8",
    )
    mod["check_sft_resume"](resume_log)
    dup_resume_log = tmp_path / "dup-resume.log"
    dup_resume_log.write_text(
        "successfully loaded checkpoint at iteration 0\n"
        "Restored SFT data boundary step=1 epoch=0 position=8\n"
        + step0_line
        + "Saved SFT data boundary next_step=2 epoch=0 position=16\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repeated first step"):
        mod["check_sft_resume"](dup_resume_log)

    # Separate fully-async resume log starting at step 4 works with start_step=4.
    async_resume = tmp_path / "async-resume.log"
    async_resume.write_text(
        "\x1b[32mBatch 8 transferred successfully for rollout_id: 4\x1b[0m\n" + step4_line,
        encoding="utf-8",
    )
    mod["check_transfers"](async_resume, 4, start_step=4)
    assert mod["check_step"](async_resume, 4, "grpo")["global_batch_size"] == 32


def test_muse_glimmer_16xnpu_sft_recipe_modes_and_fallbacks(tmp_path):
    """Verify 16xNPU SFT VPP=2 defaults and VPP=1 fallbacks pass static recipe checks."""
    script = ROOT / "scripts/training/sft/run-muse-glimmer-1.5-30B-sft-16xnpu.sh"
    helper = ROOT / "scripts/entrypoint/runtime-env-npu.sh"
    for path in (script, helper):
        syntax = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, check=False)
        assert syntax.returncode == 0, syntax.stderr

    base_env = {
        "PATH": os.environ["PATH"],
        "MODEL_DIR": str(tmp_path / "models"),
        "PROMPT_DATA": str(tmp_path / "train.jsonl"),
        "SAVE_DIR": str(tmp_path / "out"),
        "DRY_RUN": "1",
    }

    # 1. Default frozen-ViT 16xNPU recipe emits VPP=2 + 16K packing / 32K admission and passes check_argv.py.
    default_res = subprocess.run(
        ["bash", str(script), "submit"],
        env=base_env,
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    payload = json.loads(default_res.stdout)
    argv = payload["argv"]
    env_vars = payload["runtime_env"]["env_vars"]
    assert argv[argv.index("--seq-length") + 1] == "32768"
    assert argv[argv.index("--max-tokens-per-gpu") + 1] == "16384"
    assert argv[argv.index("--sft-oversize-strategy") + 1] == "custom"
    assert (
        argv[argv.index("--sft-oversize-custom-function-path") + 1]
        == "relax.engine.sft.dataset.oversize.keep_within_sequence_limit"
    )
    assert (
        argv[argv.index("--hybrid-layer-pattern") + 1] == "****|*******|********|*******|*****|*******|*******|*******"
    )
    assert argv[argv.index("--optimizer-offload-fraction") + 1] == "0.3"
    assert "--no-overlap-p2p-communication" in argv
    assert "--decoder-first-pipeline-num-layers" not in argv
    assert env_vars["PYTORCH_NPU_ALLOC_CONF"] == "expandable_segments:True"
    assert env_vars["RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS"] == "1"

    check_res = subprocess.run(
        [sys.executable, str(TOOLS / "check_argv.py"), "16", "--expect-backend", "megatron"],
        input=default_res.stdout,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert check_res.returncode == 0, check_res.stderr

    # 2. Frozen ViT with HYBRID_PP_PATTERN="" falls back to VPP=1 (10|15|15|12) + full offload.
    vpp1_frozen = json.loads(
        subprocess.run(
            ["bash", str(script), "submit"],
            env={**base_env, "HYBRID_PP_PATTERN": ""},
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
    )
    f_argv = vpp1_frozen["argv"]
    assert f_argv[f_argv.index("--decoder-first-pipeline-num-layers") + 1] == "10"
    assert f_argv[f_argv.index("--decoder-last-pipeline-num-layers") + 1] == "12"
    assert f_argv[f_argv.index("--optimizer-offload-fraction") + 1] == "1.0"
    assert "--hybrid-layer-pattern" not in f_argv
    assert "--no-overlap-p2p-communication" not in f_argv
    assert vpp1_frozen["runtime_env"]["env_vars"]["PYTORCH_NPU_ALLOC_CONF"] == "expandable_segments:False"

    # 3. Unfrozen ViT falls back to VPP=1 (8|16|16|12) + full offload, and --no-use-health-check disables health check.
    unfrozen = json.loads(
        subprocess.run(
            ["bash", str(script), "submit", "--no-use-health-check"],
            env={**base_env, "FREEZE_VISION_MODEL": "0"},
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
    )
    u_argv = unfrozen["argv"]
    assert u_argv[u_argv.index("--decoder-first-pipeline-num-layers") + 1] == "8"
    assert u_argv[u_argv.index("--decoder-last-pipeline-num-layers") + 1] == "12"
    assert u_argv[u_argv.index("--optimizer-offload-fraction") + 1] == "1.0"
    assert "--hybrid-layer-pattern" not in u_argv
    assert "--use-health-check" not in u_argv


@pytest.mark.parametrize("ray_serializer", ["list2cmdline", "shlex_join"])
def test_submit_910c_job_ray_entrypoint_quoting_roundtrip(tmp_path, ray_serializer):
    """Verify submit_910c_job survives both Ray <=2.55 (list2cmdline) and Ray >=2.56 (shlex.join)."""
    import shlex

    helper = ROOT / "scripts/entrypoint/runtime-env-npu.sh"
    stub_pkg = tmp_path / "stub_ray" / "ray" / "dashboard" / "modules" / "job"
    stub_pkg.mkdir(parents=True)
    for parent in (
        tmp_path / "stub_ray" / "ray",
        tmp_path / "stub_ray" / "ray" / "dashboard",
        tmp_path / "stub_ray" / "ray" / "dashboard" / "modules",
        stub_pkg,
    ):
        (parent / "__init__.py").write_text("", encoding="utf-8")
    cli_src = (
        "import shlex\ndef submit(entrypoint):\n    return shlex.join(entrypoint)\n"
        if ray_serializer == "shlex_join"
        else "import subprocess\ndef submit(entrypoint):\n    return subprocess.list2cmdline(entrypoint)\n"
    )
    (stub_pkg / "cli.py").write_text(cli_src, encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    captured = tmp_path / "ray_argv.json"
    (bin_dir / "ray").write_text(
        f"#!{sys.executable}\nimport json, sys\nopen({str(captured)!r}, 'w').write(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    (bin_dir / "ray").chmod(0o755)

    test_args = [
        "--hybrid-layer-pattern",
        "****|*******|********|*******|*****|*******|*******|*******",
        "--multimodal-keys",
        '{"video":"videos"}',
        "--resource",
        '{"sft": [1, 0], "actor": [1, 16]}',
        "--train-env-vars",
        '{"A":"1","B":"2"}',
        "--tab-val",
        "has\ttab|pipe",
        "--empty-val",
        "",
        "--mixed-val",
        "a'b\"c|d*e$f",
    ]
    quoted_cli = " ".join(shlex.quote(a) for a in test_args)
    submit_cmd = (
        f'source "{helper}"; '
        "extra_env=(RELAX_SELECTIVE_LOGITS); "
        'export EXP_NAME=test-quote SAVE_DIR="$PWD" LOG_DIR="$PWD/logs" HOST_IP=127.0.0.1; '
        f"submit_910c_job submit http://127.0.0.1:8265 extra_env {quoted_cli}"
    )
    subprocess.run(
        ["bash", "-c", submit_cmd],
        env={
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(tmp_path / "stub_ray"),
        },
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    ray_argv = json.loads(captured.read_text(encoding="utf-8"))
    entrypoint = ray_argv[ray_argv.index("--") + 1 :]
    assert entrypoint[:3] == ["python3", "-m", "relax.entrypoints.train"]

    probe = [sys.executable, "-c", "import json, sys; print(json.dumps(sys.argv[1:]))", *entrypoint[3:]]
    shell_cmd = shlex.join(probe) if ray_serializer == "shlex_join" else subprocess.list2cmdline(probe)
    for shell in ("/bin/sh", "bash"):
        parsed = json.loads(
            subprocess.run([shell, "-c", shell_cmd], cwd=tmp_path, check=True, capture_output=True, text=True).stdout
        )
        assert parsed == test_args


def test_submit_910c_job_fails_loudly_on_unrecognized_ray_serializer(tmp_path):
    """Verify submit_910c_job aborts with diagnostics instead of silently falling back when Ray probing fails."""
    helper = ROOT / "scripts/entrypoint/runtime-env-npu.sh"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Non-Python bash shim must fall back to python3 rather than executing Python code with /bin/bash.
    (bin_dir / "ray").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (bin_dir / "ray").chmod(0o755)
    stub_pkg = tmp_path / "stub_bad_ray" / "ray" / "dashboard" / "modules" / "job"
    stub_pkg.mkdir(parents=True)
    for parent in (
        tmp_path / "stub_bad_ray" / "ray",
        tmp_path / "stub_bad_ray" / "ray" / "dashboard",
        tmp_path / "stub_bad_ray" / "ray" / "dashboard" / "modules",
        stub_pkg,
    ):
        (parent / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "cli.py").write_text("def submit(entrypoint):\n    return ' '.join(entrypoint)\n", encoding="utf-8")

    submit_cmd = (
        f'source "{helper}"; '
        "extra_env=(RELAX_SELECTIVE_LOGITS); "
        'export EXP_NAME=test-fail SAVE_DIR="$PWD" LOG_DIR="$PWD/logs" HOST_IP=127.0.0.1; '
        'submit_910c_job submit http://127.0.0.1:8265 extra_env --hybrid-layer-pattern "****|****"'
    )
    res = subprocess.run(
        ["bash", "-c", submit_cmd],
        env={
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(tmp_path / "stub_bad_ray"),
        },
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 2
    assert "unrecognized Ray job submit entrypoint serializer" in res.stderr
    assert "aborting ray job submit" in res.stderr
