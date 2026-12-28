# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU unit tests for Qwen4 256K RL optimizations and recipe script."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[4]
RECIPE_PATH = REPO_ROOT / "scripts/training/text/run-qwen4-35B-A3B-grpo-256k-16xh800.sh"


def test_token_routes_local_query_positions_and_canonical_sort():
    from relax.models.qwen3_8.ops.qsa_mixed_ops.routes import token_routes

    # Two documents: [0..16) and [16..32), local queries at physical positions [14, 26].
    # Unsorted selected block IDs should be canonicalized for Grouped CP reduction order.
    selection = SimpleNamespace(
        selected_ids=torch.tensor([[2, 0, -1], [1, 0, -1]], dtype=torch.int32),
        positions=torch.tensor([[14, 10]], dtype=torch.int32),
        compress_ratio=4,
    )
    query_positions = torch.tensor([14, 26], dtype=torch.int64)
    routes = token_routes(selection, 1, 2, query_positions=query_positions)
    assert routes.shape == (1, 2, 15)  # 3 blocks * 4 + 3 tail slots
    # Row 0 (doc_start = 0): sorted ids = [-1, 0, 2] -> [-1*4, 0..3, 8..11], tail for pos=14 (count=3): [12, 13, 14]
    assert routes[0, 0].tolist() == [-1, -1, -1, -1, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14]
    # Row 1 (doc_start = 16): sorted ids = [-1, 0, 1] -> [-1*4, 16..19, 20..23], tail for pos=10: [24, 25, 26]
    assert routes[0, 1].tolist() == [-1, -1, -1, -1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]


def test_token_routes_local_query_positions_validation():
    from relax.models.qwen3_8.ops.qsa_mixed_ops.routes import token_routes

    selection = SimpleNamespace(
        selected_ids=torch.zeros((2, 2, 2), dtype=torch.int32),
        positions=torch.zeros((2, 2), dtype=torch.int32),
        compress_ratio=4,
    )
    with pytest.raises(ValueError, match="Local-Q token routes"):
        token_routes(selection, 2, 2, query_positions=torch.tensor([0, 1]))


def test_hc_triton_mix_supports_none_inject(monkeypatch):
    from relax.models.qwen3_8.ops import hc_triton_mix

    x = torch.randn(4, 1, 16)
    norm_w = torch.ones(16)
    down_w = torch.randn(4, 16)
    up_w = torch.randn(16, 4)

    monkeypatch.setattr(hc_triton_mix, "grouped_rms_norm", lambda t, w, g, eps: t)
    monkeypatch.setattr(hc_triton_mix, "hc_scale_silu", lambda t, s: torch.nn.functional.silu(t * s))
    monkeypatch.setattr(hc_triton_mix, "hc_mix_and_reduce", lambda up, normed, n: (up + normed)[..., :4])

    block_input, inject = hc_triton_mix.triton_mix(x, norm_w, down_w, up_w, None, 4, 1e-6)
    assert block_input.shape == (4, 1, 4)
    assert inject is None


def test_hc_fused_mix_routes_none_inject_to_triton_only_when_enabled(monkeypatch):
    from relax.models.qwen3_8.ops import hc_fused_mix, hc_triton_mix

    stub_utils = ModuleType("megatron.core.utils")
    stub_utils.ensure_params_ready = None
    for mod_name in ("megatron", "megatron.core"):
        monkeypatch.setitem(sys.modules, mod_name, sys.modules.get(mod_name, ModuleType(mod_name)))
    monkeypatch.setitem(sys.modules, "megatron.core.utils", stub_utils)

    called: list[str] = []
    monkeypatch.setattr(hc_fused_mix, "_supported", lambda hc, x, ensure_ready: True)
    monkeypatch.setattr(
        hc_triton_mix,
        "triton_mix",
        lambda x, nw, dw, uw, iw, n, eps: called.append("triton") or (x[..., :4], None),
    )
    monkeypatch.setattr(
        hc_fused_mix,
        "compiled_mix",
        lambda fixed_width, recompute_activations=False: (
            lambda x, nw, dw, uw, iw, n, eps: called.append("compiled") or (x[..., :4], None)
        ),
    )

    hc = SimpleNamespace(
        n=4,
        norm_eps=1e-6,
        hc_norm=SimpleNamespace(weight=torch.ones(16), _forward_pre_hooks={}),
        input_mix_weight_down=SimpleNamespace(weight=torch.randn(4, 16), _forward_pre_hooks={}),
        input_mix_weight_up=SimpleNamespace(weight=torch.randn(16, 4), _forward_pre_hooks={}),
        block_inject_weight=None,
    )
    x = torch.randn(4, 1, 16)

    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_MIX", "0")
    out, inject = hc_fused_mix.fused_mix(hc, x)
    assert inject is None and out.shape == (4, 1, 4)
    assert called == ["compiled"]

    called.clear()
    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_MIX", "1")
    out, inject = hc_fused_mix.fused_mix(hc, x)
    assert inject is None and out.shape == (4, 1, 4)
    assert called == ["triton"]


def test_qsa_community_validate_backend_allows_grouped_cp(monkeypatch):
    # Provide stub megatron module when running in CPU-only environments.
    stub_qsa = ModuleType("megatron.core.transformer.experimental_attention_variant.qsa")
    stub_qsa.QSACoreAttention = object
    stub_qsa.QSASelection = object
    for mod_name in (
        "megatron",
        "megatron.core",
        "megatron.core.transformer",
        "megatron.core.transformer.experimental_attention_variant",
    ):
        monkeypatch.setitem(sys.modules, mod_name, sys.modules.get(mod_name, ModuleType(mod_name)))
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.experimental_attention_variant.qsa", stub_qsa)
    monkeypatch.setenv("RELAX_QWEN38_QSA_COMMUNITY_BACKEND", "mixed")
    monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "id_sparse")
    monkeypatch.setenv("RELAX_QWEN38_QSA_CP", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_FUSED_SELECTOR", "0")
    monkeypatch.setenv("RELAX_QWEN38_QSA_MIXED_LONG_BACKEND", "grouped_cp")

    mod = importlib.import_module("relax.models.qwen3_8.qsa_community")
    mod.validate_backend()

    monkeypatch.setenv("RELAX_QWEN38_QSA_CP", "0")
    with pytest.raises(ValueError, match="RELAX_QWEN38_QSA_CP=1"):
        mod.validate_backend()

    from relax.models.qwen3_8.ops.qsa_mixed_ops import attention_for_selection

    q = torch.zeros(1, 4, 16, 256, dtype=torch.bfloat16)
    kv = torch.zeros(1, 4, 2, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="context_parallel_size > 1"):
        attention_for_selection(q, kv, kv, SimpleNamespace(compress_ratio=4, selected_ids=None), 0.0625, False)


def test_qsa_cute_cp_grouped_cp_requires_cuda(monkeypatch):
    from relax.models.qwen3_8.ops.qsa_cute import cp as qsa_cp

    monkeypatch.setenv("RELAX_QWEN38_QSA_MIXED_LONG_BACKEND", "grouped_cp")
    monkeypatch.setattr(qsa_cp.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(qsa_cp, "gather_sequence", lambda tensor, group, reorder: tensor)

    owner = SimpleNamespace(pg_collection=SimpleNamespace(cp=object()), softmax_scale=0.0625)
    packed = SimpleNamespace(qkv_format="thd")
    selection = SimpleNamespace(
        _relax_qsa_query_positions=torch.arange(2, dtype=torch.int64),
        _relax_qsa_key_reorder=torch.arange(2, dtype=torch.int64),
    )
    q = torch.zeros(2, 16, 256, dtype=torch.bfloat16)
    kv = torch.zeros(2, 2, 256, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="Grouped CP requires CUDA tensors"):
        qsa_cp.core_forward(owner, q, kv, kv, selection, packed)


@pytest.mark.parametrize(
    ("src_device", "src_dtype", "pinned", "allow_non_blocking", "expected_calls"),
    [
        (
            torch.device("cpu"),
            torch.int32,
            True,
            True,
            [{"device": torch.device("cuda", 0), "non_blocking": True}, {"dtype": torch.long}],
        ),
        (
            torch.device("cpu"),
            torch.int32,
            False,
            True,
            [{"device": torch.device("cuda", 0), "non_blocking": False}, {"dtype": torch.long}],
        ),
        (
            torch.device("cpu"),
            torch.int32,
            True,
            False,
            [{"device": torch.device("cuda", 0), "non_blocking": False}, {"dtype": torch.long}],
        ),
        (
            torch.device("cuda", 0),
            torch.long,
            False,
            True,
            [],
        ),
    ],
    ids=["pinned_cuda_async", "unpinned_cpu_sync", "backend_disallows_async", "already_on_device_long"],
)
def test_routing_replay_transfer_respects_pinning_and_backend_policy(
    monkeypatch,
    src_device,
    src_dtype,
    pinned,
    allow_non_blocking,
    expected_calls,
):
    from relax.distributed.replay_manager.backend import megatron as replay_megatron

    recorded_calls: list[dict] = []

    class _FakeTensor:
        def __init__(self, device, dtype, is_pinned_flag):
            self.device = device
            self.dtype = dtype
            self._pinned = is_pinned_flag

        def is_pinned(self):
            return self._pinned

        def to(self, **kwargs):
            recorded_calls.append(kwargs)
            next_device = kwargs.get("device", self.device)
            next_dtype = kwargs.get("dtype", self.dtype)
            return _FakeTensor(next_device, next_dtype, False if next_device != self.device else self._pinned)

    replay = object.__new__(replay_megatron.RoutingReplay)
    replay.channel = MagicMock()
    replay.channel.consume.side_effect = lambda _stage: _FakeTensor(src_device, src_dtype, pinned)
    monkeypatch.setattr(replay_megatron.device_utils, "make_current_torch_device", lambda: torch.device("cuda", 0))
    monkeypatch.setattr(replay_megatron.device_utils, "use_non_blocking_copy", lambda: allow_non_blocking)

    replay.pop_forward()
    replay.pop_backward()
    assert recorded_calls == expected_calls + expected_calls


def test_hopper_256k_recipe_branches_and_dosa_json_propagation(tmp_path: Path):
    assert RECIPE_PATH.is_file()
    subprocess.run(["bash", "-n", str(RECIPE_PATH)], check=True)
    save_dir = tmp_path / "save"
    base_env = {
        **os.environ,
        "DRY_RUN": "1",
        "MODEL_DIR": "/tmp/dummy-qwen4-model",
        "DATA_DIR": "/tmp/dummy-data",
        "SAVE_DIR": str(save_dir),
        "MEGATRON": "/tmp/dummy-megatron",
    }
    base_env.pop("QWEN38_DOSA_INTERVAL_CONFIG", None)

    proc = subprocess.run(["bash", str(RECIPE_PATH)], env=base_env, capture_output=True, text=True, check=True)
    assert "--save " not in proc.stdout
    assert "--debug-train-only" not in proc.stdout

    save_proc = subprocess.run(
        ["bash", str(RECIPE_PATH)],
        env={**base_env, "ENABLE_SAVE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--save " in save_proc.stdout

    debug_proc = subprocess.run(
        ["bash", str(RECIPE_PATH)],
        env={**base_env, "DEBUG_TRAIN_ONLY": "1", "DEBUG_ROLLOUT_DATA": "/tmp/batch_{rollout_id}.pt"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--debug-train-only" in debug_proc.stdout
    assert "--load-debug-rollout-data" in debug_proc.stdout

    # Verify Ray runtime_env propagation keeps both default and overridden DoSA JSON valid.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "ray_argv.json"
    fake_ray = fake_bin / "ray"
    fake_ray.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['CAPTURE_RAY_ARGV']).write_text(json.dumps(sys.argv[1:]))\n"
    )
    fake_ray.chmod(0o755)

    for override, expected in (
        (None, {"boundary_reuse_topk": True}),
        ('{"capacity":512}', {"capacity": 512}),
    ):
        sub_env = {
            **base_env,
            "DRY_RUN": "0",
            "RELAX_ENTRYPOINT_MODE": "test",
            "RELAX_UNRELATED_TEST_VAR": "should-not-propagate",
            "CAPTURE_RAY_ARGV": str(capture),
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        }
        if override is not None:
            sub_env["QWEN38_DOSA_INTERVAL_CONFIG"] = override
        subprocess.run(["bash", str(RECIPE_PATH)], env=sub_env, capture_output=True, text=True, check=True)
        argv = json.loads(capture.read_text())
        runtime_arg = next(arg for arg in argv if arg.startswith("--runtime-env-json="))
        env_vars = json.loads(runtime_arg.split("=", 1)[1])["env_vars"]
        assert env_vars["RELAX_FUSED_LOGPROB_ENTROPY"] == "1"
        assert "RELAX_SKIP_CLUSTER_CLEANUP" not in env_vars
        assert "RELAX_UNRELATED_TEST_VAR" not in env_vars
        assert "RELAX_ENTRYPOINT_MODE" not in env_vars
        propagated = set(env_vars["RELAX_PROPAGATE_ENV_VARS"].split(","))
        assert "RELAX_FUSED_LOGPROB_ENTROPY" in propagated
        assert "RELAX_SKIP_CLUSTER_CLEANUP" not in propagated
        parsed = json.loads(env_vars["QWEN38_DOSA_INTERVAL_CONFIG"])
        for key, value in expected.items():
            assert parsed[key] == value
