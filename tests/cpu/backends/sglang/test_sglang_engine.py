# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
import sys
from dataclasses import make_dataclass
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


pytest_plugins = ["tests.cpu.backends.sglang.test_router_registration"]


@pytest.mark.parametrize("node_rank", [0, 1])
def test_launch_server_process_returns_owned_process_and_only_head_waits(monkeypatch, sglang_engine_module, node_rank):
    module = sglang_engine_module
    events = []

    process = Mock()
    process.start.side_effect = lambda: events.append("start")
    process.is_alive.return_value = True
    multiprocessing = SimpleNamespace(set_start_method=Mock(), Process=Mock(return_value=process))

    wait = Mock(side_effect=lambda **_kwargs: events.append("wait"))
    monkeypatch.setattr(module, "multiprocessing", multiprocessing)
    monkeypatch.setattr(module, "_wait_server_healthy", wait)
    monkeypatch.setattr(module.os, "getpid", lambda: 123)
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", False, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    server_args = SimpleNamespace(node_rank=node_rank, url=lambda: "http://worker:8000", api_key="api_key")

    assert module.launch_server_process(server_args) is process

    multiprocessing.set_start_method.assert_called_once_with("spawn", force=True)
    multiprocessing.Process.assert_called_once_with(
        target=module._launch_server_with_patches, args=(server_args, 123, False)
    )
    process.start.assert_called_once_with()
    if node_rank == 0:
        assert events == ["start", "wait"]
        wait.assert_called_once()
        assert wait.call_args.kwargs["base_url"] == "http://worker:8000"
        assert wait.call_args.kwargs["api_key"] == "api_key"
        assert wait.call_args.kwargs["is_process_alive"]()
        process.is_alive.assert_called_once_with()
    else:
        assert events == ["start"]
        wait.assert_not_called()


@pytest.mark.parametrize(
    ("routing_replay", "parent_alive", "references", "reference_publication", "disaggregation_mode"),
    [
        (False, True, False, False, "null"),
        (True, True, False, False, "null"),
        (False, False, False, False, "null"),
        (False, True, True, True, "null"),
        (True, True, True, True, "null"),
        (False, True, True, False, "prefill"),
    ],
    ids=["plain-launch", "patched-launch", "parent-exited", "references", "references-optimized", "pd-native"],
)
@pytest.mark.parametrize("weight_plugin", [False, True])
def test_server_child_installs_parent_guard_before_check_and_preserves_patches(
    monkeypatch,
    sglang_engine_module,
    routing_replay,
    parent_alive,
    references,
    reference_publication,
    disaggregation_mode,
    weight_plugin,
):
    module = sglang_engine_module
    events = []
    http_server = ModuleType("sglang.srt.entrypoints.http_server")
    http_server.launch_server = Mock(side_effect=lambda *_args, **_kwargs: events.append("launch"))
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.http_server", http_server)
    monkeypatch.setattr(
        sys.modules["sglang.srt.utils"],
        "kill_itself_when_parent_died",
        lambda: events.append("guard"),
        raising=False,
    )

    def getppid():
        events.append("parent_check")
        return 123 if parent_alive else 1

    monkeypatch.setattr(module.os, "getppid", getppid)
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", routing_replay, raising=False)
    plugin = ModuleType("relax.distributed.weight_sync.sglang_http")
    plugin.install_http_extension = lambda: events.append("weight_plugin")
    monkeypatch.setitem(sys.modules, "relax.distributed.weight_sync.sglang_http", plugin)
    if weight_plugin:
        monkeypatch.setenv("RELAX_WEIGHT_VERSION_PLUGIN", "1")
    else:
        monkeypatch.delenv("RELAX_WEIGHT_VERSION_PLUGIN", raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_REPLAY_REFERENCES", references)
    server_args = SimpleNamespace(disaggregation_mode=disaggregation_mode)
    module._launch_server_with_patches(server_args, 123, reference_publication)

    if parent_alive:
        assert events == ["guard", "parent_check"] + (["weight_plugin"] if weight_plugin else []) + ["launch"]
        kwargs = {"run_scheduler_process_func": module._patched_run_scheduler_process} if routing_replay else {}
        if reference_publication:
            from relax.distributed.replay_manager.backend.sglang import (
                run_reference_detokenizer,
                run_reference_scheduler,
            )

            kwargs = {
                "run_scheduler_process_func": run_reference_scheduler,
                "run_detokenizer_process_func": run_reference_detokenizer,
            }
        http_server.launch_server.assert_called_once_with(server_args, **kwargs)
    else:
        assert events == ["guard", "parent_check"]
        http_server.launch_server.assert_not_called()


def test_local_genrm_does_not_start_reference_scheduler(monkeypatch, sglang_engine_module):
    module = sglang_engine_module
    monkeypatch.setattr(module.Envs, "RELAX_REPLAY_REFERENCES", True)
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", False, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    monkeypatch.setattr(module, "ServerArgs", SimpleNamespace)
    monkeypatch.setattr(
        module,
        "_compute_genrm_server_args",
        Mock(
            return_value=(
                {"node_rank": 0, "host": "127.0.0.1", "port": 5000, "dp_size": 1, "disaggregation_mode": "null"},
                [],
            )
        ),
    )

    http_server = ModuleType("sglang.srt.entrypoints.http_server")
    http_server.launch_server = Mock()
    monkeypatch.setitem(sys.modules, http_server.__name__, http_server)
    monkeypatch.setattr(sys.modules["sglang.srt.utils"], "kill_itself_when_parent_died", lambda: None, raising=False)
    process = SimpleNamespace(pid=123, is_alive=lambda: False)

    def launch(server_args, *, reference_publication=False, on_started):
        on_started(process)
        module._launch_server_with_patches(server_args, module.os.getppid(), reference_publication)
        return process

    monkeypatch.setattr(module, "launch_server_process", launch)
    engine = module.GenRMEngine(
        SimpleNamespace(
            rollout_external=False,
            optimize_routing_replay=False,
            sglang_external_model_package=None,
            warm_hf_checkpoint_page_cache=False,
        ),
        rank=0,
    )
    engine.init("127.0.0.1:6000", 5000, 6001, host="127.0.0.1")
    assert engine.process is process
    http_server.launch_server.assert_called_once_with(
        SimpleNamespace(node_rank=0, host="127.0.0.1", port=5000, dp_size=1, disaggregation_mode="null")
    )


@pytest.fixture
def expert_sync_engine_module(monkeypatch, sglang_engine_module):
    import relax.utils

    misc = ModuleType("relax.utils.misc")
    misc.get_hf_config = Mock()
    monkeypatch.setitem(sys.modules, misc.__name__, misc)
    monkeypatch.setattr(relax.utils, "misc", misc, raising=False)
    return sglang_engine_module


@pytest.mark.parametrize(
    "external, attach_kwargs, disaggregation",
    [(True, None, "null"), (False, {"server_url": "http://worker"}, "null"), (False, None, "prefill")],
    ids=["external", "attached", "prefill-decode"],
)
def test_engine_rejects_mm_replay_without_local_capture(
    monkeypatch, sglang_engine_module, external, attach_kwargs, disaggregation
):
    module = sglang_engine_module
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        use_rollout_indexer_replay=False,
        enable_mtp_training=False,
        rollout_external=external,
        use_rollout_mm_embedding_replay=True,
        sglang_router_ip=None,
        sglang_router_port=None,
    )
    engine = module.SGLangEngine(args, rank=0)
    monkeypatch.setattr(module.Envs, "RELAX_REPLAY_REFERENCES", True)
    monkeypatch.setattr(
        module, "_compute_server_args", lambda *args, **kwargs: ({"disaggregation_mode": disaggregation}, [])
    )
    monkeypatch.setattr(engine, "_init_normal", Mock())
    monkeypatch.setattr(engine, "_init_external", Mock())
    with pytest.raises(ValueError, match="requires local SGLang capture"):
        engine.init("127.0.0.1:6000", 5000, 6001, host="127.0.0.1", init_external_kwargs=attach_kwargs)
    engine._init_normal.assert_not_called()
    engine._init_external.assert_not_called()


@pytest.mark.parametrize(
    ("enable_mtp_training", "speculative_algorithm", "overrides", "expected"),
    [
        (True, "EAGLE", None, False),
        (False, None, None, False),
        (False, "EAGLE", None, True),
        (False, None, {"speculative_algorithm": "EAGLE"}, True),
        (False, "EAGLE", {"speculative_algorithm": None}, False),
    ],
)
def test_draft_weights_cpu_backup_follows_mtp_and_speculative_config(
    enable_mtp_training, speculative_algorithm, overrides, expected
):
    pytest.importorskip("sglang.srt.server_args", exc_type=ImportError)

    from relax.backends.sglang.sglang_engine import _enable_draft_weights_cpu_backup

    args = SimpleNamespace(
        enable_mtp_training=enable_mtp_training,
        sglang_speculative_algorithm=speculative_algorithm,
    )

    assert _enable_draft_weights_cpu_backup(args, overrides) is expected


@pytest.mark.parametrize("omni", [False, True])
def test_expert_sync_layout_uses_runtime_overrides(monkeypatch, expert_sync_engine_module, omni):
    from relax.utils import misc

    module = expert_sync_engine_module
    engine = object.__new__(module.SGLangEngine)
    engine.node_rank = 0
    engine.worker_type = "regular"
    engine.server_host, engine.server_port = "localhost", 1234
    response = Mock()
    response.json.return_value = {
        "model_path": "/test/runtime-model",
        "tp_size": 16,
        "ep_size": 16,
        "enable_eplb": True,
        "moe_dp_size": 1,
        "ignored_server_field": "ignored",
        "json_model_override_args": "{}",
        "custom_weight_loader": ["relax.backends.sglang.weight_loader.load_expert_slices"],
        "speculative_draft_model_path": "/test/runtime-model",
    }
    get = Mock(return_value=response)
    text = SimpleNamespace(num_experts=896, n_shared_experts=1)
    config = Mock(
        return_value=SimpleNamespace(thinker_config=SimpleNamespace(text_config=text))
        if omni
        else SimpleNamespace(text_config=text)
    )
    monkeypatch.setattr(module.requests, "get", get)
    monkeypatch.setattr(misc, "get_hf_config", config)
    result = engine.get_expert_weight_sync_layout()
    assert result["enable_eplb"] is True
    assert result["num_experts"] == 896
    assert result["num_shared_experts"] == 1
    assert result["speculative_draft_model_path"] == "/test/runtime-model"
    assert result["custom_weight_loader"] == ["relax.backends.sglang.weight_loader.load_expert_slices"]
    assert "ignored_server_field" not in result
    config.assert_called_once_with("/test/runtime-model")
    get.assert_called_once_with("http://localhost:1234/server_info", timeout=30)
    response.raise_for_status.assert_called_once()


@pytest.mark.parametrize(
    ("algorithm", "draft_model_path", "draft_revision", "external_draft", "selector"),
    [
        ("NEXTN", None, None, None, "all"),
        ("NEXTN", "/policy", None, None, "all"),
        ("NEXTN", "/policy", "other-revision", None, None),
        ("NEXTN", "/separate-draft", None, None, None),
        ("NEXTN", None, None, "/policy", "all"),
        ("NEXTN", None, None, "/separate-draft", None),
        ("EAGLE", None, None, None, None),
        (None, None, None, None, None),
    ],
)
def test_distributed_update_selects_same_checkpoint_nextn_runners(
    monkeypatch, sglang_engine_module, algorithm, draft_model_path, draft_revision, external_draft, selector
):
    module = sglang_engine_module
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        use_rollout_indexer_replay=False,
        enable_mtp_training=False,
        rollout_external=external_draft is not None,
        sglang_router_ip=None,
        sglang_router_port=None,
        fully_async=True,
        rollout_num_gpus_per_engine=1,
        coordinator_url="http://dcs",
    )
    create_client = Mock()
    monkeypatch.setattr(module, "create_client", create_client)
    engine = module.SGLangEngine(args, rank=0)
    server_args = {
        "node_rank": 0,
        "host": "127.0.0.1",
        "port": 5000,
        "model_path": "/policy",
        "speculative_algorithm": algorithm,
        "speculative_draft_model_path": draft_model_path,
        "speculative_draft_model_revision": draft_revision,
    }
    monkeypatch.setattr(module, "_compute_server_args", Mock(return_value=(server_args, [])))
    monkeypatch.setattr(engine, "_init_normal", Mock())
    monkeypatch.setattr(engine, "get_pid_and_node_id", Mock(return_value={}), raising=False)
    if external_draft is not None:
        actual = {**server_args, "speculative_algorithm": "EAGLE", "speculative_draft_model_path": external_draft}
        monkeypatch.setattr(module, "_wait_server_healthy", Mock())
        monkeypatch.setattr(module.requests, "get", Mock(return_value=Mock(json=Mock(return_value=actual))))
    engine.init("127.0.0.1:6000", 5000, 6001, host="127.0.0.1", skip_router_registration=True)
    if external_draft is None:
        engine._init_normal.assert_called_once_with(server_args, reference_publication=False)
    assert create_client.call_args.kwargs["metadata"]["sync_nextn_draft"] is (selector == "all")

    request = Mock(return_value={"success": True})
    monkeypatch.setattr(engine, "_make_request", request)
    engine.update_weights_from_distributed(
        ["mtp.layers.0.o_proj.weight_scale_inv"], ["torch.float32"], [[1, 1]], "rollout", weight_version="7"
    )
    payload = {
        "names": ["mtp.layers.0.o_proj.weight_scale_inv"],
        "dtypes": ["float32"],
        "shapes": [[1, 1]],
        "group_name": "rollout",
        "flush_cache": False,
        "weight_version": "7",
    }
    if selector is not None:
        payload["selector"] = selector
    request.assert_called_once_with("update_weights_from_distributed", payload)


def test_expert_sync_version_commit_does_not_abort_again(monkeypatch, sglang_engine_module):
    engine = object.__new__(sglang_engine_module.SGLangEngine)
    request = Mock(return_value={"success": True})
    monkeypatch.setattr(engine, "_make_request", request)
    assert engine.update_weight_version("7") == {"success": True}
    request.assert_called_once_with("update_weight_version", {"new_version": "7", "abort_all_requests": False})


@pytest.mark.parametrize(
    ("runtime", "accelerator", "local_engine", "expected_backend"),
    [
        ({}, "cuda", True, "triton"),
        ({"moe_runner_backend": "triton"}, "cuda", True, "triton"),
        ({"moe_runner_backend": "flashinfer_trtllm"}, "cuda", True, "flashinfer_trtllm"),
        ({"moe_runner_backend": "triton_kernel"}, "cuda", True, "triton_kernel"),
        ({"moe_runner_backend": "deep_gemm"}, "cuda", True, "deep_gemm"),
        ({"moe_runner_backend": "flashinfer_cutlass"}, "cuda", True, "flashinfer_cutlass"),
        ({"moe_runner_backend": "deep_gemm"}, "rocm", True, "deep_gemm"),
        ({"moe_a2a_backend": "deepep"}, "cuda", True, "triton"),
        ({"device": "cpu"}, "cuda", True, "auto"),
        ({}, "rocm", True, "auto"),
        (None, "cuda", True, "auto"),
        ({}, "cuda", False, "auto"),
        ({"moe_runner_backend": "deep_gemm"}, "cuda", False, "deep_gemm"),
        ({"moe_runner_backend": "flashinfer_cutlass"}, "cuda", False, "flashinfer_cutlass"),
    ],
)
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_expert_sync_auto_uses_scheduler_config_and_dtype_resolver(
    monkeypatch, expert_sync_engine_module, runtime, accelerator, local_engine, expected_backend, dtype
):
    from relax.utils import misc

    module = expert_sync_engine_module
    engine = object.__new__(module.SGLangEngine)
    engine.node_rank, engine.worker_type = 0, "regular"
    engine.server_host, engine.server_port = "localhost", 1234
    if local_engine:
        engine.process = Mock(is_alive=Mock(return_value=False))
    startup = dict(
        model_path="/test/model",
        dtype="auto",
        device="cuda",
        moe_runner_backend="auto",
        moe_a2a_backend="none",
        disable_shared_experts_fusion=True,
    )
    states = [] if runtime is None else [startup | runtime]
    response = Mock()
    response.json.return_value = startup | {"internal_states": states}
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    text_config = SimpleNamespace(num_experts=256, dtype=dtype)
    monkeypatch.setattr(misc, "get_hf_config", lambda _: SimpleNamespace(text_config=text_config))
    model_config = ModuleType("sglang.srt.configs.model_config")
    resolver = Mock(return_value=f"torch.{dtype}")
    model_config._get_and_verify_dtype = resolver
    monkeypatch.setitem(sys.modules, model_config.__name__, model_config)
    monkeypatch.setattr(module.device_utils, "get_accelerator_type", lambda: accelerator, raising=False)
    monkeypatch.setattr(module.device_utils, "AcceleratorType", SimpleNamespace(CUDA="cuda"), raising=False)

    layout = engine.get_expert_weight_sync_layout()

    assert layout["moe_runner_backend"] == expected_backend
    assert layout["is_cuda"] is (
        local_engine and accelerator == "cuda" and (runtime or {}).get("device", "cuda") == "cuda"
    )
    assert layout["dtype"] == dtype
    assert layout["disable_shared_experts_fusion"] is True
    resolver.assert_called_once_with(text_config, "auto")
    assert module.requests.get.call_count == (2 if runtime is None else 1)
    assert startup["dtype"] == startup["moe_runner_backend"] == "auto"


@pytest.mark.parametrize(
    "field,value",
    [
        ("dtype", "float16"),
        ("disable_shared_experts_fusion", False),
        ("ep_size", 2),
        ("moe_dp_size", 2),
        ("dwdp_size", 2),
        ("elastic_ep_backend", "mooncake"),
    ],
)
def test_expert_sync_rejects_inconsistent_scheduler_layouts(monkeypatch, expert_sync_engine_module, field, value):
    module = expert_sync_engine_module
    engine = object.__new__(module.SGLangEngine)
    engine.node_rank, engine.worker_type = 0, "regular"
    engine.server_host, engine.server_port = "localhost", 1234
    startup = dict(model_path="/test/model", dtype="bfloat16", disable_shared_experts_fusion=True)
    response = Mock()
    response.json.return_value = startup | {"internal_states": [startup, startup | {field: value}]}
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))

    with pytest.raises(ValueError, match="schedulers disagree"):
        engine.get_expert_weight_sync_layout()


@pytest.mark.parametrize(
    ("supported", "offload", "global_backend", "overrides", "expected"),
    [
        (True, True, None, {}, "disabled"),
        (True, False, None, {}, None),
        (True, True, "breakable", {}, "breakable"),
        (True, True, "disabled", {"cuda_graph_backend_prefill": "breakable"}, "breakable"),
        (True, True, None, {"enable_memory_saver": False}, None),
        (True, False, None, {"enable_memory_saver": True}, "disabled"),
        (False, True, None, {}, None),
    ],
)
def test_genrm_prefill_cuda_graph_respects_memory_saver_and_overrides(
    monkeypatch, sglang_engine_module, supported, offload, global_backend, overrides, expected
):
    module = sglang_engine_module
    fields = [("enable_memory_saver", bool, False)]
    if supported:
        fields.append(("cuda_graph_backend_prefill", str, None))
    monkeypatch.setattr(module, "ServerArgs", make_dataclass("ServerArgs", fields))
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda gpu_id: gpu_id)
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        use_rollout_indexer_replay=False,
        enable_mtp_training=False,
        genrm_num_gpus_per_engine=1,
        num_gpus_per_node=8,
        genrm_model_path="/test/genrm",
        genrm_engine_config=overrides,
        seed=42,
        offload_rollout=offload,
        use_rollout_routing_replay=False,
        fp16=False,
        sglang_cuda_graph_backend_prefill=global_backend,
    )

    result, _ = module._compute_genrm_server_args(args, 0, "localhost:8000", 8001, "localhost", 8002, base_gpu_id=0)

    assert result.get("cuda_graph_backend_prefill") == expected
    if not supported:
        assert "cuda_graph_backend_prefill" not in result


@pytest.mark.parametrize(
    ("enforce", "overrides", "expected_disabled"),
    [
        (False, None, True),
        (True, None, False),
        (False, {"disable_shared_experts_fusion": False}, False),
        (False, {"disable_shared_experts_fusion": True}, True),
        (False, {"enforce_shared_experts_fusion": True}, False),
    ],
)
def test_policy_shared_experts_default_respects_explicit_overrides(
    monkeypatch, sglang_engine_module, enforce, overrides, expected_disabled
):
    module = sglang_engine_module
    server_args = make_dataclass(
        "ServerArgs",
        [("disable_shared_experts_fusion", bool, False), ("enforce_shared_experts_fusion", bool, False)],
    )
    monkeypatch.setattr(module, "ServerArgs", server_args)
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda gpu_id: gpu_id)
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        enable_mtp_training=False,
        rollout_num_gpus_per_engine=2,
        num_gpus_per_node=8,
        hf_checkpoint="/test/model",
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=False,
        fp16=False,
        sglang_disable_shared_experts_fusion=False,
        sglang_enforce_shared_experts_fusion=enforce,
        use_rollout_indexer_replay=False,
    )

    result, _ = module._compute_server_args(
        args, 0, "localhost:8000", 8001, "localhost", 8002, base_gpu_id=0, sglang_overrides=overrides
    )

    assert result["disable_shared_experts_fusion"] is expected_disabled


@pytest.mark.parametrize(
    "existing", [None, [], ["custom.loader"], ["relax.backends.sglang.weight_loader.load_expert_slices"]]
)
def test_expert_slice_loader_registration_preserves_user_loaders(monkeypatch, sglang_engine_module, existing):
    module = sglang_engine_module
    monkeypatch.setattr(module, "ServerArgs", make_dataclass("ServerArgs", [("custom_weight_loader", list, None)]))
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda value: value)
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        enable_mtp_training=False,
        rollout_num_gpus_per_engine=2,
        num_gpus_per_node=8,
        hf_checkpoint="/test/model",
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=False,
        fp16=False,
        use_rollout_indexer_replay=False,
        colocate=True,
    )
    result, _ = module._compute_server_args(
        args,
        0,
        "localhost:8000",
        8001,
        "localhost",
        8002,
        base_gpu_id=0,
        sglang_overrides={"custom_weight_loader": existing},
    )
    from relax.backends.sglang.weight_loader import EXPERT_SLICE_LOADER, NATIVE_SYNC_FENCE_LOADER

    expected = list(dict.fromkeys([*(existing or []), EXPERT_SLICE_LOADER, NATIVE_SYNC_FENCE_LOADER]))
    assert result["custom_weight_loader"] == expected
    assert result["custom_weight_loader"] is not existing


@pytest.mark.parametrize("worker_type", ["prefill", "decode"])
def test_policy_pd_routing_replay_accepts_configured_topology(monkeypatch, sglang_engine_module, worker_type):
    module = sglang_engine_module
    monkeypatch.setattr(
        module,
        "ServerArgs",
        make_dataclass(
            "ServerArgs", [("disaggregation_mode", str, "null"), ("enable_return_routed_experts", bool, False)]
        ),
    )
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda gpu_id: gpu_id)
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        enable_mtp_training=False,
        rollout_num_gpus_per_engine=2,
        num_gpus_per_node=8,
        hf_checkpoint="/test/model",
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=True,
        sglang_disaggregation_mode=None,
        fp16=False,
        use_rollout_indexer_replay=False,
    )
    result, _ = module._compute_server_args(
        args,
        0,
        "localhost:8000",
        8001,
        "localhost",
        8002,
        worker_type=worker_type,
        disaggregation_bootstrap_port=8003,
        base_gpu_id=0,
        sglang_overrides=None,
    )

    assert result["disaggregation_mode"] == worker_type
    assert result["enable_return_routed_experts"] is True


@pytest.mark.parametrize("engine_class,actual_mode", [("SGLangEngine", "prefill"), ("GenRMEngine", "decode")])
def test_external_pd_routing_replay_registers_native_worker(
    monkeypatch, sglang_engine_module, engine_class, actual_mode
):
    module = sglang_engine_module
    engine = object.__new__(getattr(module, engine_class))
    engine.args = SimpleNamespace(use_rollout_routing_replay=True)
    engine.rank, engine.worker_type = 0, "regular"
    engine.server_host, engine.server_port = "localhost", 8000
    engine._skip_router_registration = False
    engine.process = None
    engine.register_to_router = Mock()
    response = Mock()
    response.json.return_value = {"disaggregation_mode": actual_mode}
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    monkeypatch.setattr(module, "_wait_server_healthy", Mock())
    # Actual PD topology is accepted for both policy and independent GenRM engines.
    engine._init_external({}, external_engine_need_check_fields=[])
    engine.register_to_router.assert_called_once_with()


@pytest.mark.parametrize(
    "engine,worker,gpus,engine_gpus,cli,overrides,expected",
    [
        ("policy", "regular", 2, None, [], {}, "cuda_ipc"),
        ("policy", "prefill", 32, None, [], {}, None),
        ("policy", "decode", 32, None, [], {}, None),
        ("policy", "regular", 32, 2, [], {}, "cuda_ipc"),
        ("genrm", "regular", 32, 2, [], {}, "cuda_ipc"),
        ("genrm", "regular", 2, 32, [], {}, None),
        ("genrm", "regular", 2, 2, [], {"nnodes": 4}, None),
        ("genrm", "regular", 2, 2, [], {"mm_feature_transport": None}, None),
        ("policy", "regular", 2, None, ["--sglang-mm-feature-transport", "cpu"], {}, "cpu"),
        (
            "policy",
            "regular",
            32,
            None,
            ["--sglang-mm-feature-transport", "cuda_ipc"],
            {"mm_feature_transport": "cpu"},
            "cpu",
        ),
        ("policy", "regular", 32, None, ["--sglang-mm-feature-transport", "cuda_ipc"], {}, "cuda_ipc"),
    ],
)
def test_transport_respects_engine_topology_and_native_validation(
    request, monkeypatch, engine, worker, gpus, engine_gpus, cli, overrides, expected
):
    actual = _compute_engine_server_args(request, monkeypatch, engine, worker, gpus, engine_gpus, cli, overrides)
    assert actual["mm_feature_transport"] == expected
    _check_native_transport_validation(monkeypatch, actual, expected)


@pytest.mark.parametrize("engine", ["policy", "genrm"])
def test_transport_keeps_sglang_auto_policy_on_rocm(request, monkeypatch, engine):
    # SGLang rejects CUDA IPC on ROCm, so a single-node ROCm engine keeps the auto policy.
    actual = _compute_engine_server_args(request, monkeypatch, engine, "regular", 2, 2, [], {}, is_rocm=True)
    assert actual["mm_feature_transport"] is None


def _compute_engine_server_args(
    request, monkeypatch, engine, worker, gpus, engine_gpus, cli, overrides, is_rocm=False
):
    from relax.backends.sglang.arguments import ServerArgs, add_sglang_arguments

    # Keep the real CLI and SGLang validation; isolate only hardware/model discovery.
    parser = add_sglang_arguments(argparse.ArgumentParser(add_help=False))
    parsed = parser.parse_args(cli)
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        use_rollout_indexer_replay=False,
        enable_mtp_training=False,
        rollout_num_gpus_per_engine=gpus,
        genrm_num_gpus_per_engine=engine_gpus or 2,
        num_gpus_per_node=8,
        hf_checkpoint="policy-model",
        genrm_model_path="reward-model",
        genrm_engine_config=overrides,
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=False,
        fp16=False,
        sglang_mm_feature_transport=parsed.sglang_mm_feature_transport,
        sglang_device=getattr(parsed, "sglang_device", None),
    )
    module = request.getfixturevalue("sglang_engine_module")
    monkeypatch.setattr(module, "ServerArgs", ServerArgs)
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda gpu: gpu)
    # The fixture stubs relax.utils.device, so the flag may not exist yet.
    monkeypatch.setattr(module.device_utils, "is_rocm", is_rocm, raising=False)
    monkeypatch.setattr(module.device_utils, "is_npu_available", False, raising=False)
    compute = module._compute_genrm_server_args if engine == "genrm" else module._compute_server_args
    options = {} if engine == "genrm" else {"sglang_overrides": overrides, "num_gpus_per_engine": engine_gpus}
    actual, _ = compute(
        args,
        0,
        "localhost:1234",
        1235,
        "localhost",
        1236,
        worker_type=worker,
        disaggregation_bootstrap_port=1237,
        base_gpu_id=0,
        **options,
    )
    return actual


def _check_native_transport_validation(monkeypatch, actual, expected):
    from relax.backends.sglang.arguments import ServerArgs

    cfg = SimpleNamespace(
        **{"encoder_only": False, "tokenizer_worker_num": 1, "disaggregation_mode": "null", **actual}
    )
    monkeypatch.delenv("SGLANG_USE_CUDA_IPC_TRANSPORT", raising=False)
    if hasattr(ServerArgs, "_handle_multimodal_feature_transport"):
        cfg.keep_mm_feature_on_device = False
        validate_transport = ServerArgs._handle_multimodal_feature_transport
        monkeypatch.setitem(validate_transport.__globals__, "is_cuda", lambda: True)
        # 0.5.17's native auto policy chooses IPC for a regular single-node engine.
        native_default = "cuda_ipc" if cfg.nnodes == 1 and cfg.disaggregation_mode == "null" else "cpu"
    else:
        from sglang.srt.arg_groups import serving_hook

        monkeypatch.setattr(serving_hook, "resolving_view", lambda _: cfg)
        monkeypatch.setattr(serving_hook, "model_config_of", lambda _: SimpleNamespace(is_multimodal=True))
        monkeypatch.setattr(serving_hook, "get_platform", lambda: SimpleNamespace(is_cuda=True))
        monkeypatch.setattr(serving_hook, "is_mnnvl_fabric_device", lambda: False)
        monkeypatch.setattr(serving_hook, "declare_resolution", lambda _, __, **values: vars(cfg).update(values))
        validate_transport = serving_hook.handle_multimodal_feature_transport
        native_default = "cpu"
    if expected == "cuda_ipc" and actual["nnodes"] > 1:
        # Explicit incompatible user choices must still receive SGLang's error.
        with pytest.raises(ValueError, match="only supports a single node"):
            validate_transport(cfg)
    else:
        validate_transport(cfg)
        assert cfg.mm_feature_transport == (expected or native_default)


@pytest.mark.parametrize("versioned", [False, True])
def test_startup_readiness_with_closed_installation_gate(monkeypatch, sglang_engine_module, versioned):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from relax.distributed.weight_sync.admission import AdmissionGate, AdmissionMiddleware, InstallationFence

    app, calls = FastAPI(), []

    @app.get("/health")
    async def health():
        calls.append("health")
        return {}

    @app.get("/health_generate")
    async def health_generate():
        calls.append("health_generate")
        return {}

    @app.get("/flush_cache")
    async def flush():
        calls.append("flush_cache")
        return {}

    if versioned:
        import asyncio

        monkeypatch.setenv("RELAX_WEIGHT_VERSION_PLUGIN", "1")
        fence = InstallationFence()
        app.add_middleware(AdmissionMiddleware, gate=AdmissionGate(), fence=fence, control=asyncio.Lock())
    else:
        monkeypatch.delenv("RELAX_WEIGHT_VERSION_PLUGIN", raising=False)
    monkeypatch.setattr(sglang_engine_module.requests, "Session", lambda: TestClient(app))
    # This checks endpoint selection and admission, including TestClient startup.
    sglang_engine_module._wait_server_healthy("http://testserver", None, lambda: True, timeout=5)
    assert calls == (["health"] if versioned else ["health_generate", "flush_cache"])
    if versioned:
        with TestClient(app) as client:
            assert client.get("/flush_cache").status_code == 200
            fence.claim({"epoch": 0, "installation_id": "startup", "root": "target", "workers": {"0": "worker"}})
            assert client.get("/flush_cache").status_code == 409
            assert client.get("/health_generate").status_code == 503


def test_offload_flush_uses_current_installation_identity(monkeypatch, sglang_engine_module):
    import asyncio

    import requests
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from relax.distributed.weight_sync.admission import AdmissionGate, AdmissionMiddleware, InstallationFence

    app, calls = FastAPI(), []
    identity = {"epoch": 2, "installation_id": "install-2", "root": "target-2", "workers": {"0": "worker-0"}}
    fence = InstallationFence()
    fence.claim(identity)
    app.add_middleware(AdmissionMiddleware, gate=AdmissionGate(), fence=fence, control=asyncio.Lock())

    @app.get("/flush_cache")
    async def flush():
        calls.append("flush")
        return {}

    client = TestClient(app)

    def get(url, **options):
        result = client.get(url, **options)
        response = requests.Response()
        response.status_code, response._content = result.status_code, result.content
        return response

    engine = object.__new__(sglang_engine_module.SGLangEngine)
    engine.node_rank = 0
    engine.server_host, engine.server_port = "testserver", 80
    engine._weight_consumer_enabled = True
    group = SimpleNamespace(installation_identity=identity, control_headers={})
    monkeypatch.setattr(
        engine, "_get_version_consumer", lambda: SimpleNamespace(session=SimpleNamespace(engines=group))
    )
    monkeypatch.setattr(sglang_engine_module.requests, "get", get)
    engine.flush_cache(timeout_s=0.1)
    assert calls == ["flush"]
    group.installation_identity = {**identity, "epoch": 1}
    with pytest.raises(requests.HTTPError, match="409"):
        engine.flush_cache(timeout_s=0.1)
    assert calls == ["flush"]


@pytest.fixture
def sglang_control_auth():
    # Import the installed HTTP policy before the lightweight engine fixture.
    auth = pytest.importorskip("sglang.srt.utils.auth")
    constants = pytest.importorskip("sglang.srt.constants")
    return auth, constants


@pytest.mark.parametrize("admin_key", [None, "test-admin"])
def test_authenticated_offload_restore(admin_key, sglang_control_auth, sglang_engine_module, monkeypatch):
    import asyncio

    import requests
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from relax.distributed.weight_sync.admission import AdmissionGate, AdmissionMiddleware, InstallationFence
    from relax.distributed.weight_sync.sglang_loader import EmbeddedSGLangGroup, SGLangHTTPGroup

    auth, constants = sglang_control_auth
    monkeypatch.setitem(sys.modules, "sglang.srt.constants", constants)
    monkeypatch.setattr(EmbeddedSGLangGroup, "__init__", lambda *args, **kwargs: None)
    group = SGLangHTTPGroup(
        "http://testserver", ".", tp_size=1, audit_directory=".", api_key="test-api", admin_api_key=admin_key
    )
    fence = InstallationFence()
    group.installation_identity = {"epoch": 1, "installation_id": "v1", "root": "root", "workers": {"0": "worker"}}
    fence.claim(group.installation_identity)
    app = FastAPI()
    calls = []

    def endpoint(name):
        @auth.auth_level(auth.AuthLevel.ADMIN_OPTIONAL)
        async def operation():
            calls.append(name)
            return {}

        return operation

    for name, method in (
        ("flush_cache", "GET"),
        ("release_memory_occupation", "POST"),
        ("resume_memory_occupation", "POST"),
    ):
        app.add_api_route("/" + name, endpoint(name), methods=[method])
    app.add_middleware(AdmissionMiddleware, gate=AdmissionGate(), fence=fence, control=asyncio.Lock())
    auth.add_api_key_middleware(app, api_key="test-api", admin_api_key=admin_key)
    client = TestClient(app)

    def request(method, url, *, timeout=None, **options):
        result = client.request(method, url, **options)
        response = requests.Response()
        response.status_code, response._content = result.status_code, result.content
        return response

    from functools import partial

    monkeypatch.setattr(sglang_engine_module.requests, "get", partial(request, "GET"))
    monkeypatch.setattr(sglang_engine_module.requests, "post", partial(request, "POST"))
    engine = object.__new__(sglang_engine_module.SGLangEngine)
    engine.node_rank, engine.server_host, engine.server_port = 0, "testserver", 80
    engine._weight_consumer_enabled = True
    engine._version_consumer = SimpleNamespace(
        session=SimpleNamespace(engines=group, suspend=lambda: calls.append("suspend"))
    )
    monkeypatch.setattr(engine, "_get_version_consumer", lambda: engine._version_consumer)
    assert client.get("/flush_cache").status_code == 401
    engine.release_memory_occupation()
    engine.resume_memory_occupation()
    assert calls == ["suspend", "flush_cache", "release_memory_occupation", "resume_memory_occupation"]
    assert engine._version_offloaded_tags == set()


@pytest.mark.parametrize("operation", ["release_memory_occupation", "resume_memory_occupation"])
def test_native_memory_request_reports_unconfirmed_timeout(sglang_engine_module, monkeypatch, operation):
    from relax.distributed.settlement import UnsafeInferenceError

    engine = object.__new__(sglang_engine_module.SGLangEngine)
    engine.node_rank, engine.server_host, engine.server_port = 0, "worker", 80
    engine.args = SimpleNamespace(rollout_http_timeout=7)
    monkeypatch.setattr(engine, "flush_cache", Mock())
    post = Mock(side_effect=sglang_engine_module.requests.ReadTimeout())
    monkeypatch.setattr(sglang_engine_module.requests, "post", post)
    with pytest.raises(UnsafeInferenceError, match=operation):
        getattr(engine, operation)()
    assert post.call_args.kwargs["timeout"] == 7
    post.side_effect = sglang_engine_module.ConnectTimeout()
    with pytest.raises(sglang_engine_module.ConnectTimeout):
        getattr(engine, operation)()


def test_uninitialized_genrm_can_be_retired(sglang_engine_module):
    engine = sglang_engine_module.GenRMEngine(SimpleNamespace(rollout_external=False), rank=0)
    engine.unregister_from_router = Mock()
    engine.shutdown()
    engine.unregister_from_router.assert_not_called()


@pytest.mark.parametrize("versioned_replay", [False, True])
def test_failed_readiness_keeps_started_server_for_shutdown(monkeypatch, sglang_engine_module, versioned_replay):
    from importlib import metadata

    module = sglang_engine_module
    from tests.cpu.backends.sglang.test_router_registration import _pd_engine

    engine = _pd_engine(module)
    engine._skip_router_registration = True
    engine._weight_consumer_enabled = versioned_replay
    if versioned_replay:
        engine.worker_type = "regular"
    monkeypatch.delenv("RELAX_WEIGHT_VERSION_PLUGIN", raising=False)
    monkeypatch.setattr(metadata, "entry_points", lambda *, group: [SimpleNamespace(name="relax_weight_versions")])
    process = Mock()
    inherited = []
    process.start.side_effect = lambda: inherited.append(module.os.environ.get("RELAX_WEIGHT_VERSION_PLUGIN"))
    monkeypatch.setattr(module.multiprocessing, "set_start_method", Mock())
    monkeypatch.setattr(module.multiprocessing, "Process", Mock(return_value=process))
    monkeypatch.setattr(module, "ServerArgs", SimpleNamespace)
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", False, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    monkeypatch.setattr(module, "_wait_server_healthy", Mock(side_effect=RuntimeError("health check failed")))
    args = dict(
        host="worker",
        node_rank=0,
        url=lambda: "http://worker",
        api_key=None,
        disaggregation_bootstrap_port=9000,
        dp_size=1,
    )
    try:
        with pytest.raises(RuntimeError, match="health check failed"):
            engine._init_normal(args, apply_policy_load_plan=False, reference_publication=versioned_replay)
        assert engine.process is process
        assert module.multiprocessing.Process.call_args.kwargs["args"][-1] is versioned_replay
        assert inherited == ["1" if versioned_replay else None]
        assert "RELAX_WEIGHT_VERSION_PLUGIN" not in module.os.environ
    finally:
        engine.process = None


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux process exit and zombie states")
def test_shutdown_retries_surviving_child_after_parent_exits(monkeypatch, tmp_path, sglang_engine_module):
    import multiprocessing
    import os
    import time

    import psutil

    module = sglang_engine_module
    engine = module.GenRMEngine(SimpleNamespace(rollout_external=False), rank=0)
    # The partial startup owns a server process but has no router endpoint.
    child_file = tmp_path / "child.pid"
    code = (
        "import pathlib, subprocess, sys, time;"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); time.sleep(60)"
    )
    parent = multiprocessing.get_context("spawn").Process(
        target=os.execl, args=(sys.executable, sys.executable, "-c", code, str(child_file))
    )
    parent.start()
    engine.process = parent
    child = None
    try:
        deadline = time.monotonic() + 10
        while not child_file.exists() or not child_file.read_text():
            assert parent.is_alive() and time.monotonic() < deadline
            time.sleep(0.02)
        child = psutil.Process(int(child_file.read_text()))
        assert child.ppid() == parent.pid
        kill = psutil.Process.kill
        with monkeypatch.context() as attempt:
            attempt.setattr(module, "_SERVER_SHUTDOWN_TIMEOUT_S", 0.5)
            attempt.setattr(psutil.Process, "kill", lambda proc: None if proc == child else kill(proc))
            with pytest.raises(TimeoutError, match=str(child.pid)):
                engine.shutdown()
        parent.join(timeout=5)
        assert not parent.is_alive() and child.is_running()
        engine.shutdown()
        assert engine.process is None
        assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
    finally:
        if child is not None and child.is_running():
            child.kill()
        if parent.is_alive():
            parent.kill()
        parent.join(timeout=5)


@pytest.mark.parametrize("mismatch", [False, True])
def test_external_engine_diagnostics_do_not_disclose_credentials(monkeypatch, sglang_engine_module, caplog, mismatch):
    module = sglang_engine_module
    secret, actual_secret = "expected-private-admin-key", "actual-private-api-key"
    engine = module.SGLangEngine(SimpleNamespace(), 0)
    engine.server_host, engine.server_port = "worker", 8000
    engine._skip_router_registration = True
    expected = {"admin_api_key": secret, "model_path": "expected"}
    actual = {"api_key": actual_secret, "model_path": "different" if mismatch else "expected"}
    response = Mock()
    response.json.return_value = actual
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    health = Mock()
    monkeypatch.setattr(module, "_wait_server_healthy", health)
    with caplog.at_level("INFO"):
        if mismatch:
            with pytest.raises(AssertionError, match="model_path") as caught:
                engine._init_external(expected, ["model_path"])
            assert secret not in str(caught.value) and actual_secret not in str(caught.value)
        else:
            engine._init_external(expected, ["model_path"])
    assert secret not in caplog.text and actual_secret not in caplog.text
    assert health.call_args.kwargs["api_key"] == secret
    assert module.requests.get.call_args.kwargs["headers"] == {"Authorization": f"Bearer {secret}"}


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".toml", ".yaml-date"])
@pytest.mark.parametrize("enabled", [False, True])
def test_file_hicache_config_enables_versioned_weight_control(
    monkeypatch, sglang_engine_module, tmp_path, suffix, enabled
):
    import json

    module = sglang_engine_module
    config = tmp_path / ("cache" + (".yaml" if suffix == ".yaml-date" else suffix))
    contents = {
        ".json": json.dumps({"relax_weight_versioned_cache": enabled, "extra_backend_tag": "run-layout"}),
        ".yaml": f"relax_weight_versioned_cache: {str(enabled).lower()}\nextra_backend_tag: run-layout\n",
        ".toml": f'relax_weight_versioned_cache = {str(enabled).lower()}\nextra_backend_tag = "run-layout"\n',
        ".yaml-date": f"relax_weight_versioned_cache: {str(enabled).lower()}\nextra_backend_tag: 2026-12-04\n",
    }
    config.write_text(contents[suffix])
    key = tmp_path / "admin.key"
    key.write_text("shared-test-admin")
    key.chmod(0o600)
    monkeypatch.setenv("RELAX_HICACHE_ADMIN_KEY_FILE", str(key))
    server_args = {
        "hicache_storage_backend": "mooncake",
        "hicache_storage_backend_extra_config": "@" + str(config),
        "node_rank": 0,
        "host": "worker",
        "port": 8000,
    }
    monkeypatch.setattr(module, "_compute_server_args", lambda *_args, **_kwargs: (server_args, []))
    args = SimpleNamespace(
        fully_async=True, rollout_external=True, sglang_router_ip="router", sglang_router_port=30000
    )
    engine = module.SGLangEngine(args, 0, worker_type="prefill")
    engine._init_external = Mock()
    engine.get_pid_and_node_id = lambda: {}
    engine.init("worker:8001", 8000, 8002, host="worker", skip_dcs_registration=True)
    assert engine._weight_versioned_hicache is enabled
    effective = engine._init_external.call_args.args[0]
    assert effective.get("admin_api_key") == ("shared-test-admin" if enabled else None)
    if enabled:
        assert json.loads(effective["hicache_storage_backend_extra_config"]) == {
            "relax_weight_versioned_cache": True,
            "extra_backend_tag": "2026-12-04" if suffix == ".yaml-date" else "run-layout",
        }
    else:
        assert effective["hicache_storage_backend_extra_config"] == f"@{config}"
    response = Mock(status_code=200)
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    engine.flush_cache(timeout_s=2)
    assert module.requests.get.call_args.kwargs.get("headers") == (
        {"Authorization": "Bearer shared-test-admin"} if enabled else None
    )
