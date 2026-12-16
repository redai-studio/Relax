# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import gzip
import json
import sys
from argparse import Namespace
from types import ModuleType
from unittest.mock import Mock

import pytest

from relax.utils import profile_utils


@pytest.mark.parametrize("initialized", [False, True])
def test_rank_tag_supports_fsdp_and_megatron(monkeypatch, initialized):
    core = ModuleType("megatron.core")
    core.mpu = Mock()
    core.mpu.is_initialized.return_value = initialized
    core.mpu.get_data_parallel_rank.return_value = 2
    core.mpu.get_tensor_model_parallel_rank.return_value = 1
    core.mpu.get_pipeline_model_parallel_rank.return_value = 0
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda group: 5)
    assert profile_utils._get_rank_tag() == ("rank5_dp2_tp1_pp0" if initialized else "rank5")
    if not initialized:
        core.mpu.get_data_parallel_rank.assert_not_called()
        core.mpu.get_tensor_model_parallel_rank.assert_not_called()
        core.mpu.get_pipeline_model_parallel_rank.assert_not_called()


@pytest.mark.parametrize("rank,selected", [(0, True), (48, True), (1, False)])
def test_train_profiler_honors_rank_selection(monkeypatch, rank, selected):
    args = Namespace(
        profile_ranks=[0, 48],
        use_pytorch_profiler=True,
        record_memory_history=True,
        profile_target=["train_overall", "train_actor", "train_log_probs"],
        tb_experiment_name="rank-selection",
        profile_output_dir="traces",
        memory_snapshot_dir=None,
        memory_snapshot_num_steps=1,
    )
    monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda group: rank)
    create_torch = Mock()
    create_memory = Mock()
    monkeypatch.setattr(profile_utils, "_create_torch_profiler", create_torch)
    monkeypatch.setattr(profile_utils._BaseMemoryProfiler, "create", create_memory)
    profiler = profile_utils.TrainProfiler(args)
    profiler.on_init_end()
    profiler.step(0)
    assert list(profiler.iterate_train_actor(iter([10, 20]))) == [10, 20]
    assert list(profiler.iterate_train_log_probs(iter([30]))) == [30]
    assert create_torch.call_count == (3 if selected else 0)
    assert create_memory.call_count == int(selected)
    if selected:
        assert create_torch.return_value.start.call_count == 3
        assert create_torch.return_value.step.call_count == 4
        create_memory.return_value.start.assert_called_once()
        create_memory.return_value.stop.assert_called_once()


def test_train_profiler_without_rank_filter_preserves_legacy_behavior(monkeypatch):
    get_rank = Mock(side_effect=AssertionError("No distributed state is needed without a rank filter"))
    monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", get_rank)
    assert profile_utils._should_profile_train_rank(Namespace())
    get_rank.assert_not_called()


def _python_stack_probe_leaf(tensor):
    return tensor.sin().square()


@pytest.mark.parametrize("compression", [None, "1"])
def test_train_profiler_exports_python_operator_call_stacks(monkeypatch, tmp_path, compression):
    """with_stack alone can omit operator Call stack fields from Chrome
    traces."""
    torch = profile_utils.torch
    if compression is None:
        monkeypatch.delenv("RELAX_PROFILE_GZIP_LEVEL", raising=False)
    else:
        monkeypatch.setenv("RELAX_PROFILE_GZIP_LEVEL", compression)
    monkeypatch.setattr(profile_utils.tempfile, "tempdir", str(tmp_path))
    original_profile = torch.profiler.profile

    def cpu_profile(**kwargs):
        return original_profile(activities=[torch.profiler.ProfilerActivity.CPU], **kwargs)

    monkeypatch.setattr(torch.profiler, "profile", cpu_profile)
    monkeypatch.setattr(profile_utils, "_get_rank_tag", lambda: "rank0_dp0_tp0_pp0")
    monkeypatch.setattr(profile_utils, "_get_train_trace_dir", lambda args: str(tmp_path))
    args = Namespace(
        profile_step_start=0,
        profile_step_end=0,
        profile_with_stack=True,
        profile_with_memory=False,
        profile_with_flops=False,
    )
    tensor = torch.randn(16)
    # Initialize Torch's annotation machinery before collecting Python stacks.
    # A cold ProfilerStep annotation can import _cupti_monitor inside the trace
    # and produce invalid UTF-8 stack labels. Keep strict trace decoding below.
    with torch.profiler.record_function("initialize-profiler-annotations"):
        pass
    with profile_utils._create_torch_profiler(args, "stack-test") as profiler:
        _python_stack_probe_leaf(tensor)
        profiler.step()
    files = list(tmp_path.glob("*.pt.trace.json.gz"))
    assert len(files) == 1
    with gzip.open(files[0], "rt") as stream:
        events = json.load(stream)["traceEvents"]
    assert any(
        event.get("cat") == "python_function" and "_python_stack_probe_leaf" in event["name"] for event in events
    )
    assert any(
        event.get("cat") == "cpu_op" and "_python_stack_probe_leaf" in event.get("args", {}).get("Call stack", "")
        for event in events
    )
    assert not list(tmp_path.glob("relax-*.json"))
    assert not list(tmp_path.glob("*.partial"))


def test_failed_trace_export_preserves_local_evidence(monkeypatch, tmp_path):
    monkeypatch.setenv("RELAX_PROFILE_GZIP_LEVEL", "1")
    monkeypatch.setattr(profile_utils.tempfile, "tempdir", str(tmp_path))
    output = tmp_path / "published"

    def interrupted_export(path):
        profile_utils.Path(path).write_text('{"traceEvents": [')
        raise RuntimeError("simulated export interruption")

    profiler = Mock()
    profiler.export_chrome_trace.side_effect = interrupted_export
    with pytest.raises(RuntimeError, match="simulated export interruption"):
        profile_utils._create_train_trace_handler(str(output), "rank0")(profiler)
    retained = list(tmp_path.glob("relax-rank0-*.json"))
    assert len(retained) == 1
    assert retained[0].read_text() == '{"traceEvents": ['
    assert not list(output.iterdir())


def test_sglang_profile_control_requests_use_admin_headers(monkeypatch, tmp_path):
    import asyncio

    calls = []

    async def fake_post(url, payload, **kwargs):
        calls.append((url, kwargs.get("headers")))
        return {}

    async def fake_urls(_args):
        return ["http://worker:8000"]

    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "profile-admin")
    monkeypatch.setattr(profile_utils, "_should_profile_sglang", lambda *_args: True)
    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", fake_urls)
    monkeypatch.setattr(profile_utils, "_get_sglang_trace_dir", lambda _args: str(tmp_path))
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    args = Namespace(
        sglang_profile_num_steps=-1,
        sglang_profile_activities=["CPU"],
        sglang_profile_by_stage=False,
        sglang_profile_with_stack=False,
        sglang_profile_record_shapes=False,
    )

    asyncio.run(profile_utils.start_sglang_profile(args, 0))
    asyncio.run(profile_utils.stop_sglang_profile(args, 0))

    assert [url for url, _ in calls] == ["http://worker:8000/start_profile", "http://worker:8000/stop_profile"]
    assert [headers for _, headers in calls] == [
        {"Authorization": "Bearer profile-admin"},
        {"Authorization": "Bearer profile-admin"},
    ]
