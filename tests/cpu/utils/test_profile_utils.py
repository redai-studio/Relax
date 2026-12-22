# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import gzip
import json
import logging
import os
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.utils import profile_utils


@pytest.mark.parametrize("event", ["oom", "scheduled", "failed_oom"])
def test_torch_memory_profiler_preserves_first_snapshot(monkeypatch, tmp_path, event):
    observers = []
    memory = Mock()
    monkeypatch.setattr(profile_utils.torch._C, "_cuda_attach_out_of_memory_observer", observers.append, raising=False)
    monkeypatch.setattr(profile_utils.device_utils, "get_torch_device_module", lambda: profile_utils.torch.cuda)
    monkeypatch.setattr(profile_utils.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(profile_utils.torch.cuda, "memory", memory)
    monkeypatch.setattr(profile_utils, "print_memory", Mock())
    args = Namespace(memory_snapshot_dir=str(tmp_path), memory_snapshot_path="snapshot.pickle")
    recorder = profile_utils._TorchMemoryProfiler(args)
    recorder.start()
    [observe] = observers
    if event == "failed_oom":
        memory._dump_snapshot.side_effect = [OSError("write failed"), None]
    if event != "scheduled":
        observe(0, 1, 2, 3)
        memory._dump_snapshot.assert_called_once()
    if event == "oom":
        observe(0, 1, 2, 3)
    recorder.stop()
    observe(0, 1, 2, 3)
    assert memory._dump_snapshot.call_count == (2 if event == "failed_oom" else 1)
    memory._record_memory_history.assert_called_with(enabled=None)


@pytest.mark.parametrize("initialized", [False, True])
def test_rank_tag_supports_fsdp_and_megatron(monkeypatch, initialized):
    core = ModuleType("megatron.core")
    core.mpu = Mock()
    core.mpu.model_parallel_is_initialized.return_value = initialized
    core.mpu.get_data_parallel_rank.return_value = 2
    core.mpu.get_tensor_model_parallel_rank.return_value = 1
    core.mpu.get_pipeline_model_parallel_rank.return_value = 0
    core.mpu.get_context_parallel_group.return_value = None
    core.mpu.get_expert_model_parallel_group.return_value = None
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setattr(profile_utils.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda group: 5)
    ranks = profile_utils._get_trace_ranks()
    assert profile_utils._get_rank_tag(ranks) == ("rank5_dp2_tp1_pp0" if initialized else "rank5")
    if not initialized:
        core.mpu.get_data_parallel_rank.assert_not_called()
        core.mpu.get_tensor_model_parallel_rank.assert_not_called()
        core.mpu.get_pipeline_model_parallel_rank.assert_not_called()


@pytest.mark.parametrize(
    "cli_ranks,env_ranks,rank,selected",
    [([0, 48], "", 48, True), ([0, 48], "", 1, False), ([], "0,48", 0, True), ([0, 48], "48", 0, False)],
)
def test_train_profiler_honors_rank_selection(monkeypatch, cli_ranks, env_ranks, rank, selected):
    monkeypatch.setenv("RELAX_PROFILE_RANKS", env_ranks)
    monkeypatch.setattr(profile_utils.torch.distributed, "is_initialized", lambda: True)
    args = Namespace(
        profile_ranks=cli_ranks,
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


@pytest.mark.parametrize("args", [Namespace(), Namespace(profile_ranks=[])])
def test_train_profiler_without_rank_filter_preserves_legacy_behavior(monkeypatch, args):
    get_rank = Mock(side_effect=AssertionError("No distributed state is needed without a rank filter"))
    monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", get_rank)
    assert profile_utils._should_profile_train_rank(args)
    get_rank.assert_not_called()


@pytest.mark.parametrize(
    ("profile_ranks", "rank", "expected"),
    [
        ([-1], 0, True),  # MindSpeed's documented "-1 means all ranks" sentinel
        ([-1], 15, True),
        ([0], 0, True),
        ([0], 3, False),
        ([0, 48], 48, True),
        ([0, 48], 2, False),
    ],
)
def test_should_profile_train_rank_honors_mindspeed_all_ranks_sentinel(monkeypatch, profile_ranks, rank, expected):
    monkeypatch.setenv("RELAX_PROFILE_RANKS", "")  # env layer stays open
    monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda group: rank)
    monkeypatch.setattr(profile_utils.torch.distributed, "is_initialized", lambda: True)
    args = Namespace(profile_ranks=profile_ranks)
    assert profile_utils._should_profile_train_rank(args) is expected


def test_train_output_dir_does_not_redirect_other_profilers(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    args = Namespace(
        tb_experiment_name="run",
        profile_output_dir="train-only",
        memory_snapshot_dir=None,
        memory_snapshot_path="memory.pickle",
        sglang_profile_output_dir=None,
    )
    assert profile_utils._get_train_trace_dir(args) == "train-only"
    snapshot = profile_utils._BaseMemoryProfiler(args)
    assert snapshot._dump_path().parent.as_posix() == "traces/run/memory_snapshot"
    assert Path(profile_utils._get_sglang_trace_dir(args)).as_posix() == "traces/run/sglang_trace"


def test_train_profiler_falls_back_to_add_metadata_json(monkeypatch, tmp_path):
    profiler = Mock(spec_set=["add_metadata_json"])
    monkeypatch.setattr(profile_utils.torch.profiler, "profile", lambda **kwargs: profiler)
    args = Namespace(
        profile_output_dir=str(tmp_path),
        profile_step_start=1,
        profile_step_end=3,
        profile_with_stack=False,
        profile_with_memory=False,
        profile_with_flops=False,
    )

    assert profile_utils._create_torch_profiler(args, "train_overall") is profiler
    profiler.add_metadata_json.assert_called_once()
    key, payload = profiler.add_metadata_json.call_args.args
    assert key == "relax"
    metadata = json.loads(payload)
    assert metadata["target"] == "train_overall"
    assert metadata["window"] == {"start": 1, "end": 3}


@pytest.mark.parametrize(
    ("record", "num_steps", "rollout_id", "expected"),
    [
        (True, 3, 2, True),
        (True, 3, 1, False),
        (True, 3, 3, False),
        (True, None, 0, False),
        (False, 3, 2, False),
    ],
)
def test_should_dump_sglang_memory_snapshot_mirrors_training_step_condition(record, num_steps, rollout_id, expected):
    args = Namespace(record_memory_history=record, memory_snapshot_num_steps=num_steps)
    assert profile_utils.should_dump_sglang_memory_snapshot(args, rollout_id) is expected


def _sglang_dump_args(num_steps=3):
    # train_backend is part of the training arg tree the dump path reads the
    # admin key through (load_turbo_admin_key); anything but "fsdp_turbo"
    # without a key file keeps it a plain None key.
    return Namespace(record_memory_history=True, memory_snapshot_num_steps=num_steps, train_backend="megatron")


class _FakeDeviceMemory:
    """Mimics ``torch.<device>.memory``: records calls, dumps to a path."""

    def __init__(self):
        self.record_calls = []
        self.dump_paths = []

    def _record_memory_history(self, **kwargs):
        self.record_calls.append(kwargs)

    def _dump_snapshot(self, path):
        self.dump_paths.append(path)


def test_torch_memory_profiler_dumps_filename_grouped_by_step(monkeypatch, tmp_path):
    device_memory = _FakeDeviceMemory()
    monkeypatch.setattr(
        profile_utils.device_utils, "get_torch_device_module", lambda: SimpleNamespace(memory=device_memory)
    )
    monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(profile_utils.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setitem(sys.modules, "megatron.core", None)
    args = Namespace(
        memory_snapshot_dir=str(tmp_path),
        memory_snapshot_path="snapshot.pickle",
        tb_experiment_name="step-grouping",
    )
    profiler = profile_utils._TorchMemoryProfiler(args)
    profiler.set_step(4)
    profiler.start()
    profiler.stop()
    assert len(device_memory.dump_paths) == 1
    path = str(device_memory.dump_paths[0])
    assert path.startswith(str(tmp_path))
    assert "memory_snapshot_step4_" in path
    assert "rank0" in path
    assert "snapshot.pickle" in path
    assert {"enabled": None} in device_memory.record_calls


def test_torch_memory_profiler_oom_observer_needs_active_usable_cuda_backend(monkeypatch, tmp_path):
    """The CUDA observer attach initializes the CUDA runtime and raises on
    driverless hosts (CPU CI), so it must stay skipped unless the active device
    module really is torch.cuda *and* CUDA is usable."""
    attached = []
    monkeypatch.setattr(profile_utils.torch._C, "_cuda_attach_out_of_memory_observer", attached.append, raising=False)
    monkeypatch.setattr(
        profile_utils.device_utils, "get_torch_device_module", lambda: SimpleNamespace(memory=_FakeDeviceMemory())
    )
    monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(profile_utils.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setitem(sys.modules, "megatron.core", None)
    args = Namespace(
        memory_snapshot_dir=str(tmp_path),
        memory_snapshot_path="snapshot.pickle",
        tb_experiment_name="observer-guard",
    )

    # A non-CUDA backend must never reach the CUDA observer — even with CUDA
    # usable, so dropping the backend check fails here rather than only on
    # hosts where is_available() coincides with False (CPU CI).
    monkeypatch.setattr(profile_utils.torch.cuda, "is_available", lambda: True)
    profiler = profile_utils._TorchMemoryProfiler(args)
    profiler.start()
    assert attached == []

    # The real torch.cuda backend attaches exactly once when CUDA is usable,
    # so deleting or breaking the attach call fails here.
    monkeypatch.setattr(profile_utils.device_utils, "get_torch_device_module", lambda: profile_utils.torch.cuda)
    monkeypatch.setattr(profile_utils.torch.cuda.memory, "_record_memory_history", lambda **kwargs: None)
    monkeypatch.setattr(profile_utils.torch.cuda, "is_available", lambda: True)
    profiler = profile_utils._TorchMemoryProfiler(args)
    profiler.start()
    assert len(attached) == 1

    # A driverless host (is_available False) never attaches again.
    monkeypatch.setattr(profile_utils.torch.cuda, "is_available", lambda: False)
    profiler = profile_utils._TorchMemoryProfiler(args)
    profiler.start()
    assert len(attached) == 1


@pytest.mark.asyncio
async def test_dump_sglang_memory_snapshots_fans_out_to_all_engines(monkeypatch):
    args = _sglang_dump_args()
    urls = ["http://engine0:8000", "http://engine1:8000"]

    async def fake_worker_urls(_args):
        return urls

    posted = []

    async def fake_post(url, payload, headers=None):
        posted.append((url, payload, headers))

    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", fake_worker_urls)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    await profile_utils.dump_sglang_memory_snapshots(args, rollout_id=2)
    assert posted == [(f"{url}/relax_dump_memory_snapshot?rollout_id=2", {}, None) for url in urls]


@pytest.mark.asyncio
async def test_dump_sglang_memory_snapshots_presents_engine_admin_key(monkeypatch):
    """The dump route sits at sglang's ADMIN_OPTIONAL level (like.

    /start_profile); the driver must authenticate or every dump 401s.
    """
    args = _sglang_dump_args()
    args.sglang_admin_api_key = "secret-admin-key"

    async def fake_worker_urls(_args):
        return ["http://engine0:8000"]

    posted = []

    async def fake_post(url, payload, headers=None):
        posted.append((url, headers))

    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", fake_worker_urls)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    await profile_utils.dump_sglang_memory_snapshots(args, rollout_id=2)
    assert posted == [
        ("http://engine0:8000/relax_dump_memory_snapshot?rollout_id=2", {"Authorization": "Bearer secret-admin-key"})
    ]


@pytest.mark.asyncio
async def test_dump_sglang_memory_snapshots_times_out_instead_of_hanging(monkeypatch):
    """The dump runs in the rollout's finally block on a shared HTTP client
    without timeout: a wedged engine must not hang teardown past the budget."""
    args = _sglang_dump_args()

    async def fake_worker_urls(_args):
        return ["http://engine0:8000", "http://engine1:8000"]

    async def wedged_post(url, payload, headers=None):
        await asyncio.Event().wait()  # never returns; only the wait_for cancels it

    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", fake_worker_urls)
    monkeypatch.setattr("relax.utils.http_utils.post", wedged_post)
    monkeypatch.setattr(profile_utils, "_SGLANG_DUMP_TIMEOUT_S", 0.05)
    await profile_utils.dump_sglang_memory_snapshots(args, rollout_id=2)  # must return, not hang


@pytest.mark.asyncio
async def test_dump_sglang_memory_snapshots_never_raises_on_credential_failure(monkeypatch):
    """The dump runs in the rollout's finally block: a credential resolution
    that raises (unreadable key file, Ray object gone) must degrade to a logged
    no-op, not fail the rollout."""
    args = _sglang_dump_args()

    def broken_admin_headers(_args):
        raise RuntimeError("admin key file unreadable")

    async def fake_worker_urls(_args):
        return ["http://engine0:8000"]

    posted = Mock()

    async def fake_post(url, payload, headers=None):
        posted(url, payload)

    monkeypatch.setattr("relax.backends.sglang.admin_auth.get_engine_admin_headers", broken_admin_headers)
    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", fake_worker_urls)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    await profile_utils.dump_sglang_memory_snapshots(args, rollout_id=2)  # must return, not raise
    posted.assert_not_called()


@pytest.mark.asyncio
async def test_dump_sglang_memory_snapshots_uses_hicache_key_for_prefill_engines(monkeypatch):
    """Versioned HiCache PD prefill engines authenticate with their own admin
    key; sending the rollout key there would 401 the dump and leave their
    recording on."""
    args = _sglang_dump_args()
    args.sglang_router_ip = "router-host"
    args.sglang_router_port = 29000
    monkeypatch.setenv("RELAX_HICACHE_ADMIN_KEY_FILE", "/keys/hicache.key")

    async def fake_worker_urls(_args):
        return ["http://engine0:8000", "http://engine1:8000"]

    async def fake_get(url, *get_args, **get_kwargs):
        assert url == "http://router-host:29000/workers"
        return {
            "workers": [
                {"url": "http://engine0:8000", "worker_type": "prefill"},
                {"url": "http://engine1:8000", "worker_type": "decode"},
            ]
        }

    posted = []

    async def fake_post(url, payload, headers=None):
        posted.append((url, headers))

    hicache_module = ModuleType("relax.backends.sglang.hicache_weight_namespace")
    hicache_module.load_hicache_admin_key = lambda: "hicache-key"
    monkeypatch.setitem(sys.modules, hicache_module.__name__, hicache_module)

    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", fake_worker_urls)
    monkeypatch.setattr("relax.utils.http_utils.get", fake_get)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    await profile_utils.dump_sglang_memory_snapshots(args, rollout_id=2)
    assert posted == [
        ("http://engine0:8000/relax_dump_memory_snapshot?rollout_id=2", {"Authorization": "Bearer hicache-key"}),
        ("http://engine1:8000/relax_dump_memory_snapshot?rollout_id=2", None),
    ]


@pytest.mark.asyncio
async def test_dump_sglang_memory_snapshots_falls_back_when_worker_roles_unavailable(monkeypatch):
    """With HiCache configured but the router unable to confirm worker roles,
    the dump still fans out with the rollout admin key (per-engine failures are
    reported by the results) instead of being skipped."""
    args = _sglang_dump_args()
    args.sglang_admin_api_key = "rollout-key"
    args.sglang_router_ip = "router-host"
    args.sglang_router_port = 29000
    monkeypatch.setenv("RELAX_HICACHE_ADMIN_KEY_FILE", "/keys/hicache.key")

    async def fake_worker_urls(_args):
        return ["http://engine0:8000", "http://engine1:8000"]

    async def broken_get(url, *get_args, **get_kwargs):
        raise RuntimeError("router down")

    posted = []

    async def fake_post(url, payload, headers=None):
        posted.append((url, headers))

    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", fake_worker_urls)
    monkeypatch.setattr("relax.utils.http_utils.get", broken_get)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    await profile_utils.dump_sglang_memory_snapshots(args, rollout_id=2)
    rollout_headers = {"Authorization": "Bearer rollout-key"}
    assert posted == [
        (f"{url}/relax_dump_memory_snapshot?rollout_id=2", rollout_headers)
        for url in ["http://engine0:8000", "http://engine1:8000"]
    ]


@pytest.mark.asyncio
async def test_dump_sglang_memory_snapshots_falls_back_on_conflicting_worker_roles(monkeypatch):
    """Two workers resolving to the same base URL with different roles are a
    router-level anomaly: silently keying the engines by the last-seen role
    would send half of them the wrong admin credential, so the dump falls back
    to the rollout admin key everywhere instead."""
    args = _sglang_dump_args()
    args.sglang_admin_api_key = "rollout-key"
    args.sglang_router_ip = "router-host"
    args.sglang_router_port = 29000
    monkeypatch.setenv("RELAX_HICACHE_ADMIN_KEY_FILE", "/keys/hicache.key")

    async def fake_worker_urls(_args):
        return ["http://engine0:8000"]

    async def fake_get(url, *get_args, **get_kwargs):
        assert url == "http://router-host:29000/workers"
        return {
            "workers": [
                {"url": "http://engine0:8000@0", "worker_type": "decode"},
                {"url": "http://engine0:8000@1", "worker_type": "prefill"},
            ]
        }

    posted = []

    async def fake_post(url, payload, headers=None):
        posted.append((url, headers))

    # Stub a readable key so a last-write-wins implementation would actually
    # load it (an unreadable key raises, and the resulting fallback would make
    # this pass on the old code too) — with the stub, keying the engine as
    # prefill sends hicache-key and the assertion below fails.
    hicache_module = ModuleType("relax.backends.sglang.hicache_weight_namespace")
    hicache_module.load_hicache_admin_key = lambda: "hicache-key"
    monkeypatch.setitem(sys.modules, hicache_module.__name__, hicache_module)

    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", fake_worker_urls)
    monkeypatch.setattr("relax.utils.http_utils.get", fake_get)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    await profile_utils.dump_sglang_memory_snapshots(args, rollout_id=2)
    # Not hicache-key even though prefill is the last-seen role for the URL:
    # the conflict is resolved by refusing to pick one.
    assert posted == [
        ("http://engine0:8000/relax_dump_memory_snapshot?rollout_id=2", {"Authorization": "Bearer rollout-key"})
    ]


@pytest.mark.asyncio
async def test_dump_sglang_memory_snapshots_warns_when_engines_report_failed_dumps(monkeypatch, caplog):
    """The route answers success=false when a scheduler could not land its
    pickle: the driver must say so instead of logging an unqualified success
    the operator would never see."""
    args = _sglang_dump_args()

    async def fake_worker_urls(_args):
        return ["http://engine0:8000"]

    async def fake_post(url, payload, headers=None):
        return {"success": False, "dump_request": 123, "failed": 2}

    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", fake_worker_urls)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    with caplog.at_level(logging.WARNING, logger="relax.utils.profile_utils"):
        await profile_utils.dump_sglang_memory_snapshots(args, rollout_id=2)
    assert any("failed scheduler dump" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_dump_sglang_memory_snapshots_noop_outside_dump_step(monkeypatch):
    args = _sglang_dump_args()
    worker_urls = Mock(side_effect=AssertionError("router must not be queried outside the dump step"))
    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", worker_urls)
    await profile_utils.dump_sglang_memory_snapshots(args, rollout_id=1)
    worker_urls.assert_not_called()


@pytest.mark.asyncio
async def test_dump_sglang_memory_snapshots_never_raises_on_discovery_failure(monkeypatch):
    args = _sglang_dump_args()

    async def broken_worker_urls(_args):
        raise RuntimeError("router down")

    posted = Mock()

    async def fake_post(url, payload):
        posted(url, payload)

    monkeypatch.setattr(profile_utils, "_get_sglang_worker_urls", broken_worker_urls)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    await profile_utils.dump_sglang_memory_snapshots(args, rollout_id=2)  # must not raise
    posted.assert_not_called()


def test_resolve_memory_snapshot_dir_honors_explicit_dir(monkeypatch):
    args = Namespace(memory_snapshot_dir="/explicit/dir", tb_experiment_name="exp")
    assert profile_utils.resolve_memory_snapshot_dir(args) == "/explicit/dir"


def test_resolve_memory_snapshot_dir_defaults_to_traces(monkeypatch):
    args = Namespace(memory_snapshot_dir=None, tb_experiment_name="exp", profile_output_dir="traces")
    assert profile_utils.resolve_memory_snapshot_dir(args) == os.path.join("traces", "exp", "memory_snapshot")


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
    monkeypatch.setattr(profile_utils, "_get_trace_ranks", lambda: {"global": 3, "dp": 1, "tp": 0, "pp": 1})
    monkeypatch.chdir(tmp_path)
    # Explicit "traces" is a final directory even though the default also starts there.
    output_dir = "traces" if compression is None else None
    expected_dir = tmp_path / "traces" if output_dir else tmp_path / "traces" / "test-run" / "train_trace"
    args = Namespace(
        tb_experiment_name="test-run",
        profile_output_dir=output_dir,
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
    files = list(expected_dir.glob("*.pt.trace.json.gz"))
    assert len(files) == 1
    with gzip.open(files[0], "rt") as stream:
        trace = json.load(stream)
    metadata = trace["relax"]
    assert metadata["schema_version"] == 1
    assert metadata["target"] == "stack-test"
    assert metadata["ranks"] == {"global": 3, "dp": 1, "tp": 0, "pp": 1}
    assert metadata["window"] == {"start": 0, "end": 0}
    assert metadata["options"]["with_stack"] is True
    events = trace["traceEvents"]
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
        train_backend="megatron",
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
