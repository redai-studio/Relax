# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections import deque
from contextlib import ExitStack
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.sglang.delta_weight_sync.weight_sync_proxy import WeightSyncProxy
from relax.distributed.checkpoint_service.backends import device_direct


pytest_plugins = ["tests.cpu.backends.sglang.test_router_registration"]


@pytest.mark.parametrize("failure", [None, "exited", "duplicate_uuid", "cumem_changed"])
def test_prepare_binds_prewarmed_receivers_to_current_worker_tree(monkeypatch, failure, sglang_engine_module):
    import psutil

    from relax.backends.sglang.delta_weight_sync import weight_sync_proxy

    root = Mock(pid=42)
    root.children.return_value = [Mock(pid=43), Mock(pid=44)]
    monkeypatch.setattr(psutil, "Process", Mock(return_value=root))
    monkeypatch.setattr(weight_sync_proxy, "_process_identity", lambda pid: (pid, pid + 1))
    layout = dict(nnodes=1, tp_size=2, pp_size=1, dp_size=1, base_gpu_id=4, gpu_id_step=1)
    proxy = WeightSyncProxy(SimpleNamespace(process=root, _weight_sync_server_args=layout))

    def receivers():
        return [
            (
                Mock(poll=Mock(return_value=None)),
                Mock(poll=Mock(return_value=True), recv=Mock(return_value=dict(success=True, uuid=str(index)))),
            )
            for index in range(2)
        ]

    warm, cold = receivers(), receivers()
    spawn = Mock(side_effect=[*warm, *cold])
    monkeypatch.setattr(proxy, "_spawn_child", spawn)
    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
    proxy.prewarm(2, nccl_cumem_enable="0")
    assert not proxy.children
    for _, channel in warm:
        channel.send.assert_not_called()
    if failure == "exited":
        warm[0][0].poll.return_value = 1
    elif failure == "duplicate_uuid":
        warm[1][1].recv.return_value = warm[0][1].recv.return_value
        with pytest.raises(ValueError, match="distinct physical GPUs"):
            proxy.prepare([7, 8], timeout=1, nccl_cumem_enable="0")
        assert not proxy.children and not proxy.identities and not proxy._unbound_children

    mode = "1" if failure == "cumem_changed" else "0"
    assert proxy.prepare([7, 8], timeout=1, nccl_cumem_enable=mode) == [
        dict(success=True, uuid="0"),
        dict(success=True, uuid="1"),
    ]
    assert [c.args[0]["NCCL_CUMEM_ENABLE"] for c in spawn.call_args_list] == ["0", "0"] + (
        [mode] * 2 if failure else []
    )

    assert proxy.children == (cold if failure else warm)
    assert not proxy._unbound_children
    for index, (_, channel) in enumerate(proxy.children):
        config = channel.send.call_args.args[0]
        assert config["rank"] == 7 + index
        assert config["device"] == 4 + index
        assert config["workers"] == [(42, 43), (43, 44), (44, 45)]
    if failure is None:
        proxy.join({"group_name": "live", "transport": "nccl"}, [1, 2], timeout=2)
        proxy.engine._weight_sync_proxy = proxy
        with pytest.raises(RuntimeError, match="different delta proxy group"):
            sglang_engine_module.SGLangEngine.delta_weight_sync(
                proxy.engine, "close", abort_group=True, retiring_group="retired"
            )
        assert proxy.engine._weight_sync_proxy is proxy and len(proxy.ready(0, timeout=2)) == 2
    if failure:
        for process, channel in warm:
            process.wait.assert_called_once()
            channel.close.assert_called_once()


def test_prepared_multinode_leader_routes_data_without_owning_local_children(monkeypatch, sglang_engine_module):
    from relax.backends.sglang.delta_weight_sync import multinode_weight_sync

    engine = SimpleNamespace(
        _delta_mesh_generation=("head", "follower"),
        _delta_mesh_owners=("follower",),
        _weight_sync_server_args={"tp_size": 8},
    )
    orders = []

    def on_owners(engine, peers, generation, operation, arguments, deadline):
        orders.append(operation)
        if operation == "prepare":
            assert [p["ranks"] for p in arguments] == [[1, 2, 3, 4], [5, 6, 7, 8]]
            assert all(p["nccl_cumem_enable"] == "0" for p in arguments)
            return [[dict(rank=r, tp_rank=r - 1, uuid=str(r)) for r in p["ranks"]] for p in arguments]
        return [[{"success": True} for cmd in part["commands"]] for part in arguments]

    monkeypatch.setattr(multinode_weight_sync, "_on_owners", on_owners)
    request = sglang_engine_module.SGLangEngine.delta_weight_sync
    request(engine, "prepare", ranks=list(range(1, 9)), timeout=2, nccl_cumem_enable="0")
    assert not engine._weight_sync_proxy.children
    assert len(request(engine, "ready", round_id=1, timeout=2)) == 8
    assert orders == ["prepare", "commands"]


def test_engine_retires_real_unconfigured_receiver_on_invalid_prepare_or_close(
    monkeypatch, tmp_path, sglang_engine_module
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sglang_engine_module.Envs, "NCCL_CUMEM_ENABLE", "0", raising=False)
    (tmp_path / "config.json").write_text("{}")
    sync = tmp_path / "sync.json"
    sync.write_text('{"stream":"test","transport":"nccl_socket"}')
    engine = sglang_engine_module.SGLangEngine(
        SimpleNamespace(
            memory_weight_sync_config=str(sync),
            fully_async=True,
            bf16=True,
            hf_checkpoint=str(tmp_path),
            rollout_num_gpus_per_engine=1,
        ),
        rank=0,
    )
    engine.node_rank = 0
    engine._weight_sync_server_args = dict(nnodes=1, tp_size=1, pp_size=1, dp_size=1, base_gpu_id=0, gpu_id_step=1)
    server = SimpleNamespace(model_path=str(tmp_path))
    engine._prewarm_weight_sync_receivers(server, ExitStack())
    proxy = engine._weight_sync_proxy
    process, pipe = proxy._unbound_children[0]
    try:
        assert process.poll() is None and not pipe.poll() and not proxy.children
        for action, kwargs in [("ready", {"round_id": 1}), ("receive", {"batches": []})]:
            with pytest.raises(ValueError, match="must be prepared"):
                engine.delta_weight_sync(action, **kwargs)
        with pytest.raises(ValueError, match="per TP/PP coordinate"):
            engine.delta_weight_sync("prepare", ranks=[1, 2], timeout=3)
        assert process.poll() is not None and pipe.closed and not proxy._unbound_children
        engine.delta_weight_sync("close", timeout=3)
        engine._prewarm_weight_sync_receivers(server, ExitStack())
        process, pipe = engine._weight_sync_proxy._unbound_children[0]
        engine.args.rollout_external = False
        engine.server_host, engine.server_port = "localhost", 1
        monkeypatch.setattr(engine, "unregister_from_router", lambda **kwargs: None)
        engine.shutdown()
        assert engine._weight_sync_proxy is None
        engine._prewarm_weight_sync_receivers(server, ExitStack())
        fresh = engine._weight_sync_proxy
        try:
            engine.delta_weight_sync("close", timeout=3, abort_group=True, retiring_group="retired")
            assert fresh._unbound_children[0][0].poll() is None
            assert engine._weight_sync_proxy is fresh
        finally:
            engine.delta_weight_sync("close", timeout=3)
        assert process.poll() is not None and pipe.closed and engine._weight_sync_proxy is None
    finally:
        process.kill()
        process.wait(timeout=3)
        pipe.close()


@pytest.mark.parametrize(
    "outcome",
    [
        "registered",
        "launch_failure",
        "register_failure",
        "existing",
        "skip_dcs",
        "skip_router",
        "tcp",
    ],
)
def test_receiver_prewarm_precedes_server_and_rolls_back_only_new_children(
    monkeypatch, tmp_path, sglang_engine_module, outcome
):
    import json
    import os
    from pathlib import Path

    module = sglang_engine_module
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
    monkeypatch.setattr(module.Envs, "NCCL_CUMEM_ENABLE", "0", raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    (tmp_path / "config.json").write_text("{}")
    sync = tmp_path / "sync.json"
    sync.write_text(
        json.dumps(
            {
                "stream": "s",
                "transport": "tcp" if outcome == "tcp" else "nccl_socket",
                "sync_timeout_s": 120,
            }
        )
    )
    args = SimpleNamespace(
        fully_async=True,
        bf16=True,
        train_backend="megatron",
        memory_weight_sync_config=str(sync),
        hf_checkpoint=str(tmp_path),
        rollout_external=False,
        sglang_router_port=None,
        sglang_router_ip=None,
        rollout_num_gpus_per_engine=1,
        optimize_routing_replay=False,
        sglang_external_model_package=None,
        warm_hf_checkpoint_page_cache=False,
        train_env_vars={"NCCL_CUMEM_ENABLE": "1"} if outcome == "register_failure" else {},
    )
    engine = module.SGLangEngine(args, rank=0)
    server = dict(
        node_rank=0,
        host="127.0.0.1",
        port=1234,
        model_path=str(tmp_path),
        nnodes=1,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        base_gpu_id=0,
        gpu_id_step=1,
        speculative_algorithm=None,
    )
    monkeypatch.setattr(module, "_compute_server_args", lambda *a, **kw: (server, []))
    monkeypatch.setattr(module, "_apply_sglang_policy_load_plan", lambda s, _args: s)
    monkeypatch.setattr(module, "ServerArgs", SimpleNamespace)
    monkeypatch.setattr(engine, "register_to_router", lambda **kw: True)
    before = Mock() if outcome == "existing" else None
    engine._weight_sync_proxy = before
    captured = []

    def launch(*args, **kwargs):
        if outcome in ("skip_dcs", "skip_router", "existing"):
            assert engine._weight_sync_proxy is before
        else:
            proxy = engine._weight_sync_proxy
            process, pipe = proxy._unbound_children[0]
            captured.append((process, pipe))
            assert not proxy.children and not proxy.identities and process.poll() is None and not pipe.poll()
            env = Path(f"/proc/{process.pid}/environ").read_bytes().split(b"\0")
            expected = {"tcp": None, "register_failure": b"NCCL_CUMEM_ENABLE=1"}.get(outcome, b"NCCL_CUMEM_ENABLE=0")
            assert [e for e in env if e.startswith(b"NCCL_CUMEM_ENABLE=")] == ([] if expected is None else [expected])
            assert "NCCL_CUMEM_ENABLE" not in os.environ
        if outcome in ("launch_failure", "existing"):
            raise RuntimeError("server launch failed")
        return SimpleNamespace(is_alive=lambda: False)

    monkeypatch.setattr(module, "launch_server_process", launch)

    def registered():
        if outcome in ("register_failure",):
            raise RuntimeError("registration failed")

    register = Mock(side_effect=registered)
    monkeypatch.setattr(engine, "register_dcs", register)
    try:

        def start():
            return engine.init(
                "127.0.0.1:1234",
                1234,
                None,
                host="127.0.0.1",
                skip_dcs_registration=outcome == "skip_dcs",
                skip_router_registration=outcome == "skip_router",
            )

        if outcome in ("launch_failure", "register_failure", "existing"):
            with pytest.raises(RuntimeError, match="failed"):
                start()
            assert engine._weight_sync_proxy is before
            if before:
                before.close_unbound.assert_not_called()
            for process, pipe in captured:
                assert process.poll() is not None and pipe.closed
        else:
            start()
            assert register.call_count == (outcome != "skip_dcs")
            if captured:
                assert engine._weight_sync_proxy._unbound_children == captured
                engine.delta_weight_sync("close", timeout=3)
    finally:
        for process, pipe in captured:
            process.kill()
            process.wait(timeout=3)
            pipe.close()


def test_native_full_fallbacks_do_not_spawn_receivers(monkeypatch, tmp_path, sglang_engine_module):
    spawn = Mock(side_effect=AssertionError("unexpected receiver"))
    monkeypatch.setattr(WeightSyncProxy, "_spawn_child", spawn)
    args = SimpleNamespace(
        memory_weight_sync_config="enabled",
        fully_async=True,
        bf16=True,
        hf_checkpoint=str(tmp_path),
        rollout_num_gpus_per_engine=8,
    )
    engine = sglang_engine_module.SGLangEngine(args, rank=0)
    engine.node_rank = 0
    engine._weight_sync_server_args = dict(nnodes=1, tp_size=8, pp_size=1, dp_size=1)
    server = SimpleNamespace(model_path=str(tmp_path))
    config = tmp_path / "config.json"
    config.write_text("{}")
    for name, value in [("mtp_num_layers", 1), ("sglang_config", "multiple-models.yaml"), ("use_lora", True)]:
        with monkeypatch.context() as patch:
            patch.setattr(args, name, value, raising=False)
            engine._prewarm_weight_sync_receivers(server, ExitStack())
    config.write_text('{"text_config":{"quantization_config":{"quant_method":"unsupported"}}}')
    engine._prewarm_weight_sync_receivers(server, ExitStack())
    for name, value in (
        ("memory_weight_sync_config", None),
        ("rollout_engine_class_path", "custom.Engine"),
        ("offload_rollout", True),
        ("hybrid", True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(args, name, value, raising=False)
            engine._prewarm_weight_sync_receivers(server, ExitStack())
    config.write_text("{}")
    sync = tmp_path / "auto.json"
    sync.write_text('{"stream":"auto","auto_select":true}')
    args.memory_weight_sync_config = str(sync)
    engine._prewarm_weight_sync_receivers(server, ExitStack())
    spawn.assert_not_called()


def test_proxy_consumes_entire_failed_reply_batch_before_reporting_error():
    class Channel:
        def __init__(self):
            self.replies = deque([dict(success=False, error="pending IPC"), dict(success=True)])

        def poll(self, timeout):
            return bool(self.replies)

        def recv(self):
            return self.replies.popleft()

    proxy = WeightSyncProxy(SimpleNamespace())
    proxy.children = [(None, Channel()), (None, Channel())]
    with pytest.raises(RuntimeError, match="batch failed"):
        proxy._receive_replies(deadline=monotonic() + 1)
    assert proxy._receive_replies(deadline=monotonic() + 1) == [dict(success=True), dict(success=True)]


@pytest.fixture
def native_serializer():
    return pytest.importorskip("sglang.srt.utils").MultiprocessingSerializer


def _metadata(entries, *, entropy=0):
    import base64
    import random

    from relax.distributed.delta_weight_sync.codec import encode

    rng = random.Random(709)
    names = [f"model.layers.0.mlp.experts.{index}.down_proj.weight" for index in range(entries)]
    if entropy:
        names = [name + base64.b64encode(rng.randbytes(entropy)).decode("ascii") for name in names]
    indices = torch.empty(0, dtype=torch.int32)
    values = torch.empty(0, dtype=torch.bfloat16)
    directory, _ = encode(
        [(name, (2048, 768), values.dtype, indices, values) for name in names],
        max_bytes=16 << 20,
    )
    return directory


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_inline_candidate_preflights_actual_whole_engine_serializer_on_both_sides_of_limit(tp, native_serializer):
    from relax.backends.sglang.delta_weight_sync import weight_sync_proxy as wire

    proxy = WeightSyncProxy(None)
    proxy.children = [None] * tp

    # Vary only the canonical base64 length. The actual native serializer
    # accounts for the frame control, two reducers and the whole-engine JSON.
    def measure(n):
        ctl = dict(
            op="consume",
            version="123",
            frame=17,
            metadata_id="a" * 64,
            metadata_zlib=dict(bytes=101000, data="A" * (4 * n)),
        )
        body = proxy._payload([wire._serialize(ctl, wire._CudaWireSize(), wire._CudaWireSize()) for _ in range(tp)])
        return ctl, wire._http_bytes(body)

    lo, hi = 0, wire.MAX_HTTP_BYTES // 4
    while lo + 1 < hi:
        n = (lo + hi) // 2
        if measure(n)[1] <= wire.MAX_HTTP_BYTES:
            lo = n
        else:
            hi = n
    good, low = measure(lo)
    bad, high = measure(hi)
    assert 0 <= wire.MAX_HTTP_BYTES - low < 12 * tp and 0 < high - wire.MAX_HTTP_BYTES <= 12 * tp
    assert proxy._fits_ipc(good) and not proxy._fits_ipc(bad)


def test_large_inline_preview_falls_back_for_whole_engine_before_export(monkeypatch, native_serializer):
    from relax.backends.sglang.delta_weight_sync import weight_sync_proxy as wire

    proxy = WeightSyncProxy(None)
    proxy.children = [None] * 4
    proxy.version, proxy.batch = "3", 0
    proxy.metrics = {"update_directory_calls": 0, "consume_calls": 0}
    proxy._inline_frame_directory = True
    metadata = _metadata(64, entropy=140)
    data = wire.json_bytes(metadata)
    assert wire._compressed_directory(data, 4) is not None
    # The lower bound fits, but the fully serialized TP4 request exceeds 64 KiB.
    events = []

    def commands(cmds, *, deadline):
        operation = cmds[0]["op"]
        events.append(operation)
        if operation == "export":
            assert all("metadata_zlib" not in c["control"] for c in cmds)
            return [dict(serialized="ipc")] * 4
        if operation == "status":
            flags = [0] * 64
            flags[-1] = 1
            return [dict(full_required=flags)] + [dict(full_required=[0] * 64)] * 3
        return [{}] * 4

    monkeypatch.setattr(proxy, "_controls", lambda controls, **kw: events.append("document"))
    monkeypatch.setattr(proxy, "_commands", commands)
    monkeypatch.setattr(proxy, "_request", lambda *args, **kw: events.append("payload"))
    result = proxy.consume(0, metadata, timeout=30)
    assert events[:-4] == ["document"] * proxy.metrics["update_directory_calls"] and events[0] == "document"
    assert events[-4:] == ["export", "payload", "status", "release"]
    assert proxy.metrics["inline_directory_fallback_frames"] == 1
    assert result["full_required"] == [metadata["tensors"][-1]["name"]]
    assert wire._compressed_directory(wire.json_bytes(_metadata(160, entropy=140)), 4) is None


def test_ipc_manifest_admission_charges_every_flush(monkeypatch):
    import zlib

    from relax.backends.sglang.delta_weight_sync import weight_sync_proxy as wire
    from relax.distributed.delta_weight_sync.codec import encode

    dense = torch.ones(128, dtype=torch.bfloat16)
    positions = torch.arange(8, dtype=torch.int32)
    values = torch.zeros(8)
    metadata, _ = encode(
        [
            ("dense", (128,), dense.dtype, None, dense),
            ("sparse", (256,), values.dtype, positions, values),
        ],
        max_bytes=4096,
    )
    proxy = WeightSyncProxy(None)
    proxy.children = [None, None]
    proxy.tp_size, proxy.pp_size = 1, 2
    proxy._inline_frame_directory = True
    documents = []
    # Drive the already-tested HTTP serializer boundary into IPC or fragments.
    monkeypatch.setattr(proxy, "_fits_ipc", lambda control: "metadata_zlib" not in control)
    monkeypatch.setattr(proxy, "_send_frame_directory", lambda data, *args, **kw: documents.append(data))
    data = wire.json_bytes(metadata)
    compressed = zlib.compress(data, level=1)
    status_bytes = len(metadata["tensors"]) + len(compressed) + 1
    allocation = ((status_bytes + 511) // 512) * 512
    # 1,280 dense decoder bytes, 4,096 bytes for the largest slot's scratch,
    # and 64 bytes for int64 positions, in addition to the IPC status slab.
    proxy._workspace_budget = 1280 + 4096 + 64 + allocation - 1
    controls, inline, tail = proxy._shared_controls(metadata, monotonic() + 1)
    assert not inline and not tail and all("metadata_ipc" not in control for control in controls)
    assert documents == [data]
    proxy._workspace_budget += 1
    controls, inline, tail = proxy._shared_controls(metadata, monotonic() + 1)
    assert not inline and tail == compressed
    assert all(control["metadata_ipc"] == [2, len(compressed), len(data)] for control in controls)
    assert documents == [data]


def test_inline_roundtrip_uses_existing_loader_ipc_status_and_version(monkeypatch, native_serializer):
    import json

    import torch

    from relax.backends.sglang.delta_weight_sync import delta_loader
    from relax.backends.sglang.delta_weight_sync import weight_sync_proxy as wire
    from relax.distributed.delta_weight_sync.codec import encode

    class Matrix(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.ParameterList(
                [torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16), requires_grad=False) for _ in range(40)]
            )

        def load_weights(self, items):
            for name, value in items:
                self.weights[int(name.split(".")[5])].copy_(value.T)

    for encoding in ("documents", "inline", "ipc"):
        inline = encoding != "documents"
        models = [Matrix() for _ in range(4)]
        proxy = WeightSyncProxy(None)
        assert proxy._inline_frame_directory is False
        proxy._inline_frame_directory = inline
        if encoding == "ipc":
            fits = proxy._fits_ipc
            monkeypatch.setattr(proxy, "_fits_ipc", lambda ctl: "metadata_zlib" not in ctl and fits(ctl))
        proxy.children = [None] * 4
        proxy.identities = [dict(uuid=f"cpu-{tp}") for tp in range(4)]
        events = []
        statuses = []

        def request(endpoint, body, *, deadline):
            if endpoint == "update_weight_version":
                assert all(m._relax_delta_receiver.version == body["new_version"] for m in models)
                return
            for m, serialization in zip(models, body["serialized_named_tensors"], strict=True):
                items = native_serializer.deserialize(serialization)
                ctl = json.loads(items[0][0])
                if ctl["op"] == "consume":
                    assert ("metadata_zlib" in ctl) == (encoding == "inline")
                    assert ("metadata_ipc" in ctl) == (encoding == "ipc")
                    assert torch.equal(items[0][1], raw)
                delta_loader.load_delta_weights(m, items)
            events.append(ctl["op"])

        def commands(cmds, *, deadline):
            first = cmds[0]
            if first["op"] == "export":
                acks = [wire._status_buffer(c["count"], c.get("directory_tail", b""), "cpu") for c in cmds]
                statuses[:] = [ack[: c["count"]].fill_(99) for ack, c in zip(acks, cmds, strict=True)]
                events.append("export")
                return [
                    dict(serialized=wire._serialize(c["control"], raw, ack)) for c, ack in zip(cmds, acks, strict=True)
                ]
            if first["op"] == "status":
                events.append("status")
                return [dict(full_required=s.tolist()) for s in statuses]
            events.append(first["op"])
            return [dict(success=True)] * 4

        monkeypatch.setattr(proxy, "_request", request)
        monkeypatch.setattr(proxy, "_commands", commands)
        words = torch.tensor([0x7FC1, 0, 7, -4], dtype=torch.int16)
        for version, seed in (("0", True), ("1", False)):
            proxy.begin(
                dict(
                    version=version,
                    base=None if seed else "0",
                    seed=seed,
                    receiver_gpu_budget_bytes=32768,
                    staging_budget_bytes=1024,
                ),
                timeout=30,
            )
            indices = None if seed else torch.tensor([1], dtype=torch.int32)
            if not seed:
                words[1] = -32768
            vals = (words if seed else words[1:2]).view(torch.bfloat16)
            metadata, raw = encode(
                [(item["name"], (2, 2), torch.bfloat16, indices, vals) for item in _metadata(40)["tensors"]],
                max_bytes=8192,
            )
            events.clear()
            assert proxy.consume(0, metadata, timeout=30) == dict(success=True, full_required=[])
            assert events[-4:] == ["export", "consume", "status", "release"]
            assert bool(events.count("document")) is (not inline)
            if encoding == "ipc":
                assert proxy.metrics["ipc_directory_frames"] == 1 and proxy.metrics["update_directory_calls"] == 0
                assert proxy.metrics["ipc_directory_bytes"] > 0
            result = proxy.finalize(version, timeout=30)
            assert not result["force_full_seed"]
            assert result["metrics"]["finalize_s"] >= result["metrics"]["finalize_ack_s"] >= 0
            for model in models:
                assert model._relax_delta_receiver.version == version
                assert all(torch.equal(p.view(torch.int16), words.reshape(2, 2).T) for p in model.parameters())


@pytest.mark.parametrize("failure", [None, "worker_failed", "missing_worker", "wrong_version"])
def test_native_full_adoption_uses_actual_worker_results_without_resending_weights(
    monkeypatch, native_serializer, failure
):
    import json

    import ray

    from relax.backends.sglang.delta_weight_sync import delta_loader
    from relax.backends.sglang.delta_weight_sync import weight_sync_proxy as wire
    from relax.distributed.delta_weight_sync.config import DeltaSyncConfig
    from relax.distributed.delta_weight_sync.transport import DeltaTransfer

    class Matrix(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16), requires_grad=False)
            self.frozen = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16), requires_grad=False)
            self.loads = 0

        def load_weights(self, items):
            self.loads += 1
            for name, value in items:
                getattr(self, name).copy_(value)

    models = [Matrix(), Matrix()]
    proxy = WeightSyncProxy(None)
    proxy.tp_size = 2
    proxy.children = [None] * 2
    proxy.identities = [dict(uuid=f"cpu-{rank}") for rank in range(2)]
    statuses, controls, delivered_bytes = [], [], []

    def request(endpoint, body, *, deadline):
        if endpoint == "update_weight_version":
            assert all(model._relax_delta_receiver.version == body["new_version"] for model in models)
            return
        for model, serialized in zip(models, body["serialized_named_tensors"], strict=True):
            items = native_serializer.deserialize(serialized)
            controls.append(json.loads(items[0][0])["op"])
            delivered_bytes.append(items[0][1].numel())
            delta_loader.load_delta_weights(model, items)

    def commands(cmds, *, deadline):
        if cmds[0]["op"] == "export":
            statuses[:] = [torch.full((cmd["count"],), 255, dtype=torch.uint8) for cmd in cmds]
            return [
                dict(serialized=wire._serialize(cmd["control"], torch.empty(0, dtype=torch.uint8), status))
                for cmd, status in zip(cmds, statuses, strict=True)
            ]
        if cmds[0]["op"] == "status":
            return [dict(full_required=status.tolist()) for status in statuses]
        if cmds[0]["op"] == "receive":
            assert all(cmd["batch"]["bytes"] == 0 for cmd in cmds)
        return [dict(success=True)] * len(cmds)

    monkeypatch.setattr(proxy, "_request", request)
    monkeypatch.setattr(proxy, "_commands", commands)
    monkeypatch.setattr(ray, "get", lambda value, **kwargs: value)
    engine = SimpleNamespace(
        delta_weight_sync=SimpleNamespace(remote=lambda action, **kw: getattr(proxy, action)(**kw))
    )
    transfer = DeltaTransfer(DeltaSyncConfig(stream="native", staging_budget_bytes=1024), "cpu")
    transfer.engines = (engine,)
    complete = {name: ((2,), "bfloat16") for name in ("weight", "frozen")}
    for version in ("0", "1"):
        transfer.begin(version=version, base=None, seed=True, native_full=True)
        sent = complete if version == "0" else {"weight": complete["weight"]}
        for rank, model in enumerate(models):
            values = [(name, torch.full((2,), int(version) + 1, dtype=torch.bfloat16)) for name in sent]
            model.load_weights(values)  # The existing native model-loader boundary.
            receiver = model._relax_delta_receiver
            if version == "1" and rank == 1 and failure == "missing_worker":
                continue
            receiver.record_native_full(
                "stale" if version == "1" and rank == 1 and failure == "wrong_version" else version,
                list(sent),
                [(2,)] * len(sent),
                ["bfloat16"] * len(sent),
                not (version == "1" and rank == 1 and failure == "worker_failed"),
            )
        if version == "1" and failure is not None:
            with pytest.raises(ValueError, match="successful worker installation"):
                transfer.adopt_native(complete, sent, ["frozen"])
            assert models[1]._relax_delta_receiver.version == "0"
            assert models[1]._relax_delta_receiver.failed
        else:
            assert transfer.adopt_native(complete, sent, [] if version == "0" else ["frozen"])["frames"] == 0
            assert all(model._relax_delta_receiver.version == version for model in models)
    assert all(model.loads == 2 for model in models)
    assert not any(delivered_bytes) and "consume" not in controls
    for model in models:
        assert torch.equal(model.weight, torch.full((2,), 2, dtype=torch.bfloat16))
        assert torch.equal(model.frozen, torch.ones(2, dtype=torch.bfloat16))
    if failure is None:
        from relax.distributed.delta_weight_sync.codec import encode

        metadata, raw = encode(
            [
                (
                    "weight",
                    (2,),
                    torch.bfloat16,
                    torch.tensor([1], dtype=torch.int32),
                    torch.tensor([3], dtype=torch.bfloat16),
                )
            ],
            max_bytes=1024,
        )
        for model in models:
            receiver = model._relax_delta_receiver
            receiver.begin(
                dict(seed=False, version="2", base="1", receiver_gpu_budget_bytes=4096, staging_budget_bytes=1024)
            )
            receiver.consume(
                dict(version="2", frame=0, metadata=metadata), raw, torch.full((1,), 255, dtype=torch.uint8)
            )
            receiver.finalize(dict(version="2", frames=1), torch.full((1,), 255, dtype=torch.uint8))
            assert torch.equal(model.weight, torch.tensor([2, 3], dtype=torch.bfloat16))
            assert torch.equal(model.frozen, torch.ones(2, dtype=torch.bfloat16))


def test_inline_ambiguous_payload_error_does_not_start_legacy_delivery(monkeypatch, native_serializer):
    proxy = WeightSyncProxy(None)
    proxy.children = [None] * 4
    proxy.version, proxy.batch = "2", 1
    proxy._inline_frame_directory = True
    proxy.metrics = {"consume_calls": 0, "update_directory_calls": 0}
    events = []

    def export(commands, **kw):
        events.append(commands[0]["op"])
        assert all("metadata_zlib" in c["control"] for c in commands)
        return [dict(serialized="ipc")] * 4

    def failed(*args, **kw):
        events.append("payload")
        raise TimeoutError("ambiguous delivery")

    monkeypatch.setattr(proxy, "_controls", lambda *a, **kw: pytest.fail("unexpected legacy delivery"))
    monkeypatch.setattr(proxy, "_commands", export)
    monkeypatch.setattr(proxy, "_request", failed)
    with pytest.raises(TimeoutError, match="ambiguous"):
        proxy.consume(1, _metadata(160), timeout=30)
    assert events == ["export", "payload"] and proxy.batch == 1 and proxy.metrics["consume_calls"] == 0


def test_missing_final_ack_keeps_human_version_unpublished(monkeypatch):
    proxy = WeightSyncProxy(None)
    proxy.children = [None] * 4
    proxy.version, proxy.batch, proxy.staging_budget = "0", 1, 512
    events = []

    def commands(cmds, *, deadline):
        op = cmds[0]["op"]
        events.append(op)
        if op == "export":
            assert all(c["count"] == 1 for c in cmds)
            return [dict(serialized="handle")] * 4
        if op == "status":
            return [dict(full_required=[0])] * 3 + [dict(full_required=[255])]
        pytest.fail(op)

    monkeypatch.setattr(proxy, "receive", lambda *a, **k: events.append("receive"))
    monkeypatch.setattr(proxy, "ready", lambda *a, **k: events.append("ready"))
    monkeypatch.setattr(proxy, "_commands", commands)
    monkeypatch.setattr(proxy, "_request", lambda op, *a, **k: events.append(op))
    with pytest.raises(RuntimeError, match="Incomplete"):
        proxy.finalize("0", timeout=20)
    with pytest.raises(RuntimeError, match="ambiguous"):
        proxy.finalize("0", timeout=20)
    assert events == ["receive", "ready", "export", "update_weights_from_tensor", "status"]


def test_pipeline_ipc_opens_exactly_the_local_stage_payload(monkeypatch, native_serializer):
    from sglang.srt.distributed import parallel_state

    from relax.backends.sglang.delta_weight_sync.delta_pipeline import local_payload

    tp = SimpleNamespace(world_size=3, rank_in_group=0)
    pp = SimpleNamespace(world_size=2, rank_in_group=0)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: pp)
    inner = [native_serializer.serialize((p, t), output_str=True) for p in range(2) for t in range(3)]
    # An invalid pickle on the other stage must not even be opened.
    inner[4] = "AAAA"
    proxy = WeightSyncProxy(None)
    proxy.tp_size, proxy.pp_size = tp.world_size, pp.world_size
    routed = proxy._payload(inner)["serialized_named_tensors"]
    for tp.rank_in_group in range(3):
        assert local_payload(native_serializer.deserialize(routed[tp.rank_in_group])) == (0, tp.rank_in_group)
    pp.rank_in_group, tp.rank_in_group = 1, 2
    assert local_payload(native_serializer.deserialize(routed[2])) == (1, 2)
    with pytest.raises(ValueError, match="topology"):
        local_payload(native_serializer.deserialize(routed[0]))


def test_pipeline_completion_observes_flush_and_rejects_aliases():
    import json

    import torch

    from relax.backends.sglang.delta_weight_sync.delta_pipeline import _install

    model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    before = model.weight.detach().view(torch.uint8).clone()
    raw = torch.empty(0, dtype=torch.uint8)
    status = torch.zeros(1, dtype=torch.uint8)
    control = (json.dumps(dict(op="confirm_flush", version="2")), raw)
    receiver = model._relax_delta_receiver = SimpleNamespace(version="1", failed=False, active=None)
    with pytest.raises(ValueError, match="completed"):
        _install(model, [control, ("__delta_capability__", status)])
    assert status.item() == 0
    receiver.version = "2"
    with pytest.raises(ValueError):
        _install(model, [control, ("__delta_capability__", model.weight.detach().view(torch.uint8)[0, :1])])
    assert torch.equal(model.weight.detach().view(torch.uint8), before)
    _install(model, [control, ("__delta_capability__", status)])
    assert status.item() == 1


def test_missing_ordinary_ack_keeps_ipc_storage_and_old_version(monkeypatch):
    from relax.backends.sglang.delta_weight_sync.weight_sync_proxy import _status_buffer

    assert _status_buffer(2, bytes([17, 0]), "cpu").tolist() == [255, 255, 17, 0]
    proxy = WeightSyncProxy(None)
    proxy.children = [(None, None)]
    proxy.version, proxy.batch, proxy.staging_budget = "2", 0, 1024
    operations = []

    def commands(cmds, *, deadline):
        op = cmds[0]["op"]
        operations.append(op)
        return [dict(serialized="ipc")] if op == "export" else [dict(full_required=[255])]

    monkeypatch.setattr(proxy, "_commands", commands)
    monkeypatch.setattr(proxy, "_request", lambda action, *args, **kwargs: operations.append(action))
    monkeypatch.setattr(proxy, "receive", lambda *args, **kwargs: None)
    monkeypatch.setattr(proxy, "ready", lambda *args, **kwargs: None)
    monkeypatch.setattr(proxy, "_shared_controls", lambda *args: ([{}], False, b""))
    with pytest.raises(RuntimeError, match="install acknowledgement"):
        proxy.consume(0, _metadata(1), timeout=10)
    with pytest.raises(RuntimeError, match="ambiguous"):
        proxy.finalize("2", timeout=10)
    with pytest.raises(RuntimeError, match="ambiguous"):
        proxy.consume(0, _metadata(1), timeout=10)
    assert operations == ["export", "update_weights_from_tensor", "status"]


@pytest.mark.parametrize("fault", ["short", "unwritten", "missing_stage", "flush_result", "flush_timeout"])
def test_pipeline_final_mask_requires_every_stage_and_flush_before_release(monkeypatch, fault):
    proxy = WeightSyncProxy(None)
    proxy.tp_size, proxy.pp_size = 1, 2
    proxy.children = [None, None]
    proxy.version, proxy.batch, proxy.staging_budget, proxy._workspace_budget = "2", 2, 128, 128
    operations = []
    confirmations = []

    def commands(cmds, *, deadline):
        op = cmds[0]["op"]
        operations.append(op)
        if op == "export":
            control = cmds[0]["control"]
            confirm = control["op"] == "confirm_flush"
            confirmations.append(confirm)
            assert all(c["count"] == (0 if confirm else 3) for c in cmds)
            return [dict(serialized="ipc")] * 2
        if op == "status":
            if confirmations[-1]:
                if fault == "flush_timeout":
                    raise TimeoutError
                return [dict(full_required=[]), dict(full_required=[1])]
            if fault == "missing_stage":
                return [dict(full_required=[0, 0, 0])]
            second = {"short": [0, 1], "unwritten": [0, 1, 255]}.get(fault, [0, 1, 1])
            return [dict(full_required=[0, 0, 0]), dict(full_required=second)]
        pytest.fail(op)

    monkeypatch.setattr(proxy, "receive", lambda *a, **kw: None)
    monkeypatch.setattr(proxy, "ready", lambda *a, **kw: None)
    monkeypatch.setattr(proxy, "_payload", lambda *a, **kw: {})
    monkeypatch.setattr(proxy, "_request", lambda action, *a, **kw: operations.append(action))
    monkeypatch.setattr(proxy, "_commands", commands)
    with pytest.raises((RuntimeError, TimeoutError)):
        proxy.finalize("2", timeout=20, final_schema=dict(count=2, digest="0" * 64))
    assert "release" not in operations and "update_weight_version" not in operations
    assert len(confirmations) == (2 if fault.startswith("flush") else 1)


@pytest.mark.parametrize(
    ("headers", "supported", "force"),
    [([2, 2], True, False), ([2, 0], False, False), ([3, 2], True, True), ([2, 255], None, None)],
)
def test_compact_capability_uses_every_actual_finalize_ack(monkeypatch, headers, supported, force):
    proxy = WeightSyncProxy(None)
    proxy.tp_size, proxy.pp_size = 2, 1
    proxy.children = [None, None]
    proxy.version, proxy.batch, proxy.staging_budget, proxy._workspace_budget = "1", 0, 128, 128
    proxy._compact_positions_requested = True
    operations = []

    def commands(cmds, *, deadline):
        op = cmds[0]["op"]
        operations.append(op)
        if op == "export":
            assert cmds[0]["control"]["compact_positions_ack"] is True
            return [dict(serialized="ipc")] * 2
        if op == "status":
            return [dict(full_required=[header, 0, 1]) for header in headers]
        assert op == "release"
        return [dict(success=True)] * 2

    monkeypatch.setattr(proxy, "receive", lambda *a, **kw: None)
    monkeypatch.setattr(proxy, "ready", lambda *a, **kw: None)
    monkeypatch.setattr(proxy, "_payload", lambda *a, **kw: {})
    monkeypatch.setattr(proxy, "_request", lambda action, *a, **kw: operations.append(action))
    monkeypatch.setattr(proxy, "_commands", commands)
    if supported is None:
        with pytest.raises(RuntimeError, match="Incomplete delta final acknowledgement"):
            proxy.finalize("1", timeout=20, final_schema=dict(count=2, digest="0" * 64))
        assert "release" not in operations and "update_weight_version" not in operations
        return
    result = proxy.finalize("1", timeout=20, final_schema=dict(count=2, digest="0" * 64))
    assert result["compact_positions_supported"] is supported
    assert result["force_full_seed"] is force and result["full_required_mask"] == [0, 1]
    assert operations == ["export", "update_weights_from_tensor", "status", "release", "update_weight_version"]


@pytest.mark.parametrize("local_shutdown", [False, True])
def test_proxy_retirement_fences_workers_and_reaps_each_child(local_shutdown):
    import select
    import signal
    import subprocess
    import sys
    from multiprocessing import Pipe

    from relax.backends.sglang.delta_weight_sync.weight_sync_proxy import _process_identity

    # Drive the production child protocol. Only CUDA discovery and the PG are
    # replaced. Hold graceful teardown after its ACK and group abort before its ACK.
    code = """
from multiprocessing.connection import Connection
from types import SimpleNamespace
import sys
import torch
from relax.backends.sglang.delta_weight_sync import weight_sync_proxy

torch.cuda.set_device = lambda _: None
torch.cuda.get_device_properties = lambda _: SimpleNamespace(uuid="test")
torch.cuda.mem_get_info = lambda _: (1024, 1024)
torch.cuda.memory_allocated = torch.cuda.memory_reserved = lambda _: 0
torch.cuda.max_memory_allocated = torch.cuda.max_memory_reserved = lambda _: 0
arena = weight_sync_proxy._StagingArena
weight_sync_proxy._StagingArena = lambda capacity, device: arena(capacity, "cpu")
weight_sync_proxy._status_buffer = lambda count, tail, device: torch.zeros(count, dtype=torch.uint8)
weight_sync_proxy._serialize = lambda *a: "local test IPC handle"
calls = []
def graceful():
    calls.append("close")
    sys.stdin.buffer.read(1)
def abort():
    calls.append("abort")
    print("entered abort", flush=True)
    sys.stdin.buffer.read(1)
weight_sync_proxy.GpuSyncGroup = lambda *a, **kw: SimpleNamespace(
    close=graceful, abort=abort, receive=lambda batch, slab: (slab, []),
    fence=lambda works, **kw: None,
)
weight_sync_proxy._child(Connection(int(sys.argv[1])))
assert calls == [sys.argv[2]], calls
"""
    proxy = WeightSyncProxy(None)
    children = []
    model = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        proxy._workers = [_process_identity(model.pid)]
        for rank in range(2):
            parent, child = Pipe()
            process = subprocess.Popen(
                [sys.executable, "-c", code, str(child.fileno()), "abort" if local_shutdown else "close"],
                pass_fds=(child.fileno(),),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            child.close()
            children.append((process, parent))
            parent.send(
                dict(
                    workers=proxy._workers,
                    device=rank,
                    rank=rank,
                    tp_size=2,
                    pp_size=1,
                    tp_rank=rank,
                    pp_rank=0,
                    timeout_s=5,
                )
            )
        for rank, (_, channel) in enumerate(children):
            assert channel.poll(30) and channel.recv()["success"]
            channel.send(dict(op="join", connection={"transport": "nccl"}, rank=rank))
            assert channel.poll(5) and channel.recv()["success"]
        proxy.children = list(children)
        if local_shutdown:
            with pytest.raises(RuntimeError, match="original model workers"):
                proxy.close(timeout=1, after_worker_exit=True)
            assert all(not channel.closed and process.poll() is None for process, channel in children)
            # One live model has an exported, unfenced IPC read. Its sibling
            # is blocked inside group abort; this child must retain its storage.
            channel = children[0][1]
            for command in (
                dict(op="receive", round=0, batch={"bytes": 1}, budget=16),
                dict(op="ready", round=0, deadline=monotonic() + 10),
                dict(op="export", round=0, control={}, count=1),
            ):
                channel.send(command)
                assert channel.poll(5) and channel.recv()["success"]
            with pytest.raises(RuntimeError, match="Retaining unresolved IPC"):
                proxy.close(timeout=1, abort_group=True)
            assert not channel.closed and not children[1][1].closed
            blocked = children[1][0].stdout
            assert select.select([blocked], [], [], 3)[0] and blocked.readline() == b"entered abort\n"
            model.kill()
            model.wait(timeout=5)
            proxy.close(timeout=5, after_worker_exit=True)
            assert all(process.returncode == -signal.SIGKILL for process, _ in children)
            proxy.close(timeout=0, after_worker_exit=True)
        else:
            with pytest.raises(subprocess.TimeoutExpired):
                proxy.close(timeout=1)
            assert all(channel.closed and process.poll() is None for process, channel in children)
            with pytest.raises(subprocess.TimeoutExpired):
                proxy.close(timeout=0.05)
            for process, _ in children:
                process.stdin.close()
            proxy.close(timeout=5)
            assert all(process.returncode == 0 for process, _ in children)
        assert all(channel.closed for _, channel in children)
        assert not proxy.children
    finally:
        model.kill()
        model.wait(timeout=5)
        model.stdin.close()
        for process, channel in children:
            process.kill()
            process.wait(timeout=5)
            process.stdin.close()
            process.stdout.close()
            channel.close()


def test_stopped_engine_keeps_children_until_every_process_is_reaped(monkeypatch, sglang_engine_module):
    import os
    import signal
    import subprocess
    import sys
    from multiprocessing import Pipe

    from relax.backends.sglang.delta_weight_sync.weight_sync_proxy import _process_identity

    # A real model process provides a birth identity that can be proven dead.
    with subprocess.Popen([sys.executable, "-c", "import sys;sys.stdin.read()"], stdin=subprocess.PIPE) as model:
        owner = _process_identity(model.pid)
        model.stdin.close()
    engine = object.__new__(sglang_engine_module.SGLangEngine)
    proxy = engine._weight_sync_proxy = WeightSyncProxy(engine)
    proxy._workers = [owner]
    children = []
    try:
        for _ in range(2):
            parent, child = Pipe()
            code = (
                "from multiprocessing.connection import Connection; import sys; "
                "Connection(int(sys.argv[1])).send(dict(op='close', success=True)); sys.stdin.read()"
            )
            process = subprocess.Popen(
                [sys.executable, "-c", code, str(child.fileno())], pass_fds=(child.fileno(),), stdin=subprocess.PIPE
            )
            child.close()
            children.append((process, parent))
        first, last = children
        assert all(channel.poll(3) for _, channel in children)
        # One normal close already received its ACK, the other has a late reply.
        assert first[1].recv()["success"]
        first[1].close()
        proxy._closing.update({first[1]: (False, True), last[1]: (False, False)})
        proxy.children = children.copy()
        # An OS error must still let the owner terminate and reap its other child.
        with monkeypatch.context() as patch:

            def denied():
                raise PermissionError("test signal failure")

            patch.setattr(first[0], "kill", denied)
            with pytest.raises(PermissionError, match="test signal failure"):
                proxy.close(timeout=0.1, after_worker_exit=True)
        assert last[0].returncode == -signal.SIGKILL and first[0].poll() is None
        assert proxy.children == children and not last[1].closed
        # Delay termination to exercise a real, bounded Popen.wait timeout.
        with monkeypatch.context() as patch:
            patch.setattr(first[0], "kill", lambda: first[0].send_signal(signal.SIGSTOP))
            with pytest.raises(subprocess.TimeoutExpired):
                proxy.close(timeout=0.05, after_worker_exit=True)
        with pytest.raises(RuntimeError, match="Local GPU proxy retirement"):
            engine.delta_weight_sync("close", timeout=0.05)
        with monkeypatch.context() as patch:
            patch.setattr(proxy, "_workers", [_process_identity(os.getpid())])
            with pytest.raises(RuntimeError, match="original model workers exit"):
                engine.delta_weight_sync("close", timeout=0.05, abort_group=True)
        assert engine._weight_sync_proxy is proxy and first[0].poll() is None
        engine.delta_weight_sync("close", timeout=3, abort_group=True)
        engine.delta_weight_sync("close", timeout=0, abort_group=True)
        assert engine._weight_sync_proxy is None
        assert not proxy.children and not proxy._closing and last[1].closed
        assert first[0].returncode == -signal.SIGKILL
    finally:
        for process, channel in children:
            process.kill()
            process.wait(timeout=3)
            process.stdin.close()
            channel.close()


def test_decode_lease_cannot_overwrite_prefetched_frames_or_outlive_original_reservation():
    from relax.backends.sglang.delta_weight_sync.weight_sync_proxy import _StagingArena

    arena = _StagingArena(128, "cpu")
    payload = arena.reserve(0, 13).fill_(0x55)
    prefetched = arena.reserve(1, 8).fill_(0xAA)
    assert arena.extend_for_decode(0, 64) is None
    leased = arena.extend_for_decode(1, 64)
    leased[8:].fill_(0xCC)
    assert torch.all(prefetched == 0xAA) and torch.all(payload == 0x55)
    with pytest.raises(ValueError, match="exceeds"):
        arena.reserve(2, 64)
    arena.release(1)
    replacement = arena.extend_for_decode(0, 64)
    replacement[16:].fill_(0x11)
    assert torch.all(payload == 0x55)
    arena.release(0)
    assert arena.reserve(2, 128).numel() == 128


def test_cuda_frame_uses_native_rebuild_with_receiver_device_uuid(monkeypatch, tmp_path, native_serializer):
    import json
    import os
    import subprocess
    import sys

    from relax.backends.sglang.delta_weight_sync.weight_sync_proxy import _serialize_cuda_frame

    # Replace only the driver's storage export. Torch still builds the real
    # tensor recipe, views, weak refs, offsets, strides and pickle globals.
    uuid = "same-physical-gpu"
    storage = torch.zeros(16, dtype=torch.uint8)
    slab, ack = storage[3:9], storage[10:13]
    exported = []
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "device", property(lambda tensor: torch.device("cuda", 4)))
        m.setattr(torch.UntypedStorage, "device", property(lambda storage: torch.device("cuda", 4)))

        def share(storage):
            exported.append(storage._untyped_storage.nbytes())
            return 4, b"ipc-handle", 16, 0, b"ref", len(exported), b"event", True

        m.setattr(torch.storage.TypedStorage, "_share_cuda_", share)
        from relax.backends.sglang.delta_weight_sync import weight_sync_proxy as wire

        def unexpected_fallback(*args):
            pytest.fail("The stock CUDA export must not import SGLang or retry the same handle")

        m.setattr(wire, "_serialize", unexpected_fallback)
        payload = _serialize_cuda_frame({"op": "consume", "frame": 0}, slab, ack, uuid)
    assert exported == [16, 16]

    # Use the native consumer in a separate process. Its visible GPU ordinal
    # differs from the producer. No Relax code is available to the unpickler.
    runner = """
import importlib.abc, json, sys, torch
from types import SimpleNamespace

class NoRelax(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'relax' or fullname.startswith('relax.'):
            raise ImportError(fullname)
sys.meta_path.insert(0, NoRelax())

from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions
from torch.multiprocessing import reductions
monkey_patch_torch_reductions()
torch.cuda.device_count = lambda: 2
torch.cuda.get_device_properties = lambda d: SimpleNamespace(uuid=('other-gpu', 'same-physical-gpu')[d])
# Capture exactly what SGLang hands to the low-level Torch storage import.
reductions._rebuild_cuda_tensor_original = lambda *a: [list(a[1]), list(a[2]), a[3], str(a[5]), a[6], a[8], a[12], a[14]]
payload = sys.stdin.read()
decoded = MultiprocessingSerializer.deserialize(payload)
torch.cuda.get_device_properties = lambda d: SimpleNamespace(uuid="unrelated-gpu")
try:
    MultiprocessingSerializer.deserialize(payload)
except Exception as exc:
    assert "uuid" in str(exc).lower(), str(exc)
else:
    raise AssertionError("Native receiver accepted an unowned physical GPU")
assert not any(k == 'relax' or k.startswith('relax.') for k in sys.modules)
print(json.dumps(decoded))
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run(
        [sys.executable, "-c", runner],
        input=payload,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert done.returncode == 0, done.stderr
    items = json.loads(done.stdout.strip().splitlines()[-1])
    assert json.loads(items[0][0]) == {"op": "consume", "frame": 0}
    assert items[0][1] == [[6], [1], 3, "torch.uint8", 1, 16, 1, True]
    assert items[1] == ["__delta_capability__", [[3], [1], 10, "torch.uint8", 1, 16, 2, True]]


def test_cuda_frame_partial_export_does_not_retry_or_change_process_reducers(monkeypatch):
    import io
    from multiprocessing.reduction import ForkingPickler

    from torch.multiprocessing import reductions

    from relax.backends.sglang.delta_weight_sync import weight_sync_proxy as wire

    original = ForkingPickler(io.BytesIO()).dispatch_table[torch.Tensor]
    assert original is reductions.reduce_tensor
    slab = torch.zeros(3, dtype=torch.uint8)
    ack = torch.zeros(1, dtype=torch.uint8)
    monkeypatch.setattr(torch.Tensor, "device", property(lambda _: torch.device("cuda", 2)))
    monkeypatch.setattr(torch.UntypedStorage, "device", property(lambda _: torch.device("cuda", 2)))
    calls = []

    def share(storage):
        nbytes = storage._untyped_storage.nbytes()
        calls.append(nbytes)
        if calls == [3, 1]:
            raise RuntimeError("second handle failed")
        return 2, b"ipc", nbytes, 0, b"ref", len(calls), b"event", False

    monkeypatch.setattr(torch.storage.TypedStorage, "_share_cuda_", share)
    monkeypatch.setattr(wire, "_serialize", lambda *a: pytest.fail("must not re-export an ambiguous IPC handle"))
    with pytest.raises(RuntimeError, match="second handle failed"):
        wire._serialize_cuda_frame({}, slab, ack, "target-uuid")
    assert calls == [3, 1]
    assert ForkingPickler(io.BytesIO()).dispatch_table[torch.Tensor] is original
    assert reductions.reduce_tensor is original
    # An independently-owned frame still succeeds using the same producer process.
    assert wire._serialize_cuda_frame({}, slab.clone(), ack.clone(), "target-uuid")
    assert calls == [3, 1, 3, 1]


def test_cuda_frame_custom_rebuilder_delegates_before_sharing_storage(monkeypatch):
    from torch.multiprocessing import reductions

    from relax.backends.sglang.delta_weight_sync import weight_sync_proxy as wire

    slab, ack = torch.zeros(3, dtype=torch.uint8), torch.zeros(1, dtype=torch.uint8)
    monkeypatch.setattr(torch.Tensor, "device", property(lambda _: torch.device("cuda", 2)))
    monkeypatch.setattr(reductions, "rebuild_cuda_tensor", lambda *args: None)
    monkeypatch.setattr(torch.storage.TypedStorage, "_share_cuda_", lambda _: pytest.fail("unclaimed handle"))
    original = object()
    calls = []

    def native(control, data, status):
        calls.append((control, data is slab, status is ack))
        return original

    monkeypatch.setattr(wire, "_serialize", native)
    assert wire._serialize_cuda_frame({"frame": 1}, slab, ack, "physical-uuid") is original
    assert calls == [({"frame": 1}, True, True)]


@pytest.mark.parametrize("namespace_failure", [False, True])
def test_borrowed_dcs_flush_prepares_namespace_after_authenticated_flush(
    monkeypatch, sglang_engine_module, namespace_failure
):
    engine = sglang_engine_module.SGLangEngine(SimpleNamespace(rollout_num_gpus_per_engine=2), rank=3)
    engine.node_rank, engine.server_host, engine.server_port = 0, "host", 1234
    engine.checkpoint_engine_client = Mock(is_registered=True)
    engine._dcs_control_registered = True
    engine.process = Mock()
    engine._admin_request_kwargs = {"headers": {"Authorization": "Bearer unit-test-admin"}}
    namespace = engine._hicache_weight_namespace = Mock()
    response = SimpleNamespace(
        status_code=200,
        headers={"Content-Type": "application/json"},
    )
    get = Mock(return_value=response)
    monkeypatch.setattr(device_direct.requests, "get", get)

    def prepare(version):
        get.assert_called_once_with(
            "http://host:1234/flush_cache",
            headers={"Authorization": "Bearer unit-test-admin"},
            timeout=5.0,
        )
        assert version == "2"
        if namespace_failure:
            raise RuntimeError("namespace unconfirmed")

    namespace.prepare.side_effect = prepare
    identity = (3, "host", 1234, 2, "replacement-actor")
    if namespace_failure:
        with pytest.raises(RuntimeError, match="namespace unconfirmed"):
            engine._dcs_control(identity, "flush_cache", weight_version="2")
    else:
        assert engine._dcs_control(identity, "flush_cache", weight_version="2") is None
    namespace.prepare.assert_called_once_with("2")


def test_borrowed_dcs_control_checks_generation_before_http_and_preserves_failures(monkeypatch, sglang_engine_module):
    import requests

    engine = sglang_engine_module.SGLangEngine(SimpleNamespace(rollout_num_gpus_per_engine=2), rank=3)
    engine.node_rank, engine.server_host, engine.server_port = 0, "host", 1234
    engine.checkpoint_engine_client = Mock(is_registered=True)
    engine._dcs_control_registered = True
    engine.process = Mock()
    identity = (3, "host", 1234, 2, "replacement-actor")
    get, post = Mock(), Mock()
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    for i, wrong in enumerate((4, "elsewhere", 5678, 4, "old-actor")):
        invalid = (*identity[:i], wrong, *identity[i + 1 :])
        with pytest.raises(RuntimeError, match="registration changed"):
            engine._dcs_control(invalid, "make_request", "/pause_generation", {})
    engine.process.is_alive.return_value = False
    with pytest.raises(RuntimeError, match="server has exited"):
        engine._dcs_control(identity, "make_request", "/pause_generation", {})
    engine.process.is_alive.return_value = True
    post.assert_not_called()
    get.return_value.raise_for_status.side_effect = requests.HTTPError("503")
    with pytest.raises(requests.HTTPError, match="503"):
        engine._dcs_control(identity, "health", generate=True, timeout=5)
    get.assert_called_once_with("http://host:1234/health_generate", timeout=5)
    get.side_effect = [SimpleNamespace(status_code=503), SimpleNamespace(status_code=200)]
    engine._dcs_control(identity, "flush_cache")
    assert [item.args for item in get.call_args_list[-2:]] == [("http://host:1234/flush_cache",)] * 2
    get.side_effect = device_direct.NewConnectionError(None, "disconnected")
    with pytest.raises(device_direct.NewConnectionError):
        engine._dcs_control(identity, "flush_cache")
    post.return_value.raise_for_status.side_effect = requests.HTTPError("failed")
    with pytest.raises(requests.HTTPError) as error:
        engine._dcs_control(identity, "make_request", "/continue_generation", {})
    post.assert_called_once_with("http://host:1234/continue_generation", json={}, timeout=None)
    assert "response.text=" in error.value.__notes__[0]
    engine.unregister_dcs()
    with pytest.raises(RuntimeError, match="registration changed"):
        engine._dcs_control(identity, "make_request", "/continue_generation", {})
    assert post.call_count == 1
    engine.process.is_alive.return_value = False
