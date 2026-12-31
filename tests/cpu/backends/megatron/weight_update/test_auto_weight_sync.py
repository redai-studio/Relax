# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.megatron.weight_update import hf_weight_iterator_bridge as bridge
from relax.backends.megatron.weight_update import update_weight_from_tensor as sync
from relax.backends.megatron.weight_update.expert_layout import DirectExpertLayout
from relax.backends.megatron.weight_update.hf_weight_iterator_bridge import HfWeightIteratorBridge
from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter


def _routed_fp8_config():
    return dict(
        quant_method="fp8",
        fmt="e4m3",
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
        routed_experts_only=True,
    )


def receiver(backend="triton", **overrides):
    return (
        dict(
            tp_size=2,
            ep_size=1,
            pp_size=1,
            moe_dp_size=1,
            moe_runner_backend=backend,
            moe_a2a_backend="none",
            is_cuda=True,
            dtype="bfloat16",
            disable_shared_experts_fusion=True,
            num_experts=4,
            hidden_size=6,
            moe_intermediate_size=8,
        )
        | overrides
    )


@pytest.mark.parametrize("ignored", ["layers.0.mlp.experts", "mlp.experts", "layers.0", "up_proj.weight"])
def test_routed_fp8_rejects_ignored_experts_on_receiver(ignored):
    config = _routed_fp8_config() | {"modules_to_not_convert": ["mlp.gate", "mtp", ignored]}
    server = receiver(
        ep_size=2,
        quantization="fp8",
        quantization_config=config,
        json_model_override_args=json.dumps({"quantization_config": config}),
    )
    with pytest.raises(ValueError, match="modules_to_not_convert"):
        sync.validate_native_server_layout(server, 2, 2, 4, config)


@pytest.mark.parametrize(
    ("fp8", "failure"),
    [(False, kind) for kind in ("none", "layout", "query", "source", "peer", "fsdp", "retained")]
    + [(True, kind) for kind in ("none", "layout", "runner", "a2a", "peer", "cross_node", "mixed")],
)
def test_native_routing_negotiates_before_enabling_and_restores_fallback(monkeypatch, failure, fp8):
    updater = sync.UpdateWeightFromTensor.__new__(sync.UpdateWeightFromTensor)
    updater.args = SimpleNamespace(num_experts=4, use_megatron_fsdp=failure == "fsdp")
    updater.actor_weight_retention_enabled = failure == "retained"
    updater.use_distribute = failure == "mixed"
    updater._ipc_engines_local = failure != "cross_node"
    updater._route_experts = updater._auto_expert_routing = False
    updater.rollout_engines = [Mock()]
    configured, reductions = [], []

    def configure(layout, **kwargs):
        configured.append(layout)
        if layout is not None and failure == "source":
            raise ValueError("unsupported source mapping")
        if layout is not None:
            assert kwargs["allow_replicas"]

    updater._hf_weight_iterator = SimpleNamespace(configure_expert_routing=configure)
    updater.quantization_config = None
    receivers = [receiver(ep_size=2)]
    if fp8:
        config = _routed_fp8_config()
        updater.quantization_config = config | {"_sglang_receivers": [{"dtype": "bfloat16"}]}
        receivers[0].update(
            quantization="fp8",
            quantization_config=config,
            json_model_override_args=json.dumps({"quantization_config": config}),
        )
    if failure == "layout":
        if fp8:
            receivers[0]["quantization_config"] = config | {"scale_fmt": "ue8m0"}
        else:
            receivers[0]["quantization"] = "fp8"
    elif failure == "runner":
        receivers[0]["moe_runner_backend"] = "auto"
    elif failure == "a2a":
        receivers[0]["moe_a2a_backend"] = "deepep"
    monkeypatch.setattr(
        sync.ray,
        "get",
        Mock(side_effect=RuntimeError("query failed")) if failure == "query" else Mock(return_value=receivers),
    )
    monkeypatch.setattr(sync, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(sync.dist, "get_rank", lambda **kwargs: 0)
    monkeypatch.setattr(sync.dist, "get_world_size", lambda **kwargs: 2)
    monkeypatch.setattr(sync.dist, "get_backend", lambda **kwargs: "nccl")
    monkeypatch.setattr(sync.dist, "broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(sync.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sync.mpu, "get_expert_tensor_parallel_world_size", lambda: 1)
    monkeypatch.setattr(sync.mpu, "get_expert_model_parallel_world_size", lambda: 2)

    def reduce(tensor, **kwargs):
        reductions.append(tensor.item())
        if failure == "peer" and len(reductions) == 2:
            tensor.zero_()

    monkeypatch.setattr(sync.dist, "all_reduce", reduce)
    updater._configure_auto_expert_routing([2], [0])
    assert updater._auto_expert_routing == updater._route_experts == (failure == "none")
    if failure == "none":
        assert configured[0].blockwise_fp8 is fp8
    elif failure == "fsdp":
        assert not configured
        assert reductions == [0]
        sync.ray.get.assert_not_called()
    elif failure in ("retained", "cross_node", "mixed"):
        assert not configured and not reductions
        sync.ray.get.assert_not_called()
    else:
        assert configured[-1] is None


def test_bridge_sync_collective_closure_includes_tp_and_etp(monkeypatch):
    expected = []
    for dimension in ("pipeline_model", "expert_model", "tensor_model", "expert_tensor"):
        group = object()
        expected.append(group)
        monkeypatch.setattr(bridge.mpu, f"get_{dimension}_parallel_world_size", lambda: 2)
        monkeypatch.setattr(bridge.mpu, f"get_{dimension}_parallel_group", lambda value=group: value)
    iterator = HfWeightIteratorBridge.__new__(HfWeightIteratorBridge)
    assert iterator.weight_sync_process_groups() == expected
    monkeypatch.setattr(bridge.mpu, "get_expert_tensor_parallel_world_size", lambda: 1)
    assert iterator.weight_sync_process_groups() == expected[:-1]


@pytest.mark.parametrize("quantization", [None, {"quant_method": "fp8"}, {"format": "mxfp4-pack-quantized"}])
def test_communicator_plan_is_independent_of_quantization_and_releases_on_remote_reconnect(monkeypatch, quantization):
    updater = sync.UpdateWeightFromTensor.__new__(sync.UpdateWeightFromTensor)
    updater.args = SimpleNamespace(
        offload_train=True,
        colocate=True,
        num_experts=8,
        megatron_to_hf_mode="bridge",
        rollout_external=False,
    )
    updater.use_distribute = updater.lora_enabled = updater._sync_groups_configured = False
    updater.quantization_config = quantization
    updater.process_groups_for_update = None
    group = SimpleNamespace(_keep_alive_for_weight_sync=True)
    updater._hf_weight_iterator = SimpleNamespace(weight_sync_process_groups=Mock(return_value=[group]))
    monkeypatch.setattr(sync, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(sync.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sync.dist, "get_backend", lambda **kwargs: "nccl")
    monkeypatch.setattr(sync.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(sync.dist, "get_rank", lambda **kwargs: 0)
    retain = Mock(return_value=(group,))
    monkeypatch.setattr(sync, "retain_process_groups", retain)
    updater._configure_sync_process_groups()
    assert updater.process_groups_for_update == (group,)
    retain.assert_called_once_with([group], metadata_group="gloo")
    updater.use_distribute = True
    updater._configure_sync_process_groups()
    assert updater.process_groups_for_update is None and not group._keep_alive_for_weight_sync


@pytest.mark.parametrize(
    "failure",
    [
        "none",
        "local_not_ready",
        "peer_not_ready",
        "configure",
        "query",
        "peer_reject",
        "unsupported_layout",
        "mixed_layout",
        "mixed_parallelism",
    ],
)
@pytest.mark.parametrize("backend", ["triton", "deep_gemm", "flashinfer_cutlass"])
def test_negotiation_agrees_before_selecting_or_falling_back(monkeypatch, failure, backend):
    updater = sync.UpdateWeightFromTensor.__new__(sync.UpdateWeightFromTensor)
    updater.args = SimpleNamespace(colocate=True)
    updater.use_distribute = updater._route_experts = updater.lora_enabled = False
    updater.quantization_config = None
    configured, reductions = [], []

    def configure(layout):
        configured.append(layout)
        if layout is not None and failure == "configure":
            raise ValueError("unsupported source mapping")
        return layout is not None

    updater._hf_weight_iterator = SimpleNamespace(
        configure_direct_experts=configure, _bf16_expert_buckets=[] if failure == "local_not_ready" else [object()]
    )
    engine = Mock()
    updater.rollout_engines = [engine]
    receivers = [receiver(backend)]
    if failure == "unsupported_layout":
        receivers[0]["moe_runner_backend"] = "triton_kernel"
    elif failure == "mixed_layout":
        receivers.append(receiver("triton" if backend == "flashinfer_cutlass" else "flashinfer_cutlass"))
        updater.rollout_engines.append(Mock())
    elif failure == "mixed_parallelism":
        receivers.append(receiver(backend, ep_size=2))
        updater.rollout_engines.append(Mock())
    get = Mock(side_effect=RuntimeError("query failed")) if failure == "query" else Mock(return_value=receivers)
    monkeypatch.setattr(sync.ray, "get", get)
    monkeypatch.setattr(sync, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(sync.dist, "get_rank", lambda **kwargs: 0)
    monkeypatch.setattr(sync.dist, "broadcast_object_list", lambda *args, **kwargs: None)

    def reduce(tensor, *, op, group):
        assert op == sync.dist.ReduceOp.MIN and group == "gloo" and tensor.device.type == "cpu"
        reductions.append(tensor.item())
        if failure == "peer_not_ready" and len(reductions) == 1 or failure == "peer_reject" and len(reductions) == 2:
            tensor.zero_()

    monkeypatch.setattr(sync.dist, "all_reduce", reduce)
    updater._configure_direct_experts([2] * len(receivers))
    assert (updater._direct_expert_layout is not None) == (failure == "none")
    if failure in ("local_not_ready", "peer_not_ready"):
        assert len(reductions) == 1 and configured == [None]
        get.assert_not_called()
    else:
        assert len(reductions) == 2
        if failure != "none":
            assert configured[-1] is None


@pytest.mark.parametrize(
    "topology",
    [
        dict(tp_size=2, ep_size=2, moe_a2a_backend="deepep"),
        dict(tp_size=4, ep_size=2),
        dict(tp_size=4, ep_size=2, moe_dp_size=2),
    ],
)
def test_negotiation_preserves_full_engine_placement_for_expert_parallelism(monkeypatch, topology):
    updater = sync.UpdateWeightFromTensor.__new__(sync.UpdateWeightFromTensor)
    updater.args = SimpleNamespace(colocate=True)
    updater.use_distribute = updater._route_experts = updater.lora_enabled = False
    updater.quantization_config = None
    configure = Mock(side_effect=lambda layout: layout is not None)
    updater._hf_weight_iterator = SimpleNamespace(configure_direct_experts=configure, _bf16_expert_buckets=[object()])
    updater.rollout_engines = [Mock()]
    config = receiver("deep_gemm", **topology)
    monkeypatch.setattr(sync.ray, "get", lambda _: [config])
    monkeypatch.setattr(sync, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(sync.dist, "get_rank", lambda **kwargs: 0)
    monkeypatch.setattr(sync.dist, "broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(sync.dist, "all_reduce", lambda *args, **kwargs: None)
    updater._configure_direct_experts([config["tp_size"]])
    expected = DirectExpertLayout.from_receiver(config)
    assert updater._direct_expert_layout == expected
    configure.assert_called_once_with(expected)


def _same_node_updater(monkeypatch, *, rank, world_size, engine_gpus, colocate):
    monkeypatch.setattr(sync.torch.cuda, "is_available", lambda: False)
    updater = sync.UpdateWeightFromTensor.__new__(sync.UpdateWeightFromTensor)
    updater.actor_weight_retention_requested = updater.actor_weight_retention_enabled = False
    updater._model_update_groups = None
    updater.quantization_config = None
    updater.args = SimpleNamespace(
        rollout_num_gpus_per_engine=engine_gpus,
        offload_train=False,
        colocate=colocate,
        megatron_to_hf_mode="bridge",
        rollout_external=False,
    )
    updater._route_experts = updater.lora_enabled = False
    updater._ipc_placement = updater._ipc_gather_group = updater._ipc_gather_src = updater._ipc_engine = None
    updater._configure_direct_experts = Mock()
    updater._hf_weight_iterator = SimpleNamespace(
        param_filter=WeightSyncFilter(SimpleNamespace(train_backend="megatron", qwen_ple_skip_frozen_sync=False), [])
    )
    monkeypatch.setattr(sync.ray, "get", lambda refs: [{"node_id": "local"} for _ in refs])
    monkeypatch.setattr(sync.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "local"))
    monkeypatch.setattr(sync, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(sync.dist, "get_world_size", lambda group=None: world_size)
    monkeypatch.setattr(sync.dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(
        sync.dist, "all_gather_object", lambda out, local, **kw: out.__setitem__(slice(None), [local] * world_size)
    )
    create = Mock(return_value="ipc")
    monkeypatch.setattr(sync.dist, "new_group", create)
    monkeypatch.setattr(sync.dist, "all_reduce", lambda *args, **kwargs: None)
    return updater, create


@pytest.mark.parametrize("nodes", [["local"], ["local", "remote"]], ids=["cross_node", "mixed"])
def test_routed_fp8_falls_back_to_standard_sync_for_nonlocal_engines(monkeypatch, nodes):
    updater, create = _same_node_updater(monkeypatch, rank=0, world_size=2, engine_gpus=2, colocate=True)
    updater.quantization_config = _routed_fp8_config()
    updater._auto_route_candidate = True
    engines = [Mock() for _ in nodes]
    monkeypatch.setattr(sync.ray, "get", lambda refs: [{"node_id": node} for node in nodes])
    monkeypatch.setattr(sync.mpu, "get_data_parallel_rank", lambda **kw: 1)

    def gather(out, local, **kwargs):
        out[:] = [local, ("second", *local[1:]) if isinstance(local, tuple) else local]

    monkeypatch.setattr(sync.dist, "all_gather_object", gather)
    locality = Mock(wraps=sync.ipc_engines_are_local)
    monkeypatch.setattr(sync, "ipc_engines_are_local", locality)
    updater.connect_rollout_engines(engines, None, [2] * len(nodes), [2 * i for i in range(len(nodes))])

    locality.assert_called_once_with(("local", "second"), ["local"], [2], [0])
    create.assert_called_once_with(ranks=[0, 1], backend="gloo")
    assert not updater._route_experts
    assert updater._ipc_engine is engines[0]
    assert updater.rollout_engines == engines[:1]


def test_separate_gpu_pools_on_one_node_use_distributed_broadcast(monkeypatch):
    updater, create = _same_node_updater(monkeypatch, rank=0, world_size=2, engine_gpus=4, colocate=False)
    for axis in ("data", "tensor_model", "pipeline_model"):
        monkeypatch.setattr(sync.mpu, f"get_{axis}_parallel_rank", Mock(return_value=0))
    connect = Mock()
    monkeypatch.setattr(sync, "connect_rollout_engines_from_distributed", connect)
    engine = Mock()
    updater.connect_rollout_engines([engine], None, [4], [0])
    create.assert_not_called()
    connect.assert_called_once_with(updater.args, updater._group_name, [engine], engine_gpu_counts=[4])
    assert updater.distributed_rollout_engines == [engine]
    assert not updater.rollout_engines and updater._ipc_engine is None

    # Fault recovery replaces the dead Ray actor before reconnecting the group.
    replacement, disconnect = Mock(), Mock()
    monkeypatch.setattr(sync, "disconnect_rollout_engines_from_distributed", disconnect)
    updater.connect_rollout_engines([replacement], None, [4], [0])
    assert disconnect.call_args.args[3] == [replacement]
    connect.assert_called_with(updater.args, "slime", [replacement], engine_gpu_counts=[4])


@pytest.mark.parametrize("rank", [0, 3])
def test_reconnect_creates_groups_once_including_placeholder_ranks(monkeypatch, rank):
    updater, create = _same_node_updater(monkeypatch, rank=rank, world_size=4, engine_gpus=2, colocate=True)
    first, replacement = Mock(), Mock()
    updater.connect_rollout_engines([first], None, [2], [0])
    updater.connect_rollout_engines([replacement], None, [2], [0])
    create.assert_called_once_with(ranks=[0, 1], backend="gloo")
    assert updater._ipc_engine is (replacement if rank == 0 else None)
    with pytest.raises(ValueError, match="changed IPC GPU placement"):
        updater.connect_rollout_engines([replacement], None, [2], [1])


def test_independent_engines_reuse_group_and_destroy_only_matching_generation(monkeypatch):
    updater, _ = _same_node_updater(monkeypatch, rank=0, world_size=2, engine_gpus=2, colocate=True)
    updater.args.offload_train = True
    baseline, dynamic = Mock(), Mock()

    def connect_group(args, name, engines, *, remember_group, **kwargs):
        handle = f"{name}-handle"
        remember_group(handle)
        return handle

    connect = Mock(side_effect=connect_group)
    disconnect = Mock()
    monkeypatch.setattr(sync, "connect_rollout_engines_from_distributed", connect)
    monkeypatch.setattr(sync, "disconnect_rollout_engines_from_distributed", disconnect)
    monkeypatch.setattr(sync.mpu, "get_data_parallel_rank", Mock(side_effect=RuntimeError("DP group is offloaded")))

    for _ in range(2):
        updater.connect_rollout_engines([baseline, dynamic], None, [2, 2], [0, 0], mixed_full=sync.MixedFull(1, "old"))
    assert updater._ipc_engine is baseline
    assert connect.call_count == 1
    assert connect.call_args.args == (updater.args, "old", [dynamic])
    assert connect.call_args.kwargs["engine_gpu_counts"] == [2]
    dynamic.get_pid_and_node_id.remote.assert_not_called()
    updater.disconnect_distributed_group("old")
    assert disconnect.call_args.args == (updater.args, "old", "old-handle", [dynamic])
    assert disconnect.call_args.kwargs["strict"]
    updater.connect_rollout_engines([baseline, dynamic], None, [2, 2], [0, 0], mixed_full=sync.MixedFull(1, "next"))
    updater.disconnect_distributed_group("old")
    assert disconnect.call_count == 1
    updater.disconnect_distributed_group("next")
    assert disconnect.call_count == 2
    assert disconnect.call_args.args == (updater.args, "next", "next-handle", [dynamic])


@pytest.mark.parametrize("success", [True, False])
def test_colocate_disconnect_still_requires_live_receiver_ack(monkeypatch, success):
    from ray.exceptions import ActorDiedError

    monkeypatch.setattr("time.sleep", Mock())
    updater = sync.UpdateWeightFromTensor.__new__(sync.UpdateWeightFromTensor)
    updater.args = SimpleNamespace()
    group = updater._model_update_groups = Mock()
    updater._group_name = "full"
    updater.distributed_rollout_engines = [Mock(), Mock()]
    destroy_group = Mock()
    monkeypatch.setattr(sync.dist, "destroy_process_group", destroy_group)
    monkeypatch.setattr(sync.ray, "get", Mock(side_effect=[ActorDiedError(), {"success": success}]))

    if success:
        updater.disconnect_distributed_group("full")
    else:
        with pytest.raises(RuntimeError, match="did not acknowledge"):
            updater.disconnect_distributed_group("full")
        with pytest.raises(RuntimeError, match="without all acknowledgments"):
            updater.disconnect_distributed_group("full")
        updater.abort_colocate_group("full")
    destroy_group.assert_called_once_with(group)
    group.abort.assert_not_called()


@pytest.mark.parametrize("abort_before_ack", [False, True])
def test_colocate_sender_abort_during_group_creation(monkeypatch, abort_before_ack):
    from relax.backends.megatron.weight_update import update_weight_from_distributed as distributed

    updater, _ = _same_node_updater(monkeypatch, rank=0, world_size=2, engine_gpus=2, colocate=True)
    local_group = Mock()
    monkeypatch.setattr(distributed.device_utils, "get_dist_backend", lambda: "nccl")
    monkeypatch.setattr(distributed.ray._private.services, "get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(distributed, "init_process_group", Mock(return_value=local_group))
    destroy_group = Mock()
    monkeypatch.setattr(sync.dist, "destroy_process_group", destroy_group)

    waiting = threading.Event()
    ack = threading.Event()

    def receive_ack(refs, **kwargs):
        if not abort_before_ack:
            raise TimeoutError("receiver ACK missing")
        waiting.set()
        assert ack.wait(5)
        return [{"success": True}]

    def on_abort():
        # The receiver can acknowledge creation before NCCL abort returns.
        ack.set()
        with pytest.raises(RuntimeError, match="aborted during setup"):
            connecting.result(timeout=5)

    monkeypatch.setattr(distributed.ray, "get", receive_ack)
    with pytest.raises(RuntimeError, match="not connected"):
        updater.abort_colocate_group("full")
    full = sync.MixedFull(1, "full")
    with ThreadPoolExecutor(max_workers=1) as pool:
        connecting = pool.submit(
            updater.connect_rollout_engines, [Mock(), Mock()], None, [2, 2], [0, 0], mixed_full=full
        )
        if abort_before_ack:
            assert waiting.wait(5)
            local_group.abort.side_effect = on_abort
        else:
            with pytest.raises(RuntimeError, match="Failed to connect rollout engines"):
                connecting.result(timeout=5)
        updater.abort_colocate_group("full")
    local_group.abort.assert_called_once_with()
    destroy_group.assert_called_once_with(local_group)
    assert updater._model_update_groups is None


@pytest.mark.parametrize("launch_fails", [False, True])
def test_colocate_precheck_uses_sender_device_and_every_receiver_rank(monkeypatch, launch_fails):
    from relax.backends.megatron.weight_update import colocate_full as distributed

    receivers = [Mock(), Mock()]
    for receiver in receivers:
        receiver.run_scale_weight_sync_precheck.remote.return_value = {
            "success": True,
            "stopped": True,
            "fingerprint": {},
        }
    monkeypatch.setattr(distributed.device_utils, "get_dist_backend", lambda: "nccl")
    monkeypatch.setattr(distributed.torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(distributed.torch.cuda, "mem_get_info", lambda device: (1 << 30, 1 << 30))
    monkeypatch.setattr(distributed.ray._private.services, "get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(distributed.ray, "get", lambda refs, **kwargs: refs)
    launch = Mock(return_value=Mock(wait=Mock(return_value=0), poll=Mock(return_value=0)))
    monkeypatch.setattr(distributed, "launch_probe", launch)

    if launch_fails:
        launch.side_effect = OSError("FD limit")
        assert distributed.precheck_colocate_receiver(receivers, 2, timeout=30) == (False, True, ())
        for receiver in receivers:
            receiver.run_scale_weight_sync_precheck.remote.assert_not_called()
        return

    monkeypatch.delenv("NCCL_IB_DISABLE", raising=False)
    assert distributed.precheck_colocate_receiver(receivers, 2, timeout=30) == (True, True, ())
    receivers[0].run_scale_weight_sync_precheck.remote.return_value["fingerprint"] = {"nccl_ib_disable": "1"}
    assert distributed.precheck_colocate_receiver(receivers, 2, timeout=30) == (False, True, ())

    _, port, rank, world_size, device, _, _ = launch.call_args.args
    assert (rank, world_size, device) == (0, 5, 3)
    receiver_calls = [receiver.run_scale_weight_sync_precheck.remote.call_args.kwargs for receiver in receivers]
    assert [(call["group_rank"], call["tp_size"], call["world_size"]) for call in receiver_calls] == [
        (1, 2, 5),
        (3, 2, 5),
    ]
    assert all(call["ports"].split(",") == [port] * 2 for call in receiver_calls)


@pytest.mark.parametrize("geometry", [(256, 2048, 512), (256, 7168, 2048)])
@pytest.mark.parametrize("slices", [False, True])
@pytest.mark.parametrize("ep", [8, 16, 32])
def test_packed_projection_memory_budget_uses_metadata_only(monkeypatch, geometry, slices, ep):
    e, h, i = geometry
    iterator = HfWeightIteratorBridge.__new__(HfWeightIteratorBridge)
    iterator.args = SimpleNamespace(num_experts=e, update_weight_buffer_size=512 * 1024**2)
    iterator._packed_expert_sync = False
    iterator._direct_expert_layout = None
    infos = [
        SimpleNamespace(
            name=f"decoder.layers.0.mlp.experts.linear_fc{fc}.weight{expert}",
            dtype=torch.bfloat16,
            shape=shape,
            src_rank=expert // (e // ep),
            size=shape[0] * shape[1] * 2,
        )
        for fc, shape in [(1, (2 * i, h)), (2, (h, i))]
        for expert in range(e)
    ]
    iterator._bf16_expert_buckets = [infos]
    iterator._bridge_converter = SimpleNamespace(supports_packed_experts=lambda names: True)
    monkeypatch.setattr(bridge.mpu, "get_expert_model_parallel_group", lambda: "ep")
    monkeypatch.setattr(bridge.dist, "get_process_group_ranks", lambda group: list(range(ep)))
    enabled = h == 2048 or slices
    layout = DirectExpertLayout(e, h, i, 2, supports_expert_slices=slices)
    assert iterator.configure_direct_experts(layout) is enabled
    assert iterator._packed_expert_sync is enabled
    if enabled:
        gathers = iterator._bf16_expert_gathers
        assert len(gathers) == (2 if h == 2048 else 48)
        for bucket, gather in zip(iterator._bf16_expert_buckets, gathers, strict=True):
            full = gather._expert_ranges is None
            assert sum(info.size for info in bucket) <= iterator.args.update_weight_buffer_size * (2 if full else 1)
            if h == 7168 and ep == 8:
                assert {info.src_rank for info in bucket} == set(range(8))
                assert sum(info.size for info in bucket) == 448 * 1024**2
        assert sorted(info.name for bucket in iterator._bf16_expert_buckets for info in bucket) == sorted(
            info.name for info in infos
        )
        assert iterator.configure_direct_experts(layout)
        assert iterator._bf16_expert_gathers is gathers
        assert not iterator.configure_direct_experts(None)
        assert not iterator._packed_expert_sync


def test_ordinary_wait_drains_all_readers_without_adding_collectives(monkeypatch):
    updater = sync.UpdateWeightFromTensor.__new__(sync.UpdateWeightFromTensor)
    updater._route_experts = False
    calls = []

    def get(ref):
        calls.append(ref)
        if isinstance(ref, list) or ref == "failed":
            raise RuntimeError("reader failed")
        return {"success": True}

    monkeypatch.setattr(sync.ray, "get", get)
    reduce = Mock()
    monkeypatch.setattr(sync.dist, "all_reduce", reduce)
    with pytest.raises(RuntimeError, match="reader failed"):
        updater._wait_for_ipc(["failed", "pending"])
    assert calls == [["failed", "pending"], "failed", "pending"]
    reduce.assert_not_called()


@pytest.mark.parametrize("failure", ["conversion", "previous_ack", "dispatch"])
def test_pipeline_retains_both_chunks_until_submitted_readers_finish(monkeypatch, failure):
    class Storage:
        pass

    updater = sync.UpdateWeightFromTensor.__new__(sync.UpdateWeightFromTensor)
    updater._route_experts = updater.lora_enabled = updater.lora_merge_mode = updater.use_distribute = False
    updater._colocate_ipc_reclaim = False
    updater.quantization_config = None
    updater.weight_version = 0
    updater.rollout_engines = updater.distributed_rollout_engines = []
    updater.weights_getter = lambda: {}
    alive, completed = {}, []

    def chunks(weights):
        yield []
        if failure == "conversion":
            assert alive["chunk0"]() is not None
            raise RuntimeError("next conversion failed")
        yield []

    def send(tensors, *, dispatch_errors, pack_error_group=None):
        key = "chunk" + str(len(alive))
        storage = Storage()
        alive[key] = weakref.ref(storage)
        if failure == "dispatch" and key == "chunk1":
            dispatch_errors.append("partial dispatch failed")
        return [key], storage

    def get(refs):
        names = refs if isinstance(refs, list) else [refs]
        for name in names:
            assert alive[name]() is not None, "IPC source storage was released while a reader was active"
        if failure == "previous_ack" and refs == ["chunk0"]:
            assert alive["chunk1"]() is not None
            raise RuntimeError("previous reader failed")
        completed.extend(names)
        return [{} for _ in names] if isinstance(refs, list) else {}

    updater._hf_weight_iterator = SimpleNamespace(
        get_hf_weight_chunks=chunks,
        param_filter=WeightSyncFilter(SimpleNamespace(train_backend="megatron", qwen_ple_skip_frozen_sync=False), []),
    )
    updater._send_hf_params = send
    monkeypatch.setattr(sync.ray, "get", get)
    get_rank = Mock(return_value=0)
    monkeypatch.setattr(sync.dist, "get_rank", get_rank)
    monkeypatch.setattr(sync.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(sync, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(sync.device_utils, "maybe_backend_barrier_on_weight_chunk", lambda **kw: None)
    expected_error = {
        "conversion": "next conversion failed",
        "previous_ack": "previous reader failed",
        "dispatch": "partial dispatch failed",
    }
    with pytest.raises(RuntimeError, match=expected_error[failure]):
        updater.update_weights()
    get_rank.assert_called_once_with(group="gloo")
    assert set(completed) == set(alive)


@pytest.mark.parametrize(
    ("independent_pg", "error"),
    [(False, ValueError("sender failed")), (True, ValueError("sender failed")), (True, TimeoutError())],
)
def test_failed_nccl_dispatch_drains_ipc_reader_and_propagates_error(monkeypatch, independent_pg, error):
    updater, _ = _same_node_updater(monkeypatch, rank=0, world_size=1, engine_gpus=1, colocate=True)
    updater.use_distribute = updater._is_distributed_src_rank = True
    updater._colocate_remote_full = independent_pg
    updater._colocate_ipc_reclaim = False
    updater.weight_version = 0
    updater._ipc_allocator_version = 1
    updater._ipc_bucket_allocator = None
    updater._ipc_gather_group = "ipc"
    updater._group_name = "independent" if independent_pg else "slime"
    updater._model_update_groups = object()
    updater.weights_getter = lambda: {}
    updater._hf_weight_iterator.get_hf_weight_chunks = lambda weights: [[("p", torch.zeros(1))]]
    ipc, receiver = Mock(), Mock()
    updater._ipc_engine = ipc
    updater.rollout_engines, updater.distributed_rollout_engines = [ipc], [receiver]
    receiver.update_weights_from_distributed.remote.return_value = "nccl-ack"
    read_refs = []

    def get(ref):
        read_refs.extend(ref if isinstance(ref, list) else [ref])
        return [] if isinstance(ref, list) else None

    send = Mock(return_value=(["ipc-ack"], object()))
    monkeypatch.setattr(sync, "_send_to_colocated_engine", send)
    monkeypatch.setattr(sync.dist, "barrier", Mock())
    monkeypatch.setattr(sync.dist, "broadcast", Mock(side_effect=error))
    gather = Mock(wraps=sync.dist.all_gather_object)
    monkeypatch.setattr(sync.dist, "all_gather_object", gather)
    monkeypatch.setattr(sync.ray, "get", get)

    message = str(error) or type(error).__name__
    with pytest.raises(RuntimeError if independent_pg else ValueError, match=message):
        updater.update_weights()

    receiver.update_weights_from_distributed.remote.assert_called_once()
    assert "ipc-ack" in read_refs
    assert "nccl-ack" not in read_refs
    assert send.call_args.kwargs["pack_error_group"] == ("ipc" if independent_pg else None)
    if independent_pg:
        assert gather.call_args.args[1] == message
    receiver.end_weight_update.remote.assert_not_called()


@pytest.mark.parametrize("kind", ["replicated", "duplicated", "buffer", "sharded"])
def test_auto_async_plan_reads_gdn_config_only_for_sharded_parameters(monkeypatch, kind):
    attrs = dict(
        tensor_model_parallel=kind in ("duplicated", "sharded"),
        parallel_mode="duplicated" if kind == "duplicated" else None,
    )
    info = SimpleNamespace(name="decoder.layers.0.self_attention.in_proj.weight", attrs=attrs)
    converter = SimpleNamespace(init_tasks=Mock(), can_convert=Mock())
    monkeypatch.setattr(bridge, "BridgeConverter", lambda **kwargs: converter)
    monkeypatch.setattr(bridge, "_build_param_info_buckets", lambda *args, **kwargs: ([], [[info]], {}, {}))
    monkeypatch.setattr(bridge.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bridge.mpu, "get_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(bridge.mpu, "get_tensor_model_parallel_world_size", lambda: 4)
    config = Mock(
        return_value=SimpleNamespace(
            linear_key_head_dim=2, linear_value_head_dim=4, linear_num_key_heads=4, linear_num_value_heads=4
        )
    )
    monkeypatch.setattr(bridge, "get_hf_config", config)
    iterator = HfWeightIteratorBridge(
        SimpleNamespace(hf_checkpoint="test", train_backend="megatron", qwen_ple_skip_frozen_sync=False),
        [],
        "any-model",
        None,
    )
    assert iterator._async_weight_gather
    if kind == "sharded":
        config.assert_called_once_with("test")
        assert iterator._gdn_split_sizes == {info.name: (2, 2, 4, 4, 1, 1)}
    else:
        config.assert_not_called()
        assert iterator._gdn_split_sizes == {}


@pytest.mark.parametrize("size,enabled", [(56 * 1024**2, True), (513 * 1024**2, False)])
def test_expert_eligibility_uses_full_buffer_instead_of_per_owner_quota(monkeypatch, size, enabled):
    converter = SimpleNamespace(init_tasks=Mock(), can_convert=Mock())
    info = SimpleNamespace(name="expert", src_rank=0, size=size, dtype=torch.bfloat16, attrs={})
    monkeypatch.setattr(bridge, "BridgeConverter", lambda **kwargs: converter)
    monkeypatch.setattr(bridge, "_build_param_info_buckets", lambda *args, **kwargs: ([[info]], [], {}, {}))
    monkeypatch.setattr(bridge.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bridge.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    monkeypatch.setattr(bridge.mpu, "get_expert_tensor_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge.mpu, "get_expert_model_parallel_world_size", lambda: 16)
    monkeypatch.setattr(bridge.mpu, "get_expert_model_parallel_group", lambda: "ep")
    monkeypatch.setattr(bridge.dist, "get_process_group_ranks", lambda group: list(range(16)))
    iterator = HfWeightIteratorBridge(
        SimpleNamespace(
            update_weight_buffer_size=512 * 1024**2, train_backend="megatron", qwen_ple_skip_frozen_sync=False
        ),
        [],
        "any-model",
        None,
    )
    assert (iterator._bf16_expert_buckets is not None) is enabled


def test_pool_reconnect_remaps_transferred_node_without_recreating_groups(monkeypatch, tmp_path):
    from relax.hot_tune.mode import configure_hot_tune

    updater, create = _same_node_updater(monkeypatch, rank=16, world_size=64, engine_gpus=8, colocate=True)
    updater.args._genrm_instances_resolved = {"judge": {"num_gpus": 48}}
    updater.args.hot_tune = {"mode": "benchmark", "directory": str(tmp_path), "rollout": {}}
    configure_hot_tune(updater.args)
    engines = [Mock() for _ in range(3)]
    monkeypatch.setattr(sync.ray, "get", lambda refs: [{"node_id": str(i)} for i in range(len(refs))])
    monkeypatch.setattr(sync.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "2"))

    def gather(out, local, **kwargs):
        if isinstance(local, bool):
            # All ranks use the same Shard P2P setting before exchanging placement.
            out[:] = [local] * len(out)
            return
        out[:] = [(str(i // 8), *local[1:]) for i in range(64)]

    monkeypatch.setattr(sync.dist, "all_gather_object", gather)
    create.side_effect = lambda ranks, backend: tuple(ranks)
    for count in (2, 3, 2, 3):
        updater.connect_rollout_engines(engines[:count], None, [8] * count, list(range(0, count * 8, 8)))
        assert updater._ipc_engine is (engines[2] if count == 3 else None)
        assert updater._ipc_gather_group == tuple(range(16, 24))
        assert updater._ipc_gather_src == 16
    assert create.call_count == 8
    with pytest.raises(ValueError, match="dense prefix"):
        updater.connect_rollout_engines(engines, None, [8] * 3, [0, 8, 24])


@pytest.mark.parametrize(
    ("device_type", "allocator_backend", "event_ready", "backend_calls", "query_calls", "empty_cache_calls"),
    [
        pytest.param("npu", "native", True, 0, 0, 0, id="npu-skips-cuda-allocator-and-empty-cache"),
        pytest.param("cuda", "native", True, 1, 1, 1, id="cuda-native-ready-trims-cache"),
        pytest.param("cuda", "native", False, 1, 1, 0, id="cuda-native-not-ready-skips-trim"),
        pytest.param("cuda", "cudaMallocAsync", True, 1, 0, 0, id="cuda-non-native-allocator-skips-trim"),
    ],
)
def test_bridge_lm_head_bucket_trims_cache_once_per_device_and_allocator(
    monkeypatch, device_type, allocator_backend, event_ready, backend_calls, query_calls, empty_cache_calls
):
    from relax.backends.megatron.weight_update import hf_weight_iterator_bridge as bridge
    from relax.utils.types import ParamInfo

    names = [
        "decoder.layers.0.self_attention.linear_qkv.weight",
        "output_layer.weight",
        "language_model.output_layer.weight",
    ]
    infos = [
        ParamInfo(name=name, dtype=torch.bfloat16, shape=torch.Size([2, 2]), attrs={}, size=8, src_rank=0)
        for name in names
    ]
    trim_event = SimpleNamespace(query=Mock(return_value=event_ready))
    get_allocator_backend = Mock(return_value=allocator_backend)
    empty_cache = Mock()
    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", get_allocator_backend)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(bridge, "_load_to_gpu", lambda bucket, *args, **kwargs: [torch.ones(2, 2) for _ in bucket])
    monkeypatch.setattr(bridge, "all_gather_param", lambda args, name, param: param)
    monkeypatch.setattr(bridge.device_utils, "make_current_torch_device", lambda: SimpleNamespace(type=device_type))
    monkeypatch.setattr(bridge.dist, "get_rank", lambda *args, **kwargs: 0)
    monkeypatch.setattr(bridge.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge.mpu, "get_expert_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        bridge,
        "device_module",
        SimpleNamespace(current_stream=lambda: SimpleNamespace(synchronize=lambda: None)),
    )

    iterator = HfWeightIteratorBridge.__new__(HfWeightIteratorBridge)
    iterator.args = SimpleNamespace()
    iterator.quantization_config = {"quant_method": "fp8"}
    iterator._async_weight_gather = False
    iterator.lora_merge_mode = False
    iterator._expert_buckets = []
    iterator._expert_broadcast_caches = []
    iterator._non_expert_buckets = [[info] for info in infos]
    iterator._vanilla_key_map = {info.name: info.name for info in infos}
    iterator.param_filter = SimpleNamespace(should_skip=lambda _name: False)
    iterator._bridge_converter = SimpleNamespace(
        init_tasks=lambda: None,
        broadcast_and_apply_configs=lambda: None,
        convert=lambda name, tensor: [(f"hf.{name}", tensor)],
    )

    converted = list(iterator._iter_hf_params({}, native_expert_export=True, backup_done=trim_event))

    assert [name for name, _ in converted] == [f"hf.{name}" for name in names]
    assert all(torch.equal(tensor, torch.ones(2, 2)) for _, tensor in converted)
    assert get_allocator_backend.call_count == backend_calls
    assert trim_event.query.call_count == query_calls
    assert empty_cache.call_count == empty_cache_calls
