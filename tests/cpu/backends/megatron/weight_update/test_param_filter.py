# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import ArgumentParser, Namespace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.models.qwen3_8.weight_sync import frozen_ple_skip_pattern
from tests.cpu.backends.megatron.weight_update.test_mtp_global_names import common as _common_fixture
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


arguments_module = _arguments_module_fixture
common = _common_fixture


def _table_model(*, buffer: bool, frozen: bool = True) -> torch.nn.Module:
    model = torch.nn.Module()
    table = model
    for name in ("per_layer_embedding", "ple_embedding", "ngram_embedding"):
        child = torch.nn.Module()
        table.add_module(name, child)
        table = child
    if buffer:
        table.register_buffer("weight", torch.ones(2, 2))
    else:
        table.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 2), requires_grad=not frozen))
    return model


@pytest.mark.parametrize(
    "offload,buffer,frozen,expected",
    [(False, True, True, False), (True, True, True, True), (True, False, True, True), (True, False, False, False)],
)
def test_qwen38_skip_requires_offloaded_frozen_table(monkeypatch, offload, buffer, frozen, expected):
    group = object()

    def reduce(status, *, op, group):
        assert group is process_group

    process_group = group
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1" if offload else "0")
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    pattern = frozen_ple_skip_pattern([_table_model(buffer=buffer, frozen=frozen)], group)
    assert (pattern is not None) is expected


@pytest.mark.parametrize("flag", ["--weight-sync-skip-params", "--qwen38-skip-frozen-ple-sync"])
def test_param_filter_bootstraps_each_consumer(arguments_module, monkeypatch, flag):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **kwargs: parser)
    parser = ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    argv = [flag, r"ngram_embedding\.weight$"] if flag == "--weight-sync-skip-params" else [flag]
    args = parser.parse_args(argv)
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    policy = WeightSyncFilter(args, [_table_model(buffer=True)])
    name = "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    policy.begin(("rollout",), object())
    assert not policy.should_skip(name)
    policy.complete(("rollout",))
    policy.begin(("rollout",), object())
    assert policy.should_skip(name)
    assert not policy.should_skip("decoder.layers.0.per_layer_embedding.projection.weight")
    policy.begin(("rollout", "raw"), object())
    assert not policy.should_skip(name), "a late raw consumer still needs its first full table"
    policy.complete(("raw",))
    policy.begin(("rollout", "raw"), object())
    assert policy.should_skip(name)
    policy.reset()
    policy.begin(("rollout", "raw"), object())
    assert not policy.should_skip(name)


def test_default_filter_needs_no_extra_collectives(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("the default synchronization path must not add a collective")

    monkeypatch.setattr(torch.distributed, "all_reduce", unexpected)
    policy = WeightSyncFilter(Namespace(), [])
    policy.begin(("rollout",), object())
    assert not policy.should_skip("anything")


def _frozen_parameter_worker(rank: int, rendezvous: str, args: Namespace) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        model = torch.nn.Module()
        model.register_parameter("frozen", torch.nn.Parameter(torch.ones(2), requires_grad=False))
        model.register_parameter("mixed", torch.nn.Parameter(torch.ones(2), requires_grad=rank == 1))
        model.register_parameter("trained", torch.nn.Parameter(torch.ones(2)))
        if rank == 1:
            model.register_parameter("owner_only", torch.nn.Parameter(torch.ones(2), requires_grad=False))
        model.register_buffer("counter", torch.zeros(1))
        model.add_module("decoder", _table_model(buffer=True))
        # Frozen inputs can still feed a changing merged or fused export.
        layer = torch.nn.Module()
        model.add_module("layer", layer)
        for name in ("linear_q_down_proj", "linear_kv_down_proj", "linear_kv_proj", "linear_wkv", "linear_wgate"):
            linear = torch.nn.Linear(2, 2, bias=False)
            linear.requires_grad_(False)
            layer.add_module(name, linear)
        layer.register_parameter("alpha_pre", torch.nn.Parameter(torch.ones(1), requires_grad=False))
        wrapped = torch.nn.Module()
        wrapped.add_module("to_wrap", torch.nn.Linear(2, 2, bias=False).requires_grad_(False))
        layer.add_module("adapted", wrapped)
        policy = WeightSyncFilter(args, [model])
        group = dist.group.WORLD
        policy.begin(("rollout",), group)
        assert not policy.should_skip("frozen"), "bootstrap must send every weight"
        policy.complete(("rollout",))
        policy.begin(("rollout",), group)
        assert policy.should_skip("frozen")
        assert policy.should_skip("decoder.per_layer_embedding.ple_embedding.ngram_embedding.weight")
        assert policy.should_skip("owner_only"), "non-owning ranks must agree with the parameter owner"
        assert not policy.should_skip("mixed"), "one trainable shard must veto omission on every rank"
        assert not policy.should_skip("trained")
        assert not policy.should_skip("counter"), "buffers can change without gradients"
        for name, _ in layer.named_parameters():
            assert not policy.should_skip(f"layer.{name}"), "merged/fused exports must retain all their inputs"
        policy.begin(("rollout", "raw"), group)
        assert not policy.should_skip("frozen"), "a new raw receiver needs its full weights"
        policy.complete(("raw",))
        policy.begin(("rollout", "raw"), group)
        assert policy.should_skip("frozen")
        if rank == 0:
            policy.reset()
        policy.begin(("rollout", "raw"), group)
        assert not policy.should_skip("frozen"), "one source discovering replacement must force full sync everywhere"
    finally:
        dist.destroy_process_group()


def test_param_filter_automatically_selects_frozen_parameters(arguments_module, monkeypatch, tmp_path):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **kwargs: parser)
    parser = ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    args = parser.parse_args(["--skip-frozen-parameter-sync"])
    # Backend selection is supplied by the entrypoint's separate early parser.
    args.train_backend = "fsdp_turbo"
    multiprocessing.spawn(_frozen_parameter_worker, args=(f"file://{tmp_path / 'gloo'}", args), nprocs=2, join=True)


def test_param_filter_selects_global_layer_and_expert_names(common, monkeypatch):
    monkeypatch.setattr(common.mpu, "get_expert_model_parallel_rank", lambda: 7)
    monkeypatch.setattr(dist, "get_world_size", lambda **kwargs: 1)
    monkeypatch.setattr(dist, "all_gather_object", lambda states, local, **kwargs: states.__setitem__(0, local))
    local_name = "module.module.decoder.layers.0.mlp.experts.linear_fc1.weight0"
    param = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    model = SimpleNamespace(
        config=Namespace(), named_parameters=lambda: iter([(local_name, param)]), named_buffers=lambda: iter(())
    )
    policy = WeightSyncFilter(Namespace(skip_frozen_parameter_sync=True, num_experts=8), [model])
    policy.select_frozen_parameters(object())
    assert policy.matches("module.module.decoder.layers.32.mlp.experts.linear_fc1.weight7")
    assert not policy.matches(local_name), "PP layer and EP expert offsets must match actual export names"


def test_param_filter_retains_changing_lora_merged_weights(monkeypatch):
    pytest.importorskip("megatron.bridge", exc_type=ImportError)
    from relax.backends.megatron.weight_update.hf_weight_iterator_bridge import _base_param_prefix
    from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend

    monkeypatch.setattr(dist, "get_world_size", lambda **kwargs: 1)
    monkeypatch.setattr(dist, "all_gather_object", lambda states, local, **kwargs: states.__setitem__(0, local))
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    model = torch.nn.Module()
    model.add_module("layer", torch.nn.Module())
    model.layer.add_module("to_wrap", torch.nn.Linear(2, 2, bias=False).requires_grad_(False))
    model.register_parameter("untouched", torch.nn.Parameter(torch.ones(1), requires_grad=False))
    with torch.no_grad():
        model.layer.to_wrap.weight.zero_()
    args = Namespace(skip_frozen_parameter_sync=True, train_backend="fsdp_turbo", lora_alpha=2, lora_rank=1)
    policy = WeightSyncFilter(args, [model])
    policy.begin(("rollout",), object())
    policy.complete(("rollout",))
    policy.begin(("rollout",), object())
    backend = DeviceDirectBackend.__new__(DeviceDirectBackend)
    backend.args = args
    backend._megatron = SimpleNamespace(base_param_prefix=_base_param_prefix)
    backend._lora_adapter_full = {"layer": {"in": torch.tensor([[1.0, 2.0]]), "out": torch.tensor([[3.0], [4.0]])}}
    expected = [torch.tensor([[6.0, 12.0], [8.0, 16.0]]), torch.tensor([[8.0, 16.0], [10.0, 20.0]])]
    for reference in expected:
        emitted = {
            name: backend._merge_full_base(name, param)
            for name, param in model.named_parameters()
            if not policy.should_skip(name)
        }
        assert set(emitted) == {"layer.to_wrap.weight"}
        torch.testing.assert_close(emitted["layer.to_wrap.weight"], reference)
        backend._lora_adapter_full["layer"]["out"].add_(1)
