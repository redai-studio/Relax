# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from argparse import ArgumentParser, Namespace
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.weight_update.hf_weight_iterator_base import HfWeightIteratorBase
from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.backends.megatron.weight_update.qwen_ple_filter import frozen_qwen_ple_skip_pattern
from relax.utils.utils import recovery_load_path
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


arguments_module = _arguments_module_fixture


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
def test_qwen_ple_skip_requires_offloaded_frozen_table(monkeypatch, offload, buffer, frozen, expected):
    group = object()

    def reduce(status, *, op, group):
        assert group is process_group

    process_group = group
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1" if offload else "0")
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    pattern = frozen_qwen_ple_skip_pattern([_table_model(buffer=buffer, frozen=frozen)], group)
    assert (pattern is not None) is expected


@pytest.mark.parametrize("wrapped", [False, True])
def test_param_filter_bootstraps_each_consumer(arguments_module, monkeypatch, wrapped):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **kwargs: parser)
    parser = ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    args = parser.parse_args(["--qwen-ple-skip-frozen-sync"])
    args.train_backend = "megatron"
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    model = _table_model(buffer=True)
    prefix = ""
    if wrapped:
        wrapper = torch.nn.Module()
        wrapper.add_module("language_model", model)
        model = wrapper
        prefix = "language_model."
    policy = WeightSyncFilter(args, [model])
    name = prefix + "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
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


@pytest.mark.parametrize(
    ("model_type", "load_format", "preload", "skip_sync", "expected"),
    [
        ("qwen4_moe", "dummy", True, True, True),
        ("qwen4_moe_text", "dummy", True, True, True),
        ("qwen4_moe", "dummy", False, True, False),
        ("qwen4_moe", "dummy", True, False, False),
        ("qwen4_moe", "auto", True, True, False),
        ("qwen4_exp", "dummy", True, True, False),
        ("qwen4_moe", None, None, True, False),
    ],
)
def test_iterator_skips_first_ple_sync_only_for_preloaded_qwen4(
    tmp_path, monkeypatch, model_type, load_format, preload, skip_sync, expected
):
    class Iterator(HfWeightIteratorBase):
        def get_hf_weight_chunks(self, megatron_local_weights):
            raise NotImplementedError

    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    args = Namespace(train_backend="megatron", qwen_ple_skip_frozen_sync=skip_sync, hf_checkpoint=str(tmp_path))
    if load_format is not None:
        args.sglang_load_format = load_format
        args.sglang_qwen4_preload_ple = preload
        args.rollout_external = False
    policy = Iterator(args, [_table_model(buffer=True)], model_type, None).param_filter
    policy.begin(("rollout",), object())
    assert policy.should_skip("decoder.layers.3.per_layer_embedding.ple_embedding.ngram_embedding.weight") is expected


def test_preloaded_ple_skips_first_rollout_and_replacement_but_not_raw_consumers(monkeypatch):
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    args = Namespace(train_backend="megatron", qwen_ple_skip_frozen_sync=True)
    policy = WeightSyncFilter(args, [_table_model(buffer=True)], preloaded_ple=True)
    key = "decoder.layers.3.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    policy.begin(("rollout",), object())
    assert policy.should_skip(key)
    assert not policy.should_skip("decoder.layers.3.per_layer_embedding.projection.weight")
    policy.reset()
    policy.begin(("rollout",), object())
    assert policy.should_skip(key)
    policy.begin(("rollout", "raw"), object())
    assert not policy.should_skip(key)

    trainable = WeightSyncFilter(args, [_table_model(buffer=False, frozen=False)], preloaded_ple=True)
    with pytest.raises(ValueError, match="frozen CPU"):
        trainable.begin(("rollout",), object())


def test_fsdp_turbo_skips_only_initialized_frozen_ple_tables(monkeypatch):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    model = torch.nn.Module()
    model.ple = torch.nn.Module()
    model.ple.ple_embedding = torch.nn.Module()
    model.ple.ple_embedding.ngram_embedding = torch.nn.Embedding(2, 2).requires_grad_(False)
    args = Namespace(train_backend="fsdp_turbo", qwen_ple_skip_frozen_sync=True)
    policy = WeightSyncFilter(args, [model])
    name = "model.layers.0.ple.ple_embedding.ngram_embedding.weight"
    policy.begin(("rollout",), object())
    assert not policy.should_skip(name)
    policy.complete(("rollout",))
    policy.begin(("rollout",), object())
    assert policy.should_skip(name)
    assert not policy.should_skip("model.layers.0.ple.projection.weight")
    policy.reset()
    policy.begin(("rollout",), object())
    assert not policy.should_skip(name)


def test_default_filter_needs_no_extra_collectives(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("the default synchronization path must not add a collective")

    monkeypatch.setattr(torch.distributed, "all_reduce", unexpected)
    policy = WeightSyncFilter(Namespace(train_backend="megatron", qwen_ple_skip_frozen_sync=False), [])
    policy.begin(("rollout",), object())
    assert not policy.should_skip("anything")


@pytest.mark.parametrize("source", ["hf", "worker_hf", "native", "explicit_step", "recovery"])
def test_frozen_ple_requires_first_successful_sync(arguments_module, monkeypatch, tmp_path, source):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **kwargs: parser)
    parser = ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    args = parser.parse_args(["--rollout-load-frozen-ple-from-hf", "--colocate", "--megatron-to-hf-mode", "bridge"])
    args.train_backend = "megatron"
    args.train_env_vars = {"QWEN38_PLE_CPU_OFFLOAD": "0", "QWEN4_EXP_PLE_CPU_OFFLOAD": "0"}

    hf, saved = tmp_path / "hf", tmp_path / "saved"
    hf.mkdir()
    (hf / "config.json").write_text("{}")
    (saved / "iter_0000007").mkdir(parents=True)
    if source in ("native", "recovery"):
        (saved / "latest_checkpointed_iteration.txt").write_text("7\n")
    args.hf_checkpoint, args.ref_load = str(hf), None
    args.load = str(saved if source in ("native", "explicit_step") else hf)
    args.ckpt_step = 7 if source == "explicit_step" else None
    if source == "explicit_step":
        ref = tmp_path / "ref"
        ref.mkdir()
        (ref / "config.json").write_text("{}")
        args.ref_load = str(ref)
    worker_hf = tmp_path / "worker_hf"
    if source == "worker_hf":
        args.load = str(worker_hf)

    arguments_module._validate_rollout_ple_from_hf(args)
    if source == "worker_hf":
        # Only the training worker can see this HF checkpoint.
        worker_hf.mkdir()
        (worker_hf / "config.json").write_text("{}")
    if source == "recovery":
        args.save = str(saved)
        args.no_save_optim = args.no_save_rng = False
        recovery_load_path(args)
        assert args.load == str(saved)

    model = torch.nn.Module()
    model.ple = torch.nn.Module()
    model.ple.ple_embedding = torch.nn.Embedding(3, 2).requires_grad_(False)
    policy = WeightSyncFilter(args, [model])
    name = "language_model.decoder.layers.1.ple.ple_embedding.weight"
    policy.begin(("rollout",), object())
    assert not policy.should_skip(name)
    # A failed first attempt must not authorize skipping the next transfer.
    policy.begin(("rollout",), object())
    assert not policy.should_skip(name)
    policy.complete(("rollout",))
    policy.begin(("rollout",), object())
    assert policy.should_skip(name)
    assert not policy.should_skip("language_model.decoder.layers.1.ple.projection.weight")
    policy.reset("rollout")
    policy.begin(("rollout",), object())
    assert not policy.should_skip(name)


def test_hf_ple_rejects_a_trainable_table(monkeypatch):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    args = Namespace(train_backend="megatron", qwen_ple_skip_frozen_sync=False, rollout_load_frozen_ple_from_hf=True)
    policy = WeightSyncFilter(args, [_table_model(buffer=False, frozen=False)])
    with pytest.raises(ValueError, match="frozen Bridge PLE"):
        policy.begin(("rollout",), object())
