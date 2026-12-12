# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""The native DCP resume path must refill a frozen PLE table."""

from types import SimpleNamespace

import torch

from relax.backends.megatron import checkpoint as checkpoint_mod
from relax.backends.megatron.checkpoint import _refill_frozen_ple_tables


class _TableModule(torch.nn.Module):
    def __init__(self, *, trainable: bool, loaded: bool = False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=trainable)
        self.table_path = "/tmp/ple-table"
        self._table_loaded = loaded
        self.calls = 0

    def load_table(self):
        self.calls += 1
        self.weight.data.fill_(42.0)
        self._table_loaded = True


def _native_resume(monkeypatch):
    args = SimpleNamespace(load="/ckpt", hf_checkpoint="/hf", ckpt_step=1)
    monkeypatch.setattr(checkpoint_mod, "get_args", lambda: args)
    monkeypatch.setattr(checkpoint_mod, "_collective_checkpoint_probe", lambda probe: probe())
    monkeypatch.setattr(
        checkpoint_mod,
        "_checkpoint_load_state",
        lambda *_args, **_kwargs: {
            "load_path": "/ckpt",
            "load_optimizer": False,
            "exists": True,
            "megatron": True,
            "iteration_dir": "/ckpt/iter_0000001",
            "valid_iteration": True,
            "has_optimizer": True,
            "hf": False,
        },
    )
    monkeypatch.setattr(checkpoint_mod, "is_rm_mode", lambda _args: False)
    monkeypatch.setattr(checkpoint_mod, "_load_checkpoint_metadata", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(checkpoint_mod, "_load_checkpoint_megatron", lambda **_kwargs: (1, 0))
    return args


def test_refill_frozen_ple_table_after_native_resume():
    frozen = _TableModule(trainable=False)
    chunk = torch.nn.Module()
    chunk.add_module("ple", frozen)

    _refill_frozen_ple_tables([chunk])
    assert frozen.calls == 1
    assert frozen._table_loaded is True
    assert torch.equal(frozen.weight, torch.full_like(frozen.weight, 42.0))


def test_load_checkpoint_refills_frozen_ple_table(monkeypatch):
    frozen = _TableModule(trainable=False)
    chunk = torch.nn.Module()
    chunk.add_module("ple", frozen)
    _native_resume(monkeypatch)

    assert checkpoint_mod.load_checkpoint([chunk], None, None, {}, False) == (1, 0)
    assert frozen.calls == 1
    assert torch.equal(frozen.weight, torch.full_like(frozen.weight, 42.0))


def test_load_checkpoint_skip_load_does_not_refill(monkeypatch):
    frozen = _TableModule(trainable=False)
    chunk = torch.nn.Module()
    chunk.add_module("ple", frozen)
    _native_resume(monkeypatch)

    assert checkpoint_mod.load_checkpoint([chunk], None, None, {}, True) == (1, 0)
    assert frozen.calls == 0
    assert torch.equal(frozen.weight, torch.zeros_like(frozen.weight))


def test_refill_skips_trainable_and_already_loaded_tables():
    trainable = _TableModule(trainable=True)
    loaded = _TableModule(trainable=False, loaded=True)
    chunk = torch.nn.Module()
    chunk.add_module("trainable", trainable)
    chunk.add_module("loaded", loaded)

    _refill_frozen_ple_tables([chunk])
    assert trainable.calls == 0
    assert loaded.calls == 0
