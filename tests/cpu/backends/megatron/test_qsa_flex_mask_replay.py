# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise CP1 replay on CPU without importing the Megatron runtime."""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


_ROOT = Path(__file__).resolve().parents[4] / "relax/models/qwen3_8"


def _load_functions(filename, names, namespace):
    tree = ast.parse((_ROOT / filename).read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    prefix = ast.parse(
        "from __future__ import annotations\n"
        "from contextvars import ContextVar\n"
        "from dataclasses import dataclass, field\n"
        "from functools import wraps\n"
    ).body
    exec(compile(ast.Module(body=prefix + nodes, type_ignores=[]), filename, "exec"), namespace)


class _CudaFacade(torch.Tensor):
    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize("is_thd", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_cp1_mask_replay_is_scoped_to_each_checkpoint(monkeypatch, is_thd, enabled):
    replay = ModuleType("relax.models.qwen3_8.qsa_cp")
    monkeypatch.setitem(sys.modules, replay.__name__, replay)
    _load_functions("qsa_cp.py", {"_ReplayTape", "_cached", "_with_replay"}, replay.__dict__)
    replay._active_tape = replay.ContextVar("test_tape", default=None)
    masks = []
    used_masks = []

    def build(selection, mask_mod, sequence_length):
        mask = object()
        masks.append(mask)
        return mask

    def attention(q, k, v, **kwargs):
        used_masks.append(kwargs["block_mask"])
        return q

    namespace = {
        "__name__": "qsa_flex_replay_test.block",
        "__package__": "qsa_flex_replay_test",
        "torch": torch,
        "Envs": SimpleNamespace(RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=enabled),
        "qsa": SimpleNamespace(
            HAVE_FLEX_ATTENTION=True,
            _qsa_mask_mod_factory=lambda selection: object(),
            _compiled_flex_attention=lambda: attention,
        ),
        "_build_sparse_block_mask": build,
    }
    _load_functions("qsa_block_mask.py", {"_sparse_flex_forward"}, namespace)
    query = torch.zeros((5, 2, 4) if is_thd else (5, 1, 2, 4)).as_subclass(_CudaFacade)
    owner = SimpleNamespace(softmax_scale=0.5)
    selection = SimpleNamespace(selected_bits=object(), compress_ratio=4, bits_per_row=1)

    def forward():
        return namespace["_sparse_flex_forward"](owner, query, query, query, selection, is_thd)

    first = replay._with_replay(forward)
    torch.testing.assert_close(first(), first())
    second = replay._with_replay(forward)
    second()
    second()
    assert len(masks) == (2 if enabled else 4)
    assert (used_masks[0] is used_masks[1]) == enabled
    assert used_masks[0] is not used_masks[2]
    assert replay._active_tape.get() is None
    forward()
    forward()
    assert used_masks[-2] is not used_masks[-1]


def test_cute_sparse_attention_caches_metadata_and_superset_per_checkpoint(monkeypatch):
    import importlib

    existing = set(sys.modules)
    package = ModuleType("relax.models")
    package.__path__ = [str(_ROOT.parent)]
    monkeypatch.setitem(sys.modules, "relax.models", package)
    qwen38 = ModuleType("relax.models.qwen3_8")
    qwen38.__path__ = [str(_ROOT)]
    monkeypatch.setitem(sys.modules, "relax.models.qwen3_8", qwen38)

    replay = ModuleType("relax.models.qwen3_8.qsa_cp")
    monkeypatch.setitem(sys.modules, replay.__name__, replay)
    qwen38.qsa_cp = replay
    _load_functions("qsa_cp.py", {"_ReplayTape", "_cached", "_with_replay"}, replay.__dict__)
    replay._active_tape = replay.ContextVar("test_cute_tape", default=None)

    try:
        adapter = importlib.import_module("relax.models.qwen3_8.ops.qsa_cute.adapter")
        cute_op = importlib.import_module("relax.models.qwen3_8.ops.qsa_cute.cute_qsa_attn")

        real_block_metadata = adapter.block_metadata
        real_superset_builder = cute_op._superset_builder
        meta_calls = 0
        superset_calls = 0
        captured = []

        def spy_block_metadata(ids_arg, *args, **kwargs):
            nonlocal meta_calls
            meta_calls += 1
            return real_block_metadata(ids_arg.as_subclass(torch.Tensor), *args, **kwargs)

        def spy_superset_builder(static_shapes: bool, tile_queries: int):
            builder = real_superset_builder(static_shapes, tile_queries)

            def _wrapped(*args, **kwargs):
                nonlocal superset_calls
                superset_calls += 1
                return builder(*args, **kwargs)

            return _wrapped

        def fake_apply(q, k, v, q_pos, ss, kv_csr, block_bases, block_ends, scale, bq):
            captured.append((ss, q_pos, block_bases, block_ends))
            return q

        monkeypatch.setattr(adapter, "block_metadata", spy_block_metadata)
        monkeypatch.setattr(cute_op, "_superset_builder", spy_superset_builder)
        monkeypatch.setattr(cute_op.QSASparseAttnFunction, "apply", staticmethod(fake_apply))
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (10, 0))

        q = torch.zeros((1, 4, 4, 256), dtype=torch.bfloat16).as_subclass(_CudaFacade)
        k = torch.zeros((1, 8, 2, 256), dtype=torch.bfloat16).as_subclass(_CudaFacade)
        v = torch.zeros((1, 8, 2, 256), dtype=torch.bfloat16).as_subclass(_CudaFacade)
        ids = torch.tensor([[[0, -1], [0, -1], [0, -1], [0, 1]]], dtype=torch.int32).as_subclass(_CudaFacade)
        q_pos = torch.arange(4, dtype=torch.int64)
        owner = object()

        def forward():
            return adapter.sparse_attention(q, k, v, ids, (0, 8), 0.125, q_pos, replay_owner=owner)

        first = replay._with_replay(forward)
        first()
        first()
        assert meta_calls == 1 and superset_calls == 1
        assert captured[0][0] is captured[1][0]
        torch.testing.assert_close(captured[0][1], captured[1][1])
        torch.testing.assert_close(captured[0][2], captured[1][2])
        torch.testing.assert_close(captured[0][3], captured[1][3])

        second = replay._with_replay(forward)
        second()
        second()
        assert meta_calls == 2 and superset_calls == 2
        assert captured[2][0] is captured[3][0]
        assert captured[2][0] is not captured[0][0]
        assert replay._active_tape.get() is None

        adapter.sparse_attention(q, k, v, ids, (0, 8), 0.125, q_pos, replay_owner=None)
        adapter.sparse_attention(q, k, v, ids, (0, 8), 0.125, q_pos, replay_owner=None)
        assert meta_calls == 4 and superset_calls == 4
        assert captured[4][0] is not captured[5][0]
    finally:
        for name in set(sys.modules) - existing:
            if name.startswith("relax.models."):
                sys.modules.pop(name, None)
