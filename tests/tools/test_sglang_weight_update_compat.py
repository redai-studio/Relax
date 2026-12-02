# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check that SGLang completes tensor copies before a weight-update RPC returns."""

from __future__ import annotations

import ast
import unittest
from types import MethodType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

from tests.tools.sglang_patch_source import PATCH_PATH, patched_functions


UPDATER_PATH = "python/sglang/srt/model_executor/model_runner_components/weight_updater.py"


def _native_updater(model: Any, device: Any) -> Any:
    """Run the actual updater; isolate model and device I/O at its boundary."""

    class Bucket:
        def __init__(self, *, flattened_tensor, metadata):
            self.tensor = flattened_tensor
            self.metadata = metadata

        def reconstruct_tensors(self):
            return [(metadata.name, self.tensor) for metadata in self.metadata]

    names = {
        "update_weights_from_tensor",
        "_update_weights_from_flattened_bucket",
    }
    module = ast.parse("from __future__ import annotations\n")
    module.body.extend(patched_functions(UPDATER_PATH, names))
    namespace = {
        "torch": SimpleNamespace(device=lambda value: value, get_device_module=lambda _: device),
        "_unsupported_derived_weight_cache_error": lambda _: None,
        "monkey_patch_torch_reductions": lambda: None,
        "_unwrap_tensor": lambda value, **_: value,
        "FlattenedTensorMetadata": SimpleNamespace,
        "FlattenedTensorBucket": Bucket,
    }
    exec(compile(module, str(PATCH_PATH), "exec"), namespace)
    updater = SimpleNamespace(
        get_model=lambda: model,
        device="cuda",
        tp_rank=0,
        custom_weight_loaders={},
        _assert_weight_cache_inactive=lambda _: None,
    )
    for name in names:
        setattr(updater, name, MethodType(namespace[name], updater))
    return updater


class TestNativeWeightUpdateCompletion(unittest.TestCase):
    def test_tensor_rpc_finishes_copies_before_sender_reuses_storage(self) -> None:
        for load_format in (None, "flattened_bucket"):
            with self.subTest(load_format=load_format):
                source, received, pending = [1, 2, 3], {}, []

                def load_weights(named_tensors):
                    for name, value in named_tensors:
                        pending.append(lambda name=name, value=value: received.update({name: list(value)}))

                def synchronize():
                    for copy in pending:
                        copy()
                    pending.clear()

                model = SimpleNamespace(load_weights=load_weights)
                device = SimpleNamespace(current_device=lambda: 0, synchronize=synchronize)
                updater = _native_updater(model, device)
                payload = [("weight", source)]
                if load_format == "flattened_bucket":
                    metadata = SimpleNamespace(
                        name="weight", shape=(3,), dtype="float32", start_idx=0, end_idx=3, numel=3
                    )
                    payload = {"flattened_tensor": source, "metadata": [metadata]}
                success, _ = updater.update_weights_from_tensor(payload, load_format=load_format)
                self.assertTrue(success)
                source[:] = [9, 9, 9]
                synchronize()
                self.assertEqual(received, {"weight": [1, 2, 3]})

    def test_async_copy_failure_cannot_return_success(self) -> None:
        for load_format in (None, "flattened_bucket"):
            with self.subTest(load_format=load_format):
                device = SimpleNamespace(
                    current_device=lambda: 0, synchronize=Mock(side_effect=RuntimeError("async write failed"))
                )
                updater = _native_updater(SimpleNamespace(load_weights=Mock()), device)
                payload = [] if load_format is None else {"flattened_tensor": [], "metadata": []}
                with self.assertRaisesRegex(RuntimeError, "async write failed"):
                    updater.update_weights_from_tensor(payload, load_format=load_format)
