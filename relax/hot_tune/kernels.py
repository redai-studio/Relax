# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Discover Python launch sites.

Never replace a dispatcher registration or unload a native library.
"""

import dis
import hashlib
import inspect
import os
import sys
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_map

from .megatron.operators.bindings import RuntimeArtifact, prepare_bindings
from .protocol import PreparedUpdate, UpdatePlan
from .state import publish_json, read_json


def _kind(value: Any) -> str | None:
    cls = type(value)
    if cls.__module__.startswith("triton.runtime.") and cls.__name__ == "JITFunction":
        return "triton"
    if cls.__module__ in ("torch._ops", "torch._library.custom_ops") and cls.__name__ in (
        "OpOverload",
        "OpOverloadPacket",
        "CustomOpDef",
    ):
        return "custom_op"
    if inspect.isbuiltin(value):
        name = value.__module__ or ""
        if type(value.__self__).__name__.startswith(
            ("PyCapsule", "pybind11_detail_function_record")
        ) and not name.startswith("torch."):
            return "extension"
    return None


def _references(function: Any) -> Iterator[tuple[ModuleType, str, Any]]:
    """Follow literal global and module attribute loads, without evaluating
    descriptors."""
    owner = sys.modules.get(function.__module__)
    if owner is None or vars(owner) is not function.__globals__:
        return
    parent = None
    for op in dis.get_instructions(function):
        if op.opname == "LOAD_GLOBAL":
            parent = owner
        elif op.opname not in ("LOAD_ATTR", "LOAD_METHOD") or not isinstance(parent, ModuleType):
            parent = None
            continue
        value = vars(parent).get(op.argval)
        if value is not None:
            yield parent, op.argval, value
        parent = value


def discover_kernels(classes: Iterable[type], directory: Path, inbox: Path, exclude: set | None = None) -> dict:
    pending = [fn for cls in classes for fn in vars(cls).values() if inspect.isfunction(fn)]
    seen = set()
    found = {}
    while pending:
        fn = pending.pop()
        if fn in seen or not fn.__module__ or fn.__module__.split(".")[0] in ("torch", "triton", "numpy"):
            continue
        seen.add(fn)
        for owner, name, value in _references(fn):
            if inspect.isfunction(value) and hasattr(value, "_relax_observer"):
                value = value._relax_observer.original
            if inspect.isfunction(value):
                if value.__module__ == fn.__module__ or (value.__module__ or "").startswith(
                    ("sglang.", "megatron.", "relax.")
                ):
                    pending.append(value)
                continue
            kind = _kind(value)
            if not kind:
                continue
            if kind == "triton":
                # Keep __getitem__, autotuners and compiled callers intact. Only Python launches use .run.
                owner, name = value, "run"
                source = f"{value.fn.__module__}.{value.fn.__qualname__}"
            else:
                source = f"{owner.__name__}.{name}"
            key = f"kernel.{kind}.{source}"
            if key not in found and (not exclude or (id(owner), name) not in exclude):
                found[key] = KernelPatch(directory, inbox, key, kind, owner, name)
    return found


def _observation_path(directory: Path, name: str) -> Path:
    return directory / ("observed-" + hashlib.sha256(name.encode()).hexdigest() + ".json")


def catalog(directory: Path) -> dict:
    result = read_json(directory / "call-sites.json") or {}
    for name, site in result.items():
        if name.startswith("kernel."):
            site["observed"] = read_json(_observation_path(directory, name))
    return result


def _probe(function: Any, args: tuple, kwargs: dict, *, triton: bool, cotangents: list[torch.Tensor]) -> tuple:
    """Isolate out-parameters as well as return values.

    Never run two launches on live KV storage.
    """
    copies = {}

    def clone(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            if not x.is_contiguous():
                raise ValueError("Kernel probes require contiguous tensor inputs")
            if id(x) not in copies:
                copies[id(x)] = x.detach().clone().requires_grad_(x.requires_grad)
            return copies[id(x)]
        if x is None or isinstance(x, (int, float, str, torch.dtype, torch.device)):
            return x
        raise ValueError("Cannot isolate an opaque kernel argument")

    tensors = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor) and x.numel()]
    if not tensors or len({x.untyped_storage().data_ptr() for x in tensors}) != len({id(x) for x in tensors}):
        raise ValueError("Expected distinct tensor buffers")
    device_ids = sorted({x.device.index for x in tensors if x.is_cuda})
    with torch.random.fork_rng(devices=device_ids):
        inputs = tree_map(clone, (args, kwargs))
        outputs = function(*inputs[0], **inputs[1])
        values = [x for x in tree_flatten(inputs)[0] if isinstance(x, torch.Tensor)]
        active = [x for x in values if x.requires_grad]
        if triton:
            # Triton's Python launcher returns a CompiledKernel, not the output.
            outputs = None
        diff = [x for x in tree_flatten(outputs)[0] if isinstance(x, torch.Tensor) and x.requires_grad]
        grads = ()
        if active and diff:
            if not cotangents:
                cotangents.extend(torch.rand_like(x).add_(0.5) for x in diff)
            grads = torch.autograd.grad(diff, active, cotangents, allow_unused=True)
        return outputs, values, grads


class KernelPatch(RuntimeArtifact):
    level = 1
    entry_point = "kernel"

    def __init__(self, directory: Path, inbox: Path, name: str, kind: str, owner: Any, attr: str) -> None:
        super().__init__(None, inbox, directory)
        self.call_site, self.kind, self.owner, self.method = name, kind, owner, attr
        self.modules = (owner,)
        self.abi = f"{kind}-kernel-v1"
        original = getattr(owner, attr)
        if inspect.isfunction(original) and hasattr(original, "_relax_observer"):
            original._relax_observer._detach()
        self.original = getattr(owner, attr)
        self.example = None
        self.is_policy = None
        self.metadata = {
            "source": name.split(".", 2)[2],
            "kind": kind,
            "access": "unknown until isolated probe",
        }
        if isinstance(owner, ModuleType) and owner.__name__.startswith("torch.ops."):
            self.metadata["restart_required"] = "Dispatcher-owned binding. Restart the owning worker group"
        else:
            self._observe()

    def _detach(self) -> None:
        if getattr(vars(self.owner).get(self.method), "_relax_observer", None) is not self:
            return
        if self.previous is None:
            delattr(self.owner, self.method)
        else:
            setattr(self.owner, self.method, self.previous)

    def _observe(self) -> None:
        self.previous = vars(self.owner).get(self.method)

        def once(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("warmup"):
                return self.original(*args, **kwargs)
            self._detach()
            tensors = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]
            captured = any(x.is_cuda for x in tensors) and torch.cuda.is_current_stream_capturing()
            if self.kind == "triton":

                def spec(x: Any) -> Any:
                    if isinstance(x, torch.Tensor):
                        return x.dtype
                    if x is None or isinstance(x, (int, float, bool, str, torch.dtype)):
                        return x
                    return None

                self.example = (
                    tuple(map(spec, args)),
                    {k: spec(v) for k, v in kwargs.items() if k not in ("grid", "warmup")},
                )
            result = self.original(*args, **kwargs)
            if tensors:
                publish_json(
                    _observation_path(self.directory, self.call_site),
                    dict(
                        pid=os.getpid(),
                        tensors=[{"shape": list(x.shape), "dtype": str(x.dtype)} for x in tensors],
                        captured=captured,
                        signature=str(self.owner.signature)
                        if self.kind == "triton"
                        else str(
                            getattr(self.original, "_schema", None)
                            or (self.original.__doc__ or self.method).splitlines()[0]
                        ),
                    ),
                )
            return result

        once._relax_observer = self
        setattr(self.owner, self.method, once)

    def plan(self, candidate: dict) -> UpdatePlan:
        reason = self.metadata.get("restart_required", "")
        if reason:
            group = "Megatron SFT ranks" if self.is_policy is None else "Actor ranks and any paired ActorFwd ranks"
            reason = f"{reason}: {group}"
        return replace(
            super().plan(candidate), requires_trial=self.is_policy is None, supported=not reason, reason=reason
        )

    def prepare(self, candidate: dict, *, graph: bool = False) -> PreparedUpdate:
        if reason := self.metadata.get("restart_required"):
            raise ValueError(reason)
        suffix = ""
        if self.kind == "extension":
            major, minor = torch.cuda.get_device_capability()
            suffix = f"_sm{major}{minor}"
        digest, module = self.load_artifact(candidate, suffix=suffix)
        implementation = self.entry(module, self.entry_point)
        if _kind(implementation) != self.kind or implementation is self.original or implementation is self.owner:
            raise ValueError("Expected an independent kernel of the same launch type")
        triton = self.kind == "triton"
        if self.kind == "extension" and implementation.__module__ != module.__name__:
            raise ValueError("Build the CUDA extension with name=__name__ to isolate loaded libraries")
        if triton:
            if self.owner.arg_names != implementation.arg_names or self.owner.constexprs != implementation.constexprs:
                raise ValueError("Incompatible Triton kernel signature")
            if self.example is not None:
                args, kwargs = self.example
                implementation.warmup(*args, grid=(1,), **kwargs)
            implementation = implementation.run
        checked = backward_checked = False
        error = None
        calls = reported = captures = 0
        promoted = self.is_policy is None
        written = []

        def invoke(*args: Any, **kwargs: Any) -> Any:
            nonlocal checked, backward_checked, error, calls, captures
            if error or kwargs.get("warmup") or (self.is_policy and not self.is_policy()):
                return self.original(*args, **kwargs)
            capturing = graph and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            if capturing:
                captures += 1
            elif not checked or (
                not triton
                and not backward_checked
                and torch.is_grad_enabled()
                and any(isinstance(x, torch.Tensor) and x.requires_grad for x in tree_flatten((args, kwargs))[0])
            ):
                try:
                    cotangents = []
                    native = _probe(self.original, args, kwargs, triton=triton, cotangents=cotangents)
                    proposed = _probe(implementation, args, kwargs, triton=triton, cotangents=cotangents)
                    torch.testing.assert_close(proposed, native, equal_nan=True)
                    tensors = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]
                    for index, (before, after) in enumerate(zip(tensors, native[1], strict=True)):
                        if index not in written and not torch.equal(before, after):
                            written.append(index)
                    checked = True
                    backward_checked = bool(native[2])
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"[:512]
                    return self.original(*args, **kwargs)
            calls += 1
            return (implementation if promoted else self.original)(*args, **kwargs)

        def witness() -> dict:
            nonlocal reported, promoted
            observed = calls - reported
            if not graph:
                reported = calls
            ok = checked and observed > 0 and not error
            if ok:
                promoted = True
            return dict(
                self.metadata,
                access="isolated probe" if checked else "unchecked",
                changed_tensor_indices=written,
                executed=ok,
                checked=int(checked),
                backward_checked=backward_checked,
                calls=observed,
                captured_modules=int(captures > 0),
                error=error,
                modules=1,
                parameter_storage_reused=True,
            )

        prepared = prepare_bindings(digest, [(self.owner, self.method, invoke)], evidence=witness)
        return replace(prepared, rollback_on_unverified=True)
