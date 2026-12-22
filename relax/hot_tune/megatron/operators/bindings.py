# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import hashlib
import inspect
import linecache
import os
import stat
import types
from argparse import Namespace
from collections.abc import Callable, Sequence
from functools import wraps
from pathlib import Path
from typing import Any

import torch

from relax.hot_tune.protocol import PreparedUpdate, UpdatePlan
from relax.hot_tune.state import read_json, request_file
from relax.utils.misc import load_function


_MISSING = object()


class RuntimeArtifact:
    """Load a digest-verified artifact from a trusted job inbox."""

    def __init__(self, args: Namespace, inbox: Path, directory: Path) -> None:
        self.args = args
        self.inbox = inbox
        self.directory = directory

    def _artifact(self, candidate: dict[str, Any]) -> tuple[str, bytes]:
        if not isinstance(candidate, dict) or set(candidate) != {"artifact_id"}:
            raise ValueError("Expected an artifact_id")
        manifest = read_json(request_file(self.directory, candidate["artifact_id"], "artifact"))
        if manifest is None or manifest["abi"] != self.abi or manifest["call_site"] != self.call_site:
            raise ValueError("Artifact does not implement this call site")
        digest = manifest["sha256"]
        path = self.inbox / f"{digest}.py"
        if path.resolve().parent != self.inbox or path.is_symlink():
            raise ValueError("Artifact must be a regular file in the trusted inbox")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("Artifact must be a regular file")
            source = stream.read(1024 * 1024 + 1)
        if len(source) > 1024 * 1024 or hashlib.sha256(source).hexdigest() != digest:
            raise ValueError("Artifact size or digest mismatch")
        return digest, source

    def plan(self, candidate: dict[str, Any]) -> UpdatePlan:
        digest, _ = self._artifact(candidate)
        return UpdatePlan(self.level, (self.abi, digest), requires_trial=True, artifact_sha256=digest)

    def load_artifact(self, candidate: dict[str, Any], *, suffix: str = "") -> tuple[str, types.ModuleType]:
        digest, source = self._artifact(candidate)
        module = types.ModuleType(f"_relax_artifact_{digest}{suffix}")
        filename = str(self.inbox / f"{digest}.py")
        module.__file__ = filename
        linecache.cache[filename] = (len(source), None, source.decode("utf-8").splitlines(keepends=True), filename)
        exec(compile(source, filename, "exec"), module.__dict__)
        return digest, module

    @staticmethod
    def entry(module: types.ModuleType, name: str) -> Callable:
        implementation = getattr(module, name, None)
        if not callable(implementation):
            raise ValueError(f"Artifact must define {name}")
        return implementation


def prepare_bindings(
    digest: str,
    bindings: Sequence[tuple[Any, str, Callable]],
    *,
    evidence: Callable[[], dict] | None = None,
    per_step: bool = False,
) -> PreparedUpdate:
    """Prepare callbacks for installing and restoring bindings."""
    if not bindings:
        raise ValueError("A runtime patch must have at least one binding")
    previous = tuple(vars(owner).get(attr, _MISSING) for owner, attr, _ in bindings)
    calls = [0] * len(bindings)
    reported = calls.copy()

    def count(index, implementation):
        @wraps(implementation)
        def invoke(*args, **kwargs):
            result = implementation(*args, **kwargs)
            calls[index] += 1
            return result

        return invoke

    implementations = [
        count(index, implementation) if evidence is None else implementation
        for index, (_, _, implementation) in enumerate(bindings)
    ]

    def commit():
        for (owner, attr, _), implementation in zip(bindings, implementations, strict=True):
            setattr(owner, attr, implementation)

    def rollback():
        for (owner, attr, _), value in zip(bindings, previous, strict=True):
            if value is _MISSING:
                # Remove the override so inherited methods resolve through the base class again.
                if attr in vars(owner):
                    delattr(owner, attr)
            else:
                setattr(owner, attr, value)

    def witness():
        if evidence is None:
            observed = [current - prior for current, prior in zip(calls, reported, strict=True)]
            if per_step:
                reported[:] = calls
            result = {"executed": all(observed), "calls": sum(observed)}
        else:
            result = evidence()
        bound = all(
            inspect.unwrap(vars(owner).get(attr), stop=lambda fn: fn is implementation) is implementation
            for (owner, attr, _), implementation in zip(bindings, implementations, strict=True)
        )
        return {**result, "executed": bound and bool(result.get("executed")), "sha256": digest}

    return PreparedUpdate(digest, commit, rollback, witness)


class RuntimeMethodPatch(RuntimeArtifact):
    """Bind a trusted artifact to explicitly registered instance methods."""

    level = 1

    def __init__(
        self,
        args: Namespace,
        inbox: Path,
        directory: Path,
        modules: Sequence[torch.nn.Module | types.ModuleType],
        *,
        call_site: str,
        abi: str,
        method: str,
        entry_point: str,
        metadata: dict | None = None,
    ) -> None:
        super().__init__(args, inbox, directory)
        self.call_site = call_site
        self.abi = abi
        self.method = method
        self.entry_point = entry_point
        self.metadata = metadata or {}
        self.modules = tuple(dict.fromkeys(modules))
        if not method.isidentifier() or method.startswith("__"):
            raise ValueError("A runtime patch requires an explicit instance method")
        if not self.modules or not all(callable(getattr(module, method, None)) for module in self.modules):
            raise ValueError(f"No compatible instance method {method} for {call_site}")
        self.native = None

    @property
    def binding_keys(self) -> set[tuple[int, str]]:
        return {(id(module), self.method) for module in self.modules}

    @classmethod
    def from_config(cls, args, inbox, directory, model, config):
        fields = {"call_site", "abi", "module_type", "method", "entry_point"}
        if (
            not isinstance(config, dict)
            or config.keys() != fields
            or any(not isinstance(value, str) or not value.strip() for value in config.values())
        ):
            raise ValueError("A runtime method patch needs call_site, abi, module_type, method and entry_point")
        module_type = load_function(config["module_type"])
        if not isinstance(module_type, type) or not issubclass(module_type, torch.nn.Module):
            raise ValueError("runtime method patches require a torch module type")
        modules = [module for chunk in model for module in chunk.modules() if isinstance(module, module_type)]
        if not modules and getattr(args, "pipeline_model_parallel_size", 1) > 1:
            return None
        return cls(
            args,
            inbox,
            directory,
            modules,
            **{key: value for key, value in config.items() if key != "module_type"},
        )

    def prepare(self, candidate: dict[str, Any]) -> PreparedUpdate:
        return self.prepare_method(candidate)

    def prepare_method(
        self, candidate: dict[str, Any], wrap: Callable | None = None, *, per_step: bool = True
    ) -> PreparedUpdate:
        digest, artifact = self.load_artifact(candidate)
        implementation = self.entry(artifact, self.entry_point)
        inspect.signature(implementation).bind(None, None, (), {})
        if wrap is not None:
            implementation = wrap(implementation)
        # Start from the real binding after startup instrumentation, and keep
        # that baseline across subsequent revisions of this target.
        if self.native is None:
            self.native = tuple(getattr(module, self.method) for module in self.modules)

        def bind(module, original):
            @wraps(original)
            def invoke(*args, **kwargs):
                return implementation(original, module, args, kwargs)

            return invoke

        bindings = [
            (module, self.method, bind(module, original))
            for module, original in zip(self.modules, self.native, strict=True)
        ]

        def storage():
            return tuple(
                (id(p), p.data_ptr())
                for module in self.modules
                if isinstance(module, torch.nn.Module)
                for p in module.parameters()
            )

        saved_storage = storage()
        prepared = prepare_bindings(digest, bindings, per_step=per_step)

        def witness():
            result = prepared.witness()
            reused = saved_storage == storage()
            return {
                **self.metadata,
                **result,
                "executed": result["executed"] and reused,
                "modules": len(self.modules),
                "parameter_storage_reused": reused,
                "pid": os.getpid(),
            }

        return PreparedUpdate(digest, prepared.commit, prepared.rollback, witness)
