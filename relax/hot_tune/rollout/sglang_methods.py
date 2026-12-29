# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Switch SGLang model methods across a drained TP group and recapture decode
graphs."""

import hmac
import os
from functools import wraps
from pathlib import Path

import httpx
import torch
import torch.distributed as dist
from torch.utils._pytree import tree_flatten

from relax.hot_tune.operators import describe_methods, discover_methods
from relax.hot_tune.state import JobUpdateState, publish_json, read_json, request_file
from relax.utils.logging_utils import get_logger

from . import read_update_token


logger = get_logger(__name__)
_FIELD = "relax_method"


def _signature(token: str, identifier: str) -> str:
    return hmac.digest(token.encode(), f"relax-method:{identifier}".encode(), "sha256").hex()


async def set_operator(
    client: httpx.AsyncClient, endpoint: str, identifier: str, *, directory: Path, headers: dict[str, str] | None
) -> None:
    from relax.distributed.settlement import UnsafeInferenceError

    body = {"rid": f"{identifier}:{_signature(read_update_token(directory), identifier)}", "server_args": {_FIELD: 1}}
    for attempt in range(2):
        try:
            response = await client.post(f"{endpoint}/set_internal_state", headers=headers, json=body)
            if not response.is_server_error:
                response.raise_for_status()
                if response.json() != [True]:
                    raise RuntimeError("Scheduler rejected the method update")
                return
        except httpx.TransportError as error:
            if attempt:
                raise UnsafeInferenceError("Cannot confirm the scheduler update. Keep rollout paused") from error
    raise UnsafeInferenceError("Cannot confirm the scheduler update. Keep rollout paused")


def read_operator(info: dict) -> dict:
    states = info.get("internal_states") or []
    if len(states) != 1 or _FIELD not in states[0]:
        raise ValueError("Expected one scheduler with method updates enabled")
    result = states[0][_FIELD]
    if len(result["tp_ranks"]) != info["tp_size"]:
        raise ValueError("Missing scheduler method votes")
    return result


def _buffer_identity(graph, runner) -> tuple:
    # Registry slots are persistent. Batch views and their values change at every replay.
    registry = getattr(graph, "buffer_registry", None)
    buffers = []
    if registry is not None:
        buffers.extend(registry.get_slot(name).buffer for name in registry.slot_names())
    backend = getattr(graph, "attn_backend", None)
    full = getattr(backend, "full_attn_backend", None)
    for implementation in (backend, full):
        if implementation is None:
            continue
        for name, value in vars(implementation).items():
            if name.startswith(("_graph_", "cuda_graph_", "decode_cuda_graph_")):
                if isinstance(value, dict):
                    buffers.extend(v for v in value.values() if isinstance(v, torch.Tensor))
                elif isinstance(value, torch.Tensor):
                    buffers.append(value)
    return (
        id(graph.backend),
        id(backend),
        id(full),
        id(getattr(runner, "attn_backend", None)),
        id(getattr(runner, "token_to_kv_pool", None)),
        id(registry),
        tuple((id(t), t.data_ptr(), t.shape, t.stride(), t.dtype) for t in buffers if isinstance(t, torch.Tensor)),
    )


def _guard_graph(methods, runner) -> None:
    graph = runner.decode_cuda_graph_runner
    buffers = _buffer_identity(graph, runner)
    version = methods.decode_version
    bindings = methods.decode_bindings

    def guard(function, *, observe=False):
        @wraps(function)
        def checked(*args, **kwargs):
            if (
                graph is not runner.decode_cuda_graph_runner
                or methods.decode_version != version
                or buffers != _buffer_identity(graph, runner)
                or any(vars(owner).get(attr) is not value for owner, attr, value in bindings)
            ):
                raise RuntimeError("Stale decode graph: backend, kernel or buffers changed")
            result = function(*args, **kwargs)
            if observe:
                methods.replayed.add(int(graph._replay_graph_key.size))
            return result

        return checked

    # Plan streams can stage input before execute(). Check before either entry mutates a request.
    for name in ("load_batch", "stage_verify_metadata_early", "execute"):
        function = getattr(graph, name, None)
        if callable(function):
            setattr(graph, name, guard(function, observe=name == "execute"))


class SchedulerMethods:
    def __init__(self, directory: Path, model: torch.nn.Module, runner=None) -> None:
        self.directory = directory
        self.methods = discover_methods([model], directory, directory / "artifacts")
        if runner is not None:
            from relax.hot_tune.kernels import discover_kernels

            backend = getattr(runner, "attn_backend", None)
            if backend is not None:
                excluded = {(id(p.owner), p.method) for p in self.methods.values() if hasattr(p, "owner")}
                backends = [type(backend)]
                if getattr(backend, "full_attn_backend", None) is not None:
                    backends.append(type(backend.full_attn_backend))
                self.methods.update(discover_kernels(backends, directory, directory / "artifacts", excluded))
        sites = describe_methods(self.methods)
        for key, site in sites.items():
            site["paths"] = ["prefill"] if site["method"] == "select_prefill_tokens" else ["prefill", "decode"]
            site["recapture"] = _graph_batches(runner) if "decode" in site["paths"] else []
            site["cache"] = "flush"
            site["buffers"] = ["kv", "attention_indices"]
        self.prefill_only = {k for k, v in sites.items() if "decode" not in v["paths"]}
        self.decode_version = 0
        self.decode_bindings = []
        self.requires_capture = True
        if _graph_batches(runner):
            _guard_graph(self, runner)
        with JobUpdateState(directory).locked():
            path = directory / "call-sites.json"
            existing = read_json(path)
            if existing is not None and existing != sites:
                raise ValueError("Rollout replicas have different method catalogs")
            publish_json(path, sites)
        self.active = None
        self.identifier = "native"
        self.epoch = 0
        self.captured = set()
        self.warmed = set()
        self.replayed = set()
        self.recapturing = False
        self.checked = set()
        self.failed = False

    def _check_first_call(self, implementation):
        def invoke(original, layer, args, kwargs):
            if self.recapturing and torch.cuda.is_current_stream_capturing():
                # No output comparisons or host synchronization inside a CUDA graph.
                if self.failed:
                    return original(*args, **kwargs)
                output = implementation(original, layer, args, kwargs)
                self.captured.add(id(layer))
                return output
            if id(layer) in self.checked:
                return original(*args, **kwargs) if self.failed else implementation(original, layer, args, kwargs)
            # The first invocation of each layer must follow the same sequence on every TP rank
            # even if a previous layer failed its local comparison.
            self.checked.add(id(layer))
            reference = original(*args, **kwargs)
            try:
                candidate = implementation(original, layer, args, kwargs)
                # A small intermediate can change drastically without moving the final token scores.
                outputs = [x for x in tree_flatten(reference)[0] if isinstance(x, torch.Tensor)]
                if not outputs:
                    raise ValueError("Cannot verify a method without tensor outputs")
                tolerance = max((2 * torch.finfo(x.dtype).eps for x in outputs if x.is_floating_point()), default=0)
                torch.testing.assert_close(candidate, reference, atol=0, rtol=tolerance)
            except Exception:
                self.failed = True
                return reference
            return candidate

        return invoke

    def recapture(self, runner, batches: list[int]) -> None:
        if not batches:
            return
        self.recapturing = True
        try:
            if hasattr(runner, "eager_runner"):
                # SGLang releases the last decode graph in init_decode_cuda_graph.
                # Reusing its retired allocator pool can fail CUDA capture_begin.
                from sglang.srt.model_executor.runner import set_global_graph_memory_pool

                set_global_graph_memory_pool(None)
            runner.init_decode_cuda_graph()
            torch.cuda.synchronize()
        finally:
            self.recapturing = False
            # Decode-only methods have no eager prefill invocation. Keep their warm-up evidence,
            # but still check the first live input for every method shared by both phases.
            self.warmed = self.checked.copy()
            self.checked.clear()
        graph = runner.decode_cuda_graph_runner
        if list(graph.capture_bs) != batches:
            raise RuntimeError("Decode graph coverage changed")
        _guard_graph(self, runner)

    def snapshot(self, runner=None) -> dict:
        batches = _graph_batches(runner)
        evidence = self.active.witness() if self.active else {}
        if self.active and "kind" in evidence:
            evidence["output_check_failed"] = bool(evidence.get("error"))
            if batches and self.requires_capture:
                evidence["graph_replayed"] = bool(self.replayed)
                evidence["executed"] &= bool(self.replayed) and bool(evidence["captured_modules"])
        elif self.active:
            verified = self.checked | (self.warmed & self.captured)
            evidence["executed"] &= not self.failed and len(verified) == evidence["modules"]
            evidence["output_check_failed"] = self.failed
            if batches and self.requires_capture:
                evidence.update(captured_modules=len(self.captured), graph_replayed=bool(self.replayed))
                evidence["executed"] &= bool(self.replayed) and len(self.captured) == evidence["modules"]
        return dict(
            evidence,
            digest=self.identifier,
            pid=os.getpid(),
            epoch=self.epoch,
            decode_graph_batches=batches,
            replayed_batches=sorted(self.replayed),
        )

    def switch(self, identifier: str) -> None:
        if identifier == self.identifier:
            return
        if identifier == "native":
            self.requires_capture = bool(self.decode_bindings)
            self.active.rollback()
            self.decode_bindings = []
            self.active = None
        else:
            if self.active is not None:
                raise ValueError("Restore the native method first")
            manifest = read_json(request_file(self.directory, identifier, "artifact"))
            patch = self.methods[manifest["call_site"]]
            # Health/metrics readers may request server_info between generation and verification.
            if manifest["call_site"].startswith("kernel."):
                prepared = patch.prepare({"artifact_id": identifier}, graph=True)
            else:
                prepared = patch.prepare_method({"artifact_id": identifier}, self._check_first_call, per_step=False)
            try:
                prepared.commit()
            except Exception:
                prepared.rollback()
                raise
            self.active = prepared
            self.requires_capture = manifest["call_site"] not in self.prefill_only
            if self.requires_capture:
                self.decode_bindings = [(obj, patch.method, vars(obj)[patch.method]) for obj in patch.modules]
        if self.requires_capture:
            self.decode_version += 1
        self.checked = set()
        self.warmed = set()
        self.captured = set()
        self.replayed = set()
        self.failed = False
        self.identifier = identifier
        self.epoch += 1


def _graph_batches(runner) -> list[int]:
    return list(getattr(getattr(runner, "decode_cuda_graph_runner", None), "capture_bs", ()) or ())


def _gather(group, value) -> list:
    with torch.inference_mode(False):
        values = [None] * dist.get_world_size(group)
        dist.all_gather_object(values, value, group=group)
        return values


def _group_snapshot(scheduler) -> dict:
    local = scheduler._relax_methods.snapshot(scheduler.tp_worker.model_runner)
    ranks = _gather(scheduler.tp_cpu_group, local)
    if any(any(row[key] != local[key] for key in ("epoch", "digest", "decode_graph_batches")) for row in ranks):
        raise RuntimeError("TP ranks disagree on the active method or graph")
    return dict(
        local,
        tp_ranks=ranks,
        tp_pids=[row["pid"] for row in ranks],
        executed=all(row.get("executed") for row in ranks),
        output_check_failed=any(row.get("output_check_failed") for row in ranks),
    )


def _switch_group(scheduler, identifier: str) -> bool:
    group = scheduler.tp_cpu_group
    methods = scheduler._relax_methods
    runner = scheduler.tp_worker.model_runner
    prior = _group_snapshot(scheduler)
    if any(target != identifier for target in _gather(group, identifier)):
        return False
    if identifier == prior["digest"]:
        return True
    batches = prior["decode_graph_batches"]
    # Retain the exact closures referenced by the live graph, including on a failed undo.
    previous = vars(methods).copy()
    torch.cuda.synchronize()
    switched = False
    try:
        methods.switch(identifier)
        switched = True
    except Exception:
        logger.exception("Scheduler method switch failed")
    # No rank may start graph capture while another rank is still validating the artifact.
    capture_started = all(_gather(group, switched))
    if capture_started:
        captured = False
        try:
            if methods.requires_capture:
                methods.recapture(runner, batches)
            captured = not methods.failed and methods.identifier == identifier and methods.epoch == prior["epoch"] + 1
        except Exception:
            logger.exception("Scheduler graph capture failed")
        if all(_gather(group, captured)):
            confirmed = _group_snapshot(scheduler)
            if confirmed["digest"] == identifier and confirmed["decode_graph_batches"] == batches:
                return True
    restored = False
    try:
        if switched:
            if methods.active is not None:
                methods.active.rollback()
            vars(methods).update(previous)
            if methods.active is not None:
                methods.active.commit()
        restored = True
    except Exception:
        logger.exception("Could not restore scheduler bindings")
    if not all(_gather(group, restored)):
        raise RuntimeError("TP group could not restore prior bindings")
    if capture_started and batches:
        # Recapture on every rank even if just one rank lost the original graph.
        methods.replayed = set()
        try:
            methods.recapture(runner, batches)
        except Exception:
            restored = False
            logger.exception("Could not restore scheduler graph")
        if not all(_gather(group, restored)):
            raise RuntimeError("TP group could not restore prior graphs")
    _group_snapshot(scheduler)
    return False


def install_method_updates(directory: Path) -> None:
    from sglang.srt.managers.io_struct import SetInternalStateReqOutput
    from sglang.srt.managers.scheduler import Scheduler

    token = read_update_token(directory)
    init = Scheduler.__init__
    read = Scheduler.get_internal_state
    update = Scheduler.set_internal_state

    @wraps(init)
    def initialize(self, *args, **kwargs):
        init(self, *args, **kwargs)
        runner = self.tp_worker.model_runner
        if _graph_batches(runner) and not callable(getattr(runner.decode_cuda_graph_runner, "execute", None)):
            raise ValueError("Method updates require a decode graph runner with observable execution")
        self._relax_methods = SchedulerMethods(directory, runner.model, runner)

    @wraps(read)
    def snapshot(self, *args, **kwargs):
        result = read(self, *args, **kwargs)
        result.internal_state[_FIELD] = _group_snapshot(self)
        return result

    @wraps(update)
    def apply(self, request):
        if _FIELD not in request.server_args:
            return update(self, request)
        rid = request.rid if isinstance(request.rid, str) else ""
        identifier, _, signature = rid.partition(":")
        if request.server_args != {_FIELD: 1} or not hmac.compare_digest(
            signature.encode(), _signature(token, identifier).encode()
        ):
            return SetInternalStateReqOutput(updated=False)
        if all(_gather(self.tp_cpu_group, self._relax_methods.identifier == identifier)):
            return SetInternalStateReqOutput(updated=_group_snapshot(self)["digest"] == identifier)
        if not all(_gather(self.tp_cpu_group, self.is_fully_idle())):
            return SetInternalStateReqOutput(updated=False)
        if not all(_gather(self.tp_cpu_group, self.flush_cache(empty_cache=False))):
            return SetInternalStateReqOutput(updated=False)
        return SetInternalStateReqOutput(updated=_switch_group(self, identifier))

    Scheduler.__init__ = initialize
    Scheduler.get_internal_state = snapshot
    Scheduler.set_internal_state = apply
