# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run one shadow comparison per local method before promoting a GRPO
operator."""

import copy
import json
import math
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import fields, replace
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_map

from relax.hot_tune.megatron.operators.bindings import RuntimeMethodPatch
from relax.hot_tune.megatron.session import MegatronUpdateSession, run_on_leader
from relax.hot_tune.megatron.targets import PackingTarget, outer_artifact_level
from relax.hot_tune.operators import describe_methods, discover_methods, hybrid_trials_enabled
from relax.hot_tune.protocol import PreparedUpdate, UpdatePlan
from relax.hot_tune.rollout import shares_rollout_gpus
from relax.hot_tune.state import publish_json, read_json, request_file


def _copy_tensor(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone().requires_grad_(value.requires_grad)
    if value is None or isinstance(value, (int, float, str, torch.dtype, torch.device)):
        return value
    if type(value).__module__ == "megatron.core.transformer.experimental_attention_variant.qsa" and (
        type(value).__name__ == "QSASelection"
    ):
        return replace(value, **{f.name: _copy_tensor(getattr(value, f.name)) for f in fields(value)})
    if any(
        base.__module__ == "megatron.core.transformer.transformer_config" and base.__name__ == "TransformerConfig"
        for base in type(value).__mro__
    ):
        # DSA reads backend and MLA dimensions from config. Distributed groups must never be deep-copied.
        return copy.copy(value)
    raise ValueError("Shadow validation requires tensor inputs and immutable scalar metadata")


class _Probe(torch.nn.Module):
    """Substitute private parameter and buffer copies without installing
    gradient hooks on the live weights."""

    def __init__(self, layer: torch.nn.Module, function: Callable) -> None:
        super().__init__()
        self.layer = layer
        self.function = function

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.function(*args, **kwargs)


def _measure(layer: torch.nn.Module, function: Callable, args: tuple, kwargs: dict, backward: bool) -> tuple:
    probe = _Probe(layer, function)
    args, kwargs = tree_map(_copy_tensor, (args, kwargs))
    state = {**dict(probe.named_parameters()), **dict(probe.named_buffers())}
    state = tree_map(_copy_tensor, state)
    tensors = [v for v in tree_flatten((args, kwargs, state))[0] if isinstance(v, torch.Tensor)]
    devices = sorted({v.device.index for v in tensors if v.is_cuda})
    with torch.random.fork_rng(devices=devices):
        for device in devices:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        output = torch.func.functional_call(probe, state, args, kwargs)
        outputs = [v for v in tree_flatten(output)[0] if isinstance(v, torch.Tensor)]
        if not outputs:
            raise ValueError("No tensor output")
        grads = ()
        if backward:
            inputs = [v for v in tensors if v.requires_grad]
            active = [v for v in outputs if v.requires_grad]
            if not active or not inputs:
                raise ValueError("No differentiable input or output")
            # A constant cotangent can hide permutations of token or feature gradients.
            grads = torch.autograd.grad(
                active, inputs, [torch.rand_like(v).add_(0.5) for v in active], allow_unused=True
            )
            if all(g is None for g in grads):
                raise ValueError("Missing gradients")
        for device in devices:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        return tree_map(_copy_tensor, output), grads, elapsed


@contextmanager
def _deterministic_scatter(call_site: str):
    # The unfused DSA VJP accumulates repeated key indices. BF16 atomics can make even identical
    # candidates disagree. Restrict deterministic reductions to the two isolated probe calls.
    if call_site != "megatron.dsa.sparse_attention":
        yield
        return
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


class CheckedMethod:
    def __init__(self, patch: RuntimeMethodPatch, role: str, is_policy: Callable[[], bool]) -> None:
        self.patch = patch
        self.backward = role == "actor"
        self.is_policy = is_policy

    def plan(self, candidate: dict) -> UpdatePlan:
        if not isinstance(candidate, dict) or set(candidate) - {"artifact_id", "max_time_ratio"}:
            raise ValueError("Expected artifact_id and optional max_time_ratio")
        ratio = candidate.get("max_time_ratio", 1)
        if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("Expected a positive finite time ratio")
        if not isinstance(candidate.get("artifact_id"), str):
            raise ValueError("Expected a registered artifact ID")
        plan = self.patch.plan({"artifact_id": candidate["artifact_id"]})
        return replace(plan, requires_trial=False)

    def prepare(self, candidate: dict) -> PreparedUpdate:
        samples = {}
        promoted = False
        failure = None

        def wrap(implementation: Callable) -> Callable:
            def invoke(original, layer, args, kwargs):
                nonlocal failure
                if not self.is_policy():
                    return original(*args, **kwargs)
                if promoted:
                    return implementation(original, layer, args, kwargs)

                def trial(*a, **kw):
                    return implementation(original, layer, a, kw)

                if failure is None and id(layer) not in samples and (not self.backward or torch.is_grad_enabled()):
                    try:
                        with _deterministic_scatter(self.patch.call_site):
                            expected, gradients, baseline = _measure(layer, original, args, kwargs, self.backward)
                            actual, observed, elapsed = _measure(layer, trial, args, kwargs, self.backward)
                        torch.testing.assert_close(actual, expected)
                        torch.testing.assert_close(observed, gradients)
                        samples[id(layer)] = (baseline, elapsed)
                    except Exception as error:
                        failure = f"{type(error).__name__}: {error}"[:512]
                # Only the original result enters the live step until every rank has validated.
                return original(*args, **kwargs)

            return invoke

        prepared = self.patch.prepare_method({"artifact_id": candidate["artifact_id"]}, wrap)

        def witness() -> dict:
            nonlocal promoted
            result = prepared.witness()
            baseline = sum(row[0] for row in samples.values())
            elapsed = sum(row[1] for row in samples.values())
            within_budget = "max_time_ratio" not in candidate or elapsed <= baseline * candidate["max_time_ratio"]
            promoted = result["executed"] and len(samples) == len(self.patch.modules) and within_budget and not failure
            return dict(
                result,
                executed=promoted,
                checked=len(samples),
                backward=self.backward,
                error=failure,
                native_seconds=baseline,
                candidate_seconds=elapsed,
                within_budget=within_budget,
            )

        return replace(prepared, witness=witness, rollback_on_unverified=True)


class ActorPacking(PackingTarget):
    """Hybrid and colocated actors rebuild packed iterators before training.
    The async streaming iterator consumes only a token budget."""

    def __init__(self, actor: Any, *, paired: bool) -> None:
        super().__init__(actor.args, actor.model)
        if self.runtime and self.supported and self.args.log_probs_max_tokens_per_gpu:
            self.max_budget = min(self.max_budget, self.args.log_probs_max_tokens_per_gpu)
        if (
            self.runtime
            and self.supported
            and paired
            and actor.role == "actor"
            and getattr(self.args, "ref_actor_config", None)
        ):
            from relax.utils.data.packing import token_budget_limits
            from relax.utils.utils import process_args

            forward = copy.copy(self.args)
            process_args(forward, "actor_fwd")
            minimum, alignment = token_budget_limits(forward)
            self.minimum = max(self.minimum, minimum)
            self.alignment = math.lcm(self.alignment, alignment)
            self.max_budget = min(self.max_budget, forward.max_tokens_per_gpu)
        if not (self.args.hybrid or shares_rollout_gpus(self.args)):
            del self.options["packing_strategy"]

    def prepare(self, candidate: dict) -> PreparedUpdate:
        update = super().prepare(candidate)
        fields = {"max_tokens_per_gpu": "max_tokens_per_gpu", "packing_strategy": "sft_packing_strategy"}
        previous = {fields[key]: getattr(self.args, fields[key]) for key in candidate}
        if "max_tokens_per_gpu" in candidate:
            previous["log_probs_max_tokens_per_gpu"] = self.args.log_probs_max_tokens_per_gpu

        def commit() -> None:
            update.commit()
            for key, value in candidate.items():
                setattr(self.args, fields[key], value)
            if "max_tokens_per_gpu" in candidate:
                self.args.log_probs_max_tokens_per_gpu = candidate["max_tokens_per_gpu"]

        def rollback() -> None:
            update.rollback()
            for key, value in previous.items():
                setattr(self.args, key, value)

        return replace(update, commit=commit, rollback=rollback, rollback_on_unverified=True)


class TrainingFusions:
    """Apply the native switches strictly inside training, leaving Hybrid
    reference calls untouched."""

    def __init__(self, model: list) -> None:
        from .megatron.operators.fusions import MegatronFusions

        self.target = MegatronFusions(model)
        self.active = None

    def plan(self, candidate: dict) -> UpdatePlan:
        return self.target.plan(candidate)

    def prepare(self, candidate: dict) -> PreparedUpdate:
        prepared = self.target.prepare(candidate)

        def commit() -> None:
            self.active = prepared

        def rollback() -> None:
            self.active = None

        return replace(prepared, commit=commit, rollback=rollback)

    def run(self, train: Callable, **options: Any) -> None:
        active = self.active
        try:
            if active:
                active.commit()
            train(**options)
        finally:
            if active:
                active.rollback()


class ActorUpdateSession(MegatronUpdateSession):
    """Join the two independent Gloo groups only at an Actor → ActorFwd weight
    transfer."""

    def __init__(self, *args, role: str, paired: bool, **kwargs) -> None:
        self.packing = None
        self.role = role
        self.paired = paired
        self.final_step = False
        self.transfer_id: str | None = None
        super().__init__(*args, publisher=role == "actor", **kwargs)

    def _plan(self, target: str, candidate: Any) -> UpdatePlan:
        if self.history and not (self.packing and self.packing.runtime):
            raise ValueError("Roll back the active Actor update before trying another one")
        return super()._plan(target, candidate)

    def begin_transfer(self, *, maintenance: bool, rollout_only: bool = False) -> None:
        # Publish before sending weights. The receiver can only observe this transfer after DCS returns.
        if self.paired and self.role == "actor":
            if rollout_only:
                if self.final_step and not maintenance:
                    # No peer vote is possible and there will be no later transfer.
                    receipt = self.verifying[0] if self.verifying else None
                    self.close_collectively(receipt, error="Final weight transfer skipped ActorFwd verification")
                return
            run_on_leader(self.group, lambda: self._publish_transfer(maintenance))

    def _publish_transfer(self, maintenance: bool) -> None:
        state = self.job_state.read()
        pending = None if maintenance else read_json(self.directory / "pending.json")
        if pending and (
            pending["id"] == self.seen
            or state.get("maintenance")
            or read_json(request_file(self.directory, pending["id"], "receipt"))
        ):
            pending = None
        self.outgoing = dict(
            nonce=uuid.uuid4().hex,
            request=pending,
            verifying=self.verifying is not None,
            final=self.final_step,
            revision=state["active_revision"],
            maintenance=maintenance or state.get("maintenance"),
        )
        publish_json(self.directory / "transfer.json", self.outgoing)

    def _take_transfer(self) -> dict:
        if self.publisher:
            return self.outgoing
        # A shared mount can cache the previous transfer.json across the DCS barrier.
        # Claim this delivery under a fresh name before reading it, even after a restart.
        delivery = self.directory / f"{uuid.uuid4().hex}.transfer.json"
        (self.directory / "transfer.json").replace(delivery)
        try:
            return read_json(delivery)
        finally:
            delivery.unlink()

    def finish_transfer(self, step: int) -> None:
        if not self.paired:
            return
        command = run_on_leader(self.group, self._take_transfer)
        if command["maintenance"]:
            return
        if self.revision != command["revision"]:
            if self.history:
                raise RuntimeError("Actor revision changed with active bindings")
            self.revision = command["revision"]
            self.plans.clear()
        if not command["request"] and not command["verifying"] and not command["final"]:
            return
        self.transfer_id = command["nonce"]
        self.vote = 0
        try:
            if command["verifying"]:
                self.after_step(step=step)
            if command["final"]:
                self.close_collectively()
            else:
                self.dispatch(command["request"], step + 1)
        finally:
            self.transfer_id = None

    def _exchange_reports(self, reports: list[dict]) -> list[dict]:
        # Two clients appending to a shared FileStore can overwrite each other's votes.
        # Each role publishes one immutable file per vote. Only its peer removes it.
        self.vote += 1
        peer = "actor_fwd" if self.publisher else "actor"
        outgoing = request_file(self.directory, self.transfer_id, f"{self.role}.{self.vote}")
        incoming = request_file(self.directory, self.transfer_id, f"{peer}.{self.vote}")
        for report in reports:
            report["role"] = self.role
        local = json.loads(json.dumps(reports, allow_nan=False))
        publish_json(outgoing, {"reports": local})
        deadline = time.monotonic() + 120
        while (message := read_json(incoming)) is None:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Missing {peer} vote for transfer {self.transfer_id}, round {self.vote}")
            time.sleep(0.02)
        incoming.unlink()
        remote = message["reports"]
        return local + remote if self.publisher else remote + local

    def collect_reports(self, function: Callable) -> tuple[Any, list[dict]]:
        result, reports = super().collect_reports(function)
        if self.transfer_id is None:
            return result, reports
        return result, run_on_leader(self.group, lambda: self._exchange_reports(reports))


def create_session(actor: Any, group: Any) -> ActorUpdateSession:
    args, role = actor.args, actor.role
    colocated = shares_rollout_gpus(args)
    if (
        args.advantage_estimator != "grpo"
        or not (args.hybrid or args.fully_async or (colocated and role == "actor"))
        or (args.offload_train and not colocated)
        or getattr(args, "dynamic_context_parallel", False)
        or outer_artifact_level(actor.model)
    ):
        raise ValueError("Operator updates require eager Megatron GRPO with resident or colocated training")
    directory = args._hot_tune.actor_directory
    runtime = args._hot_tune.mode == "runtime"
    methods = {} if runtime else discover_methods(actor.model, directory, directory / "artifacts")

    def is_policy() -> bool:
        return role == "actor_fwd" or not (args.hybrid or colocated) or actor._active_model_tag == "actor"

    from .kernels import KernelPatch

    targets = {}
    for key, patch in methods.items():
        if isinstance(patch, KernelPatch):
            patch.is_policy = is_policy
            targets[key] = patch
        else:
            targets[key] = CheckedMethod(patch, role, is_policy)
    state = run_on_leader(group, lambda: read_json(directory / "state.json"))
    joining = state is not None and state.get("maintenance") == role
    session = ActorUpdateSession(
        directory,
        group,
        targets,
        cadence=1,
        role=role,
        paired=args.fully_async and not args.hybrid and not args.true_on_policy_mode,
        join_revision=state["active_revision"] + 1 if joining else None,
    )
    if joining:
        session.seen = run_on_leader(group, lambda: (read_json(directory / "pending.json") or {}).get("id"))
    if role == "actor" and args._hot_tune.diagnostics:
        from .megatron.input_capture import TrainingInputCapture
        from .megatron.profile import TrainingProfile

        capabilities = ["straggler"]
        if not args.use_pytorch_profiler:
            capabilities.append("torch")
        session.profile = TrainingProfile(session, args.num_rollout, capabilities, list(args._hot_tune.nsys_ranks))
        session.capture = TrainingInputCapture(directory, group, args.num_rollout)
    sites = describe_methods(methods)
    optimizer = getattr(actor, "optimizer", None)
    if getattr(optimizer, "_relax_nonfinite_guard_installed", False) and hybrid_trials_enabled(args, role):
        from megatron.core.optimizer.optimizer import ChainedOptimizer

        from .megatron.operators.fusions import OPTIONS
        from .megatron.operators.fusions import TARGET as FUSIONS
        from .megatron.operators.optimizer import RuntimeOptimizerPatch

        if type(optimizer) is ChainedOptimizer:
            session.measure_trials = True
            session.fusions = TrainingFusions(actor.model)
            targets[FUSIONS] = session.fusions
            sites[FUSIONS] = {"level": 1, "options": OPTIONS}
            optimizer = RuntimeOptimizerPatch(args, directory / "artifacts", directory)
            optimizer.call_site = "megatron.optimizer"
            targets[optimizer.call_site] = optimizer
            sites[optimizer.call_site] = {"level": 1, "abi": optimizer.abi, "entry_point": "step"}
    if getattr(args, "use_dynamic_batch_size", False):
        packing = ActorPacking(actor, paired=session.paired)
        if packing.supported:
            session.packing = packing
            targets["megatron.packing"] = packing
            sites["megatron.packing"] = packing.describe()
    if not runtime and any(
        type(layer).__name__ == "GatedDeltaNet" for chunk in actor.model for layer in chunk.modules()
    ):
        from .megatron.operators.recompute import GDN, TARGET, MegatronRecompute

        targets[TARGET] = MegatronRecompute(actor.model, forward_only=role == "actor_fwd")
        sites[TARGET] = {"level": 1, "options": [GDN]}
    if args.pipeline_model_parallel_size > 1:
        from megatron.core import mpu

        sites = session.pipeline_sites(sites, mpu.get_pipeline_model_parallel_rank())
    if role == "actor":
        run_on_leader(group, lambda: publish_json(directory / "call-sites.json", sites))
    return session
