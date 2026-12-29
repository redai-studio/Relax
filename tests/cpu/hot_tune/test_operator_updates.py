# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import hashlib
import os
import sys
import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from fastapi import HTTPException

from relax.hot_tune.control import UpdateControl
from relax.hot_tune.grpo import create_session
from relax.hot_tune.lifecycle import RoleLifecycle
from relax.hot_tune.megatron.control import MegatronControl
from relax.hot_tune.megatron.nsys import launch_options
from relax.hot_tune.mode import configure_hot_tune
from relax.hot_tune.operators import operator_boundary


class Policy:
    def __init__(
        self, role, layer, root, *, group=None, colocate=False, diagnostics=False, mode="benchmark", **options
    ):
        self.role = role
        self.model = [layer]
        self._active_model_tag = "actor"
        self.args = SimpleNamespace(
            advantage_estimator="grpo",
            colocate=colocate,
            hybrid=group is None and not colocate,
            fully_async=group is not None,
            true_on_policy_mode=False,
            offload_train=colocate,
            pipeline_model_parallel_size=1,
            **options,
        )
        self.args.hot_tune = {"mode": mode, "directory": str(root.parents[1]), "operator_roles": ["actor"]}
        if diagnostics:
            self.args.hot_tune.update(diagnostics=True, nsys_ranks=[0])
            self.args.num_rollout = 3
            self.args.use_pytorch_profiler = False
        configure_hot_tune(self.args)
        self._grpo_update_session = create_session(self, group if group is not None else dist.group.WORLD)

    @operator_boundary
    def step(self, rollout_id, x):
        return self.model[0](x)


def register(control, source):
    site, metadata = next(iter(control.call_sites().items()))
    digest = hashlib.sha256(source.encode()).hexdigest()
    (control.inbox / f"{digest}.py").write_text(source)
    artifact = control.register_artifact({"call_site": site, "abi": metadata["abi"], "sha256": digest})
    return {"target": site, "candidate": {"artifact_id": artifact["id"]}, "expected_revision": 0}


@pytest.fixture
def job(tmp_path):
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        yield tmp_path
    finally:
        dist.destroy_process_group()


def test_kernel_checks_nonuniform_gradients_after_inference(tmp_path):
    from relax.hot_tune.kernels import KernelPatch
    from relax.hot_tune.megatron.targets import RegionVariant, TrainingRegion

    @torch.library.custom_op("relax_test::native_clone", mutates_args=())
    def native(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    @torch.library.custom_op("relax_test::wrong_clone", mutates_args=())
    def wrong(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    native.register_autograd(lambda ctx, grad: grad)
    wrong.register_autograd(lambda ctx, grad: grad.flip(0))
    x = torch.ones(3, requires_grad=True)
    region = TrainingRegion(native, {"flip": RegionVariant("flip", 1, lambda: wrong)}, lambda: [(x,)])
    with pytest.raises(AssertionError):
        region.prepare("flip")

    owner = SimpleNamespace(op=native)
    site = KernelPatch(tmp_path, tmp_path, "kernel.custom_op.clone", "custom_op", owner, "op")
    site.is_policy = lambda: True
    with patch.object(site, "load_artifact", return_value=("digest", SimpleNamespace(kernel=wrong))):
        binding = site.prepare({})
    binding.commit()
    with torch.no_grad():
        torch.testing.assert_close(owner.op(x), x)
    assert binding.witness()["executed"]
    grad = torch.tensor([1.0, 2.0, 4.0])
    torch.testing.assert_close(torch.autograd.grad(owner.op(x), x, grad)[0], grad)
    assert binding.witness()["error"]


def test_operator_updates_grpo_profiles_only_actor_at_training_boundary(job, monkeypatch):
    root = job / "operators" / "actor"
    (root / "artifacts").mkdir(parents=True)
    policy = Policy("actor", torch.nn.Linear(1, 1, bias=False), root, group=dist.group.WORLD, diagnostics=True)
    forward = Policy("actor_fwd", torch.nn.Identity(), root, group=dist.group.WORLD, diagnostics=True)
    control = MegatronControl(root, mode="benchmark", inbox=root / "artifacts")
    ranges = []
    monkeypatch.setattr(torch.cuda.nvtx, "range_start", lambda name: ranges.append("open") or 1)
    monkeypatch.setattr(torch.cuda.nvtx, "range_end", lambda handle: ranges.append("close"))
    request = control.schedule_profile({"profiler": "nsys", "num_steps": 1})
    forward.step(0, torch.ones(1, 1))
    assert not ranges and control.profile_status(request["id"])["phase"] == "queued"
    policy.step(0, torch.ones(1, 1))
    result = control.profile_status(request["id"])
    assert ranges == ["open", "close"] and result["phase"] == "completed"
    report = result["steps"][0]["ranks"][0]["value"]["report"]
    output = launch_options(policy.args, 1, {})[0]["runtime_env"]["_nsight"]["o"]
    assert report == output.replace("%p", str(os.getpid())) + ".1.nsys-rep"

    lifecycle = RoleLifecycle()
    lifecycle.training = root
    lifecycle.begin("actor", "stop", None, 0)
    lifecycle.finish("actor", "stopped")
    with pytest.raises(HTTPException) as error:
        control.schedule_profile({"profiler": "nsys", "num_steps": 1})
    assert error.value.status_code == 409
    lifecycle.begin("actor", "start", None, 1)
    restarted = Policy("actor", policy.model[0], root, group=dist.group.WORLD, diagnostics=True)
    lifecycle.finish("actor", "running")
    restarted.step(1, torch.ones(1, 1))
    assert control.profile_status(request["id"]) == result
    assert ranges == ["open", "close"]


def test_operator_updates_exclude_profiles_during_actor_maintenance(job):
    root = job / "operators" / "actor"
    (root / "artifacts").mkdir(parents=True)
    Policy("actor", torch.nn.Identity(), root, diagnostics=True)
    control = MegatronControl(root, mode="benchmark")
    lifecycle = RoleLifecycle()
    lifecycle.training = root
    body = {"profiler": "nsys", "num_steps": 1}
    lifecycle.reserve("actor", "stop", plan=True)
    control.schedule_profile(body)
    with pytest.raises(RuntimeError, match="profile"):
        lifecycle.reserve("actor", "stop")


@pytest.fixture
def hybrid_policy(job):
    from megatron.core.optimizer.optimizer import ChainedOptimizer

    root = job / "operators" / "actor"
    (root / "artifacts").mkdir(parents=True)
    policy = Policy("actor", torch.nn.Identity(), root)
    vars(policy.args).update(
        bf16=True,
        context_parallel_size=1,
        use_routing_replay=False,
        reset_optimizer_states=False,
        overlap_param_gather=False,
        enable_mtp_training=False,
        custom_megatron_before_train_step_hook_path=None,
    )
    policy.optimizer = ChainedOptimizer([])
    return policy


@pytest.mark.parametrize("fp8", [None, "hybrid"])
def test_operator_updates_select_guard_before_ddp(hybrid_policy, monkeypatch, fp8):
    from relax.backends.megatron import model

    args = hybrid_policy.args
    vars(args).update(moe_use_upcycling=False, load="checkpoint", check_for_nan_in_loss_and_grad=True, fp8=fp8)
    monkeypatch.delenv("RELAX_SKIP_NONFINITE_GRAD", raising=False)

    def stop_before_build(args, role):
        raise RuntimeError("reached model construction")

    monkeypatch.setattr(model, "get_model_provider_func", stop_before_build)
    with pytest.raises(RuntimeError, match="reached model construction"):
        model.setup_model_and_optimizer(args)
    assert args.check_for_nan_in_loss_and_grad is (fp8 is not None)


@pytest.mark.asyncio
async def test_operator_updates_admit_guarded_trials_after_actor_replacement(job, hybrid_policy):
    from relax.hot_tune.api import HotTuneControl
    from relax.hot_tune.control import load_or_create_token
    from relax.utils.training.nonfinite_grad import install_nonfinite_guard

    policy = hybrid_policy
    settings = policy.args._hot_tune
    root = settings.actor_directory
    api = HotTuneControl.func_or_class.__mro__[1](settings, [], None)
    auth = f"Bearer {load_or_create_token(job, settings.mode)}"
    lifecycle = RoleLifecycle()
    lifecycle.training = root
    lifecycle.begin("actor", "stop", None, 0)
    lifecycle.finish("actor", "stopped")
    lifecycle.begin("actor", "start", None, 1)
    create_session(policy, dist.group.WORLD)
    sites = (await api.snapshot("actor", auth))["targets"]
    assert not {"megatron.fusions", "megatron.optimizer"}.intersection(sites)
    policy.model[0].ddp_config = SimpleNamespace(check_for_nan_in_grad=False)
    install_nonfinite_guard(policy.optimizer, policy.model, process_group=dist.group.WORLD)
    session = create_session(policy, dist.group.WORLD)
    lifecycle.finish("actor", "running")
    sites = (await api.snapshot("actor", auth))["targets"]
    source = b"def step(original, optimizer, args, kwargs): return original(optimizer, *args, **kwargs)"
    digest = hashlib.sha256(source).hexdigest()
    (root / "artifacts" / f"{digest}.py").write_bytes(source)
    target = "megatron.optimizer"
    artifact = api.register_operator("actor", dict(call_site=target, abi=sites[target]["abi"], sha256=digest), auth)
    body = dict(target=target, candidate={"artifact_id": artifact["id"]}, expected_revision=2)
    plan = await api.plan("actor", body, auth, None)
    session.before_step(1)
    assert (await api.status("actor", plan["id"], auth))["phase"] == "planned"
    trial = dict(steps=2, loss_bounds=[0, 1], grad_norm_bounds=[0, 1], measure_only=True, artifact_sha256=digest)
    update = await api.apply("actor", dict(plan_id=plan["id"], expected_revision=2, trial=trial), auth, None)
    assert (await api.status("actor", update["id"], auth))["phase"] == "queued"


@pytest.mark.asyncio
async def test_runtime_sft_packing_repeats_across_job_and_legacy_endpoints(job):
    from fastapi.testclient import TestClient

    from relax.hot_tune.api import HotTuneControl
    from relax.hot_tune.control import load_or_create_token
    from relax.hot_tune.sft.service import create_app
    from relax.hot_tune.sft.session import build_sft_session

    args = SimpleNamespace(
        hot_tune={"mode": "runtime"},
        sft_updates={"directory": str(job)},
        loss_type="sft",
        offload_train=False,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=16,
        tensor_model_parallel_size=2,
        data_pad_size_multiplier=2,
        rollout_max_context_len=8,
        sft_wholepack=False,
        sft_packing_strategy="balanced",
    )
    configure_hot_tune(args)
    session = build_sft_session(args, [], dist.group.WORLD)
    api = HotTuneControl.func_or_class.__mro__[1](args._hot_tune, [], None)
    auth = f"Bearer {load_or_create_token(job, 'runtime')}"
    assert set((await api.snapshot("actor", auth))["targets"]) == {"sft.packing"}
    with TestClient(create_app(job), headers={"Authorization": auth}) as bridge:
        for value in (17, False):
            body = dict(target="sft.packing", candidate={"max_tokens_per_gpu": value}, expected_revision=0)
            assert bridge.post("/sft/updates/plan", json=body).status_code == 409
        with pytest.raises(HTTPException) as error:
            await api.plan("actor", dict(body, target="megatron.fusions"), auth, None)
        assert error.value.status_code == 409
        for budget in (4, 9):
            body = dict(target="sft.packing", candidate={"max_tokens_per_gpu": budget}, expected_revision=0)
            with pytest.raises(HTTPException) as error:
                await api.plan("actor", body, auth, None)
            assert error.value.status_code == 409
            assert bridge.post("/sft/updates/plan", json=body).status_code == 409
            with pytest.raises(ValueError):
                session.packing.plan(body["candidate"])
        for revision, budget in enumerate((8, 12)):
            candidate = {"max_tokens_per_gpu": budget, "packing_strategy": "binpack"}
            body = dict(target="sft.packing", candidate=candidate, expected_revision=revision)
            plan = await api.plan("actor", body, auth, None)
            session.before_step(2 * revision)
            apply = bridge.post("/sft/updates", json=dict(plan_id=plan["id"], expected_revision=revision))
            assert apply.status_code == 202
            session.before_step(2 * revision + 1)
            assert session.packing.iterator_options() == candidate
            session.after_step(step=2 * revision + 1)
            update = apply.json()["id"]
            assert (await api.status("actor", update, auth))["phase"] == "verified"
        undo = await api.rollback("actor", update, {"expected_revision": 2}, auth, None)
        session.before_step(4)
        assert session.packing.iterator_options()["max_tokens_per_gpu"] == 8
        assert bridge.get("/sft/updates/" + undo["id"]).json()["phase"] == "rolled_back"


@pytest.mark.parametrize("mode", ["runtime", "benchmark"])
def test_colocate_packing_changes_next_iterator_and_restores_distinct_budgets(job, monkeypatch, mode):
    from relax.backends.megatron import data

    monkeypatch.setattr(data.mpu, "get_data_parallel_world_size", lambda **kwargs: 1)
    monkeypatch.setattr(data.mpu, "get_data_parallel_group", lambda: dist.group.WORLD)
    monkeypatch.setattr(data.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(data.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    root = job / "operators" / "actor"
    (root / "artifacts").mkdir(parents=True)
    policy = Policy(
        "actor",
        torch.nn.Identity(),
        root,
        colocate=True,
        mode=mode,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=8,
        log_probs_max_tokens_per_gpu=16,
        sft_packing_strategy="balanced",
        sft_wholepack=False,
        context_parallel_size=1,
        allgather_cp=False,
        global_batch_size=4,
        balance_data=False,
        partial_rollout=False,
        qkv_format="thd",
    )

    @operator_boundary
    def pack(actor, rollout_id):
        batches = []
        for budget in (actor.args.max_tokens_per_gpu, actor.args.log_probs_max_tokens_per_gpu):
            iters, counts = data.get_data_iterator(actor.args, actor.model, {"total_lengths": [4] * 4}, budget)
            assert sorted(i for batch in iters[0].micro_batch_indices for i in batch) == list(range(4))
            batches.extend(counts)
        return batches

    control = MegatronControl(root, mode=mode)
    proposal = control.plan(
        dict(
            target="megatron.packing",
            candidate={"max_tokens_per_gpu": 4, "packing_strategy": "binpack"},
            expected_revision=0,
        ),
        None,
    )
    assert pack(policy, 0) == [2, 1]
    assert control.status(proposal["id"])["phase"] == "planned"
    update = control.apply(dict(plan_id=proposal["id"], expected_revision=0), None)
    assert pack(policy, 1) == [4, 4]
    assert policy.args.sft_packing_strategy == "binpack"
    assert control.status(update["id"])["phase"] == "verified"
    control.rollback(update["id"], dict(expected_revision=1), None)
    assert pack(policy, 2) == [2, 1]
    assert policy.args.sft_packing_strategy == "balanced"


@pytest.mark.parametrize("colocate", [False, True], ids=["hybrid", "colocate"])
def test_operator_updates_promote_and_restore_with_live_parameters(job, colocate):
    role = "actor"
    root = job / "operators" / role
    (root / "artifacts").mkdir(parents=True)
    control = UpdateControl(root, mode="benchmark", inbox=root / "artifacts")
    layer = torch.nn.Linear(1, 1, bias=False)
    weight = layer.weight
    with torch.no_grad():
        weight.fill_(3)
    policy = Policy(role, layer, root, colocate=colocate)
    plan = control.plan(
        register(
            control,
            """
def invoke(original, layer, args, kwargs):
    layer.hits += 1
    return args[0] * layer.weight
""",
        ),
        None,
    )
    layer.hits = 0
    x = torch.tensor([[2.0]], requires_grad=True)
    policy.step(0, x)
    assert control.status(plan["id"])["phase"] == "planned"
    applied = control.apply({"plan_id": plan["id"], "expected_revision": 0}, None)["id"]
    lifecycle = RoleLifecycle()
    lifecycle.training = root
    with pytest.raises(RuntimeError, match="pending"):
        lifecycle.reserve(role, "stop")
    result = policy.step(1, x)
    assert control.status(applied)["phase"] == "verified"
    assert layer.weight is weight and weight.grad is None
    result.sum().backward()
    torch.testing.assert_close(weight.grad, torch.tensor([[2.0]]))
    policy._active_model_tag = "ref"
    policy.step(2, x)
    policy._active_model_tag = "actor"
    assert layer.hits == 1
    with pytest.raises(RuntimeError, match="Roll back"):
        lifecycle.reserve(role, "stop")
    with torch.no_grad():
        if colocate:
            # Manual offload can replace the backing allocation between training steps.
            weight.set_(torch.full_like(weight, 4))
        else:
            weight.fill_(4)
    torch.testing.assert_close(policy.step(3, x), torch.tensor([[8.0]]))
    assert layer.hits == 2
    undo = control.rollback(applied, {"expected_revision": 1}, None)["id"]
    policy.step(4, x)
    assert control.status(undo)["phase"] == "rolled_back"
    assert layer.hits == 2
    lifecycle.begin(role, "stop", None, 2)
    lifecycle.finish(role, "stopped")
    lifecycle.begin(role, "start", None, 3)
    restarted = Policy(role, layer, root, colocate=colocate)
    lifecycle.finish(role, "running")
    assert lifecycle.revision(role) == restarted._grpo_update_session.revision == 4


def test_runtime_packing_obeys_paired_forward_budget_and_alignment(job):
    root = job / "operators" / "actor"
    (root / "artifacts").mkdir(parents=True)
    Policy(
        "actor",
        torch.nn.Identity(),
        root,
        group=dist.group.WORLD,
        mode="runtime",
        use_dynamic_batch_size=True,
        sft_wholepack=False,
        sft_packing_strategy="balanced",
        max_tokens_per_gpu=8192,
        log_probs_max_tokens_per_gpu=8192,
        ref_load=None,
        tensor_model_parallel_size=1,
        context_parallel_size=2,
        data_pad_size_multiplier=128,
        rollout_max_context_len=4096,
        ref_actor_config={"log_probs_max_tokens_per_gpu": 4096, "tensor_model_parallel_size": 2},
    )
    control = MegatronControl(root, mode="runtime")

    def submit(budget):
        return control.plan(
            dict(target="megatron.packing", candidate={"max_tokens_per_gpu": budget}, expected_revision=0), None
        )

    for budget in (1024, 2176, 8192):
        with pytest.raises(HTTPException) as error:
            submit(budget)
        assert error.value.status_code == 409
    assert control.status(submit(4096)["id"])["phase"] == "queued"


def test_runtime_hybrid_refuses_plan_submitted_during_final_step(job):
    root = job / "operators" / "actor"
    actor = Policy(
        "actor",
        torch.nn.Identity(),
        root,
        mode="runtime",
        num_rollout=1,
        use_dynamic_batch_size=True,
        sft_wholepack=False,
        sft_packing_strategy="balanced",
        max_tokens_per_gpu=8192,
        log_probs_max_tokens_per_gpu=8192,
    )
    control = MegatronControl(root, mode="runtime")
    request = dict(target="megatron.packing", candidate={"max_tokens_per_gpu": 4096}, expected_revision=0)

    @operator_boundary
    def train(actor, rollout_id):
        return control.plan(request, None)["id"]

    pending = train(actor, 0)
    assert control.status(pending)["phase"] == "refused"
    with pytest.raises(HTTPException) as error:
        control.plan(request, None)
    assert error.value.status_code == 409


def test_final_rollout_only_transfer_closes_unconfirmed_actor_update(job):
    root = job / "operators" / "actor"
    (root / "artifacts").mkdir(parents=True)
    actor = Policy("actor", torch.nn.Identity(), root, group=dist.group.WORLD, num_rollout=1)
    session = actor._grpo_update_session
    control = UpdateControl(root, mode="benchmark", inbox=root / "artifacts")
    request = register(control, "def invoke(original, layer, args, kwargs):\n    return original(*args, **kwargs)")
    plan = control.plan(request, None)
    session.before_step(0)
    applied = control.apply(dict(plan_id=plan["id"], expected_revision=0), None)
    session.before_step(0)
    assert control.status(applied["id"])["phase"] == "awaiting_execution"
    actor.step(0, torch.ones(1, requires_grad=True))
    pending = control.rollback(applied["id"], {"expected_revision": 1}, None)
    session.begin_transfer(maintenance=True, rollout_only=True)
    assert not session.closed
    session.begin_transfer(maintenance=False, rollout_only=True)
    assert control.job_state.read()["closed"]
    assert control.status(applied["id"])["phase"] == "in_doubt"
    assert control.status(pending["id"])["phase"] == "refused"


def _paired_policy(rank, root):
    from relax.hot_tune import grpo

    dist.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        groups = [dist.new_group([i]) for i in range(2)]
        role = ("actor", "actor_fwd")[rank]
        layer = torch.nn.Identity()
        layer.calls = 0
        layer.offset = rank
        policy = Policy(role, layer, root, group=groups[rank])
        session = policy._grpo_update_session
        control = UpdateControl(root, mode="benchmark", inbox=root / "artifacts")

        def transfer(step, *, maintenance=False):
            session.begin_transfer(maintenance=maintenance)
            dist.barrier(group=dist.group.WORLD)
            session.finish_transfer(step)

        for attempt in range(2):
            if rank == 0:
                source = "def invoke(original, layer, args, kwargs):\n    layer.calls += 1\n    return args[0]"
                request = register(control, source if attempt else source + " + layer.offset")
                plan = control.plan(dict(request, expected_revision=session.revision), None)
            transfer(0)
            if rank == 0:
                applied = control.apply({"plan_id": plan["id"], "expected_revision": session.revision}, None)
            transfer(0, maintenance=True)
            if rank == 0:
                assert control.status(applied["id"])["phase"] == "queued"
            # Distinct weight syncs can share a step. The second must see apply, not the previous plan.
            transfer(0)
            transfer(0, maintenance=True)
            x = torch.tensor([1.0], requires_grad=rank == 0)
            with torch.set_grad_enabled(rank == 0):
                assert policy.step(2, x) is x
            transfer(2)
            if rank == 0:
                status = control.status(applied["id"])
                assert status["phase"] == ("verified" if attempt else "rolled_back")
                assert [r["role"] for r in status["execution_ranks"]] == ["actor", "actor_fwd"]
            calls = layer.calls
            policy.step(3, x)
            assert layer.calls == calls + attempt
        if rank == 0:
            control.rollback(applied["id"], {"expected_revision": session.revision}, None)
        transfer(4)
        policy.step(5, x)
        assert layer.calls == calls + 1
        # Only the forward worker is replaced. The surviving trainer must adopt its new revision
        # without replaying the last rollback or retaining a plan from the old pair.
        revision = session.revision
        if rank == 1:
            lifecycle = RoleLifecycle()
            lifecycle.training = root
            lifecycle.begin(role, "stop", None, revision)
            lifecycle.finish(role, "stopped")
            lifecycle.begin(role, "start", None, revision + 1)
            policy = Policy(role, torch.nn.Identity(), root, group=groups[rank])
            session = policy._grpo_update_session
            lifecycle.finish(role, "running")
        dist.barrier(group=dist.group.WORLD)
        if rank == 0:
            # The process barrier does not invalidate another host's filesystem cache.
            # Observe the completed stop/start in the control plane before requesting a new plan.
            deadline = time.monotonic() + 10
            while (state := control.job_state.read())["active_revision"] < revision + 2:
                if time.monotonic() >= deadline:
                    pytest.fail(f"Forward restart did not become visible to the Actor: {state}")
                time.sleep(0.02)
            assert state["active_revision"] == revision + 2 and not state.get("maintenance")
            plan = control.plan(dict(request, expected_revision=revision + 2), None)
        transfer(6)
        assert session.revision == revision + 2
        if rank == 0:
            assert control.status(plan["id"])["phase"] == "planned"
            pending = control.apply(dict(plan_id=plan["id"], expected_revision=session.revision), None)

        policy.args.num_rollout = 8
        policy.step(7, x)
        transfer(7, maintenance=True)
        assert not session.closed
        transfer(7)
        assert session.closed and session.revision == revision + 2
        if rank == 0:
            assert control.status(pending["id"])["phase"] == "refused"
            assert control.job_state.read()["closed"]

        # Reuse both processes as ranks of one role with a missing peer.
        session = grpo.ActorUpdateSession(root, dist.group.WORLD, {}, 1, role="actor", paired=True, join_revision=0)
        with (
            patch.object(grpo, "publish_json", side_effect=OSError("transfer write failed")),
            pytest.raises(RuntimeError, match="transfer write failed"),
        ):
            session.begin_transfer(maintenance=False)
        session.transfer_id = "e" * 32
        session.vote = 0
        with (
            patch.object(grpo, "time", SimpleNamespace(monotonic=iter([0, 121]).__next__)),
            pytest.raises(RuntimeError, match="Missing actor_fwd vote"),
        ):
            session.collect_reports(lambda: rank)
        session.publisher = False
        with pytest.raises(RuntimeError, match="FileNotFoundError"):
            session.finish_transfer(7)
        dist.barrier(group=dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def test_operator_updates_join_forward_vote_before_promotion(tmp_path):
    root = tmp_path / "operators" / "actor"
    (root / "artifacts").mkdir(parents=True)
    torch.multiprocessing.spawn(_paired_policy, args=(root,), nprocs=2)


def test_operator_updates_reject_wrong_backward_before_training(job):
    root = job / "operators" / "actor"
    (root / "artifacts").mkdir(parents=True)
    control = UpdateControl(root, mode="benchmark", inbox=root / "artifacts")
    policy = Policy("actor", torch.nn.Identity(), root)
    plan = control.plan(
        register(
            control,
            """
def invoke(original, layer, args, kwargs):
    x = args[0]
    return x + (x - x.detach())
""",
        ),
        None,
    )
    x = torch.tensor([2.0], requires_grad=True)
    policy.step(0, x)
    applied = control.apply({"plan_id": plan["id"], "expected_revision": 0}, None)
    policy.step(1, x).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert control.status(applied["id"])["phase"] == "rolled_back"
    assert policy.step(2, x) is x


def test_scheduler_method_evidence_survives_health_polls_and_resets_on_rollback(tmp_path):
    from relax.hot_tune.rollout.sglang_methods import SchedulerMethods

    inbox = tmp_path / "artifacts"
    inbox.mkdir()
    control = UpdateControl(tmp_path, mode="benchmark", inbox=inbox)
    model = torch.nn.ReLU()
    scheduler = SchedulerMethods(tmp_path, model)
    candidate = register(control, "def invoke(original, layer, args, kwargs):\n    return args[0].clamp_min(0)")
    x = torch.tensor([-1.0, 2.0])
    scheduler.switch(candidate["candidate"]["artifact_id"])
    assert not scheduler.snapshot()["executed"]
    torch.testing.assert_close(model(x), torch.tensor([0.0, 2.0]))
    assert scheduler.snapshot()["executed"]
    assert scheduler.snapshot()["executed"]
    scheduler.switch("native")
    torch.testing.assert_close(model(x), torch.tensor([0.0, 2.0]))
    bad = register(control, "def invoke(original, layer, args, kwargs):\n    return args[0].abs()")
    scheduler.switch(bad["candidate"]["artifact_id"])
    assert not scheduler.snapshot()["executed"]
    torch.testing.assert_close(model(x), torch.tensor([0.0, 2.0]))
    assert scheduler.snapshot()["output_check_failed"]
    assert not scheduler.snapshot()["executed"]


square_launch = None


def test_actor_discovers_custom_op_and_rejects_equal_output_with_wrong_gradient(job, monkeypatch):

    @torch.library.custom_op("relax_test::native_square", mutates_args=())
    def square(x: torch.Tensor) -> torch.Tensor:
        return x.square()

    def save(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    square.register_autograd(lambda ctx, grad: 2 * ctx.saved_tensors[0] * grad, setup_context=save)
    monkeypatch.setattr(sys.modules[__name__], "square_launch", square)

    class Layer(torch.nn.Module):
        def forward(self, x):
            return square_launch(x)

    root = job / "operators" / "actor"
    inbox = root / "artifacts"
    inbox.mkdir(parents=True)
    control = UpdateControl(root, mode="benchmark", inbox=inbox)
    policy = Policy("actor", Layer(), root)
    x = torch.tensor([2.0, -3.0], requires_grad=True)
    policy.step(0, x)
    (site,) = [name for name in control.call_sites() if name.endswith(".square_launch")]
    metadata = control.call_sites()[site]
    assert metadata["observed"]["tensors"] == [{"shape": [2], "dtype": "torch.float32"}]
    source = """
import torch
@torch.library.custom_op("relax_test::bad_square", mutates_args=())
def kernel(x: torch.Tensor) -> torch.Tensor:
    return x*x

kernel.register_autograd(lambda ctx, grad: grad)
"""
    sha = hashlib.sha256(source.encode()).hexdigest()
    (inbox / f"{sha}.py").write_text(source)
    artifact = control.register_artifact({"call_site": site, "abi": metadata["abi"], "sha256": sha})
    plan = control.plan({"target": site, "candidate": {"artifact_id": artifact["id"]}, "expected_revision": 0}, None)
    policy.step(1, x)
    applied = control.apply({"plan_id": plan["id"], "expected_revision": 0}, None)
    policy.step(2, x).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([4.0, -6.0]))
    status = control.status(applied["id"])
    assert status["phase"] == "rolled_back"
    assert "AssertionError" in status["execution_ranks"][0]["value"]["error"]
    assert sys.modules[__name__].square_launch is square


def test_actor_plan_leaves_torch_dispatcher_binding_intact(job):
    class Layer(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.relu.default(x)

    root = job / "operators" / "actor"
    inbox = root / "artifacts"
    inbox.mkdir(parents=True)
    control = UpdateControl(root, mode="benchmark", inbox=inbox)
    original = torch.ops.aten.relu
    policy = Policy("actor", Layer(), root)
    site = "kernel.custom_op.torch.ops.aten.relu"
    meta = control.call_sites()[site]
    assert meta["restart_required"]
    source = b"kernel = None"
    sha = hashlib.sha256(source).hexdigest()
    (inbox / f"{sha}.py").write_bytes(source)
    art = control.register_artifact({"call_site": site, "abi": meta["abi"], "sha256": sha})
    plan = control.plan({"target": site, "candidate": {"artifact_id": art["id"]}, "expected_revision": 0}, None)
    torch.testing.assert_close(policy.step(0, torch.tensor([-1, 2])), torch.tensor([0, 2]))
    result = control.status(plan["id"])["plan"]
    assert not result["supported"] and "Actor" in result["reason"]
    assert torch.ops.aten.relu is original
