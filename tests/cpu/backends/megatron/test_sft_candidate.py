# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import hashlib
import os
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from fastapi import HTTPException

from relax.hot_tune.megatron.control import MegatronControl
from relax.hot_tune.megatron.session import MegatronUpdateSession
from relax.hot_tune.sft.candidate import CandidateTarget, before_step


SOURCE = b"""
from relax.hot_tune.protocol import PreparedUpdate

def prepare(args, model):
    layer = model[0]
    previous = layer.forward
    calls = 0

    def forward(x):
        nonlocal calls
        calls += 1
        return previous(x) * 2

    def commit():
        layer.forward = forward

    def rollback():
        if not args.broken:
            layer.forward = previous

    return PreparedUpdate("double", commit, rollback, lambda: {"executed": True, "calls": calls},
                          verify_rollback=lambda: layer.forward is previous)
"""


@pytest.fixture
def job(tmp_path):
    folder = tmp_path / "trusted"
    folder.mkdir(mode=0o700)
    key = hashlib.blake2b(SOURCE, digest_size=20).hexdigest()
    path = folder / f"{key}.py"
    path.write_bytes(SOURCE)
    path.chmod(0o600)
    args = Namespace(
        custom_config_path=str(tmp_path / "job.yaml"),
        trusted_candidate_dir="trusted",
        initial_candidate=key,
        broken=False,
        loss_type="sft",
        offload_train=False,
        use_dynamic_batch_size=False,
        max_tokens_per_gpu=128,
        sft_packing_strategy="balanced",
        pipeline_model_parallel_size=1,
        num_rollout=5,
        sft_updates={
            "directory": "updates",
            "target_factory": "relax.hot_tune.sft.candidate.register",
            "capture_model_inputs": True,
        },
    )
    model = [torch.nn.Identity()]
    dist.init_process_group("gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
    try:
        session = MegatronUpdateSession.from_args(args, model, dist.group.WORLD)
        yield args, model, session, MegatronControl(session.directory, mode="benchmark")
    finally:
        dist.destroy_process_group()


def apply(job):
    args, _, session, control = job
    plan = control.plan({"target": "sft.candidate", "candidate": args.initial_candidate, "expected_revision": 0}, None)
    session.before_step(0)
    request = control.apply({"plan_id": plan["id"], "expected_revision": 0}, None)
    session.before_step(1)
    return request["id"]


def test_hot_and_resumed_cold_use_same_candidate(job):
    args, model, session, control = job
    identifier = apply(job)
    x = torch.tensor(3.0, requires_grad=True)
    output = model[0](x)
    output.backward()
    assert x.grad == 2
    session.after_step()
    receipt = control.status(identifier)
    assert receipt["phase"] == "verified"
    row = receipt["execution_ranks"][0]["value"]
    assert row["pid"] == os.getpid() and row["candidate"] == args.initial_candidate and row["calls"] == 1
    assert receipt["seconds"]["first_valid_result"] >= receipt["seconds"]["cutover"] >= 0
    undo = control.rollback(identifier, {"expected_revision": 1}, None)
    session.before_step(2)
    assert control.status(undo["id"])["phase"] == "rolled_back"
    assert model[0](x) == 3
    before_step(args, 42, 0, model, None, None)
    assert model[0](x) == output
    before_step(args, 43, 0, model, None, None)
    before_step(args, 44, 0, model, None, None)
    assert model[0](x) == output


def test_unused_candidate_rolled_back(job):
    args, model, session, control = job
    identifier = apply(job)
    session.after_step()
    assert control.status(identifier)["phase"] == "rolled_back"
    before_step(args, 3, 0, model, None, None)
    with pytest.raises(RuntimeError, match="not executed"):
        before_step(args, 4, 0, model, None, None)
    assert model[0](3) == 3


@pytest.mark.parametrize("interrupt_close", [False, True])
def test_failed_restore_stops_session(job, monkeypatch, interrupt_close):
    from relax.hot_tune.megatron.profile import TrainingProfile
    from relax.hot_tune.state import read_json

    args, _, session, control = job
    args.broken = True
    identifier = apply(job)
    session.profile = TrainingProfile(session, 5, ["torch"])
    session.profile.prepare(dict(id="a" * 32, profiler="torch", ranks=None, options={}, num_steps=1), 1)
    handle = Mock()
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: handle)
    if interrupt_close:
        replace = os.replace

        def interrupt_once(source, destination):
            if destination == session.job_state.path:
                monkeypatch.setattr(os, "replace", replace)
                raise OSError("interrupted close")
            return replace(source, destination)

        monkeypatch.setattr(os, "replace", interrupt_once)
    gather = dist.all_gather_object
    admission = []

    def check_admission(*args, **kwargs):
        if control.status(identifier)["phase"] == "in_doubt":
            with pytest.raises(HTTPException) as error:
                control.plan(dict(target="sft.candidate", candidate="next", expected_revision=1), None)
            admission.append(error.value.status_code)
        return gather(*args, **kwargs)

    monkeypatch.setattr(dist, "all_gather_object", check_admission)
    with (
        pytest.raises(RuntimeError, match="interrupted close" if interrupt_close else "rollback failed"),
        session.profile.capture(1),
    ):
        session.after_step()
    assert admission == [409]
    assert read_json(session.directory / "pending.json")["id"] == identifier
    handle.stop.assert_called_once()
    assert control.status(identifier)["phase"] == "in_doubt"
    with pytest.raises(HTTPException) as error:
        control.rollback(identifier, {"expected_revision": 1}, None)
    assert error.value.status_code == 409
    assert session.closed


def test_only_approved_bytes_are_executed(job):
    args, model, *_ = job
    target = CandidateTarget(args, model)
    with pytest.raises(ValueError, match="digest"):
        target.plan("../escape")
    key = args.initial_candidate
    target.plan(key)
    path = target.directory / f"{key}.py"
    path.write_bytes(b"raise AssertionError()")
    with pytest.raises(ValueError, match="digest mismatch"):
        target.prepare(key)
    path.unlink()
    path.symlink_to(args.custom_config_path)
    path.resolve().write_bytes(SOURCE)
    with pytest.raises(OSError):
        target.prepare(key)


def test_digest_capture_compares_inputs_and_loss_separately(job):
    _, _, session, control = job
    capture = session.capture
    with pytest.raises(HTTPException):
        control.schedule_capture({"step": 0, "digest_only": "false"})
    x = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).T
    rows = []
    for step, (tokens, mask) in enumerate([(x, 1), (x.contiguous(), 1), (x + 1, 1), (x, 0)]):
        identifier = control.schedule_capture({"step": step, "digest_only": True})["id"]
        assert capture.start(step, 0)
        capture.record({"tokens": tokens}, {"loss_masks": torch.tensor(mask)})
        capture.finish()
        rows.append(control.capture_status(identifier)["artifacts"][0]["artifact"]["blake2b_160"][0])
        with pytest.raises(HTTPException) as error:
            control.capture_file(identifier, 0)
        assert error.value.status_code == 404
    assert rows[0] == rows[1]
    assert rows[0]["model_inputs"] != rows[2]["model_inputs"]
    assert rows[0]["loss_inputs"] == rows[2]["loss_inputs"]
    assert rows[0]["loss_inputs"] != rows[3]["loss_inputs"]
    assert rows[0]["model_inputs"] == rows[3]["model_inputs"]


@pytest.fixture
def replay_job(job, monkeypatch, tmp_path):
    args, model, session, control = job
    reset = _replay_session(args, model, session)
    # Exercise Relax's HF loader. Only the external format conversion and
    # Megatron's master-weight refresh are absent on the CPU Adam fixture.
    actor = reset.actor
    source = tmp_path / "weight.pt"
    torch.save(model[0].weight.detach(), source)
    actor.args.hf_checkpoint = actor.args.load = reset.initial.source = str(source)
    actor.args.megatron_to_hf_mode = "bridge"
    actor.args.fp16 = actor.args.load_main_params_from_ckpt = False
    model[0].config = Namespace(share_embeddings_and_output_weights=False)
    actor.optimizer.reload_model_params = Mock()

    def open_source(path, **kwargs):
        weight = torch.load(path, weights_only=True)
        return Namespace(load_hf_weights=lambda chunks: chunks[0].weight.copy_(weight))

    monkeypatch.setattr("megatron.bridge.AutoBridge.from_hf_pretrained", open_source)
    yield reset, control
    session.close()


def _replay_session(args, model, session):
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
    from megatron.core.tensor_parallel.random import CudaRNGStatesTracker

    from relax.hot_tune.megatron.initial_state import InitialState
    from relax.hot_tune.megatron.resident_reset import TARGET, ResidentReset

    args.hf_checkpoint = args.load = "initial"
    args.optimizer = "adam"
    args.bf16 = True
    args.save = None
    args.reset_optimizer_states = args.sft_async_prepack = False
    args.consumed_train_samples = 0
    model[0] = torch.nn.Linear(1, 1, bias=False)
    model[0].register_buffer("count", torch.zeros(1))
    optimizer = torch.optim.Adam(model[0].parameters())
    scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=0.001,
        max_lr=0.01,
        min_lr=0.001,
        lr_warmup_steps=1,
        lr_decay_steps=10,
        lr_decay_style="linear",
        start_wd=0.0,
        end_wd=0.0,
        wd_incr_steps=10,
        wd_incr_style="constant",
    )
    actor = Namespace(args=args, model=model, optimizer=optimizer, opt_param_scheduler=scheduler)
    reset = ResidentReset(actor, session, {"target": "sft.candidate", "steps": 1})
    session.targets[TARGET] = session.resident_reset = reset
    reset.initial = InitialState(actor, CudaRNGStatesTracker())
    reset.initial_id = "cold"
    reset.job_id = "job"
    return reset


def _apply_at_boundary(control, plan, revision, boundary):
    body = dict(plan_id=plan["id"], expected_revision=revision)

    def apply():
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if control.status(plan["id"])["phase"] == "planned":
                return control.apply(body, str(revision))
            time.sleep(0.005)
        pytest.fail("Reset plan did not complete")

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(apply)
        boundary()
        request = future.result()
    assert control.status(request["id"])["phase"] != "queued"
    assert control.status(request["id"])["step"] == control.status(plan["id"])["step"]
    assert control.apply(body, str(revision)) == request
    return request


def test_resident_reset_repeats_adam_update_and_preserves_live_batch(replay_job):
    from relax.hot_tune.megatron.trial_step import MeasuredStep

    reset, control = replay_job
    actor = reset.actor
    layer = actor.model[0]
    # A process-local view cannot cross the control group's pickle boundary.
    data = {"tokens": torch.tensor([3.0]), "view": memoryview(b"local")}
    reset._cache(data)
    observed = []

    def train(step, batch, *_):
        value = batch["tokens"]
        actor.optimizer.zero_grad()
        output = layer(value)
        loss = output.sum() * torch.rand(())
        loss.backward()
        actor.optimizer.step()
        actor.opt_param_scheduler.step(1)
        actor.args.consumed_train_samples += 1
        layer.count.add_(1)
        observed.append(
            (
                float(value),
                float(loss.detach()),
                layer.weight.detach().clone(),
                actor.optimizer.state[layer.weight]["step"].clone(),
            )
        )
        if reset.recording:
            reset.inputs = []
            reset.capture({"tokens": value}, {})
            reset.observe(step, MeasuredStep(0.1, True, float(loss.detach()), float(layer.weight.grad.norm())))
        value.zero_()

    reset.recording = True
    train(0, data)
    moments = actor.optimizer.state[layer.weight]
    storage = {key: tensor.data_ptr() for key, tensor in moments.items()}
    for rev in (0, 2):
        plan = control.plan(
            dict(target="sft.resident_reset", expected_revision=rev, candidate=dict(steps=1, digest=None)), None
        )
        request = _apply_at_boundary(control, plan, rev, lambda: reset.run(1, {"tokens": torch.tensor([5.0])}, train))
        receipt = control.status(request["id"])
        assert receipt["phase"] == "completed" and receipt["active_revision"] == rev + 2
        assert observed[-2] == observed[0]
        assert actor.optimizer.reload_model_params.call_count == rev // 2 + 1
        assert {key: t.data_ptr() for key, t in actor.optimizer.state[layer.weight].items()} == storage
        assert observed[-1][0] == 5.0
        assert layer.count == actor.args.consumed_train_samples == actor.opt_param_scheduler.num_steps == 2


def _failed_replay(rank, directory):
    dist.init_process_group(
        "gloo", init_method=(directory / "init").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        session = MegatronUpdateSession(directory, dist.group.WORLD, {}, 1)
        reset = _replay_session(Namespace(sft_updates={}), [None], session)

        def open_source(*args, **kwargs):
            if rank == 1:
                raise OSError("missing HF source")
            return Namespace()

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("megatron.bridge.AutoBridge.from_hf_pretrained", open_source)
            with pytest.raises(RuntimeError, match="missing HF source"):
                reset.start(
                    {"id": "a" * 32, "step": 1}, {"submitted_ns": time.time_ns()}, {"digest": None, "steps": 1}
                )
        assert session.closed
    finally:
        dist.destroy_process_group()


def test_resident_reset_one_rank_read_failure_closes_all_ranks(tmp_path):
    from relax.hot_tune.state import read_json, request_file

    torch.multiprocessing.spawn(_failed_replay, args=(tmp_path,), nprocs=2)
    receipt = read_json(request_file(tmp_path, "a" * 32, "receipt"))
    assert receipt["phase"] == "in_doubt" and receipt["failed_stage"] == "prepare_hf"
    assert [r["rank"] for r in receipt["failed_ranks"] if r["error"]] == [1]
    assert read_json(tmp_path / "state.json")["closed"]


def test_resident_reset_bridge_failure_closes_without_waiting_for_peers(replay_job, monkeypatch):
    reset, control = replay_job
    session = reset.session

    def fail_load(model):
        # Other ranks can still be blocked in a model-parallel scatter.
        monkeypatch.setattr(session, "collect_reports", lambda *_: pytest.fail("unexpected collective"))
        raise OSError("HF shard read failed")

    bridge = Namespace(load_hf_weights=fail_load)
    monkeypatch.setattr("megatron.bridge.AutoBridge.from_hf_pretrained", lambda *a, **kw: bridge)
    identifier = "a" * 32
    with pytest.raises(RuntimeError, match="Cold start required") as exc:
        reset.start({"id": identifier, "step": 1}, {"submitted_ns": time.time_ns()}, {"digest": None, "steps": 1})
    assert isinstance(exc.value.__cause__, OSError)
    assert session.job_state.read()["closed"]
    first = control.read(identifier, "receipt")
    assert first["phase"] == "in_doubt"
    assert first["failed_ranks"] == [{"rank": 0, "error": "OSError: HF shard read failed"}]
    session.job_state.close(session.revision, failure=dict(first, rank=1, error="scatter timeout"))
    assert control.read(identifier, "receipt") == first


def test_resident_reset_restores_non_hf_state_and_exact_masters(replay_job):
    from relax.hot_tune.megatron.initial_state import InitialState

    reset, _ = replay_job
    actor = reset.actor
    layer = actor.model[0]
    layer.lora_A = torch.nn.Linear(1, 2, bias=False, dtype=torch.bfloat16)
    layer.lora_B = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
    layer.register_buffer("expert_bias", torch.arange(6.0).reshape(2, 3).T)
    layer.register_buffer("running_stat", torch.arange(1.0, 5.0)[::4])
    actor.optimizer.add_param_group({"params": [layer.lora_A.weight, layer.lora_B.weight]})
    master = layer.lora_A.weight.detach().float() + 1e-5
    scaled = torch.tensor([[1024.0, 512.0]], dtype=torch.float16)
    scale = torch.tensor([0.0005])
    actor.optimizer.state[layer.lora_A.weight]["master_param"] = master
    actor.optimizer.state[layer.lora_B.weight]["master_param"] = scaled
    actor.optimizer._scales = {layer.lora_B.weight: {"master_param": scale}}
    reset.initial = InitialState(actor, reset.initial.tracker)
    tensors = [
        layer.weight,
        layer.lora_A.weight,
        layer.lora_B.weight,
        layer.expert_bias,
        layer.running_stat,
        master,
        scaled,
        scale,
    ]
    expected = [tensor.detach().clone() for tensor in tensors]
    with torch.no_grad():
        for tensor in tensors:
            tensor.zero_()
    reset.initial.restore_weights(reset.initial.prepare_reload())
    reset.initial.verify_weights()
    reset.initial.restore_optimizer()
    for tensor, original in zip(tensors, expected, strict=True):
        torch.testing.assert_close(tensor, original, rtol=0, atol=0)


def test_resident_reset_refuses_released_task_head(replay_job):
    from relax.hot_tune.megatron.resident_reset import ResidentReset

    reset, _ = replay_job
    reset.actor.args.task_type = "seq_cls"
    plan = ResidentReset(reset.actor, reset.session, {"steps": 1}).plan({"digest": None, "steps": 1})
    assert not plan.supported and "head" in plan.reason


@pytest.mark.parametrize("option", ["fp8_param_gather", "reuse_grad_buf_for_mxfp8_param_ag"])
def test_resident_reset_refuses_quantized_parameter_storage(replay_job, option):
    from relax.hot_tune.megatron.resident_reset import ResidentReset

    reset, _ = replay_job
    setattr(reset.actor.args, option, True)
    plan = ResidentReset(reset.actor, reset.session, {"steps": 1}).plan({"digest": None, "steps": 1})
    assert not plan.supported and "FP8" in plan.reason


@pytest.mark.parametrize("interrupt", [False, True])
def test_resident_reset_cancellation_reverts_candidate_before_live_step(replay_job, monkeypatch, interrupt):
    reset, control = replay_job
    actor = reset.actor
    reset._cache({"tokens": torch.ones(1)})
    plan = control.plan(
        dict(
            target="sft.resident_reset",
            expected_revision=0,
            candidate=dict(steps=1, digest=actor.args.initial_candidate),
        ),
        None,
    )
    request = _apply_at_boundary(control, plan, 0, lambda: reset.session.before_step(1))
    value = torch.ones(1)
    assert actor.model[0](value) == 2 * actor.model[0].weight
    with pytest.raises(HTTPException) as error:
        control.plan(dict(target="sft.packing", candidate={}, expected_revision=1), None)
    assert error.value.status_code == 409
    undo = control.rollback(request["id"], dict(expected_revision=1), None)
    if interrupt:
        from relax.hot_tune.state import request_file

        target = request_file(control.directory, undo["id"], "receipt")
        replace = os.replace

        def fail_once(src, dst):
            if dst == target:
                monkeypatch.setattr(os, "replace", replace)
                raise OSError("cancel receipt interrupted")
            replace(src, dst)

        monkeypatch.setattr(os, "replace", fail_once)
        with pytest.raises(RuntimeError, match="cancel receipt interrupted"):
            reset._poll_stop()
    else:
        assert reset._poll_stop()
    applied, undone = control.status(request["id"]), control.status(undo["id"])
    assert applied["phase"] == "cancelled" and applied["completed_steps"] == 0
    assert undone["phase"] == "rolled_back"
    assert applied["active_revision"] == undone["active_revision"] == control.job_state.read()["active_revision"] == 2
    assert actor.model[0](value) == actor.model[0].weight


@pytest.mark.parametrize("match", [True, False])
def test_resident_reset_profiles_only_selected_segment_step(replay_job, monkeypatch, match):
    from relax.hot_tune.megatron.profile import TrainingProfile
    from relax.hot_tune.megatron.trial_step import MeasuredStep

    reset, control = replay_job
    session = reset.session
    session.profile = TrainingProfile(session, 8, ["torch"], [0])
    reset.limit = 2
    batches = [{"tokens": torch.tensor([i])} for i in range(3)]
    ranges = []
    monkeypatch.setattr(torch.cuda.nvtx, "range_start", lambda name: ranges.append(reset.index) or 1)
    monkeypatch.setattr(torch.cuda.nvtx, "range_end", lambda handle: None)

    def train(step, batch, *_):
        with session.profile.capture(step):
            torch.eye(2) @ torch.eye(2)
        if reset.recording:
            reset.inputs = []
            reset.capture(batch, {})
            reset.observe(step, MeasuredStep(0.1, True, 1.0, 0.5))

    for step, batch in enumerate(batches[:2]):
        reset._cache(batch)
        reset.recording = True
        train(step, batch)
    options = {"operator": "aten.mm.default" if match else "aten.bmm.default"}
    candidate = dict(
        steps=2, digest=None, segment_step=1, profiles=[dict(profiler="nsys", ranks=[0], options=options)]
    )
    body = dict(target="sft.resident_reset", expected_revision=0, candidate=candidate)
    plan = control.plan(body, None)
    request = _apply_at_boundary(control, plan, 0, lambda: reset.run(3, batches[-1], train))
    receipt = control.status(request["id"])
    assert receipt["phase"] == ("completed" if match else "rejected")
    assert receipt["profile"]["phase"] == ("completed" if match else "failed")
    first, second = receipt["steps"]
    assert not first.get("profiled") and second["profiled"] and not second["scoreable"]
    assert ranges == ([1] if match else [])
    assert not reset.active and session.profile.active is None
    if match:
        assert not receipt["profile"]["steps"][0]["ranks"][0]["value"]["report_available"]
