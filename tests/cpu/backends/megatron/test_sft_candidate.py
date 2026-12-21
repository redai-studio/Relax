# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import hashlib
import os
from argparse import Namespace

import pytest
import torch
import torch.distributed as dist
from fastapi import HTTPException

from relax.hot_tune.sft.candidate import CandidateTarget, before_step
from relax.hot_tune.sft.megatron.session import MegatronUpdateSession
from relax.hot_tune.sft.service import MegatronControl


SOURCE = b"""
from relax.hot_tune.sft.protocol import PreparedUpdate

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


def test_failed_restore_stops_session(job):
    args, _, session, control = job
    args.broken = True
    identifier = apply(job)
    with pytest.raises(RuntimeError, match="rollback failed"):
        session.after_step()
    assert control.status(identifier)["phase"] == "in_doubt"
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
