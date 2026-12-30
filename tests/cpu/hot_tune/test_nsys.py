# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from fastapi.testclient import TestClient

from relax.hot_tune.control import load_or_create_token
from relax.hot_tune.megatron.profile import TrainingProfile
from relax.hot_tune.megatron.session import MegatronUpdateSession
from relax.hot_tune.protocol import PreparedUpdate
from relax.hot_tune.sft.service import create_app


@pytest.fixture
def actor(tmp_path, monkeypatch):
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=15)
    )
    try:
        session = MegatronUpdateSession(tmp_path, dist.group.WORLD, {}, 1)
        session.profile = TrainingProfile(session, 8, ["torch"], [0])
        ranges = []
        monkeypatch.setattr(torch.cuda.nvtx, "range_start", lambda name: ranges.append("open") or 1)
        monkeypatch.setattr(torch.cuda.nvtx, "range_end", lambda handle: ranges.append("close"))
        monkeypatch.setattr(torch.cuda.nvtx, "range_push", ranges.append)
        monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: ranges.append("pop"))
        token = load_or_create_token(tmp_path, "benchmark")
        with TestClient(create_app(tmp_path), headers={"Authorization": f"Bearer {token}"}) as client:
            yield client, session, ranges
    finally:
        dist.destroy_process_group()


def test_nsys_selects_backward_and_rearms(actor):
    client, session, ranges = actor
    body = dict(profiler="nsys", num_steps=2, options=dict(operator="aten.mm.default", phase="backward"))
    receipt = client.post("/sft/profiles", json=body).json()["id"]
    for step in (0, 1):
        session.before_step(step)
        with session.profile.capture(step) as captured:
            assert captured
            x = torch.eye(2, requires_grad=True)
            y = x @ x
            assert not ranges
            y.sum().backward()
            torch.testing.assert_close(x.grad, torch.full_like(x, 2))
            assert ranges == ["open", "aten.mm.default #1", "pop", "close"]
        ranges.clear()
    status = client.get("/sft/profiles/" + receipt).json()
    assert status["phase"] == "completed"
    reports = [s["ranks"][0]["value"] for s in status["steps"]]
    assert len({r["report"] for r in reports}) == 2
    assert all(r["stopped_by"] == "calls" and not r["report_available"] for r in reports)


def test_nsys_missing_operator_and_cancel(actor):
    client, session, ranges = actor
    body = dict(profiler="nsys", num_steps=1)
    assert client.post("/sft/profiles", json=dict(body, options={"max_seconds": -1})).status_code == 422
    assert client.post("/sft/profiles", json=dict(body, profiler="torch")).status_code == 409
    receipt = client.post("/sft/profiles", json=dict(body, options={"operator": "aten.mm.default"})).json()["id"]
    session.before_step(0)
    with session.profile.capture(0):
        torch.ones(2).sum()
    assert client.get("/sft/profiles/" + receipt).json()["phase"] == "failed"
    url = "/sft/profiles/" + client.post("/sft/profiles", json=body).json()["id"]
    client.delete(url)
    session.before_step(1)
    with session.profile.capture(1) as captured:
        assert not captured
        torch.eye(2) @ torch.eye(2)
    assert client.get(url).json()["phase"] == "cancelled"
    assert not ranges


def test_nsys_training_failure_releases_range(actor, monkeypatch):
    client, session, ranges = actor
    receipt = client.post("/sft/profiles", json=dict(profiler="nsys", num_steps=1)).json()["id"]
    session.before_step(0)
    with pytest.raises(RuntimeError, match="training failed"), session.profile.capture(0):
        monkeypatch.setattr(session, "collect_reports", lambda *_: pytest.fail("collective after training failure"))
        raise RuntimeError("training failed")
    assert ranges == ["open", "close"]
    assert client.get("/sft/profiles/" + receipt).json()["phase"] == "failed"


def _mixed_profile(rank, directory):
    dist.init_process_group(
        "gloo", init_method=(directory / "init").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        session = MegatronUpdateSession(directory, dist.group.WORLD, {}, 1)
        session.profile = TrainingProfile(session, 8, ["torch"], [0])
        if rank == 0:
            token = load_or_create_token(directory, "benchmark")
            client = TestClient(create_app(directory), headers={"Authorization": f"Bearer {token}"})
            nsys = dict(profiler="nsys", ranks=[0])
            kineto = dict(profiler="torch", ranks=[1], options={"record_shapes": True})
            body = dict(num_steps=1, start_step=2, profiles=[kineto, nsys])
            url = "/sft/profiles"
            assert client.post(url, json=dict(body, profiles=[kineto, kineto])).status_code == 409
            assert client.post(url, json=dict(body, profiles=[nsys, dict(kineto, ranks=[0])])).status_code == 409
            identifier = client.post(url, json=body).json()["id"]
            assert client.post(url, json=body).status_code == 409
        ranges = []
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(torch.cuda.nvtx, "range_start", lambda name: ranges.append("open") or 1)
            patch.setattr(torch.cuda.nvtx, "range_end", lambda handle: ranges.append("close"))
            for step in (1, 2, 3):
                session.before_step(step)
                with session.profile.capture(step) as captured:
                    assert captured == (step == 2)
                    with torch.profiler.record_function(f"batch-{step}"):
                        torch.ones(2).sum()
        assert ranges == (["open", "close"] if rank == 0 else [])
        if rank == 0:
            status = client.get(f"{url}/{identifier}").json()
            assert status["phase"] == "completed"
            (record,) = status["steps"]
            assert record["step"] == 2
            ns, pt = record["ranks"]
            assert ns["value"]["stopped_by"] == "step_end" and not ns["value"]["report_available"]
            events = json.loads(Path(pt["value"]).read_text())["traceEvents"]
            assert [e["name"] for e in events if e["name"].startswith("batch-")] == ["batch-2"]

        # Only the publisher writes the verification receipt. Neither rank may
        # enter profiler export if that write fails after witness agreement.
        def fail_receipt(*args):
            raise OSError("verification write failed")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("relax.hot_tune.megatron.session.publish_json", fail_receipt)
            session.profile.prepare(
                dict(id="a" * 32, num_steps=1, profiler="torch", ranks=[1], options={}, output_subdir="torch"), 4
            )
            session.verifying = (
                {"id": "b" * 32},
                PreparedUpdate("packing", lambda: None, lambda: None, lambda: {"executed": True}),
            )
            with pytest.raises(RuntimeError, match="verification write failed"), session.profile.capture(4):
                session.after_step(step=4, captured=True)
            assert session.profile.handle is None

        for step, phase in enumerate(("running", "completed", "cancelled"), start=5):

            def fail_profile(path, receipt):
                if receipt["phase"] == phase:
                    raise OSError(f"{phase} write failed")

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr("relax.hot_tune.megatron.profile.publish_json", fail_profile)
                command = dict(
                    id=str(step) * 32, num_steps=1, profiler="torch", ranks=[1], options={}, output_subdir="torch"
                )
                session.profile.prepare(command, step)
                with pytest.raises(RuntimeError, match=f"{phase} write failed"):
                    if phase == "cancelled":
                        session.profile.prepare({**command, "cancel": True}, step)
                    else:
                        with session.profile.capture(step):
                            pass
                assert session.profile.handle is None
    finally:
        dist.destroy_process_group()


def test_nsys_and_torch_capture_same_step_on_disjoint_ranks(tmp_path):
    torch.multiprocessing.spawn(_mixed_profile, args=(tmp_path,), nprocs=2)
