# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from fastapi.testclient import TestClient

from relax.hot_tune.control import load_or_create_token
from relax.hot_tune.sft.megatron.profile import SFTProfile
from relax.hot_tune.sft.megatron.session import MegatronUpdateSession
from relax.hot_tune.sft.service import create_app


@pytest.fixture
def actor(tmp_path, monkeypatch):
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=15)
    )
    try:
        session = MegatronUpdateSession(tmp_path, dist.group.WORLD, {}, 1)
        session.profile = SFTProfile(session, 8, ["torch"], [0])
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


def test_nsys_training_failure_releases_range(actor):
    client, session, ranges = actor
    receipt = client.post("/sft/profiles", json=dict(profiler="nsys", num_steps=1)).json()["id"]
    session.before_step(0)
    with pytest.raises(RuntimeError, match="training failed"), session.profile.capture(0):
        raise RuntimeError("training failed")
    assert ranges == ["open", "close"]
    assert client.get("/sft/profiles/" + receipt).json()["phase"] == "failed"
