# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch.distributed as dist

from relax.hot_tune.control import UpdateControl
from relax.hot_tune.megatron.session import MegatronUpdateSession
from relax.hot_tune.protocol import PreparedUpdate, UpdatePlan


class Adapter:
    window_steps = 3
    value = None

    def plan(self, candidate):
        return UpdatePlan(1, (candidate,))

    def prepare(self, candidate):
        def commit():
            assert self.value is None
            self.value = candidate

        return PreparedUpdate(
            candidate,
            commit,
            lambda: setattr(self, "value", None),
            lambda: {"executed": self.value == candidate and candidate != "unused"},
            rollback_on_unverified=True,
            verify_rollback=lambda: self.value is None,
        )


@pytest.fixture
def worker(tmp_path):
    dist.init_process_group("gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
    try:
        adapter = Adapter()
        session = MegatronUpdateSession(tmp_path, dist.group.WORLD, {"op": adapter}, 1)
        yield session, UpdateControl(tmp_path, mode="benchmark"), adapter
    finally:
        dist.destroy_process_group()


def test_one_boundary_replaces_candidate(worker):
    session, client, adapter = worker

    def enqueue(action, **fields):
        return client.enqueue(action, fields, None)["id"]

    def wait(identifier):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = client.status(identifier)
            if result["phase"] not in ("queued", "awaiting_execution"):
                return result
            time.sleep(0.005)
        pytest.fail("missing receipt")

    first = enqueue("plan", target="op", candidate="one", expected_revision=0)

    def controller():
        assert wait(first)["step"] == 0
        applied = enqueue("apply", plan_id=first, expected_revision=0)
        assert wait(applied)["phase"] == "verified"
        restored = wait(enqueue("rollback", update_id=applied, expected_revision=1))
        assert restored["step"] == 3
        second = enqueue("plan", target="op", candidate="unused", expected_revision=2)
        assert wait(second)["step"] == 3
        return wait(enqueue("apply", plan_id=second, expected_revision=2))

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(controller)
        for step in range(4):
            session.before_step(step)
            assert adapter.value == ("one" if step < 3 else "unused")
            session.after_step(step=step)
        receipt = future.result()
        assert receipt["step"] == 3 and receipt["phase"] == "rolled_back"
        assert adapter.value is None and session.revision == 4


def test_normal_plan_does_not_hold_boundary(worker):
    session, client, adapter = worker
    adapter.window_steps = 0
    plan = client.enqueue("plan", dict(target="op", candidate="one", expected_revision=0), None)
    session.before_step(0)
    assert client.status(plan["id"])["phase"] == "planned"
    assert not session.history and adapter.value is None


def test_resident_recording_rejects_mutations_until_prefix_complete(worker):
    from types import SimpleNamespace

    session, client, adapter = worker
    adapter.window_steps = 0
    session.resident_reset = SimpleNamespace(limit=2, unavailable=None)
    plan = client.plan(dict(target="op", candidate="one", expected_revision=0), None)
    session.before_step(0)
    body = dict(plan_id=plan["id"], expected_revision=0)
    rejected = client.apply(body, None)
    session.before_step(1)
    assert client.status(rejected["id"])["phase"] == "refused"
    assert adapter.value is None and session.revision == 0
    accepted = client.apply(body, None)
    session.before_step(2)
    session.after_step(step=2)
    assert client.status(accepted["id"])["phase"] == "verified"
    assert adapter.value == "one"


def _stage_update(rank, directory):
    from datetime import timedelta

    dist.init_process_group(
        "gloo", init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        adapter = Adapter()
        adapter.window_steps = 0
        local = {"head": adapter} if rank else {}
        session = MegatronUpdateSession(directory, dist.group.WORLD, local, 1)
        sites = session.pipeline_sites({name: {"level": 1} for name in local}, rank)
        assert sites["head"]["pipeline_stages"] == [1]
        client = UpdateControl(directory, mode="benchmark")

        def execute(action, **fields):
            if rank == 0:
                request = client.enqueue(action, fields, None)
            session.before_step(0)
            session.after_step()
            return client.status(request["id"]) if rank == 0 else {}

        plan = execute("plan", target="head", candidate="one", expected_revision=0)
        update = execute("apply", plan_id=plan.get("id"), expected_revision=0)
        assert adapter.value == ("one" if rank else None)
        if rank == 0:
            assert update["phase"] == "verified"
            first, last = update["execution_ranks"]
            assert first["value"]["participating"] is False
            assert last["value"]["executed"] is True
        execute("rollback", update_id=update.get("id"), expected_revision=1)
        assert adapter.value is None and session.revision == 2
        plan = execute("plan", target="head", candidate="unused", expected_revision=2)
        execute("apply", plan_id=plan.get("id"), expected_revision=2)
        assert session.revision == 4 and adapter.value is None
    finally:
        dist.destroy_process_group()


def test_pipeline_update_only_verifies_owners_and_rolls_back_all_stages(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_stage_update, args=(tmp_path,), nprocs=2)
