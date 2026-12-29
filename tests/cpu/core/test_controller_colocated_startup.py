# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import tempfile
import threading
from argparse import Namespace
from concurrent.futures import Future
from unittest.mock import Mock

import pytest
import ray

from relax.core import controller, service


@pytest.fixture(scope="module")
def local_ray():
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as tmp_dir,
        ray.init(address="local", num_cpus=1, num_gpus=0, include_dashboard=False, _temp_dir=tmp_dir),
    ):
        yield


@pytest.fixture
def colocated(local_ray, monkeypatch):
    ctrl = controller.Controller.__new__(controller.Controller)
    ctrl._startup_abort_event = threading.Event()
    ctrl.serve_dict = {}
    actor = Mock(role="actor", pgs=None)
    rollout = service.Service(Mock(), "rollout", None, Namespace(enable_affinity=False), defer_deploy=True)
    serve = Mock()
    serve.run_many.return_value = [Mock()]
    serve.status.return_value.applications = {"rollout": Mock(status="RUNNING")}
    monkeypatch.setattr(controller, "serve", serve)
    monkeypatch.setattr(service, "serve", serve)

    waiting = Future()

    def wait_for_actor(ref):
        waiting.set_result(ref)
        return ray.get(ref, timeout=10)

    monkeypatch.setattr(service, "ray", Mock(get=wait_for_actor))
    return ctrl, actor, rollout, waiting, serve


def test_colocated_startup_drops_gate_before_redeploy(colocated):
    ctrl, actor, rollout, waiting, serve = colocated

    def deploy_actor():
        ref = waiting.result(timeout=5)
        assert not ray.wait([ref], timeout=0)[0]
        serve.run_many.assert_called_once()

    actor.deploy.side_effect = deploy_actor
    services = ctrl._deploy_colocated(actor, rollout)
    assert not hasattr(services["rollout"].config, "_actor_ready")


@pytest.mark.parametrize("error", [RuntimeError("load failed"), KeyboardInterrupt()])
def test_colocated_startup_wakes_rollout_on_actor_failure(colocated, error):
    ctrl, actor, rollout, waiting, serve = colocated

    def fail_actor():
        waiting.result(timeout=5)
        raise error

    actor.deploy.side_effect = fail_actor
    with pytest.raises(type(error), match=str(error)):
        ctrl._deploy_colocated(actor, rollout)
    with pytest.raises(ray.exceptions.RayTaskError, match="Actor deployment failed"):
        ray.get(waiting.result(), timeout=1)
    serve.status.assert_not_called()
    serve.delete.assert_any_call("rollout")
