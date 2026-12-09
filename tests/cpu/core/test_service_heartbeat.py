# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Heartbeat shutdown must finish every Ray submission before teardown."""

from argparse import Namespace
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from relax.core.service import Service


@pytest.mark.parametrize("blocked_submission", [False, True])
def test_service_heartbeat_stop_joins_the_original_submitter(blocked_submission):
    entered, release, stopped = Event(), Event(), Event()
    calls, errors = [], []

    def submit(role, step):
        calls.append((role, step))
        entered.set()
        if blocked_submission:
            assert release.wait(10), "Test did not release heartbeat submission"

    healthy = SimpleNamespace(update_heartbeat=SimpleNamespace(remote=submit))
    service = Service(object(), "actor", healthy, Namespace(), defer_deploy=True)
    service._start_heartbeat()
    worker = service._heartbeat_thread

    def stop():
        try:
            service._stop_heartbeat_thread()
        except BaseException as error:
            errors.append(error)
        finally:
            stopped.set()

    stopper = Thread(target=stop, daemon=True)
    try:
        assert entered.wait(5)
        stopper.start()
        assert service._stop_heartbeat.wait(5)
        if blocked_submission:
            # The old two-second join incorrectly returned with an active RPC.
            assert not stopped.wait(2.2)
            assert service._heartbeat_thread is worker
            release.set()
        assert stopped.wait(5)
        assert not errors
        assert not worker.is_alive()
        assert service._heartbeat_thread is None
        service._stop_heartbeat_thread()  # Cleanup is repeatable.
        assert calls == [("actor", 0)]
    finally:
        release.set()
        service._stop_heartbeat.set()
        if stopper.ident is not None:
            stopper.join(timeout=5)
        worker.join(timeout=12)
