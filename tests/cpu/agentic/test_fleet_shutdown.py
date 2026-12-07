# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real fleet shutdown control, with the external Ray transport replaced by
Futures."""

import concurrent.futures
import threading
from types import SimpleNamespace

from relax.agentic.session import service


def test_failed_shard_does_not_interrupt_another_shards_final_cleanup(monkeypatch):
    first, second = concurrent.futures.Future(), concurrent.futures.Future()
    first.set_exception(RuntimeError("backend cleanup unconfirmed"))
    waiting = threading.Event()
    killed = []
    shards = tuple(SimpleNamespace(shutdown=SimpleNamespace(remote=lambda ref=ref: ref)) for ref in (first, second))

    def wait(refs, *, num_returns, timeout):
        if refs == [second]:
            waiting.set()
        done, _ = concurrent.futures.wait(refs, timeout=timeout, return_when=concurrent.futures.FIRST_COMPLETED)
        ready = list(done)[:num_returns]
        return ready, [ref for ref in refs if ref not in ready]

    def get(ref):
        if isinstance(ref, list):
            return [item.result(timeout=2) for item in ref]
        return ref.result(timeout=2)

    monkeypatch.setattr(service.ray, "wait", wait)
    monkeypatch.setattr(service.ray, "get", get)
    monkeypatch.setattr(service.ray, "kill", lambda shard, **_kwargs: killed.append(shard))
    errors = []

    def shutdown():
        try:
            service._shutdown_agentic_session_shards(shards)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=shutdown)
    thread.start()
    try:
        assert waiting.wait(2), "the failed Shard skipped the other Shard's cleanup"
        assert not killed
        second.set_result(None)
        thread.join(timeout=2)
        assert not thread.is_alive() and not errors
        assert killed == list(shards)
    finally:
        if not second.done():
            second.set_result(None)
        thread.join(timeout=3)


def test_unresponsive_shard_uses_one_bounded_fleet_deadline(monkeypatch):
    future = concurrent.futures.Future()
    shard = SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: future))
    killed, timeouts = [], []

    def wait(refs, *, num_returns, timeout):
        timeouts.append(timeout)
        return [], refs

    monkeypatch.setattr(service.ray, "wait", wait)
    monkeypatch.setattr(service.ray, "get", lambda _ref: (_ for _ in ()).throw(AssertionError("unready get")))
    monkeypatch.setattr(service.ray, "kill", lambda owner, **_kwargs: killed.append(owner))
    service._shutdown_agentic_session_shards((shard,))
    assert len(timeouts) == 1 and timeouts[0] > 0
    assert killed == [shard] and not future.done()
