# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Signal-safety regression tests for graceful elastic eviction."""

import signal
from threading import Event
from unittest.mock import patch

from relax.backends.sglang.sglang_engine import SGLangEngine


def test_sigterm_handler_only_publishes_eviction_intent():
    engine = object.__new__(SGLangEngine)
    engine._evicted = Event()
    captured = {}

    def _capture(_signal_number, handler):
        captured["handler"] = handler

    with (
        patch("relax.backends.sglang.sglang_engine.signal.getsignal", return_value=signal.SIG_DFL),
        patch("relax.backends.sglang.sglang_engine.signal.signal", side_effect=_capture),
        patch("relax.backends.sglang.sglang_engine.time.monotonic", return_value=10.0) as clock,
        patch("relax.backends.sglang.sglang_engine.time.sleep") as sleep,
        patch.object(SGLangEngine, "unregister_from_router") as unregister,
    ):
        engine._register_sigterm_handler()
        assert not engine.is_evicted()
        captured["handler"](signal.SIGTERM, None)
        clock.return_value = 13.0
        captured["handler"](signal.SIGTERM, None)
        assert engine.eviction_age() == 3.0

    assert engine.is_evicted()
    sleep.assert_not_called()
    unregister.assert_not_called()
