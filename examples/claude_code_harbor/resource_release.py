# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Supervisor-owned release proof for opt-in Session capacity reuse."""

from __future__ import annotations

import json
import os
import secrets
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterator


class ResourceReleaseGuard:
    """Publish outside container mounts; never infer release from agent
    output."""

    def __init__(self) -> None:
        self.required = os.environ.get("RELAX_REQUIRE_RESOURCE_RELEASE") == "1"
        self.started = False
        self.attempt_closed = True
        self.supervisor_exit_confirmed = False
        self.supervisor_pid: int | None = None
        self.supervisor_cleanup: dict | None = None
        self.attempt_nonce: str | None = None
        self.finished = False
        self._finish_published = False
        self._environment_claimed = False
        if self.required:
            # One permanent owner only: a second environment must never replace
            # another live environment's unknown receipt with its own success.
            path = Path(os.environ["RELAX_RESOURCE_RELEASE_PATH"])
            try:
                with path.open("x"):
                    os.chmod(path, 0o600)
            except FileExistsError as error:
                raise RuntimeError("Session resource proof requires exactly one Environment owner") from error
            self._publish("unknown")

    @classmethod
    def for_environment(cls) -> "ResourceReleaseGuard":
        """Claim the entry-point guard before any physical environment
        start."""
        guard = _session_resource_guard.get()
        if guard is None:
            return cls()
        if guard._environment_claimed:
            raise RuntimeError("Session resource proof requires exactly one Environment owner")
        guard._environment_claimed = True
        return guard

    def before_start(self) -> None:
        if not self.required:
            return
        if self.finished or not self.attempt_closed:
            raise RuntimeError("Previous Apptainer attempt has unconfirmed task resources; retry prohibited")
        self.started = True
        self.attempt_closed = False
        self.supervisor_exit_confirmed = False
        self.supervisor_pid = None
        self.supervisor_cleanup = None
        self.attempt_nonce = secrets.token_hex(24)
        self._publish("unknown")

    def supervisor_environment(self) -> dict[str, str] | None:
        if not self.required:
            return None
        if self.attempt_nonce is None:
            raise RuntimeError("Resource attempt must begin before spawning its supervisor")
        return {**os.environ, "RELAX_RESOURCE_RELEASE_ATTEMPT": self.attempt_nonce}

    def supervisor_reaped(self) -> bool:
        if self.supervisor_pid is None or self.attempt_nonce is None:
            return False
        try:
            path = Path(os.environ["RELAX_RESOURCE_RELEASE_PATH"]).with_suffix(".supervisor.json")
            return json.loads(path.read_text()) == {
                "schema": 1,
                "session_id": os.environ["RELAX_SESSION_ID"],
                "nonce": os.environ["RELAX_RESOURCE_RELEASE_NONCE"],
                "attempt": self.attempt_nonce,
                "pid": self.supervisor_pid,
                "children_reaped": True,
            }
        except (OSError, KeyError, ValueError):
            return False

    def after_stop(self, *, supervisor_exited: bool) -> None:
        if self.required and self.started and not self.attempt_closed:
            self.supervisor_exit_confirmed |= supervisor_exited is True
            self.attempt_closed = self.supervisor_exit_confirmed and self.supervisor_reaped()
            if not self.attempt_closed:
                raise RuntimeError(
                    f"Apptainer supervisor resource release remains unconfirmed: {self.supervisor_pid}; "
                    f"supervisor_exited={self.supervisor_exit_confirmed}"
                )

    async def wait_after_stop(self, *, supervisor_exited: bool) -> None:
        # The supervisor publishes only after waitpid reports ECHILD. Its
        # identity-bound receipt is written before the owner can observe exit.
        try:
            self.after_stop(supervisor_exited=supervisor_exited)
        except RuntimeError:
            self._record_unknown(self.supervisor_exit_confirmed)
            raise

    def _record_unknown(self, supervisor_exited: bool) -> None:
        try:
            path = Path(os.environ["RELAX_RESOURCE_RELEASE_PATH"]).with_suffix(".diagnostic.json")
            data = {
                "supervisor_exited": supervisor_exited,
                "started": self.started,
                "supervisor_pid": self.supervisor_pid,
                "children_reaped": self.supervisor_reaped(),
                "supervisor_process": dict(self.supervisor_cleanup) if self.supervisor_cleanup else None,
            }
            encoded = json.dumps(data, ensure_ascii=False)
            detail = data["supervisor_process"]
            # IPC reads at most 16 Ki characters. Escaped control characters in
            # a bounded log tail can otherwise exceed that limit by themselves.
            while len(encoded) > 16000 and detail and detail.get("server_log_tail"):
                tail = detail["server_log_tail"]
                detail["server_log_tail"] = tail[len(tail) // 2 + 1 :]
                detail["server_log_tail_truncated"] = True
                encoded = json.dumps(data, ensure_ascii=False)
            if len(encoded) > 16000:
                data["supervisor_process"] = {"diagnostic_truncated": True}
                encoded = json.dumps(data, ensure_ascii=False)
            path.write_text(encoded)
        except (OSError, KeyError):
            pass  # Diagnostics cannot turn an unknown release into success.

    def finish(self) -> None:
        if self.required and not self._finish_published:
            # Called only from permanent Environment.stop, never between retries.
            self.finished = True
            if not self.attempt_closed:
                self._record_unknown(self.supervisor_exit_confirmed)
            self._publish("released" if self.attempt_closed else "unknown")
            self._finish_published = True

    def _publish(self, status: str) -> None:
        path = Path(os.environ["RELAX_RESOURCE_RELEASE_PATH"])
        data = {
            "schema": 1,
            "session_id": os.environ["RELAX_SESSION_ID"],
            "nonce": os.environ["RELAX_RESOURCE_RELEASE_NONCE"],
            "status": status,
        }
        pool_proof = os.environ.get("HARBOR_SESSION_POOL_RELEASE_PATH")
        # Persist the pool's independent copy before Launcher may acknowledge
        # the Session receipt and remove its directory.
        for target_path in (*((Path(pool_proof),) if pool_proof else ()), path):
            temporary = target_path.with_suffix(".tmp")
            with temporary.open("w") as target:
                os.chmod(temporary, 0o600)
                json.dump(data, target)
            temporary.replace(target_path)


_session_resource_guard: ContextVar[ResourceReleaseGuard | None] = ContextVar("harbor-resource-guard", default=None)


@contextmanager
def session_resource_release() -> Iterator[None]:
    """Own never-started proof until the single Environment claims this
    guard."""
    guard = ResourceReleaseGuard()
    if not guard.required:
        yield
        return
    token = _session_resource_guard.set(guard)
    try:
        yield
    finally:
        try:
            guard.finish()
        finally:
            _session_resource_guard.reset(token)
