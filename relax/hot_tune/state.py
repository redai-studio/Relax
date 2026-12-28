# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import fcntl
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def publish_json(path: Path, value: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, allow_nan=False)
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def request_file(directory: Path, identifier: str, kind: str) -> Path:
    if not re.fullmatch("[0-9a-f]{32}", identifier):
        raise ValueError("invalid update ID")
    return directory / f"{identifier}.{kind}.json"


class JobUpdateState:
    """Publish the active job revision for both topology and rank-local
    changes."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / "state.json"
        self.staged_receipt = directory / "committing.json"

    def read(self) -> dict[str, Any] | None:
        return read_json(self.path)

    @contextmanager
    def locked(self) -> Iterator[None]:
        with (self.directory / "http.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # state.json is the commit point. Finish an interrupted rename before accepting another revision.
            receipt = read_json(self.staged_receipt)
            if receipt is not None:
                if receipt["active_revision"] == self.read()["active_revision"]:
                    self.staged_receipt.replace(request_file(self.directory, receipt["id"], "receipt"))
                else:
                    self.staged_receipt.unlink()
            yield

    def initialize(self) -> None:
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.locked():
            if self.path.exists():
                raise ValueError("Online updates require a fresh job directory")
            publish_json(self.path, {"active_revision": 0, "active_update": None, "closed": False})

    def begin_switch(self, state: dict) -> dict:
        """Publish and return the state owned by the switching executor under the admission lock."""
        switching = dict(state, switching=True)
        publish_json(self.path, switching)
        return switching

    def commit(
        self,
        revision: int,
        receipt: dict,
        *,
        switching: bool = False,
        replayable: bool = False,
        topology: bool = False,
        rollback_of: str | None = None,
        retained_undo: str | None = None,
        recovered: bool = False,
    ) -> int:
        with self.locked():
            state = self.read()
            if (
                state["active_revision"] != revision
                or state.get("closed")
                or bool(state.get("switching")) != switching
            ):
                raise RuntimeError("Update executor no longer owns this revision")
            if rollback_of != receipt["id"]:
                receipt["previous_update"] = state.get("active_update")
                receipt["previous_topology_update"] = bool(state.get("topology_update"))
                receipt["previous_replayable"] = state.get("replayable", receipt["previous_topology_update"])
            if rollback_of is not None:
                if rollback_of != state["active_update"]:
                    raise RuntimeError("Update rollback no longer owns the active update")
                applied = read_json(request_file(self.directory, rollback_of, "receipt"))
                previous = applied["previous_update"]
                previous_topology = applied["previous_topology_update"]
                # Older receipts used the topology flag for any replayable update.
                replayable = applied.get("previous_replayable", previous_topology)
                state.update(
                    active_update=previous,
                    replayable=replayable,
                    topology_update=previous_topology,
                    can_rollback=previous is not None and (replayable or previous == retained_undo),
                )
            elif not recovered:
                state.update(
                    active_update=receipt["id"], topology_update=topology, replayable=replayable, can_rollback=True
                )
            state.update(active_revision=revision + 1, switching=False)
            receipt["active_revision"] = state["active_revision"]
            destination = request_file(self.directory, receipt["id"], "receipt")
            publish_json(self.staged_receipt, receipt)
            publish_json(self.path, state)
            self.staged_receipt.replace(destination)
            return state["active_revision"]

    def close(self, revision: int | None = None, *, switching: bool = False, failure: dict | None = None) -> None:
        """Rollout owns the whole session. Training workers only own a specific revision."""
        with self.locked():
            state = self.read()
            if revision is not None and (
                state["active_revision"] != revision or bool(state.get("switching")) != switching
            ):
                return
            if failure and "id" in failure:
                publish_json(
                    request_file(self.directory, failure["id"], "receipt"),
                    dict(failure, phase="failed", active_revision=state["active_revision"]),
                )
            pending = read_json(self.directory / "pending.json")
            if pending:
                path = request_file(self.directory, pending["id"], "receipt")
                if revision is None and failure and state.get("switching"):
                    publish_json(
                        path,
                        dict(failure, id=pending["id"], phase="failed", active_revision=state["active_revision"]),
                    )
                elif read_json(path) is None:
                    publish_json(
                        path,
                        {
                            "id": pending["id"],
                            "phase": "refused",
                            "active_revision": state["active_revision"],
                            "error": "The update session is closed",
                        },
                    )
            publish_json(self.path, dict(state, closed=True, switching=False))
