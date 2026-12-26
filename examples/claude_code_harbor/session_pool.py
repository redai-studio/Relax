# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Node-local Harbor execution slots, independent of logical sample Groups."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import secrets
import stat
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator


logger = get_logger(__name__)

_QUARANTINE_SECONDS = 60.0


def _process_identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, IndexError):
        return None


def _released(owner: dict[str, Any]) -> bool:
    try:
        return json.loads(Path(owner.get("release_proof_path", owner["resource_path"])).read_text()) == {
            "schema": 1,
            "session_id": owner["session_id"],
            "nonce": owner["resource_nonce"],
            "status": "released",
        }
    except (OSError, ValueError, KeyError):
        return False


def _owner_exited(owner: dict[str, Any]) -> bool:
    pid, starttime = owner.get("pid"), owner.get("starttime")
    if type(pid) is not int or pid <= 0 or not isinstance(starttime, str) or not starttime.isdecimal():
        return False
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0] == "Z" or fields[19] != starttime
    except FileNotFoundError:
        return True
    except (OSError, IndexError):
        return False  # An unreadable identity is not evidence of owner exit.


class SessionLease:
    def __init__(self, pool: "SessionPool", index: int, fd: int, owner: dict[str, Any]) -> None:
        self.pool = pool
        self.index = index
        self.fd = fd
        self.owner = owner
        self.armed = False

    def arm(self) -> dict[str, str]:
        """Require the existing Environment to prove physical release."""
        with self.pool._locked_state() as state:
            owner = state["slots"].get(str(self.index))
            if owner is None or owner["token"] != self.owner["token"]:
                raise RuntimeError("Harbor Session slot ownership changed")
            owner["armed"] = True
        self.armed = True
        return {
            "RELAX_REQUIRE_RESOURCE_RELEASE": "1",
            "RELAX_RESOURCE_RELEASE_PATH": self.owner["resource_path"],
            "RELAX_RESOURCE_RELEASE_NONCE": self.owner["resource_nonce"],
            "HARBOR_SESSION_POOL_RELEASE_PATH": self.owner["release_proof_path"],
        }

    def release(self) -> None:
        if self.fd < 0:
            return
        cleared = False
        try:
            with self.pool._locked_state() as state:
                owner = state["slots"].get(str(self.index))
                if owner is None or owner["token"] != self.owner["token"]:
                    raise RuntimeError("Harbor Session slot ownership changed")
                if not owner["armed"] or _released(owner):
                    del state["slots"][str(self.index)]
                    cleared = True
                else:
                    owner.setdefault("quarantined_at_monotonic", time.monotonic())
                    # Keep the unknown receipt. A later claim may expire only
                    # the pool debit after 60s, owner exit and an available lock.
                    logger.warning(
                        "Harbor Session slot quarantined: session_id=%s slot=%s resource_path=%s",
                        owner["session_id"],
                        self.index,
                        owner["resource_path"],
                    )
            if cleared:
                self.pool._remove_release_proof(self.owner)
        except (OSError, ValueError, RuntimeError):
            # Cleanup failure must not invalidate an already published agent result.
            logger.warning("Harbor Session slot cleanup remains unconfirmed", exc_info=True)
        finally:
            os.close(self.fd)
            self.fd = -1


class SessionPool:
    """FIFO physical execution admission shared by all agent processes on a
    node.

    Stable flock files hold live slots. Unknown dead-owner debits expire after
    60s with an audit record; this is not physical resource-release proof.
    Train and Eval use the same pool; logical Group assembly remains in Relax.
    """

    def __init__(self, cache_root: Path, scope: str, capacity: int) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("Harbor Session capacity must be a positive integer")
        if not scope or len(scope) > 512:
            raise ValueError("Harbor Session pool needs a bounded, nonempty run scope")
        self.scope = scope
        self.capacity = capacity
        self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.directory = cache_root.resolve() / "session-pools" / hashlib.sha256(scope.encode()).hexdigest()[:32]
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise RuntimeError("Harbor Session pool directory must be private to its owner")
        with self._locked_state():
            pass

    @classmethod
    def from_environment(cls) -> "SessionPool | None":
        raw = os.environ.get("HARBOR_SESSION_CAPACITY_PER_NODE", "0")
        if not raw.isascii() or not raw.isdecimal():
            raise ValueError("HARBOR_SESSION_CAPACITY_PER_NODE must be a nonnegative integer")
        capacity = int(raw)
        if capacity == 0:
            return None
        return cls(
            Path(os.environ["HARBOR_SIF_CACHE_ROOT"]),
            os.environ["HARBOR_SESSION_POOL_SCOPE"],
            capacity,
        )

    @contextmanager
    def _locked_state(self) -> Iterator[dict[str, Any]]:
        fd = os.open(self.directory / "pool.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            path = self.directory / "state.json"
            if path.is_symlink():
                raise RuntimeError("Harbor Session pool state cannot be a symlink")
            if path.exists():
                state = json.loads(path.read_text())
            else:
                state = {
                    "schema": 1,
                    "scope": self.scope,
                    "boot_id": self.boot_id,
                    "capacity": self.capacity,
                    "next_ticket": 0,
                    "pending": {},
                    "slots": {},
                }
            if (
                state.get("schema") != 1
                or state.get("scope") != self.scope
                or state.get("boot_id") != self.boot_id
                or state.get("capacity") != self.capacity
            ):
                raise RuntimeError("Harbor Session pool scope, boot or capacity differs")
            before = json.dumps(state, sort_keys=True)
            yield state
            encoded = json.dumps(state, sort_keys=True)
            if not path.exists() or encoded != before:
                temporary = self.directory / f".state-{os.getpid()}-{secrets.token_hex(8)}"
                try:
                    with temporary.open("x") as output:
                        temporary.chmod(0o600)
                        output.write(encoded + "\n")
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
        finally:
            os.close(fd)

    def _enqueue(self, session_id: str, session_dir: Path) -> tuple[str, dict[str, Any]]:
        token = secrets.token_hex(24)
        if os.environ.get("RELAX_REQUIRE_RESOURCE_RELEASE") == "1":
            resource_path = Path(os.environ["RELAX_RESOURCE_RELEASE_PATH"]).resolve()
            resource_nonce = os.environ["RELAX_RESOURCE_RELEASE_NONCE"]
        else:
            resource_path = session_dir.resolve() / f"harbor-pool-resource-{token}.json"
            resource_nonce = secrets.token_hex(24)
        owner = {
            "session_id": session_id,
            "token": token,
            "pid": os.getpid(),
            "starttime": _process_identity(os.getpid()),
            "resource_path": str(resource_path),
            "resource_nonce": resource_nonce,
            # Launcher GC owns session_dir. Recovery proof must outlive it until
            # the persistent pool debit has been cleared.
            "release_proof_path": str(self.directory / f"release-{token}.json"),
            "armed": False,
        }
        with self._locked_state() as state:
            owners = (*state["pending"].values(), *state["slots"].values())
            if any(item["session_id"] == session_id for item in owners):
                raise RuntimeError("Harbor Session already has a pending or active slot")
            ticket = str(state["next_ticket"])
            state["next_ticket"] += 1
            state["pending"][ticket] = owner
        return ticket, owner

    def _expire_quarantined(self, state: dict[str, Any]) -> None:
        # Caller holds pool.lock. Probe every retained slot so an earlier free
        # slot cannot indefinitely hide an expired debit at a higher index.
        now = time.monotonic()
        for index, old in list(state["slots"].items()):
            if not old["armed"]:
                continue
            fd = os.open(self.directory / f"slot-{index}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if _released(old):
                    continue
                started = old.get("quarantined_at_monotonic")
                if type(started) not in (int, float) or not 0 <= started <= now:
                    # Legacy records start a full grace period at first sight.
                    old["quarantined_at_monotonic"] = now
                    continue
                if now - started < _QUARANTINE_SECONDS or not _owner_exited(old):
                    continue
                # Commit the audit and debit removal in the same state update.
                # Retain the original unknown proof for forensic inspection.
                state.setdefault("forced_reclaims", []).append(
                    {
                        "slot": index,
                        "owner": dict(old),
                        "at_monotonic": now,
                        "at_unix": time.time(),
                        "reason": "quarantine_60s_owner_exited_lock_free",
                        "physical_release_confirmed": False,
                    }
                )
                del state["slots"][index]
                logger.warning(
                    "Harbor Session slot forcibly reclaimed after quarantine: session_id=%s slot=%s; "
                    "physical release remains unconfirmed",
                    old["session_id"],
                    index,
                )
            finally:
                os.close(fd)

    def _try_grant(self, ticket: str, owner: dict[str, Any]) -> SessionLease | None:
        lease = None
        old = None
        try:
            with self._locked_state() as state:
                if ticket not in state["pending"]:
                    raise RuntimeError("Harbor Session queue ownership was lost")
                if state["pending"][ticket]["token"] != owner["token"]:
                    raise RuntimeError("Harbor Session queue identity changed")
                # Any valid waiter can expire old debits during a mixed-version
                # rollout. FIFO order still controls which waiter gets a slot.
                self._expire_quarantined(state)
                while state["pending"]:
                    first = min(state["pending"], key=int)
                    waiting = state["pending"][first]
                    if _process_identity(waiting["pid"]) != waiting["starttime"]:
                        del state["pending"][first]
                        continue
                    if first != ticket:
                        return None
                    break
                if ticket not in state["pending"]:
                    raise RuntimeError("Harbor Session queue ownership was lost")
                if state["pending"][ticket]["token"] != owner["token"]:
                    raise RuntimeError("Harbor Session queue identity changed")
                for index in range(self.capacity):
                    fd = os.open(self.directory / f"slot-{index}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        os.close(fd)
                        continue
                    old = state["slots"].get(str(index))
                    if old is not None and old["armed"] and not _released(old):
                        os.close(fd)
                        continue
                    state["slots"][str(index)] = owner
                    del state["pending"][ticket]
                    lease = SessionLease(self, index, fd, owner)
                    break
            if lease is not None and old is not None:
                self._remove_release_proof(old)
            return lease
        except BaseException:
            if lease is not None:
                os.close(lease.fd)
                lease.fd = -1
            raise

    def _remove_release_proof(self, owner: dict[str, Any]) -> None:
        path = owner.get("release_proof_path")
        if path is not None:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                logger.warning("Harbor Session pool receipt GC failed", exc_info=True)

    def _cancel_waiter(self, ticket: str, owner: dict[str, Any]) -> None:
        with self._locked_state() as state:
            current = state["pending"].get(ticket)
            if current is not None and current["token"] == owner["token"]:
                del state["pending"][ticket]

    @asynccontextmanager
    async def acquire(self, session_id: str, session_dir: Path, stop: asyncio.Event) -> AsyncIterator[SessionLease]:
        ticket, owner = self._enqueue(session_id, session_dir)
        lease = None
        try:
            while lease is None:
                if stop.is_set():
                    raise asyncio.CancelledError
                lease = self._try_grant(ticket, owner)
                if lease is None:
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=0.25)
                    except TimeoutError:
                        pass
            logger.info("Harbor Session slot acquired: session_id=%s slot=%s", session_id, lease.index)
            yield lease
        finally:
            if lease is not None:
                lease.release()
            else:
                self._cancel_waiter(ticket, owner)
