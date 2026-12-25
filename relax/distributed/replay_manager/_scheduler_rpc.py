# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Scheduler metadata RPC on the existing registry loop, without Ray drivers.

Only authenticated publishers can dispatch metadata; route bodies still use TQ.
A process shares one locked connection across its bounded publication workers.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import pickle
import secrets
import socket
import struct
from threading import Lock
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


_MAX_MESSAGE = 1 << 20
_MAX_CLIENTS = 512
_METHODS = frozenset(
    {
        "get_connection",
        "begin",
        "reserve_layers",
        "written_layers",
        "finish_publication",
        "abort",
        "claim_media",
        "lookup_media",
        "release_media",
        "abort_media_claim",
        "rollback_acquire",
        "authorize_read",
        "authorize_reads",
        "release_many",
    }
)


def _encode(value: Any, key: bytes) -> bytes:
    payload = pickle.dumps(value, protocol=5)
    if len(payload) > _MAX_MESSAGE:
        raise ValueError("Scheduler metadata exceeds the message limit")
    return struct.pack("!I", len(payload)) + hmac.digest(key, payload, hashlib.sha256) + payload


def _decode(signature: bytes, payload: bytes, key: bytes) -> Any:
    if not hmac.compare_digest(signature, hmac.digest(key, payload, hashlib.sha256)):
        raise PermissionError("Invalid scheduler metadata authentication")
    # Verify the run's private capability before deserializing Python metadata.
    return pickle.loads(payload)


class SchedulerMetadataServer:
    """Dispatch on the registry's own loop so Ray and socket calls share
    state."""

    def __init__(self, run: str, invoke: Callable[..., Awaitable[Any]]) -> None:
        self.run, self.invoke = run, invoke
        self.key = secrets.token_bytes(32)
        self.server = None
        self.clients: dict[asyncio.Task, asyncio.StreamWriter] = {}
        self.closing = False

    async def start(self, host: str) -> dict[str, Any]:
        self.server = await asyncio.start_server(self._serve, host, 0, limit=_MAX_MESSAGE + 36)
        return {"run": self.run, "host": host, "port": self.server.sockets[0].getsockname()[1], "key": self.key.hex()}

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if self.closing or len(self.clients) >= _MAX_CLIENTS:
            writer.close()
            await writer.wait_closed()
            return
        self.clients[task] = writer
        authenticated = False
        try:
            while not self.closing:
                # Authenticated publishers may idle through model loading/updates.
                header = await asyncio.wait_for(reader.readexactly(4), None if authenticated else 10)
                size = struct.unpack("!I", header)[0]
                if size > _MAX_MESSAGE:
                    raise ValueError("Scheduler metadata exceeds the message limit")
                data = await asyncio.wait_for(reader.readexactly(32 + size), 30)
                run, method, args, kwargs = _decode(data[:32], data[32:], self.key)
                if run != self.run:
                    raise PermissionError("Scheduler metadata belongs to another run")
                authenticated = True
                try:
                    if method not in _METHODS:
                        raise PermissionError("Operation is not available to scheduler publishers")
                    # Do not cancel admitted operations on disconnect. In particular,
                    # a late seal must observe the registry's response-attempt fence.
                    result = await self.invoke(method, args, kwargs)
                    response = (True, result)
                except Exception as error:
                    response = (False, error)
                writer.write(_encode(response, self.key))
                await writer.drain()
        except (
            EOFError,
            OSError,
            ValueError,
            TypeError,
            TimeoutError,
            asyncio.IncompleteReadError,
            pickle.UnpicklingError,
        ):
            pass  # Lost replies are ambiguous: the client never retries mutations here.
        finally:
            self.clients.pop(task, None)
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def close(self) -> None:
        self.closing = True
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        pending = tuple(self.clients)
        for writer in tuple(self.clients.values()):
            writer.close()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


class SchedulerMetadataClient:
    """One lazy TCP connection; no Ray runtime, worker, or background
    thread."""

    def __init__(self, endpoint: dict[str, Any], run: str, *, timeout: float = 300) -> None:
        if endpoint["run"] != run:
            raise ValueError("Scheduler metadata belongs to another run")
        self.run = run
        self.address = endpoint["host"], endpoint["port"]
        self.key = bytes.fromhex(endpoint["key"])
        if len(self.key) != 32:
            raise ValueError("Invalid scheduler metadata capability")
        self.timeout = timeout
        self._pid = os.getpid()
        self._lock = Lock()
        self._socket = None
        self._closed = False

    def _read(self, count: int) -> bytes:
        data = bytearray()
        while len(data) < count:
            block = self._socket.recv(count - len(data))
            if not block:
                raise ConnectionError("Replay registry closed the metadata connection")
            data.extend(block)
        return bytes(data)

    def invoke(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if os.getpid() != self._pid:
            raise RuntimeError("Scheduler metadata client cannot be inherited across fork")
        request = _encode((self.run, method, args, kwargs), self.key)
        with self._lock:
            if self._closed:
                raise RuntimeError("Scheduler metadata client is closed")
            try:
                if self._socket is None:
                    self._socket = socket.create_connection(self.address, timeout=self.timeout)
                    self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._socket.sendall(request)
                size = struct.unpack("!I", self._read(4))[0]
                if size > _MAX_MESSAGE:
                    raise ValueError("Scheduler metadata exceeds the message limit")
                signature = self._read(32)
                success, result = _decode(signature, self._read(size), self.key)
            except BaseException:
                if self._socket is not None:
                    self._socket.close()
                    self._socket = None
                raise
            if not success:
                raise result
            return result

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._socket is not None:
                self._socket.close()
                self._socket = None
