# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Prevent a delayed GenRM POST from entering a recovered SGLang replica."""

from fastapi import Body, FastAPI
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send


# Never evict a sealed ID while the server is running. Retire the replica
# instead if it exceeds this bound.
_MAX_SEALED = 4096


class GenRMFence:
    """One event loop owns admission and fencing on a single HTTP worker."""

    def __init__(self, app: FastAPI) -> None:
        self.sealed: set[str] = set()
        self.active: set[str] = set()
        app.add_middleware(self.middleware)
        app.post("/relax_genrm_fence")(self.fence)

    async def fence(self, rids: list[str] = Body(embed=True)) -> dict[str, bool]:
        if len(self.sealed) + len(set(rids) - self.sealed) > _MAX_SEALED:
            return {"sealed": False, "idle": False}
        self.sealed.update(rids)
        return {"sealed": True, "idle": self.active.isdisjoint(rids)}

    def middleware(self, app: ASGIApp) -> ASGIApp:
        async def guard(scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] != "http" or scope["path"] not in {"/generate", "/v1/chat/completions"}:
                return await app(scope, receive, send)
            # Use a header so we can close admission before even reading the body.
            rid = dict(scope["headers"]).get(b"x-relax-genrm-rid", b"").decode("latin-1")
            if not rid:  # Server warmup and health probes do not hold a lease.
                return await app(scope, receive, send)
            if rid in self.sealed or rid in self.active:
                return await Response(status_code=409)(scope, receive, send)
            self.active.add(rid)
            try:
                await app(scope, receive, send)
            finally:
                self.active.remove(rid)

        return guard


def install_genrm_fence() -> None:
    # Only register the management route where SGLang can enforce admin auth.
    # Unsupported servers return 404 and follow the existing retirement path.
    try:
        from sglang.srt.entrypoints.http_server import app
        from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel
    except ImportError:
        return

    AUTH_LEVELS["/relax_genrm_fence"] = AuthLevel.ADMIN_FORCE
    GenRMFence(app)
