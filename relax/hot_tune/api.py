# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One job-scoped endpoint that survives replacement of a managed
deployment."""

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from ray import serve

from relax.hot_tune.control import UpdateControl, load_or_create_token
from relax.hot_tune.sft.service import SFTControl


app = FastAPI()


@serve.deployment
@serve.ingress(app)
class HotTuneControl:
    def __init__(
        self,
        directory: Path,
        roles: list[str],
        recovery: Any,
        rollout: Path | None,
        sft: Path | None,
    ) -> None:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.auth = UpdateControl(directory, load_or_create_token(directory))
        self.roles = roles
        self.recovery = recovery
        self.updates = {}
        if rollout:
            self.updates["rollout"] = UpdateControl(rollout)
        if sft:
            self.updates["actor"] = SFTControl(sft)

    async def _lifecycle(self, role: str, action: str, body: dict, key: str | None = None) -> dict:
        if role not in self.roles:
            raise HTTPException(404, "Role maintenance unavailable")
        try:
            return await self.recovery.lifecycle_request.remote(role, action, body, key)
        except KeyError as exc:
            raise HTTPException(404, "Unknown request") from exc
        except ValueError as exc:
            raise HTTPException(422, str(getattr(exc, "cause", exc))) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(getattr(exc, "cause", exc))) from exc

    def _control(self, role: str) -> UpdateControl:
        if role not in self.updates:
            raise HTTPException(404, "Online updates unavailable for this role")
        return self.updates[role]

    @app.get("/roles")
    def list_roles(self, authorization: str | None = Header(None)) -> dict:
        self.auth.authorize(authorization)
        return {"roles": sorted(set(self.roles).union(self.updates))}

    @app.get("/roles/{role}")
    @app.get("/roles/{role}/updates")
    async def snapshot(self, role: str, authorization: str | None = Header(None)) -> dict:
        self.auth.authorize(authorization)
        result = {}
        if role in self.roles:
            result = await self._lifecycle(role, "snapshot", {})
        if role in self.updates or not result:
            control = self._control(role)
            if role == "actor":
                result.update(control.job_state.read() or {}, targets=control.call_sites())
            elif result.get("phase", "running") == "running":
                handle = serve.get_app_handle("rollout")
                manager = await handle.get_rollout_manager.remote()
                result.update(await manager.rollout_update_snapshot.remote())
        if role in self.roles:
            result.setdefault("targets", {})["role.lifecycle"] = ["stop", "start"]
        return result

    @app.post("/roles/{role}/updates/plan", status_code=202)
    async def plan(
        self,
        role: str,
        body: dict,
        authorization: str | None = Header(None),
        idempotency_key: str | None = Header(None),
    ) -> dict:
        self.auth.authorize(authorization)
        if body.get("target") == "role.lifecycle":
            return await self._lifecycle(role, "plan", body, idempotency_key)
        response = self._control(role).plan(body, idempotency_key)
        if role == "rollout":
            manager = await serve.get_app_handle("rollout").get_rollout_manager.remote()
            await manager.plan_rollout_update.remote(response["id"])
        return response

    @app.post("/roles/{role}/updates", status_code=202)
    async def apply(
        self,
        role: str,
        body: dict,
        authorization: str | None = Header(None),
        idempotency_key: str | None = Header(None),
    ) -> dict:
        self.auth.authorize(authorization)
        if str(body.get("plan_id")).startswith("life-"):
            return await self._lifecycle(role, "apply", body, idempotency_key)
        return self._control(role).apply(body, idempotency_key)

    @app.get("/roles/{role}/updates/{identifier}")
    async def status(self, role: str, identifier: str, authorization: str | None = Header(None)) -> dict:
        self.auth.authorize(authorization)
        if identifier.startswith("life-"):
            return await self._lifecycle(role, "status", {"id": identifier})
        return self._control(role).status(identifier)

    @app.post("/roles/{role}/updates/{identifier}/rollback", status_code=202)
    def rollback(
        self,
        role: str,
        identifier: str,
        body: dict,
        authorization: str | None = Header(None),
        idempotency_key: str | None = Header(None),
    ) -> dict:
        self.auth.authorize(authorization)
        if identifier.startswith("life-"):
            raise HTTPException(409, "Use start with the matching stop_id")
        return self._control(role).rollback(identifier, body, idempotency_key)
