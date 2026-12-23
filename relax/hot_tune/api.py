# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One job-scoped endpoint that survives replacement of a managed
deployment."""

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from ray import serve

from relax.hot_tune.control import ArtifactControl, UpdateControl, load_or_create_token, require_benchmark
from relax.hot_tune.megatron.control import MegatronControl
from relax.hot_tune.megatron.state import TOPOLOGY_TARGET, control_directory
from relax.hot_tune.mode import HotTuneConfig
from relax.hot_tune.sft.service import SFTControl
from relax.hot_tune.state import read_json
from relax.hot_tune.trial import validate_trial


app = FastAPI()


@serve.deployment
@serve.ingress(app)
class HotTuneControl:
    def __init__(
        self,
        settings: HotTuneConfig,
        roles: list[str],
        recovery: Any,
        sft: Path | None,
    ) -> None:
        directory, mode, rollout = settings.directory, settings.mode, settings.rollout
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.auth = UpdateControl(directory, load_or_create_token(directory, mode), mode=mode)
        self.roles = roles
        self.recovery = recovery
        self.updates = {}
        if rollout:
            self.updates["rollout"] = ArtifactControl(
                rollout,
                mode=mode,
                concurrency_limit=settings.concurrency_limit,
                inbox=rollout / "artifacts" if "rollout" in settings.operator_roles else None,
            )
        if sft:
            metadata = read_json(sft / "operator-inbox.json") if settings.actor_directory else None
            self.updates["actor"] = SFTControl(sft, mode=mode, inbox=Path(metadata["directory"]) if metadata else None)
        elif settings.actor_directory:
            root = settings.actor_directory
            if (root / "call-sites.json").is_file():
                # The replacement Actor decides which current targets require a trial.
                control = MegatronControl(root, mode=mode, inbox=root / "artifacts", trial_validator=validate_trial)
                self.updates["actor"] = control
                self.updates["actor_fwd"] = control

    async def _lifecycle(self, role: str, action: str, body: dict, key: str | None = None) -> dict:
        if action not in ("snapshot", "status"):
            require_benchmark(self.auth.mode)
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

    def _control(self, role: str) -> ArtifactControl:
        if role not in self.updates:
            raise HTTPException(404, "Online updates unavailable for this role")
        return self.updates[role]

    @app.get("/roles")
    def list_roles(self, authorization: str | None = Header(None)) -> dict:
        self.auth.authorize(authorization)
        return {
            "mode": self.auth.mode.value,
            "roles": sorted(set(self.roles).union(self.updates.keys() - {"actor_fwd"})),
        }

    @app.get("/roles/{role}")
    @app.get("/roles/{role}/updates")
    async def snapshot(self, role: str, authorization: str | None = Header(None)) -> dict:
        self.auth.authorize(authorization)
        result = {}
        if role in self.roles:
            result = await self._lifecycle(role, "snapshot", {})
        if role in self.updates or not result:
            control = self._control(role)
            if role in ("actor", "actor_fwd"):
                result.update(control.job_state.read() or {}, targets=control.call_sites())
            elif result.get("phase", "running") == "running":
                handle = serve.get_app_handle("rollout")
                manager = await handle.get_rollout_manager.remote()
                result.update(await manager.rollout_update_snapshot.remote())
        if role in self.roles:
            result.setdefault("targets", {})["role.lifecycle"] = ["stop", "start"]
            if role == "actor" and "layout" in result:
                result["targets"][TOPOLOGY_TARGET] = {"level": 3, "rebuild": ["actor"]}
        return self.updates.get(role, self.auth).snapshot(result)

    def _training(self, authorization: str | None) -> MegatronControl:
        self.auth.authorize(authorization)
        require_benchmark(self.auth.mode)
        return self._control("actor")

    @app.post("/roles/actor/profiles", status_code=202)
    def profile(self, body: dict, authorization: str | None = Header(None)) -> dict:
        return self._training(authorization).schedule_profile(body)

    @app.get("/roles/actor/profiles/{identifier}")
    def profile_status(self, identifier: str, authorization: str | None = Header(None)) -> dict:
        return self._training(authorization).profile_status(identifier)

    @app.delete("/roles/actor/profiles/{identifier}", status_code=202)
    def cancel_profile(self, identifier: str, authorization: str | None = Header(None)) -> dict:
        return self._training(authorization).cancel_profile(identifier)

    @app.post("/roles/actor/captures", status_code=202)
    def capture(self, body: dict, authorization: str | None = Header(None)) -> dict:
        return self._training(authorization).schedule_capture(body)

    @app.get("/roles/actor/captures/{identifier}")
    def capture_status(self, identifier: str, authorization: str | None = Header(None)) -> dict:
        return self._training(authorization).capture_status(identifier)

    @app.get("/roles/actor/captures/{identifier}/ranks/{rank}")
    def capture_file(self, identifier: str, rank: int, authorization: str | None = Header(None)) -> FileResponse:
        return self._training(authorization).capture_file(identifier, rank)

    @app.post("/roles/{role}/operators/artifacts")
    def register_operator(self, role: str, body: dict, authorization: str | None = Header(None)) -> dict:
        self.auth.authorize(authorization)
        require_benchmark(self.auth.mode)
        return self._control(role).register_artifact(body)

    @app.post("/roles/{role}/updates/plan", status_code=202)
    async def plan(
        self,
        role: str,
        body: dict,
        authorization: str | None = Header(None),
        idempotency_key: str | None = Header(None),
    ) -> dict:
        self.auth.authorize(authorization)
        target = body.get("target")
        if role in ("actor", "actor_fwd") or target == TOPOLOGY_TARGET:
            require_benchmark(self.auth.mode)
        if target == "role.lifecycle" or (role in self.roles and target == TOPOLOGY_TARGET):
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
    async def rollback(
        self,
        role: str,
        identifier: str,
        body: dict,
        authorization: str | None = Header(None),
        idempotency_key: str | None = Header(None),
    ) -> dict:
        self.auth.authorize(authorization)
        if identifier.startswith("life-"):
            return await self._lifecycle(role, "rollback", dict(body, id=identifier), idempotency_key)
        return self._control(role).rollback(identifier, body, idempotency_key)


def deploy_hot_tune(config: Any, roles: list[str], recovery: Any) -> None:
    from relax.core.node_group_affinity import with_control_plane_affinity

    deployment = HotTuneControl.options(ray_actor_options=with_control_plane_affinity(config, {"num_cpus": 0}))
    serve.run(
        deployment.bind(config._hot_tune, roles, recovery, control_directory(config)),
        name="hot_tune",
        route_prefix="/hot-tune",
    )
