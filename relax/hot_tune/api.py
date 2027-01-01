# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One job-scoped endpoint that survives replacement of a managed
deployment."""

from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from ray import serve
from ray.exceptions import RayError
from ray.serve.exceptions import RayServeException

from relax.hot_tune.control import UpdateControl, load_or_create_token, require_benchmark
from relax.hot_tune.lifecycle import LIFECYCLE_PREFIX
from relax.hot_tune.megatron.control import MegatronControl
from relax.hot_tune.megatron.state import GROUP_TARGETS, TOPOLOGY_TARGET
from relax.hot_tune.mode import HotTuneConfig
from relax.hot_tune.protocol import RECONFIGURE_TARGET
from relax.hot_tune.trial import validate_trial
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
app = FastAPI()


@serve.deployment
@serve.ingress(app)
class HotTuneControl:
    def __init__(
        self,
        settings: HotTuneConfig,
        roles: list[str],
        recovery: Any,
    ) -> None:
        directory, mode, rollout = settings.directory, settings.mode, settings.rollout
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.auth = UpdateControl(directory, load_or_create_token(directory, mode), mode=mode)
        self.sft_topology = settings.sft_topology
        self.actor_replay = settings.actor_replay
        self.roles = roles
        self.recovery = recovery
        self.updates = {}
        if rollout:
            self.updates["rollout"] = UpdateControl(
                rollout,
                mode=mode,
                rollout=settings,
                inbox=rollout / "artifacts" if "rollout" in settings.operator_roles else None,
            )
        if settings.sft_directory:
            self.updates["actor"] = MegatronControl(
                settings.sft_directory, mode=mode, trial_validator=validate_trial, inbox=settings.sft_inbox
            )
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

    def _control(self, role: str) -> UpdateControl:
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
            result.setdefault("targets", {})
            if role != "actor" or not self.actor_replay:
                result["targets"]["role.lifecycle"] = ["stop", "start"]
            if fields := result.pop("reconfigure_fields", None):
                result["targets"][RECONFIGURE_TARGET] = {"fields": fields, "rebuild": [role]}
            if role == "actor" and "layout" in result:
                result["targets"][TOPOLOGY_TARGET] = {"level": 3, "rebuild": ["actor"]}
        return self.updates.get(role, self.auth).snapshot(result)

    def _training(self, authorization: str | None) -> MegatronControl:
        self.auth.authorize(authorization)
        require_benchmark(self.auth.mode)
        return self._control("actor")

    @app.post("/roles/actor/profiles", status_code=202)
    async def profile(self, body: dict, authorization: str | None = Header(None)) -> dict:
        response = self._training(authorization).schedule_profile(body)
        return await self._followup("actor", response)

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

    async def _followup(self, role: str, response: dict, *, plan: bool = False) -> dict:
        if self.sft_topology and role == "actor":
            try:
                await serve.get_app_handle("actor").sft_followup.remote(response["id"] if plan else None)
            except (RayError, RayServeException, RuntimeError):
                # Admission is durable. Keep the ID even if the live notification fails.
                logger.warning("Cannot notify Actor of queued SFT request %s", response["id"], exc_info=True)
                return dict(response, warning="Actor notification failed. Check the request status before retrying.")
        return response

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
        if (role in ("actor", "actor_fwd") and role not in self.updates) or target == TOPOLOGY_TARGET:
            require_benchmark(self.auth.mode)
        if target == "role.lifecycle" or (target in GROUP_TARGETS and not (self.sft_topology and role == "actor")):
            return await self._lifecycle(role, "plan", body, idempotency_key)
        response = self._control(role).plan(body, idempotency_key)
        if role == "rollout":
            manager = await serve.get_app_handle("rollout").get_rollout_manager.remote()
            await manager.plan_rollout_update.remote(response["id"])
        elif target in GROUP_TARGETS:
            return await self._followup(role, response, plan=True)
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
        if str(body.get("plan_id")).startswith(LIFECYCLE_PREFIX):
            return await self._lifecycle(role, "apply", body, idempotency_key)
        return await self._followup(role, self._control(role).apply(body, idempotency_key))

    @app.get("/roles/{role}/updates/{identifier}")
    async def status(self, role: str, identifier: str, authorization: str | None = Header(None)) -> dict:
        self.auth.authorize(authorization)
        if identifier.startswith(LIFECYCLE_PREFIX):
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
        if identifier.startswith(LIFECYCLE_PREFIX):
            return await self._lifecycle(role, "rollback", dict(body, id=identifier), idempotency_key)
        return await self._followup(role, self._control(role).rollback(identifier, body, idempotency_key))


def deploy_hot_tune(config: Any, roles: list[str], recovery: Any) -> None:
    from relax.core.node_group_affinity import with_control_plane_affinity

    deployment = HotTuneControl.options(ray_actor_options=with_control_plane_affinity(config, {"num_cpus": 0}))
    serve.run(
        deployment.bind(config._hot_tune, roles, recovery),
        name="hot_tune",
        route_prefix="/hot-tune",
    )
