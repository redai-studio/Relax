# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Pure selection shared by the Gateway and direct discovery clients.

Gateway callers must perform selection under Manager admission, not dispatch
from a previously observed snapshot. No function here sends or retries
requests.
"""

from relax.engine.inference.types import (
    LifecycleState,
    ModelSnapshot,
    Role,
    RoleSnapshot,
    RouteTarget,
)


AdmissionRequest = tuple[str, str | None, str | None, int, str | None]
AdmissionResult = tuple[str, str, bool, str]


class RoutingError(ValueError):
    def __init__(self, code: str, message: str, status_code: int, model_id: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.model_id = model_id

    def __reduce__(self) -> tuple:
        return type(self), (self.code, str(self), self.status_code, self.model_id)


def resolve_model(snapshot: RoleSnapshot, *, model: str | None = None, route_key: str | None = None) -> ModelSnapshot:
    """Resolve explicit model, then route key mapping, then the default model.

    GenRM rejects unknown route keys and requires a selector for multiple
    judges. Other roles may fall back to their default model.

    OpenAI clients send the served model's real name (e.g. "Qwen3-8B"), which
    the router used to accept. A single-model role keeps serving it through
    its default model; only a multi-model role must be named exactly.
    """
    if snapshot.role is Role.GENRM:
        routes = dict(snapshot.routing.route_key_to_model)
        if route_key is not None and (not isinstance(route_key, str) or route_key not in routes):
            raise RoutingError(
                "unknown_route", f"No GenRM model configured for route key {route_key!r}", status_code=400
            )
        if model is None and route_key is None and len(snapshot.models) > 1:
            raise RoutingError("model_required", "Select a GenRM model or route_key", status_code=400)

    selected = model
    if (
        selected is not None
        and len(snapshot.models) == 1
        and snapshot.routing.default_model is not None
        and selected != snapshot.models[0].model_id
    ):
        selected = None
    if selected is None and route_key is not None:
        selected = dict(snapshot.routing.route_key_to_model).get(route_key)
    if selected is None:
        selected = snapshot.routing.default_model
    if selected is None:
        if route_key is not None:
            raise RoutingError("unknown_route", f"No model configured for route key {route_key!r}", status_code=400)
        raise RoutingError("model_required", "No model or default model selected", status_code=400)
    for candidate in snapshot.models:
        if candidate.model_id == selected:
            return candidate
    raise RoutingError("unknown_model", f"Unknown model {selected!r}", status_code=400, model_id=selected)


def _direct_urls(model: ModelSnapshot) -> tuple[str, ...]:
    return tuple(
        replica.base_url
        for replica in model.replicas
        if replica.direct_eligible and replica.state == LifecycleState.READY and replica.base_url
    )


def select_target(model: ModelSnapshot, *, cursor: int = 0, direct_urls: tuple[str, ...] | None = None) -> RouteTarget:
    """Select the model's Router, or else a READY direct-eligible replica.

    A Router-routed model publishes a Router URL and no direct-eligible
    replica; a direct-routed model the reverse. ``cursor`` rotates among the
    eligible replicas and is ignored for a Router.
    """
    if cursor < 0:
        raise RoutingError("invalid_cursor", "Round-robin cursor must be non-negative", status_code=400)
    if not model.admission or model.state != LifecycleState.READY:
        raise RoutingError("unavailable", "Model is not accepting requests", status_code=503, model_id=model.model_id)
    if model.router_url:
        return RouteTarget(model_id=model.model_id, base_url=model.router_url)
    eligible = _direct_urls(model) if direct_urls is None else direct_urls
    if not eligible:
        raise RoutingError(
            "unavailable", "Model has no Router or direct replica", status_code=503, model_id=model.model_id
        )
    return RouteTarget(model_id=model.model_id, base_url=eligible[cursor % len(eligible)])


class AdmissionRoutes:
    """Routing indexes for one freshly observed batch."""

    def __init__(self, snapshot: RoleSnapshot) -> None:
        self.snapshot = snapshot
        self.models = {model.model_id: model for model in snapshot.models}
        self._direct: dict[str, tuple[str, ...]] = {}
        self._by_url: dict[str, ModelSnapshot] | None = None

    def select(
        self, model: str | None, route_key: str | None, cursor: int, target: str | None
    ) -> tuple[ModelSnapshot, str, bool]:
        selected = None
        if target is not None:
            if self._by_url is None:
                self._by_url = {}
                for candidate in self.snapshot.models:
                    self._by_url.setdefault((candidate.router_url or "").rstrip("/"), candidate)
                    for replica in candidate.replicas:
                        self._by_url.setdefault((replica.base_url or "").rstrip("/"), candidate)
            selected = self._by_url.get(target)
        if selected is None:
            selected = resolve_model(self.snapshot, model=model, route_key=route_key)

        router_url = (selected.router_url or "").rstrip("/")
        if target is not None and self.snapshot.role is Role.ROLLOUT:
            if not selected.admission:
                raise RoutingError(
                    "unavailable", "Inference request is not admitted", status_code=503, model_id=selected.model_id
                )
            return selected, target, target == router_url

        direct_urls = None
        if not selected.router_url:
            if selected.model_id not in self._direct:
                self._direct[selected.model_id] = _direct_urls(selected)
            direct_urls = self._direct[selected.model_id]
        chosen = select_target(selected, cursor=cursor, direct_urls=direct_urls).base_url.rstrip("/")
        return selected, chosen, chosen == router_url
