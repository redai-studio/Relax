# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from relax.engine.inference.types import (
    LifecycleState,
    ModelSnapshot,
    ReplicaSnapshot,
    Role,
    RoleSnapshot,
    RoutingSpec,
)


def _snapshot(*, router_url: str | None = None, topology_revision: int = 0, direct: bool = False) -> RoleSnapshot:
    replica = ReplicaSnapshot("teacher/replica-0", LifecycleState.READY, "http://teacher-0", direct_eligible=direct)
    return RoleSnapshot(
        role=Role.TEACHER,
        manager_epoch="epoch-a",
        topology_revision=topology_revision,
        models=(ModelSnapshot("teacher", (replica,), router_url, LifecycleState.READY, True),),
        routing=RoutingSpec(default_model="teacher"),
    )


@pytest.mark.parametrize("url", ["http://router:3000", "http://[::1]:3001"])
def test_legacy_projection_exposes_liveness_without_router_or_admission(url):
    from dataclasses import replace

    snapshot = _snapshot(router_url=url)
    model = snapshot.models[0]
    sleeping = replace(model.replicas[0], state=LifecycleState.SLEEPING)
    dead = replace(model.replicas[0], engine_id="dead", state=LifecycleState.DEAD)
    snapshot = replace(snapshot, models=(replace(model, replicas=(sleeping, dead)),))
    active = snapshot.to_legacy_dict("active")
    projected = active["models"]["teacher"]
    assert (projected["router_ip"], projected["router_port"]) == (None, None)
    assert projected["engine_groups"][0]["engines"][0]["status"] == "active"
    assert active["total_engines"] == snapshot.to_legacy_dict("dead")["total_engines"] == 1
