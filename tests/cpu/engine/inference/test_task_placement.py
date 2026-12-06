# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest

from relax.engine.inference.placement import PlacementPlanner, ProbedPlacementGroup
from relax.engine.inference.types import Role


@pytest.mark.parametrize(
    "genrm_phase,genrm_offset,teacher_phase,valid",
    [
        ("genrm", 0, "teacher", True),
        ("inference", 0, "teacher", False),
        ("inference", 2, "teacher", True),
        ("inference", 2, "inference", False),
    ],
)
def test_task_placement_checks_physical_overlap(monkeypatch, genrm_phase, genrm_offset, teacher_phase, valid):
    from relax.distributed.ray import rollout

    args = SimpleNamespace(num_gpus_per_node=4)
    group = SimpleNamespace(worker_type="regular", num_gpus=2, num_gpus_per_engine=2)
    model = SimpleNamespace(name="policy", resolve=lambda args: None, engine_groups=[group])
    monkeypatch.setattr(rollout, "_resolve_sglang_config", lambda args: SimpleNamespace(models=[model]))
    binding = ProbedPlacementGroup(object(), list(range(4)), list(range(4)), ("node",) * 4)
    planner = PlacementPlanner(binding, args.num_gpus_per_node)
    planner.plan_rollout(args)

    def plan_static_roles():
        planner.plan(Role.GENRM, "judge", genrm_offset, 2, 2, genrm_phase)
        planner.plan(Role.TEACHER, "teacher", 2, 2, 2, teacher_phase)

    if valid:
        plan_static_roles()
    else:
        with pytest.raises(ValueError, match="overlap"):
            plan_static_roles()


def test_shared_binding_requires_controller_ownership_and_probed_devices():
    pg = object()
    binding = ProbedPlacementGroup(pg, [0], [1], ("node-a",), (0,))
    planner = PlacementPlanner(binding, 1)
    with pytest.raises(ValueError, match="borrow"):
        planner.check_borrowed_binding(binding, owned=True)
    with pytest.raises(ValueError, match="physical|binding"):
        planner.check_borrowed_binding(ProbedPlacementGroup(pg, [0], [1], ("node-b",), (0,)), owned=False)
