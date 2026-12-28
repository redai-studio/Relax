# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Independent communication-group policy and per-step offload contracts."""

from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.backends.megatron.weight_update.train_offload import configure_train_process_group_retention


def _agreement_worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        args = SimpleNamespace(
            colocate=True, offload_train=True, keep_train_process_groups=False, fully_async=False, hybrid=False
        )
        offloader = SimpleNamespace(uses_tms=rank == 0)
        group = dist.group.WORLD

        assert configure_train_process_group_retention(args, offloader, group) is False

        args.keep_train_process_groups = True
        # A rejection on just one rank must reach both ranks.
        with pytest.raises(ValueError, match="--selective-offload"):
            configure_train_process_group_retention(args, offloader, group)
        offloader.uses_tms = False
        args.moe_megakernel_backend = "mok" if rank == 0 else None
        with pytest.raises(ValueError, match="MoK is unsupported"):
            configure_train_process_group_retention(args, offloader, group)
        args.moe_megakernel_backend = None
        assert configure_train_process_group_retention(args, offloader, group) is True

        args.keep_train_process_groups = rank == 0
        with pytest.raises(ValueError, match="Actor ranks disagree"):
            configure_train_process_group_retention(args, offloader, group)
    finally:
        dist.destroy_process_group()


def test_train_group_policy_agrees_before_offload(tmp_path: Path) -> None:
    mp.spawn(_agreement_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2, join=True)


def test_actor_preserves_groups_across_per_step_offload_and_weight_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("megatron.core")
    from relax.backends.megatron import actor as module

    actor = object.__new__(module.MegatronTrainRayActor)
    actor.args = SimpleNamespace(
        debug_train_only=False,
        debug_rollout_only=False,
        offload_train=True,
        offload_rollout=False,
        use_fault_tolerance=False,
        use_critic=False,
        colocate=True,
        distributed_timeout_minutes=5,
        ci_test=False,
        keep_old_actor=False,
    )
    actor.role = "actor"
    actor._keep_train_process_groups = True
    actor._rollout_engines_connected = True
    actor._flush_resident_sft_parameters = Mock()
    actor._train_state_offloader = SimpleNamespace(uses_tms=False, offload=Mock(), disable_during_update=nullcontext)
    actor.weight_updater = SimpleNamespace(update_weights=Mock())
    actor.rollout_manager = Mock()
    actor.rollout_manager.get_rollout_engines_and_lock.remote.return_value = ([], None, 0, [], [])
    destroy = Mock()
    monkeypatch.setattr(module, "get_gloo_group", lambda: None)
    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module.dist, "barrier", Mock())
    for name in ("clear_memory", "print_memory", "reload_process_groups"):
        monkeypatch.setattr(module, name, Mock())
    monkeypatch.setattr(module, "destroy_process_groups", destroy)

    sleep = module.MegatronTrainRayActor.sleep.__wrapped__
    update_weights = module.MegatronTrainRayActor.update_weights.__wrapped__
    sleep(actor, keep_process_groups=True)
    actor._train_state_offloader.offload.assert_called_once_with()
    destroy.assert_not_called()
    update_weights(actor)
    actor.weight_updater.update_weights.assert_called_once_with()
    destroy.assert_not_called()

    # UltraEP owns symmetric memory across the initial sleep as well.
    actor.args.moe_enable_ultraep = True
    sleep(actor)
    destroy.assert_not_called()
    actor.args.moe_enable_ultraep = False
    sleep(actor)
    destroy.assert_called_once_with(defer_delay=True)
    destroy.reset_mock()
    actor._keep_train_process_groups = False
    update_weights(actor)
    destroy.assert_called_once_with()


@pytest.mark.parametrize(
    ("role", "overrides", "error"),
    [
        ("actor", {}, None),
        ("actor", {"keep_train_process_groups": False}, "keep-train-process-groups"),
        ("actor", {"selective_offload": False}, "selective-offload"),
        ("actor", {"colocate": False}, "colocate"),
        ("actor", {"fully_async": True}, "synchronous"),
        ("actor", {"hybrid": True}, "synchronous"),
        ("critic", {}, "Actor"),
        ("actor", {"use_megatron_fsdp": True}, "Megatron DDP"),
    ],
)
def test_ultraep_train_offload_admission(monkeypatch, role, overrides, error):
    pytest.importorskip("megatron.core")
    from relax.backends.megatron import model

    args = SimpleNamespace(
        moe_use_upcycling=False,
        load="checkpoint",
        moe_enable_ultraep=True,
        use_megatron_fsdp=False,
        offload_train=True,
        colocate=True,
        selective_offload=True,
        keep_train_process_groups=True,
        fully_async=False,
        hybrid=False,
    )
    vars(args).update(overrides)

    # Stop before model construction, which requires a distributed training environment.
    monkeypatch.setattr(model, "configure_nonfinite_guard", Mock(side_effect=RuntimeError("admitted")))
    if error:
        with pytest.raises(ValueError, match=error):
            model.setup_model_and_optimizer(args, role)
        model.configure_nonfinite_guard.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="admitted"):
            model.setup_model_and_optimizer(args, role)
        assert args.moe_enable_ultraep
