from types import SimpleNamespace

import torch

from relax.backends.fsdp_turbo.train_offload import HostBackups


def test_shared_storage_survives_two_rollouts():
    base = torch.arange(16)
    view = base[3:9]
    storage = view.untyped_storage()
    backups = HostBackups()
    for _ in range(2):
        expected = base.clone()
        backups.offload([storage, base.untyped_storage()])
        assert storage.nbytes() == 0
        backups.restore()
        backups.restore()
        torch.testing.assert_close(base, expected)
        torch.testing.assert_close(view, expected[3:9])
        view.add_(1)


def test_empty_rollout_keeps_training_storage_offloaded(monkeypatch):
    from relax.backends.fsdp_turbo import actor
    from relax.backends.fsdp_turbo.memory_snapshot import TurboTrainMemorySnapshot
    from relax.backends.fsdp_turbo.profiling import TurboTrainProfiler

    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(debug_train_only=False, num_rollout=1, global_batch_size=1, loss_type="policy_loss")
    trainer._manual_gc = None
    trainer._turbo_profiler = TurboTrainProfiler(SimpleNamespace(enabled=False))
    trainer._turbo_memory_snapshot = TurboTrainMemorySnapshot(
        SimpleNamespace(enable=False, mem_info=False, end_step=None), "."
    )
    trainer._dp_size = 1
    trainer._phase_offload = True
    trainer._model_backup = HostBackups()
    trainer._optimizer_backup = HostBackups()
    model, optimizer = torch.ones(8).untyped_storage(), torch.ones(4).untyped_storage()
    trainer._model_backup.offload([model])
    trainer._optimizer_backup.offload([optimizer])
    monkeypatch.setattr(trainer, "all_consumed", lambda *args: True)
    monkeypatch.setattr(actor, "build_data_fields", lambda *args, **kwargs: [])
    monkeypatch.setattr(actor, "get_gloo_group", lambda: None)
    monkeypatch.setattr(actor.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(actor.dist, "all_gather_object", lambda counts, count, group: counts.__setitem__(0, count))

    trainer.train(0)
    assert model.nbytes() == optimizer.nbytes() == 0
    trainer.wake_up()
    assert model.nbytes() == 32 and optimizer.nbytes() == 16
