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
