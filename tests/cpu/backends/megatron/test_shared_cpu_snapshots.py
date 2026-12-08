# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared CPU snapshots must survive external weight loads and history
updates."""

from types import SimpleNamespace

import pytest
import torch

from relax.utils.training import tensor_backper


pytest.importorskip("megatron.core")


@pytest.fixture
def snapshots(monkeypatch):
    # Exercise real CPU storage/copies without allocating CUDA or pinned memory.
    monkeypatch.setattr(tensor_backper, "_PIN_MEMORY", False)
    monkeypatch.setattr(tensor_backper, "_NON_BLOCKING", False)
    monkeypatch.setattr(tensor_backper, "device_module", torch.cpu)
    model = torch.nn.Module()
    model.register_buffer("table", torch.tensor([10.0, 20.0]))
    model.register_buffer("counter", torch.tensor([0.0]))
    model.weight = torch.nn.Parameter(torch.tensor([1.0]))
    model.table.parallel_mode = "column"

    def source():
        yield from model.named_parameters()
        yield from model.named_buffers()

    backuper = tensor_backper.TensorBackuper.create(source, single_tag=None, shared_cpu_buffers=(model.table,))
    for tag in ("actor", "old_actor", "rollout_actor"):
        backuper.backup(tag)
    return model, backuper


@torch.no_grad()
def test_history_shares_only_the_immutable_table(snapshots):
    model, backuper = snapshots
    version = model.table._version
    model.weight.fill_(2)
    model.counter.fill_(1)
    backuper.backup("actor")
    backuper.copy(src_tag="rollout_actor", dst_tag="old_actor")
    backuper.backup("rollout_actor")
    backuper.restore("old_actor")

    torch.testing.assert_close(model.weight, torch.tensor([1.0]))
    torch.testing.assert_close(model.counter, torch.tensor([0.0]))
    torch.testing.assert_close(backuper.get("rollout_actor")["weight"], torch.tensor([2.0]))

    model.weight.fill_(3)
    model.counter.fill_(2)
    backuper.backup("actor")
    backuper.copy(src_tag="rollout_actor", dst_tag="old_actor")
    backuper.backup("rollout_actor")
    backuper.restore("old_actor")
    torch.testing.assert_close(model.weight, torch.tensor([2.0]))
    torch.testing.assert_close(model.counter, torch.tensor([1.0]))
    assert model.table._version == version  # No in-place write, including self-copy.
    for tag in backuper.backup_tags:
        assert backuper.get(tag)["table"].data_ptr() == model.table.data_ptr()
        assert backuper.get(tag)["counter"].data_ptr() != model.counter.data_ptr()


@torch.no_grad()
def test_materialized_tags_remain_independent_after_backup_and_copy(snapshots):
    model, backuper = snapshots
    backuper.materialize_shared_cpu_buffers()
    pointers = {tag: backuper.get(tag)["table"].data_ptr() for tag in backuper.backup_tags}
    assert len(set(pointers.values()) | {model.table.data_ptr()}) == 4
    backuper.materialize_shared_cpu_buffers()
    assert pointers == {tag: backuper.get(tag)["table"].data_ptr() for tag in backuper.backup_tags}
    assert all(backuper.get(tag)["table"].parallel_mode == "column" for tag in backuper.backup_tags)

    model.table.fill_(99)
    backuper.backup("actor")
    backuper.copy(src_tag="actor", dst_tag="old_actor")
    backuper.restore("rollout_actor")
    torch.testing.assert_close(model.table, torch.tensor([10.0, 20.0]))
    backuper.restore("old_actor")
    torch.testing.assert_close(model.table, torch.tensor([99.0, 99.0]))


@pytest.mark.parametrize("dpo,fail", [(False, False), (True, False), (True, True)])
def test_checkpoint_load_preserves_shared_actor_snapshot(monkeypatch, tmp_path, snapshots, dpo, fail):
    from relax.backends.megatron import actor as actor_module

    model, backuper = snapshots
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "config.json").write_text("{}")
    actor = actor_module.MegatronTrainRayActor.__new__(actor_module.MegatronTrainRayActor)
    actor.args = SimpleNamespace(
        load="actor-checkpoint",
        hf_checkpoint=str(reference),
        no_load_optim=False,
        no_load_rng=False,
        finetune=False,
        ref_ckpt_step=None,
        opd_teacher_ckpt_step=None,
        ckpt_step=None,
        non_persistent_ckpt_type=None,
        megatron_to_hf_mode="bridge",
    )
    actor.model = [model]
    actor.weights_backuper = backuper
    actor._active_model_tag = "actor"
    actor._expected_dpo_reference_identity = None
    monkeypatch.setattr(actor, "_assert_dp_reference_digest_equal", lambda digest: None)
    monkeypatch.setattr(actor_module, "named_params_and_buffers", lambda *args, **kwargs: model.state_dict().items())

    def load_checkpoint(*args, **kwargs):
        # Replace only checkpoint I/O; PyTorch performs the actual in-place load.
        model.load_state_dict(
            {"table": torch.tensor([90.0, 91.0]), "counter": torch.tensor([9.0]), "weight": torch.tensor([9.0])}
        )
        if fail:
            raise RuntimeError("interrupted checkpoint load")
        return 0, 0

    monkeypatch.setattr(actor_module, "load_checkpoint", load_checkpoint)
    if fail:
        with pytest.raises(RuntimeError, match="interrupted checkpoint load"):
            actor._rebuild_dpo_reference(str(reference))
    elif dpo:
        actor._rebuild_dpo_reference(str(reference))
    else:
        actor.load_other_checkpoint("ref", str(reference))
        actor._switch_model("actor")

    torch.testing.assert_close(model.table, torch.tensor([10.0, 20.0]))
    torch.testing.assert_close(model.weight, torch.tensor([1.0]))
    torch.testing.assert_close(model.counter, torch.tensor([0.0]))
    assert actor._active_model_tag == "actor"
    assert actor.args.load == "actor-checkpoint"
    if not fail:
        torch.testing.assert_close(backuper.get("ref")["table"], torch.tensor([90.0, 91.0]))
