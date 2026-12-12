# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared CPU snapshots must survive external weight loads and history
updates."""

from types import SimpleNamespace

import pytest
import torch

from relax.utils.training import tensor_backuper


pytest.importorskip("megatron.core")


@pytest.fixture
def snapshots(monkeypatch):
    # Exercise real CPU storage/copies without allocating CUDA or pinned memory.
    monkeypatch.setattr(tensor_backuper, "_PIN_MEMORY", False)
    monkeypatch.setattr(tensor_backuper, "_NON_BLOCKING", False)
    monkeypatch.setattr(tensor_backuper, "device_module", torch.cpu)
    model = torch.nn.Module()
    model.register_buffer("table", torch.tensor([10.0, 20.0]))
    model.register_buffer("counter", torch.tensor([0.0]))
    model.weight = torch.nn.Parameter(torch.tensor([1.0]))
    model.table.parallel_mode = "column"

    def source():
        yield from model.named_parameters()
        yield from model.named_buffers()

    backuper = tensor_backuper.TensorBackuper.create(source, single_tag=None, shared_cpu_buffers=(model.table,))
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


@pytest.mark.parametrize("external_role", ["ref", "teacher"])
def test_initial_publication_uses_actor_after_loading_external_role(monkeypatch, snapshots, external_role):
    from relax.backends.megatron import actor as actor_module
    from relax.backends.megatron.weight_update import update_weight_from_distributed as publication

    model, _ = snapshots
    actor = actor_module.MegatronTrainRayActor.__new__(actor_module.MegatronTrainRayActor)
    actor.args = SimpleNamespace(
        fully_async=False,
        hybrid=False,
        colocate=False,
        offload_train=False,
        enable_weights_backuper=True,
        use_shard_p2p_weight_sync=False,
        qwen_ple_skip_frozen_sync=False,
        megatron_to_hf_mode="bridge",
        keep_old_actor=True,
        update_weights_interval=1,
        model_name="test-model",
        load="actor-checkpoint",
        ref_load="ref-checkpoint",
        opd_teacher_load="teacher-checkpoint",
        no_load_optim=False,
        no_load_rng=False,
        finetune=False,
        ref_ckpt_step=None,
        opd_teacher_ckpt_step=None,
    )
    actor.model, actor.role = [model], "actor"
    monkeypatch.setattr(actor, "_resolve_push_quantization_config", lambda: None)

    def load_checkpoint(*args, **kwargs):
        # Only checkpoint I/O is replaced; loading, restoring and publishing use real tensors.
        model.load_state_dict(
            {"table": torch.tensor([90.0, 91.0]), "counter": torch.tensor([9.0]), "weight": torch.tensor([9.0])}
        )
        return 0, 0

    monkeypatch.setattr(actor_module, "load_checkpoint", load_checkpoint)

    # This toy model has no HF mapping. Capture the real actor snapshot at
    # the Bridge export boundary and leave selection and publication intact.
    def export(weights):
        yield list(weights.items())

    monkeypatch.setattr(
        publication.HfWeightIteratorBase,
        "create",
        lambda args, model, **kwargs: SimpleNamespace(
            get_hf_weight_chunks=export, param_filter=publication.WeightSyncFilter(args, model)
        ),
    )
    actor._init_weight_management(
        with_ref=external_role == "ref",
        with_opd_teacher=external_role == "teacher",
        resumed_from_megatron=False,
        loaded_rollout_id=-1,
    )

    received = {}

    def receive(weights, *, pbar):
        received.update((name, param.detach().clone()) for name, param in weights)

    monkeypatch.setattr(publication.dist, "get_rank", lambda **kwargs: 0)
    monkeypatch.setattr(publication.ray, "get", lambda refs: refs)
    monkeypatch.setattr(publication.mpu, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(publication, "connect_rollout_engines_from_distributed", lambda *args, **kwargs: object())
    monkeypatch.setattr(publication.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(publication, "get_gloo_group", lambda: None)
    monkeypatch.setattr(actor.weight_updater, "_update_bucket_weights_from_distributed", receive)
    actor.weight_updater.connect_rollout_engines([], None)
    actor.weight_updater.update_weights()
    actor._advance_keep_old_actor_queue()

    torch.testing.assert_close(received["vp_stages.0.weight"], torch.tensor([1.0]))
    torch.testing.assert_close(model.weight, torch.tensor([1.0]))
    assert actor._active_model_tag == "actor"
    for tag in ("actor", "old_actor", "rollout_actor"):
        torch.testing.assert_close(actor.weights_backuper.get(tag)["vp_stages.0.weight"], torch.tensor([1.0]))
    torch.testing.assert_close(actor.weights_backuper.get(external_role)["vp_stages.0.weight"], torch.tensor([9.0]))
