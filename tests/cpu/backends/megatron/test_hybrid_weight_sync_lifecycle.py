# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.megatron import actor as actor_module
from relax.components.actor import Actor
from relax.distributed.ray import inference_sync


@pytest.fixture(params=[None, "elastic.yaml"])
def hybrid_actor(monkeypatch, request):
    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.args = SimpleNamespace(
        hybrid=True,
        advantage_estimator="grpo",
        autoscaler_config=request.param,
        fully_async=True,
        loss_type="policy_loss",
        offload_train=True,
        offload_rollout=False,
        use_critic=False,
        debug_train_only=False,
        debug_rollout_only=False,
        distributed_timeout_minutes=7,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=1,
        keep_old_actor=False,
        rollout_external=False,
    )
    actor.role = "actor"
    actor._inference_recovery = None
    actor._use_dcs_hybrid_weight_sync = True
    state = SimpleNamespace(awake=True, tp_group=object(), updating=False, events=[])

    def offload():
        assert state.awake
        state.awake = False
        state.events.append("offload")

    def reload():
        assert not state.awake, "must not resume an already resident TMS pool"
        state.awake = True
        state.events.append("reload")

    def destroy():
        state.tp_group = None
        state.events.append("destroy_groups")

    def reload_groups(**kwargs):
        assert state.awake
        assert kwargs["timeout_minutes"] == 7
        state.tp_group = object()
        state.events.append("reload_groups")

    @contextmanager
    def disable():
        state.updating = True
        try:
            yield
        finally:
            state.updating = False

    actor._train_state_offloader = SimpleNamespace(offload=offload, reload=reload, disable_during_update=disable)
    actor.set_rollout_manager = Mock()
    actor._advance_keep_old_actor_queue = Mock()
    monkeypatch.setattr(actor_module, "clear_memory", Mock())
    monkeypatch.setattr(actor_module, "print_memory", Mock())
    monkeypatch.setattr(actor_module, "destroy_process_groups", destroy)
    monkeypatch.setattr(actor_module, "reload_process_groups", reload_groups)
    monkeypatch.setattr(
        actor_module,
        "Envs",
        SimpleNamespace(
            RELAX_DEBUG_DSV4_PP_GROUP_WARMUP=False,
            RELAX_DEBUG_DSV4_CP_P2P_WARMUP=False,
        ),
    )
    return actor, state


@pytest.mark.parametrize("offload_train", [False, True])
@pytest.mark.parametrize("fail_sync", [False, True])
def test_hybrid_dcs_restores_explicit_rollout_offload(hybrid_actor, monkeypatch, offload_train, fail_sync):
    actor, state = hybrid_actor
    actor.args.offload_train = offload_train
    actor.args.offload_rollout = True
    actor.genrm_manager = None
    actor.rollout_manager = Mock()
    actor.rollout_manager.onload.remote.side_effect = lambda: state.events.append("onload_weights_and_kv")
    actor.rollout_manager.onload_kv.remote.side_effect = lambda: state.events.append("onload_kv")
    monkeypatch.setattr(actor_module.dist, "get_rank", lambda *a, **kw: 0)
    monkeypatch.setattr(actor_module.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(actor_module, "get_gloo_group", lambda: object())
    monkeypatch.setattr(actor_module.ray, "get", lambda refs: refs)
    monkeypatch.setattr(actor_module, "append_managed_opd_teacher_onload_handle", lambda *a: None)
    if offload_train:
        actor.sleep()
    state.events.clear()

    def push(*args, **kwargs):
        assert state.events[-1] == "onload_weights_and_kv"
        state.events.append("push")
        if fail_sync:
            raise RuntimeError("sync failed")

    actor.update_weights_fully_async = push
    if fail_sync:
        with pytest.raises(RuntimeError, match="sync failed"):
            actor.update_weights()
    else:
        actor.update_weights()
    expected = ["onload_weights_and_kv", "push"]
    if offload_train:
        expected = ["reload", "reload_groups", *expected, "destroy_groups", "offload"]
    assert state.events == expected
    actor.rollout_manager.onload_kv.remote.assert_not_called()


@pytest.mark.parametrize("offload_train", [False, True])
@pytest.mark.parametrize("fail_sync", [False, True])
def test_initial_hybrid_dcs_sync_restores_offloaded_state_and_tp_group(
    hybrid_actor, monkeypatch, offload_train, fail_sync
):
    actor, state = hybrid_actor
    actor.args.offload_train = offload_train
    if offload_train:
        actor.sleep()  # Same state as the end of Megatron initialization.
    state.events.clear()

    def push(*args, **kwargs):
        assert state.awake and state.tp_group is not None
        assert state.updating, "DCS conversion buffers must be outside TMS tracking"
        assert args == (0,) and kwargs == {"rollout_only": True}
        state.events.append("push")
        if fail_sync:
            raise RuntimeError("sync failed")

    actor.update_weights_fully_async = push
    config = SimpleNamespace(
        hybrid=True,
        fully_async=True,
        autoscaler_config="elastic.yaml",
        loss_type="policy_loss",
        train_backend="megatron",
    )
    manager = SimpleNamespace(get_lora_training_config=SimpleNamespace(remote=lambda: None))
    monkeypatch.setattr(actor_module.ray, "get", lambda value: value)
    service = SimpleNamespace(config=config, actor_model=actor)
    if fail_sync:
        with pytest.raises(RuntimeError, match="sync failed"):
            Actor.func_or_class.set_rollout_manager(service, manager)
    else:
        Actor.func_or_class.set_rollout_manager(service, manager)
    assert state.awake is not offload_train
    assert (state.tp_group is None) is offload_train
    assert not state.updating
    assert state.events == (
        ["reload", "reload_groups", "push", "destroy_groups", "offload"] if offload_train else ["push"]
    )
    assert actor._advance_keep_old_actor_queue.call_count == (0 if fail_sync else 1)


def test_hybrid_training_restores_offload_before_first_parallel_query(hybrid_actor, monkeypatch):
    actor, state = hybrid_actor
    actor.sleep()

    class StopBeforeTraining(Exception):
        pass

    def query(**kwargs):
        assert state.awake and state.tp_group is not None
        raise StopBeforeTraining

    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_world_size", query)
    with pytest.raises(StopBeforeTraining):
        actor.train_hybrid(0)


@pytest.mark.parametrize("save_checkpoint", [False, True])
@pytest.mark.parametrize("handshake_ok", [False, True])
def test_consecutive_hybrid_steps_sync_after_offload_and_checkpoint(
    hybrid_actor, monkeypatch, save_checkpoint, handshake_ok
):
    actor, state = hybrid_actor
    vars(actor.args).update(
        use_rollout_routing_replay=False,
        multimodal_keys=None,
        use_opd=False,
        compute_advantages_and_returns=False,
        use_routing_replay=False,
        ref_update_interval=None,
        num_rollout=10,
        save="checkpoint" if save_checkpoint else None,
        rotate_ckpt=False,
        save_interval=1,
        rollout_http_timeout=17,
    )
    actor._active_model_tag = "actor"
    actor._weights_backup_on_device = True
    actor.weights_backuper = SimpleNamespace(backup=Mock())
    actor.model = actor.optimizer = actor.opt_param_scheduler = actor.tokenizer = actor.flops_counter = None
    actor.rollout_data_postprocess = None
    actor.prof = SimpleNamespace(step=Mock())
    actor.all_consumed = lambda *_a, **_kw: False
    actor._get_data_from_transfer_queue = lambda *_a: ({"total_lengths": [2, 3]}, None)
    actor._hybrid_forward_subbatch = Mock()
    monkeypatch.setattr(inference_sync, "wait_for_previous_eval", Mock())
    monkeypatch.setattr(inference_sync, "check_services_health", lambda *a, **k: (True, not handshake_ok))
    actor.rollout_manager = object()
    cleanup = Mock(return_value=SimpleNamespace(raise_for_status=lambda: None))
    monkeypatch.setattr(inference_sync.requests, "get", cleanup)
    monkeypatch.setattr(inference_sync, "get_serve_url", lambda role: "http://rollout")
    monkeypatch.setattr(actor_module.dist, "get_rank", lambda *args, **kwargs: 0)

    def checkpoint(*_a, **_kw):
        assert state.awake and state.tp_group is not None
        state.tp_group = None  # save_model destroys the Megatron groups after saving.
        state.events.append("checkpoint")

    def push(*_a, **_kw):
        assert state.awake and state.tp_group is not None and state.updating
        state.events.append("push")

    def query(group=None, **_kw):
        assert state.awake and state.tp_group is not None
        assert group is None or group is state.tp_group
        return 2  # TP=2, DP=2; the full training world would contain four ranks.

    actor.save_model = checkpoint
    actor.update_weights_fully_async = push
    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_world_size", query)
    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_group", lambda **_kw: state.tp_group)
    monkeypatch.setattr(actor_module.dist, "get_world_size", query)
    monkeypatch.setattr(
        actor_module.dist,
        "all_gather_object",
        lambda output, value, **_kw: output.__setitem__(slice(None), [value, value]),
    )
    monkeypatch.setattr(actor_module.dist, "barrier", Mock())
    monkeypatch.setattr(actor_module, "get_gloo_group", lambda: object())
    monkeypatch.setattr(
        actor_module,
        "build_rollout_minibatch_plan",
        lambda *_a: SimpleNamespace(mini_local_sample_request=2, num_rollout_minis=1),
    )
    monkeypatch.setattr(actor_module, "timer", lambda *_a: nullcontext())
    monkeypatch.setattr(actor_module, "inverse_timer", lambda *_a: nullcontext())
    monkeypatch.setattr(actor_module, "get_data_iterator", lambda *_a: (None, 1))
    monkeypatch.setattr(actor_module, "train", Mock())
    monkeypatch.setattr(actor_module, "log_rollout_data", Mock())
    monkeypatch.setattr(actor_module, "log_perf_data", Mock())
    monkeypatch.setattr(actor_module, "Timer", lambda: SimpleNamespace(add=Mock()))
    monkeypatch.setattr(actor_module.train_dump_utils, "save_debug_train_data", Mock())
    monkeypatch.setattr(actor_module.tracking_utils, "flush_metrics", Mock())
    monkeypatch.setattr(actor_module, "compute_rollout_step", lambda *_a: 0)
    actor.sleep()
    state.events.clear()
    for step in range(2):
        actor.train_hybrid(step)
        group = SimpleNamespace(
            async_inference_call=lambda method, *args, **kwargs: [getattr(actor, method)(*args, **kwargs)],
            async_update_weights=lambda: [actor.update_weights()],
        )
        inference_sync.complete_inference_step(
            actor.args, group, step, has_rollout=True, managed=False, settle=lambda refs: refs
        )
        assert not state.awake and state.tp_group is None
    assert state.events.count("push") == (2 if handshake_ok else 0)
    assert state.events.count("checkpoint") == (2 if save_checkpoint else 0)
    assert actor._advance_keep_old_actor_queue.call_count == (2 if handshake_ok else 0)
    assert sum(call.args[0].endswith("/evaluate") for call in cleanup.call_args_list) == (2 if handshake_ok else 0)
    assert actor_module.tracking_utils.flush_metrics.call_count == 2
    if not handshake_ok:
        assert cleanup.call_count == 2
        assert all(call.args == ("http://rollout/end_update_weight",) for call in cleanup.call_args_list)
        assert all(call.kwargs == {"timeout": 17} for call in cleanup.call_args_list)


@pytest.mark.parametrize(
    ("delivery", "mm_replay", "routing_replay", "required_field"),
    [
        ("reference", True, False, "rollout_replay_refs"),
        ("full", False, True, "rollout_routed_experts"),
        ("full", False, False, None),
    ],
)
def test_hybrid_fetch_requests_enabled_replay_payload(
    hybrid_actor, monkeypatch, delivery, mm_replay, routing_replay, required_field
):
    from relax.distributed.replay_manager.config import ReplayConfig
    from relax.distributed.replay_manager.core import ReplayManager

    actor, _ = hybrid_actor
    vars(actor.args).update(
        offload_train=False,
        use_rollout_routing_replay=routing_replay,
        use_rollout_mm_embedding_replay=mm_replay,
        multimodal_keys={"image": "images"},
        use_opd=False,
    )
    monkeypatch.setattr(actor_module, "replay_data_manager", ReplayManager(config=ReplayConfig(delivery=delivery)))
    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_world_size", lambda **_kw: 2)
    monkeypatch.setattr(
        actor_module,
        "build_rollout_minibatch_plan",
        lambda *_a: SimpleNamespace(mini_local_sample_request=2, num_rollout_minis=1),
    )
    actor.all_consumed = lambda *_a, **_kw: False

    class FetchObserved(Exception):
        pass

    def fetch(task, step, fields, batch_size, batch_index):
        assert "multimodal_train_inputs" in fields
        if required_field is not None:
            assert required_field in fields
        else:
            assert "rollout_replay_refs" not in fields
            assert "rollout_routed_experts" not in fields
        raise FetchObserved

    actor._get_data_from_transfer_queue = fetch
    with pytest.raises(FetchObserved):
        actor.train_hybrid(0)


def _reference_worker(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        mesh = dist.device_mesh.init_device_mesh("cpu", (2,))
        actor = object.__new__(actor_module.MegatronTrainRayActor)
        actor.args = SimpleNamespace(keep_old_actor=False, use_rollout_logprobs=False, use_rollout_entropy=False)

        def shard(value):
            return DTensor.from_local(torch.tensor([value]), mesh, [Shard(0)], run_check=False)

        # Mimic uneven PP stages. A DTensor collective per key would desynchronize the ranks.
        snapshots = {tag: {i: shard(i) for i in range(rank + 1)} for tag in ("actor", "ref")}
        actor.weights_backuper = SimpleNamespace(backup_tags=snapshots.keys(), get=snapshots.__getitem__)
        with patch.object(actor_module, "get_gloo_group", return_value=dist.group.WORLD):
            assert actor._can_reuse_initial_reference()
            if rank == 1:
                snapshots["ref"][1] = shard(2)
            assert not actor._can_reuse_initial_reference()
    finally:
        dist.destroy_process_group()


def test_reference_reuse_agrees_across_uneven_pipeline_stages(tmp_path):
    torch.multiprocessing.spawn(_reference_worker, args=((tmp_path / "reference").as_uri(),), nprocs=2)


@pytest.mark.parametrize("fp8_targets", [None, ["attention"]])
def test_hybrid_reference_reuse_switches_once_across_minis(hybrid_actor, monkeypatch, fp8_targets):
    from relax.backends.megatron.data import DataIterator

    actor, _ = hybrid_actor
    vars(actor.args).update(
        offload_train=False,
        task_type="causal_lm",
        bf16=True,
        use_opd=False,
        use_rollout_routing_replay=False,
        use_routing_replay=False,
        use_rollout_indexer_replay=False,
        compute_advantages_and_returns=True,
        use_dynamic_batch_size=False,
        multimodal_keys=None,
        use_rollout_logprobs=False,
        get_mismatch_metrics=False,
        custom_megatron_before_log_prob_hook_path=None,
        custom_megatron_before_train_step_hook_path=None,
        custom_model_provider_path=None,
        attention_dropout=0,
        hidden_dropout=0,
        lora_dropout=0,
        fp8=None,
        fp8_target_modules=fp8_targets,
        moe_input_jitter_eps=0,
        moe_router_force_load_balancing=False,
        moe_router_enable_expert_bias=False,
        moe_expert_capacity_factor=None,
    )
    actor.model = []
    actor.rollout_data_postprocess = None
    actor._active_model_tag = "actor"
    switches, forwards = [], []
    actor.weights_backuper = SimpleNamespace(backup_tags={"ref", "actor"}, restore=switches.append)
    actor._can_reuse_initial_reference = lambda: True
    actor.all_consumed = lambda *_a, **_kw: False
    actor._get_data_from_transfer_queue = lambda *_a: ({"total_lengths": [2, 3]}, None)
    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_world_size", lambda **kwargs: 1)
    monkeypatch.setattr(actor_module.mpu, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(
        actor_module,
        "build_rollout_minibatch_plan",
        lambda *_: SimpleNamespace(mini_local_sample_request=2, num_rollout_minis=2),
    )
    monkeypatch.setattr(actor_module, "get_data_iterator", lambda args, model, batch: ([DataIterator(batch, 1)], [2]))
    monkeypatch.setattr(actor_module, "timer", lambda *_: nullcontext())
    monkeypatch.setattr(actor_module, "inverse_timer", lambda *_: nullcontext())

    def score(iterators, counts, store_prefix):
        forwards.append((actor._active_model_tag, iterators[0].micro_batch_indices))
        return {store_prefix + "log_probs": [torch.tensor([1.0]), torch.tensor([2.0])]}

    class ReachedAdvantages(Exception):
        pass

    def check_merged(args, batch):
        assert actor._active_model_tag == "actor"
        assert len(batch["log_probs"]) == 4
        for ref, actual in zip(batch["ref_log_probs"], batch["log_probs"], strict=True):
            torch.testing.assert_close(ref, actual)
            assert ref.data_ptr() != actual.data_ptr()
        raise ReachedAdvantages

    actor.compute_log_prob = score
    monkeypatch.setattr(actor_module, "compute_advantages_and_returns", check_merged)
    with pytest.raises(ReachedAdvantages):
        actor.train_hybrid(0)
    if fp8_targets:
        assert switches == ["ref", "actor"] * 2
        assert forwards == [("ref", None), ("actor", None)] * 2
    else:
        assert switches == ["ref", "actor"]
        assert forwards == [("ref", [[1], [0]])] * 2
