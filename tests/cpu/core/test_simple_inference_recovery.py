# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def _source():
    from relax.components import recovery
    from relax.core.controller import Controller
    from relax.distributed import settlement

    return {
        "InferenceRecoveryState": recovery.InferenceRecoveryState.__ray_metadata__.modified_class,
        "RecoveryGate": recovery.RecoveryGate,
        "UnsafeInferenceError": settlement.UnsafeInferenceError,
        "wait_all": settlement.wait_all,
        "Controller": Controller,
        "ray": recovery.ray,
    }


def _remote(method):
    return SimpleNamespace(remote=method)


@pytest.mark.parametrize("max_attempts", [None, 0, 1, 5])
def test_configured_budget_is_shared_and_not_reset_after_success(max_attempts):
    state_type = _source()["InferenceRecoveryState"]
    state = state_type(True) if max_attempts is None else state_type(True, max_attempts=max_attempts)
    limit = 3 if max_attempts is None else max_attempts
    for index in range(1, limit + 1):
        role = "rollout" if index % 2 else "actor_fwd"
        state.report_error(role, "explicit error")
        assert state.request_recovery(role) == (False, index)
        assert state.resume(index) == index
    role = "rollout" if (limit + 1) % 2 else "actor_fwd"
    state.report_error(role, "explicit error")
    with pytest.raises(RuntimeError, match=rf"budget \({limit}\) exhausted"):
        state.request_recovery(role)


def test_failed_producer_closes_admission_before_any_reset():
    state = _source()["InferenceRecoveryState"](False)
    assert state.enter("actor", 4, 0)
    state.report_error("rollout", "ValueError")
    assert not state.enter("advantages", 4, 0)
    with pytest.raises(RuntimeError, match="not stopped"):
        state.resume(4)
    state.leave("actor")
    state.request_recovery("rollout")
    state.resume(5)
    assert not state.enter("actor", 4, 0)
    assert state.enter("actor", 5, 1)


def test_sync_ready_is_consumed_and_failure_during_sync_cannot_recover_locally():
    state = _source()["InferenceRecoveryState"](True)
    assert not state.begin_sync()
    state.set_fwd_ready(True)
    assert state.begin_sync()
    assert not state.snapshot()["fwd_ready"]
    state.report_error("rollout", "bad response")
    state.end_sync()
    with pytest.raises(RuntimeError, match="Concurrent"):
        state.request_recovery("rollout")


def test_second_failed_role_does_not_get_another_local_recovery():
    state = _source()["InferenceRecoveryState"](True)
    state.report_error("actor_fwd", "forward error")
    state.report_error("actor", "training error")
    with pytest.raises(RuntimeError, match="Concurrent"):
        state.request_recovery("actor_fwd")


def test_healthy_receiver_can_be_released_while_all_new_work_is_paused():
    state = _source()["InferenceRecoveryState"](True)
    state.report_error("rollout", "ValueError")
    state.set_fwd_ready(True)
    assert not state.begin_sync()
    assert state.begin_sync(maintenance=True)
    assert not state.enter("actor", 3, 0)
    state.end_sync()
    state.request_recovery("rollout")
    state.resume(3)


def test_wait_all_observes_other_ranks_after_first_rank_error(monkeypatch):
    module = _source()
    observed = []

    def get(ref):
        observed.append(ref)
        if ref == "bad":
            raise ValueError("rank failed")
        return ref

    monkeypatch.setattr(module["ray"], "wait", lambda refs, **kw: (refs, []))
    monkeypatch.setattr(module["ray"], "get", get)
    with pytest.raises(ValueError, match="rank failed"):
        module["wait_all"](["bad", "good"])
    assert observed == ["bad", "good"]


def test_wait_all_unknown_rank_is_unsafe_without_cancelling_it(monkeypatch):
    module = _source()
    monkeypatch.setattr(module["ray"], "wait", lambda refs, **kw: ([refs[0]], refs[1:]))
    monkeypatch.setattr(module["ray"], "get", Mock())
    with pytest.raises(module["UnsafeInferenceError"]):
        module["wait_all"](["bad", "still running"])
    module["ray"].get.assert_not_called()


@pytest.mark.parametrize(
    "rows,columns,ready,expected", [(4, 2, True, True), (3, 2, True, False), (4, 1, True, False), (4, 2, False, False)]
)
def test_admission_requires_all_expected_rows_and_fields(rows, columns, ready, expected):
    module = _source()
    gate = module["RecoveryGate"](SimpleNamespace(rollout_batch_size=2, n_samples_per_prompt=2), "actor")

    matrix = torch.ones((rows, columns), dtype=torch.int8, device="cpu")
    if not ready:
        matrix[-1, -1] = 0

    async def completed(partition):
        return True

    async def status(**kwargs):
        return list(range(rows)), matrix

    client = SimpleNamespace(async_check_production_completed=completed, async_get_production_status=status)
    assert gate._batch_ready(client, 1, ["tokens", "advantages"]) is expected


def test_pause_between_readiness_and_enter_prevents_dispatch(monkeypatch):
    module = _source()
    state = module["InferenceRecoveryState"](False)
    stop = threading.Event()
    proxy = SimpleNamespace(snapshot=_remote(state.snapshot))

    def enter(role, step, generation):
        state.report_error("rollout", "raced with admission")
        stop.set()
        return state.enter(role, step, generation)

    proxy.enter = _remote(enter)
    gate = module["RecoveryGate"](SimpleNamespace(inference_recovery_state=proxy), "actor")
    monkeypatch.setattr(module["ray"], "get", lambda value: value)
    assert gate.admit(2, stop_event=stop) is None
    assert state.active == {}


def test_generation_change_uses_original_actors_next_step(monkeypatch):
    module = _source()
    state = module["InferenceRecoveryState"](False)
    state.resume(9)
    proxy = SimpleNamespace(snapshot=_remote(state.snapshot), enter=_remote(state.enter))
    gate = module["RecoveryGate"](SimpleNamespace(inference_recovery_state=proxy), "actor_fwd")
    monkeypatch.setattr(module["ray"], "get", lambda value: value)
    assert gate.admit(12) == 9
    assert state.active == {"actor_fwd": 9}


def test_disabled_gate_has_no_state_or_tq_side_effects():
    module = _source()
    gate = module["RecoveryGate"](SimpleNamespace(), "actor")
    assert gate.admit(3, client=object(), fields=["tokens"]) == 3
    gate.leave()
    gate.fail(ValueError("legacy behavior"))


@pytest.mark.parametrize("hybrid", [False, True])
def test_disabled_fault_tolerance_skips_eligibility_checks(monkeypatch, hybrid):
    import sys

    module = _source()
    affinity = Mock()
    monkeypatch.setitem(
        sys.modules, "relax.core.node_group_affinity", SimpleNamespace(with_control_plane_affinity=affinity)
    )
    config = SimpleNamespace(
        hybrid=hybrid, use_fault_tolerance=False, inference_recovery=True, inference_recovery_state=object()
    )
    controller = object.__new__(module["Controller"])
    controller.config = config
    assert controller._create_inference_recovery_state() is None
    assert config.inference_recovery is False
    assert config.inference_recovery_state is None
    affinity.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("write_fails", [False, True])
async def test_generation_error_waits_for_storage_ack_without_cancelling_put(monkeypatch, write_fails):
    from relax.distributed.settlement import UnsafeInferenceError
    from relax.engine.rollout import sglang_rollout

    state = SimpleNamespace(pendings=set(), protected_pendings=set(), abort_event=asyncio.Event())
    acknowledged = []

    async def write():
        await asyncio.sleep(0.01)
        acknowledged.append(True)
        if write_fails:
            raise RuntimeError("Storage ACK missing")

    async def generate(*args):
        state.recovery_transfers.append(asyncio.create_task(write()))
        raise ValueError("invalid generated response")

    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout, "_generate_rollout_async", generate)
    with pytest.raises(UnsafeInferenceError if write_fails else ValueError):
        await sglang_rollout.generate_rollout_async(SimpleNamespace(inference_recovery=True), 3, None, None)
    assert acknowledged == [True]
    assert not state.recovery_transfers[0].cancelled()


def test_rollout_maintenance_drains_and_resumes_without_spending_failure_budget(monkeypatch):
    module = _source()
    state = module["InferenceRecoveryState"](True, max_attempts=0)
    state.rollout_ready(last_step=10)
    assert state.enter("rollout", 5, 0)
    assert state.enter("actor", 3, 0)
    assert state.rollout_control("stop")["phase"] == "draining"
    assert not state.enter("advantages", 4, 0)
    assert not state.begin_sync()
    with pytest.raises(RuntimeError):
        state.rollout_stopped()
    state.leave("rollout")
    proxy = SimpleNamespace(snapshot=_remote(Mock(side_effect=[state.snapshot()])))
    gate = module["RecoveryGate"](SimpleNamespace(inference_recovery_state=proxy), "rollout")
    monkeypatch.setattr(module["ray"], "get", lambda value: value)
    assert gate.admit(6) is None
    state.leave("actor")
    assert state.request_recovery("rollout") == (True, 0)
    state.rollout_stopped()
    with pytest.raises(RuntimeError, match="incomplete"):
        state.resume(4)
    assert not state.enter("actor", 4, 0)
    assert state.rollout_control("start")["phase"] == "starting"
    with pytest.raises(RuntimeError):
        state.rollout_control("start")
    state.rollout_stopped("invalid candidate")
    assert state.rollout_control()["error"] == "invalid candidate"
    state.rollout_control("start")
    assert state.begin_sync(maintenance=True)
    with pytest.raises(RuntimeError):
        state.resume(4)
    state.end_sync()
    state.resume(4)
    state.rollout_ready(last_step=10)
    assert not state.enter("actor", 4, 0)
    assert state.enter("actor", 4, 1)
    assert state.rollout_control() == {"phase": "running", "generation": 1, "error": None}


def test_rollout_maintenance_rejects_stop_during_sync_and_final_generation():
    state = _source()["InferenceRecoveryState"](False)
    state.rollout_ready(last_step=8)
    assert state.begin_sync()
    with pytest.raises(RuntimeError):
        state.rollout_control("stop")
    state.end_sync()
    assert state.enter("rollout", 8, 0)
    with pytest.raises(RuntimeError):
        state.rollout_control("stop")
    assert not state.snapshot()["paused"]


def test_role_maintenance_only_drains_the_requested_deployment(monkeypatch):
    module = _source()
    state = module["InferenceRecoveryState"](False, max_attempts=0)
    state.enable_maintenance(["rollout", "advantages", "actor"])
    state.rollout_ready(last_step=10)
    with pytest.raises(ValueError, match="actor_fwd"):
        state.control("actor_fwd", "stop")
    with pytest.raises(RuntimeError, match="first Actor training step"):
        state.control("actor", "stop")
    assert state.enter("actor", 3, 0)
    state.control("advantages", "stop")
    proxy = SimpleNamespace(snapshot=_remote(state.snapshot))
    gate = module["RecoveryGate"](SimpleNamespace(inference_recovery_state=proxy), "advantages")
    monkeypatch.setattr(module["ray"], "get", lambda value: value)
    assert gate.admit(5) is None and gate.drained
    with pytest.raises(RuntimeError, match="busy"):
        state.mark_stopped("advantages")
    state.leave("actor")
    assert state.request_recovery("advantages") == (True, 0)
    state.mark_stopped("advantages")
    with pytest.raises(RuntimeError, match="advantages"):
        state.control("actor", "start")
    state.control("advantages", "start")
    state.mark_stopped("advantages", "bad import")
    assert state.control("advantages")["error"] == "bad import"
    state.control("advantages", "start")
    assert state.resume(4) == 1
    assert not state.enter("actor", 3, 0)
    assert state.enter("actor", 4, 1)
    assert state.control("actor", "stop")["phase"] == "draining"


def _maintenance_config(mode: str):
    return SimpleNamespace(
        colocate=mode != "fully_async",
        hybrid=mode == "hybrid",
        fully_async=mode == "fully_async",
        offload_train=mode == "colocate",
        pipeline_model_parallel_size=1,
        tensor_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        data_parallel_size=4,
        world_size=8,
        dynamic_context_parallel=False,
        lora_rank=0,
        use_routing_replay=False,
        use_distributed_optimizer=True,
        ckpt_fully_parallel_save=True,
        dist_ckpt_optim_fully_reshardable=False,
        num_experts=None,
        global_batch_size=32,
        micro_batch_size=1,
        seq_length=4096,
        num_layers=16,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=4096,
        log_probs_max_tokens_per_gpu=8192,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
        sglang_disable_radix_cache=False,
        calculate_per_token_loss=True,
    )


def test_actor_replay_skips_checkpoint_and_waits_for_first_update(tmp_path):
    from relax.hot_tune.mode import HotTuneConfig, HotTuneMode

    config = _maintenance_config("hybrid")
    config._hot_tune = HotTuneConfig(HotTuneMode.BENCHMARK, tmp_path, actor_replay=True)
    state = _source()["InferenceRecoveryState"](False)
    state.enable_maintenance(["actor"], actor_config=config)
    state.rollout_ready(10)
    assert state.enter("actor", 0, 0)
    state.leave("actor")
    request = state.lifecycle_request
    stop = dict(target="role.lifecycle", candidate={"action": "stop"}, expected_revision=0)
    with pytest.raises(ValueError, match="actor_replay"):
        request("actor", "plan", stop)
    with pytest.raises(ValueError, match="actor_replay"):
        state.control("actor", "stop")
    assert state.control("actor")["phase"] == "running" and not state.paused
    body = dict(target="role.reconfigure", candidate={"pipeline_model_parallel_size": 2}, expected_revision=0)
    plan = request("actor", "plan", body)
    assert not request("actor", "status", plan)["plan"]["checkpoint_required"]
    update = request("actor", "apply", dict(plan_id=plan["id"], expected_revision=0))
    state.mark_stopped("actor")
    assert state.control("actor")["actor_replay"]
    state.replay_ready(1, [])
    generation = state.resume(1)
    with pytest.raises(RuntimeError, match="first Actor training step"):
        request("actor", "rollback", dict(update, expected_revision=1))
    assert state.enter("actor", 1, generation)
    state.replay_updated(1)
    state.leave("actor")
    receipt = request("actor", "status", update)
    times = receipt["seconds"]
    assert times["boundary_to_ready"] <= times["boundary_to_resume"] <= times["boundary_to_update"]
    rollback = request("actor", "rollback", dict(update, expected_revision=1))
    state.mark_stopped("actor")
    assert state.control("actor")["overrides"] == {}
    state.replay_ready(2, [])
    state.resume(2)
    assert request("actor", "status", rollback)["phase"] == "rolled_back"


def test_role_reconfigure_validates_combined_layout_and_budget():
    from relax.hot_tune.reconfigure import plan_rebuild

    config = _maintenance_config("hybrid")
    config.context_parallel_size = config.data_parallel_size = 2
    config.rollout_max_context_len = 8192
    config.data_pad_size_multiplier = 128
    candidate = {"context_parallel_size": 1}
    with pytest.raises(ValueError, match="rollout_max_context_len"):
        plan_rebuild(config, "actor", "role.reconfigure", candidate, {})
    with pytest.raises(ValueError, match="divisible"):
        plan_rebuild(config, "actor", "role.reconfigure", {"max_tokens_per_gpu": 4097}, {})
    candidate["max_tokens_per_gpu"] = 8192
    assert plan_rebuild(config, "actor", "role.reconfigure", candidate, {})


def test_maintenance_releases_both_inboxes_after_partial_write(tmp_path, monkeypatch):
    from relax.hot_tune import lifecycle
    from relax.hot_tune.state import JobUpdateState, publish_json

    rollout = JobUpdateState(tmp_path / "rollout")
    training = JobUpdateState(tmp_path / "actor")
    rollout.initialize()
    training.initialize()
    job = lifecycle.RoleLifecycle(rollout.directory)
    job.training = training.directory

    def interrupt(path, state):
        if path == training.path:
            raise OSError("write failed")
        publish_json(path, state)

    with monkeypatch.context() as fault:
        fault.setattr(lifecycle, "publish_json", interrupt)
        with pytest.raises(OSError, match="write failed"):
            job.begin("actor", "stop", None, 0)
    assert job.pending is None
    job.begin("actor", "stop", None, 0)
    with monkeypatch.context() as fault:
        fault.setattr(lifecycle, "publish_json", interrupt)
        with pytest.raises(OSError, match="write failed"):
            job.finish("actor", "running")
    assert rollout.read()["maintenance"] == training.read()["maintenance"] == "actor"
    job.finish("actor", "running")
    assert not rollout.read().get("maintenance") and not training.read().get("maintenance")


@pytest.mark.parametrize("mode", ["hybrid", "colocate"])
def test_role_reconfigure_restarts_actor_with_pp_and_restores_previous_settings(mode):
    from relax.hot_tune.reconfigure import deployment_config

    config = _maintenance_config(mode)
    config.bias_dropout_fusion = True
    state = _source()["InferenceRecoveryState"](False)
    state.enable_maintenance(["actor"], actor_config=config)
    state.rollout_ready(10)
    assert state.enter("actor", 0, 0)
    state.leave("actor")
    request = state.lifecycle_request
    body = dict(
        target="role.reconfigure",
        candidate={"pipeline_model_parallel_size": 2, "max_tokens_per_gpu": 2048, "bias_dropout_fusion": False},
        expected_revision=0,
    )
    with pytest.raises(ValueError, match="fully-reshardable"):
        request("actor", "plan", body)
    assert not state.snapshot()["paused"]
    config.dist_ckpt_optim_fully_reshardable = True
    with pytest.raises(ValueError, match="overlap_grad_reduce"):
        request("actor", "plan", dict(body, candidate={"overlap_param_gather": True}))
    plan = request("actor", "plan", body)
    update = request("actor", "apply", dict(plan_id=plan["id"], expected_revision=0))
    state.mark_stopped("actor")
    start = state.control("actor")
    fresh = deployment_config(config, start["overrides"])
    assert (fresh.pipeline_model_parallel_size, fresh.data_parallel_size, fresh.max_tokens_per_gpu) == (2, 2, 2048)
    assert fresh.bias_dropout_fusion is False and config.bias_dropout_fusion is True
    assert (config.pipeline_model_parallel_size, config.data_parallel_size, config.max_tokens_per_gpu) == (1, 4, 4096)
    state.resume(1)
    receipt = request("actor", "status", update)
    assert receipt["phase"] == "applied" and not receipt["restore_rng"]
    state.control("actor", "stop")
    state.mark_stopped("actor")
    assert state.control("actor", "start")["overrides"] == start["overrides"]
    state.resume(1)
    with pytest.raises(RuntimeError, match="revision"):
        request("actor", "rollback", dict(update, expected_revision=1))
    rollback = request("actor", "rollback", dict(update, expected_revision=3))
    state.mark_stopped("actor")
    start = state.control("actor")
    restored = deployment_config(config, start["overrides"])
    assert (restored.pipeline_model_parallel_size, restored.max_tokens_per_gpu) == (1, 4096)
    assert restored.bias_dropout_fusion is True
    state.resume(2)
    assert request("actor", "status", rollback)["phase"] == "rolled_back"
    assert request("actor", "snapshot", {})["active_config_id"] is None


@pytest.mark.parametrize(
    ("pp_first", "candidate", "expected_etp", "expected_dp"),
    [
        (False, {"tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 8}, 1, 1),
        (True, {"tensor_model_parallel_size": 1, "context_parallel_size": 2}, 2, 2),
    ],
)
def test_dense_actor_reconfigure_tracks_tp_when_repartitioning_pipeline(
    pp_first, candidate, expected_etp, expected_dp
):
    config = _maintenance_config("hybrid")
    config.use_tp_pp_dp_mapping = pp_first
    if pp_first:
        config.pipeline_model_parallel_size = config.data_parallel_size = 2
    config.expert_tensor_parallel_size = None
    config.dist_ckpt_optim_fully_reshardable = True
    state = _source()["InferenceRecoveryState"](False)
    state.enable_maintenance(["actor"], actor_config=config)
    state.rollout_ready(10)
    request = state.lifecycle_request
    body = dict(
        target="role.reconfigure",
        candidate=candidate,
        expected_revision=0,
    )
    plan = request("actor", "plan", body)
    layout = request("actor", "status", plan)["plan"]["layout"]
    assert (layout["tp"], layout["etp"], layout["dp"]) == (1, expected_etp, expected_dp)
    assert "expert_tensor_parallel_size" not in request("actor", "snapshot", {})["reconfigure_fields"]


def test_actor_offload_rejects_incompatible_checkpoint_before_stopping():
    config = _maintenance_config("hybrid")
    config.optimizer = "adam"
    config.optimizer_cpu_offload = False
    config.use_precision_aware_optimizer = True
    config.main_params_dtype = torch.float32
    config.bf16 = config.store_param_remainders = True
    config.fp8_param_gather = False
    state = _source()["InferenceRecoveryState"](False)
    state.enable_maintenance(["actor"], actor_config=config)
    state.rollout_ready(10)
    request = state.lifecycle_request
    body = dict(target="role.reconfigure", candidate={"optimizer_cpu_offload": True}, expected_revision=0)
    with pytest.raises(ValueError, match="no-store-param-remainders"):
        request("actor", "plan", body)
    config.store_param_remainders = False
    with pytest.raises(ValueError, match="boolean"):
        request("actor", "plan", dict(body, candidate={"optimizer_cpu_offload": 1}))
    config.chunked_optimizer_state_offload = True
    with pytest.raises(ValueError, match="chunked"):
        request("actor", "plan", body)
    assert not state.snapshot()["paused"]
    config.chunked_optimizer_state_offload = False
    plan = request("actor", "plan", body)
    assert request("actor", "status", plan)["plan"]["settings"] == body["candidate"]


def test_actor_offload_and_layout_restore_together_after_failed_replacement():
    config = _maintenance_config("hybrid")
    config.optimizer = "adam"
    config.optimizer_cpu_offload = config.use_precision_aware_optimizer = True
    config.main_params_dtype = torch.float32
    config.bf16 = config.store_param_remainders = True
    config.dist_ckpt_optim_fully_reshardable = True
    state = _source()["InferenceRecoveryState"](False)
    state.enable_maintenance(["actor"], actor_config=config)
    state.rollout_ready(10)
    assert state.enter("actor", 0, 0)
    state.leave("actor")
    request = state.lifecycle_request
    body = dict(
        target="role.reconfigure",
        candidate={"optimizer_cpu_offload": False, "pipeline_model_parallel_size": 2},
        expected_revision=0,
    )
    plan = request("actor", "plan", body)
    update = request("actor", "apply", dict(plan_id=plan["id"], expected_revision=0))
    state.mark_stopped("actor")
    changes = state.control("actor")["overrides"]
    assert changes["pipeline_model_parallel_size"] == 2
    assert changes["optimizer_cpu_offload"] is False and changes["store_param_remainders"] is False
    state.mark_stopped("actor", "rank failed")
    assert state.control("actor")["overrides"] == {}
    state.resume(1)
    receipt = request("actor", "status", update)
    assert receipt["phase"] == "recovered"
    assert receipt["layout"]["pp"] == 1 and receipt["rejected_layout"]["pp"] == 2
    assert receipt["rejected_settings"]["optimizer_cpu_offload"] is False
    assert receipt["settings"] == {}


def test_role_reconfigure_isolates_overrides_and_recovers_without_losing_last_good_value():
    config = _maintenance_config("fully_async")
    config.rollout_max_context_len = 2048
    config.data_pad_size_multiplier = 128
    config.ref_actor_config = dict(context_parallel_size=2, tensor_model_parallel_size=4)
    config.ref_load = None
    state = _source()["InferenceRecoveryState"](False)
    state.enable_maintenance(["actor_fwd", "rollout"], actor_config=config)
    state.rollout_ready(10)
    request = state.lifecycle_request
    body = dict(target="role.reconfigure", candidate={"log_probs_max_tokens_per_gpu": 1024}, expected_revision=0)
    with pytest.raises(ValueError, match="Unsupported rollout"):
        request("rollout", "plan", body)
    with pytest.raises(ValueError, match="Unsupported actor_fwd"):
        request("actor_fwd", "plan", dict(body, candidate={"load": "untrusted"}))
    for budget, error in [(512, "rollout_max_context_len"), (1280, "divisible")]:
        with pytest.raises(ValueError, match=error):
            request("actor_fwd", "plan", dict(body, candidate={"log_probs_max_tokens_per_gpu": budget}))
    for rev, budget in enumerate((1024, 2048)):
        proposal = dict(body, expected_revision=rev, candidate={"log_probs_max_tokens_per_gpu": budget})
        plan = request("actor_fwd", "plan", proposal)
        update = request("actor_fwd", "apply", dict(plan_id=plan["id"], expected_revision=rev))
        if rev == 0:
            first = update
        state.mark_stopped("actor_fwd")
        assert state.control("actor_fwd")["overrides"] == proposal["candidate"]
        if rev:
            state.mark_stopped("actor_fwd", "failed to initialize")
            assert state.control("actor_fwd")["overrides"] == body["candidate"]
        state.resume(rev + 1)
    assert request("actor_fwd", "status", update)["phase"] == "recovered"
    assert request("rollout", "snapshot", {})["settings"] == {}
    state.control("actor_fwd", "stop")
    state.mark_stopped("actor_fwd")
    assert state.control("actor_fwd", "start")["overrides"] == body["candidate"]
    state.resume(2)
    assert request("actor_fwd", "snapshot", {})["active_config_id"] == first["id"]
    request("actor_fwd", "rollback", dict(first, expected_revision=4))
    state.mark_stopped("actor_fwd")
    assert state.control("actor_fwd")["overrides"] == {}


@pytest.mark.parametrize("mode", ["colocate", "hybrid", "fully_async"])
def test_actor_topology_keeps_admission_closed_until_replacement_or_recovery(mode: str) -> None:
    config = _maintenance_config(mode)
    state = _source()["InferenceRecoveryState"](False)
    state.enable_maintenance(["actor", "actor_fwd"] if config.fully_async else ["actor"], actor_config=config)
    state.rollout_ready(10)
    assert state.enter("actor", 0, 0)
    state.leave("actor")
    request = state.lifecycle_request
    body = {"target": "megatron.parallel_topology", "candidate": {"cp": 3}, "expected_revision": 0}
    with pytest.raises(ValueError, match="divisible"):
        request("actor", "plan", body)
    with pytest.raises(ValueError, match="fully-reshardable"):
        request("actor", "plan", dict(body, candidate={"tp": 1}))
    assert not state.snapshot()["paused"]

    body["candidate"] = {"cp": 2}
    plan = request("actor", "plan", body)
    apply = {"plan_id": plan["id"], "expected_revision": 0}
    update = request("actor", "apply", apply, "apply")
    state.mark_stopped("actor")
    assert request("actor", "apply", apply, "apply") == update
    assert not state.enter("rollout", 1, 0)
    assert state.control("actor")["overrides"]["data_parallel_size"] == 2
    state.resume(1)
    assert request("actor", "status", update)["phase"] == "applied"

    rollback = request("actor", "rollback", dict(update, expected_revision=1))
    state.mark_stopped("actor")
    assert state.control("actor")["overrides"] == {}
    state.mark_stopped("actor", "replacement failed")
    assert state.snapshot()["paused"]
    assert state.control("actor")["overrides"]["context_parallel_size"] == 2
    state.resume(1)
    assert request("actor", "status", rollback)["phase"] == "recovered"
    assert request("actor", "snapshot", {})["layout"]["dp"] == 2


def test_actor_fwd_maintenance_serializes_stop_with_weight_receive():
    state = _source()["InferenceRecoveryState"](True)
    state.enable_maintenance(["actor_fwd", "rollout"])
    state.rollout_ready(last_step=8)
    assert state.set_fwd_ready(True)
    with pytest.raises(RuntimeError, match="weight synchronization"):
        state.control("actor_fwd", "stop")
    assert state.begin_sync()
    state.end_sync()
    state.set_fwd_ready(False)
    state.control("actor_fwd", "stop")
    assert not state.set_fwd_ready(True)
    assert not state.snapshot()["fwd_ready"]


def test_rollout_failure_during_planned_drain_requires_global_recovery():
    state = _source()["InferenceRecoveryState"](False)
    state.rollout_ready(last_step=8)
    state.rollout_control("stop")
    state.report_error("rollout", "engine lost")
    with pytest.raises(RuntimeError, match="Failure during planned"):
        state.request_recovery("rollout")


def test_rollout_maintenance_waits_for_new_run_loop_after_fault_recovery():
    state = _source()["InferenceRecoveryState"](False)
    state.rollout_ready(last_step=8)
    state.report_error("rollout", "generation failed")
    state.request_recovery("rollout")
    state.resume(3)
    with pytest.raises(RuntimeError):
        state.rollout_control("stop")
    assert not state.snapshot()["paused"]
    state.rollout_ready(last_step=8)
    assert state.rollout_control("stop")["phase"] == "draining"


def test_failed_actor_start_only_removes_confirmed_dead_rank_owners(monkeypatch):
    from ray.util import state

    from relax.core import service

    instance = object.__new__(service.Service)
    instance.config = SimpleNamespace(coordinator_url="http://coordinator")
    topology = Mock()
    topology.json.return_value = {"nodes": {"actor": {"2": {"metadata": {"actor_id": "failed-worker"}}}}}
    monkeypatch.setattr(service.requests, "get", Mock(return_value=topology))
    delete = Mock()
    monkeypatch.setattr(service.requests, "delete", delete)
    worker = SimpleNamespace(state="ALIVE")
    monkeypatch.setattr(state, "get_actor", lambda identity: worker if identity == "failed-worker" else None)
    with pytest.raises(RuntimeError, match="Cannot confirm"):
        instance._clear_failed_actor_registrations()
    delete.assert_not_called()
    worker.state = "DEAD"
    instance._clear_failed_actor_registrations()
    assert delete.call_args.kwargs["params"] == {"role": "actor", "rank": "2", "actor_id": "failed-worker"}


def test_maintenance_api_rejects_stale_start_and_blocks_legacy_rollout_updates(tmp_path):
    from fastapi import HTTPException

    from relax.hot_tune.control import UpdateControl
    from relax.hot_tune.state import JobUpdateState

    JobUpdateState(tmp_path).initialize()
    legacy = UpdateControl(tmp_path, mode="benchmark")
    state = _source()["InferenceRecoveryState"](False)
    state.enable_maintenance(["actor", "rollout"], str(tmp_path))
    state.rollout_ready(10)
    request = state.lifecycle_request
    body = {"target": "role.lifecycle", "candidate": {"action": "stop"}, "expected_revision": 0}
    plan = request("rollout", "plan", body, "plan")
    apply = {"plan_id": plan["id"], "expected_revision": 0}
    stop = request("rollout", "apply", apply, "stop")
    state.mark_stopped("rollout")
    assert request("rollout", "apply", apply, "stop") == stop
    assert request("rollout", "status", stop)["phase"] == "stopped"
    with pytest.raises(HTTPException) as exc:
        legacy.plan({"target": "rollout.request_concurrency", "candidate": {}, "expected_revision": 1}, None)
    assert exc.value.status_code == 409
    with pytest.raises(RuntimeError, match="revision"):
        request("rollout", "apply", apply, "again")
    body = dict(body, expected_revision=1, candidate={"action": "start", "stop_id": "other"})
    with pytest.raises(RuntimeError, match="matching"):
        request("rollout", "plan", body)
    body["candidate"]["stop_id"] = stop["id"]
    for attempt in range(2):
        plan = request("rollout", "plan", body)
        started = request("rollout", "apply", {"plan_id": plan["id"], "expected_revision": 1})
        if not attempt:
            state.mark_stopped("rollout", "bad import")
            assert request("rollout", "status", started)["phase"] == "failed"
    with pytest.raises(RuntimeError, match="not ready"):
        state.rollout_ready(10)
    state.resume(4)
    assert request("rollout", "status", started)["phase"] == "starting"
    assert request("rollout", "snapshot", {})["phase"] == "starting"
    with pytest.raises(HTTPException, match="maintenance"):
        legacy.plan({"target": "rollout.request_concurrency", "candidate": {}, "expected_revision": 1}, None)
    state.rollout_ready(10)
    assert request("rollout", "status", started)["phase"] == "running"
    assert legacy.job_state.read()["active_revision"] == 2
    legacy.plan({"target": "rollout.request_concurrency", "candidate": {}, "expected_revision": 2}, None)
    with pytest.raises(RuntimeError, match="pending"):
        state.control("rollout", "stop")
    assert not state.snapshot()["paused"]


def test_rollout_replay_retains_latest_settings_but_excludes_rolled_back_changes(tmp_path):
    from relax.hot_tune.rollout import replay_settings
    from relax.hot_tune.state import JobUpdateState

    state = JobUpdateState(tmp_path)
    state.initialize()
    state.commit(0, dict(id="a" * 32, target="sglang.parallel_topology", candidate={"tp": 2}))
    state.commit(1, dict(id="b" * 32, target="rollout.request_concurrency", candidate={"request_concurrency": 96}))
    state.commit(2, dict(id="c" * 32, target="rollout.request_concurrency", candidate={"request_concurrency": 48}))
    assert replay_settings(tmp_path) == {"rollout_num_gpus_per_engine": 2, "sglang_server_concurrency": 48}
    state.commit(3, dict(id="d" * 32), rollback_of="c" * 32)
    assert replay_settings(tmp_path) == {"rollout_num_gpus_per_engine": 2, "sglang_server_concurrency": 96}


def test_rollout_stop_refuses_live_gdn_patch_before_draining(tmp_path):
    from relax.hot_tune.state import JobUpdateState

    updates = JobUpdateState(tmp_path)
    updates.initialize()
    updates.commit(0, dict(id="a" * 32, target="sglang.gdn_decode", candidate={}))
    gate = _source()["InferenceRecoveryState"](False)
    gate.enable_maintenance(["rollout"], str(tmp_path))
    gate.rollout_ready(10)
    with pytest.raises(RuntimeError, match="GDN"):
        gate.control("rollout", "stop")
    assert gate.control("rollout")["phase"] == "running" and not gate.paused
    assert not updates.read().get("maintenance")
