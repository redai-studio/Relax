import importlib
import sys
import types
from argparse import Namespace

import pytest
import torch

from relax.utils.data.data import get_first_fit_partitions


def _load_data_module(monkeypatch):
    # Importing a module also assigns attributes on its parent package. Restore
    # both caches so fake process groups cannot leak into later integration tests.
    parent = importlib.import_module("relax.backends.megatron")
    for leaf in ("data", "cp_utils"):
        name = f"relax.backends.megatron.{leaf}"
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
        sys.modules.pop(name)
        monkeypatch.setattr(parent, leaf, None, raising=False)

    metric_parent = importlib.import_module("relax.utils.training")
    metric_name = "relax.utils.training.train_metric_utils"
    monkeypatch.setitem(sys.modules, metric_name, sys.modules.get(metric_name))
    sys.modules.pop(metric_name)
    monkeypatch.setattr(metric_parent, "train_metric_utils", None, raising=False)

    megatron = types.ModuleType("megatron")
    core = types.ModuleType("megatron.core")
    mpu = types.ModuleType("megatron.core.mpu")
    packed_seq_params = types.ModuleType("megatron.core.packed_seq_params")
    training = types.ModuleType("megatron.training")
    global_vars = types.ModuleType("megatron.training.global_vars")
    tracking_utils = types.ModuleType("relax.utils.tracking_utils")
    monkeypatch.setattr(importlib.import_module("relax.utils"), "tracking_utils", tracking_utils, raising=False)

    class _PackedSeqParams:
        pass

    core.mpu = mpu
    packed_seq_params.PackedSeqParams = _PackedSeqParams
    global_vars.get_args = lambda: None

    modules = {
        "megatron": megatron,
        "megatron.core": core,
        "megatron.core.mpu": mpu,
        "megatron.core.packed_seq_params": packed_seq_params,
        "megatron.training": training,
        "megatron.training.global_vars": global_vars,
        "relax.utils.tracking_utils": tracking_utils,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    sys.modules.pop("relax.backends.megatron.data", None)
    return importlib.import_module("relax.backends.megatron.data")


@pytest.mark.parametrize("already_imported", [False, True])
def test_data_module_loader_restores_import_caches(monkeypatch, already_imported):
    parent = importlib.import_module("relax.backends.megatron")
    originals = {}
    for leaf in ("data", "cp_utils"):
        name = f"relax.backends.megatron.{leaf}"
        if already_imported:
            originals[leaf] = types.ModuleType(name)
            monkeypatch.setitem(sys.modules, name, originals[leaf])
            monkeypatch.setattr(parent, leaf, originals[leaf], raising=False)
        else:
            monkeypatch.delitem(sys.modules, name, raising=False)
            monkeypatch.delattr(parent, leaf, raising=False)

    with pytest.MonkeyPatch.context() as isolated:
        data_module = _load_data_module(isolated)
        assert data_module.mpu is sys.modules["megatron.core.mpu"]
        assert parent.cp_utils.mpu is data_module.mpu

    for leaf in ("data", "cp_utils"):
        name = f"relax.backends.megatron.{leaf}"
        if already_imported:
            assert sys.modules[name] is originals[leaf]
            assert getattr(parent, leaf) is originals[leaf]
        else:
            assert name not in sys.modules
            assert not hasattr(parent, leaf)


def test_vpp_microbatch_rounding_uses_ceil_multiple(monkeypatch):
    data_module = _load_data_module(monkeypatch)

    rounded = data_module._round_up_to_microbatch_group(torch.tensor([1, 2, 3, 5]), microbatch_group_size=4)

    assert rounded.tolist() == [4, 4, 4, 8]


def test_set_min_vp_group_selects_minimal_valid_group():
    from relax.backends.megatron.vpp import set_min_vp_group

    disabled = Namespace(
        relax_min_vp_group=False,
        pipeline_model_parallel_size=4,
        microbatch_group_size_per_vp_stage=4,
    )
    set_min_vp_group(disabled, 5)
    assert disabled.microbatch_group_size_per_vp_stage == 4

    enabled = Namespace(
        relax_min_vp_group=True,
        pipeline_model_parallel_size=4,
        microbatch_group_size_per_vp_stage=4,
    )
    expected = {4: 4, 5: 5, 6: 6, 7: 7, 8: 4, 9: 5, 10: 5, 11: 6, 12: 4, 13: 7, 14: 5, 15: 5, 16: 4}
    for num_microbatches, group_size in expected.items():
        set_min_vp_group(enabled, num_microbatches)
        assert enabled.microbatch_group_size_per_vp_stage == group_size
        rem = num_microbatches % group_size
        assert rem == 0 or rem >= 4

    with pytest.raises(ValueError, match="at least 4 microbatches"):
        set_min_vp_group(enabled, 3)


def test_straggler_interleaved_schedule_uses_per_call_min_vp_group(monkeypatch):
    from relax.utils.straggler.megatron_adapter import interleaved_schedule_table
    from relax.utils.straggler.relax_integration import _schedule_vp_group_size

    seen_calls: list[tuple[int, int, int]] = []
    schedules_mod = types.ModuleType("megatron.core.pipeline_parallel.schedules")

    def _fake_schedule_table(num_microbatches, num_model_chunks, microbatch_group_size_per_vp_stage):
        seen_calls.append((num_microbatches, num_model_chunks, microbatch_group_size_per_vp_stage))
        return [(0, 0)]

    schedules_mod.get_schedule_table = _fake_schedule_table
    utils_mod = types.ModuleType("megatron.core.utils")
    cfg = Namespace(
        overlap_moe_expert_parallel_comm=False,
        pipeline_model_parallel_size=4,
        microbatch_group_size_per_vp_stage=4,
        relax_min_vp_group=True,
    )
    utils_mod.get_model_config = lambda _model: cfg
    monkeypatch.setitem(sys.modules, "megatron", types.ModuleType("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", types.ModuleType("megatron.core"))
    monkeypatch.setitem(
        sys.modules, "megatron.core.pipeline_parallel", types.ModuleType("megatron.core.pipeline_parallel")
    )
    monkeypatch.setitem(sys.modules, "megatron.core.pipeline_parallel.schedules", schedules_mod)
    monkeypatch.setitem(sys.modules, "megatron.core.utils", utils_mod)

    table = interleaved_schedule_table(
        [object(), object()], [5, 6], forward_only=True, group_size_fn=_schedule_vp_group_size
    )
    assert table == [(0, 0), (5, 0)]
    assert seen_calls == [(5, 2, 5), (6, 2, 6)]


@pytest.mark.parametrize(
    ("relax_min_vp_group", "lengths", "expected_counts"),
    [
        (True, [10, 10, 10, 10, 10], [5]),
        (True, [10, 10], [4]),
        (False, [10, 10, 10, 10, 10], [8]),
    ],
)
def test_get_data_iterator_min_vp_group_avoids_dummy_rounding(
    monkeypatch, relax_min_vp_group, lengths, expected_counts
):
    data_module = _load_data_module(monkeypatch)
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_world_size", lambda **kwargs: 1, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_group", lambda: object(), raising=False)
    monkeypatch.setattr(data_module.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(data_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(data_module.dist, "all_reduce", lambda tensor, op=None, group=None: None)

    utils_mod = types.ModuleType("megatron.core.utils")
    cfg = Namespace(
        pipeline_model_parallel_size=4,
        microbatch_group_size_per_vp_stage=4,
        relax_min_vp_group=relax_min_vp_group,
    )
    utils_mod.get_model_config = lambda _model: cfg
    monkeypatch.setitem(sys.modules, "megatron.core.utils", utils_mod)

    args = Namespace(
        balance_data=False,
        global_batch_size=len(lengths),
        use_dynamic_batch_size=True,
        partial_rollout=False,
        max_tokens_per_gpu=10,
        allgather_cp=False,
        sft_packing_strategy="binpack",
        qkv_format="thd",
    )
    iterators, counts = data_module.get_data_iterator(args, [object(), object()], {"total_lengths": lengths})

    assert len(iterators) == 2
    assert counts == expected_counts


@pytest.mark.parametrize("cp_rank, expected_rows", [(0, [6, 7]), (1, [0, 1, 2, 3, 4, 5])])
def test_dynamic_cp_microbatch_slices_score_centering_heads_with_sampled_probs(monkeypatch, cp_rank, expected_rows):
    data_module = _load_data_module(monkeypatch)
    args = Namespace(dynamic_context_parallel=True, max_tokens_per_gpu=6, qwen38_sft_mok_packing=False)
    monkeypatch.setattr(data_module, "get_args", lambda: args)
    monkeypatch.setattr(data_module, "dynamic_cp_split_data", lambda batch, budget: 2)
    monkeypatch.setattr(data_module, "PackedSeqParams", types.SimpleNamespace)
    monkeypatch.setattr(data_module.mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(
        data_module.mpu, "get_dynamic_data_context_parallel_groups", lambda group_size: object(), raising=False
    )
    monkeypatch.setattr(data_module.dist, "get_rank", lambda group: cp_rank)
    token_ids = torch.arange(16).reshape(8, 2)
    log_probs = -torch.arange(16, dtype=torch.float32).reshape(8, 2)
    coverage = torch.tensor([True, False, False, True, False, True, False, True])
    batch = {
        "tokens": [torch.arange(12)],
        "total_lengths": [12],
        "response_lengths": [8],
        "loss_masks": [torch.ones(8, dtype=torch.int)],
        "rollout_log_probs": [torch.arange(8, dtype=torch.float32)],
        "rollout_topk_token_ids": [token_ids],
        "rollout_topk_log_probs": [log_probs],
        "rollout_topk_support_complete": [coverage],
    }

    result = data_module.get_batch(iter([(batch, None)]), list(batch), pad_multiplier=1)

    torch.testing.assert_close(result["rollout_topk_token_ids"][0], token_ids[expected_rows])
    torch.testing.assert_close(result["rollout_topk_log_probs"][0], log_probs[expected_rows])
    torch.testing.assert_close(result["rollout_topk_support_complete"][0], coverage[expected_rows])
    assert result["rollout_log_probs"][0].tolist() == expected_rows


@pytest.mark.parametrize(
    "seqlens, capacity, num_partitions, first_fit_count, expect_fallback",
    [
        pytest.param([2, 2, 3, 3, 5, 2], 6, 3, 3, True, id="kk-over-capacity"),
        pytest.param([6, 6, 10, 10, 7, 1] * 4, 20, 9, 8, True, id="split-fallback-to-target"),
        pytest.param([2, 2, 3, 3, 5, 2], 6, 4, 3, False, id="keep-valid-kk"),
    ],
)
def test_seqlen_partitions_respect_capacity(
    monkeypatch: pytest.MonkeyPatch,
    seqlens: list[int],
    capacity: int,
    num_partitions: int,
    first_fit_count: int,
    expect_fallback: bool,
) -> None:
    data_module = _load_data_module(monkeypatch)
    kk_partitions = data_module.get_seqlen_balanced_partitions(seqlens, num_partitions, equal_size=False)
    assert any(sum(seqlens[index] for index in partition) > capacity for partition in kk_partitions) == expect_fallback

    first_fit = get_first_fit_partitions(seqlens, capacity)
    assert len(first_fit) == first_fit_count
    assert data_module.get_minimum_num_micro_batch_size(seqlens, capacity) == first_fit_count

    partitions, dummy_offsets = data_module._get_seqlen_partitions_with_dummy_padding(
        seqlens, num_partitions, capacity
    )

    assert len(partitions) == num_partitions
    assert all(partitions)
    assert all(sum(seqlens[index] for index in partition) <= capacity for partition in partitions)
    assert sorted(index for partition in partitions for index in partition) == list(range(len(seqlens)))
    assert not dummy_offsets
    if not expect_fallback:
        assert partitions == kk_partitions


def test_rollout_minibatch_plan_derives_from_global_batch(monkeypatch):
    data_module = _load_data_module(monkeypatch)
    args = Namespace(
        rollout_batch_size=8,
        n_samples_per_prompt=8,
        global_batch_size=32,
        num_steps_per_rollout=None,
    )

    plan = data_module.build_rollout_minibatch_plan(args, dp_size=2)

    assert plan.num_rollout_minis == 2
    assert plan.mini_rollout_batch_size == 4
    assert plan.mini_global_samples == 32
    assert plan.mini_local_sample_request == 16


def test_rollout_minibatch_plan_prefers_explicit_steps(monkeypatch):
    data_module = _load_data_module(monkeypatch)
    args = Namespace(
        rollout_batch_size=12,
        n_samples_per_prompt=8,
        global_batch_size=None,
        num_steps_per_rollout=3,
    )

    plan = data_module.build_rollout_minibatch_plan(args, dp_size=2)

    assert plan.num_rollout_minis == 3
    assert plan.mini_rollout_batch_size == 4
    assert plan.mini_global_samples == 32
    assert plan.mini_local_sample_request == 16


def test_rollout_minibatch_plan_allows_prompt_groups_to_span_dp_ranks(monkeypatch):
    data_module = _load_data_module(monkeypatch)
    args = Namespace(
        rollout_batch_size=9,
        n_samples_per_prompt=8,
        global_batch_size=None,
        num_steps_per_rollout=3,
    )

    plan = data_module.build_rollout_minibatch_plan(args, dp_size=2)
    assert plan.num_rollout_minis == 3
    assert plan.mini_rollout_batch_size == 3
    assert plan.mini_global_samples == 24
    assert plan.mini_local_sample_request == 12


@pytest.mark.parametrize("steps", [None, 1])
def test_rollout_minibatch_plan_single_prompt_eight_samples_eight_dp(monkeypatch, steps):
    data_module = _load_data_module(monkeypatch)
    plan = data_module.build_rollout_minibatch_plan(
        Namespace(
            rollout_batch_size=1,
            n_samples_per_prompt=8,
            global_batch_size=8,
            num_steps_per_rollout=steps,
        ),
        dp_size=8,
    )
    assert plan.num_rollout_minis == 1
    assert plan.mini_rollout_batch_size == 1
    assert plan.mini_global_samples == 8
    assert plan.mini_local_sample_request == 1


def test_rollout_minibatch_plan_still_rejects_non_divisible_sample_count(monkeypatch):
    data_module = _load_data_module(monkeypatch)
    args = Namespace(rollout_batch_size=1, n_samples_per_prompt=7, global_batch_size=7, num_steps_per_rollout=None)
    with pytest.raises(ValueError, match=r"mini_rollout_batch_size \* n_samples_per_prompt must be divisible"):
        data_module.build_rollout_minibatch_plan(args, dp_size=8)


def test_rollout_minibatch_plan_keeps_prompt_groups_within_one_global_mini(monkeypatch):
    data_module = _load_data_module(monkeypatch)
    args = Namespace(rollout_batch_size=3, n_samples_per_prompt=8, global_batch_size=12, num_steps_per_rollout=None)
    with pytest.raises(ValueError, match="rollout_batch_size must be divisible by num_rollout_minis"):
        data_module.build_rollout_minibatch_plan(args, dp_size=2)


def test_log_rollout_data_creates_collective_stats_on_training_device(monkeypatch):
    data_module = _load_data_module(monkeypatch)
    loss_masks = [torch.tensor([0, 1]), torch.tensor([0, 1, 1])]
    requested_devices = []
    original_tensor = torch.tensor

    monkeypatch.setattr(data_module.mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(data_module.mpu, "is_pipeline_last_stage", lambda: True, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(
        data_module.mpu,
        "get_data_parallel_group",
        lambda with_context_parallel=True: object(),
        raising=False,
    )
    monkeypatch.setattr(data_module.device_utils, "make_current_torch_device", lambda: "training-device")

    def capture_tensor(*args, **kwargs):
        requested_devices.append(kwargs.get("device"))
        kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(data_module.torch, "tensor", capture_tensor)
    monkeypatch.setattr(data_module.dist, "all_reduce", lambda *_args, **_kwargs: None)
    reported = {}
    monkeypatch.setattr(data_module, "gather_log_data", lambda name, args, step, metrics, *_: reported.update(metrics))
    monkeypatch.setattr(data_module, "maybe_padded_total_lengths", lambda *_args, **_kwargs: None)

    args = Namespace(
        qkv_format="thd",
        is_vl_model=False,
        uses_unsplit_forward=False,
        dynamic_context_parallel=False,
        use_opd=False,
        rollout_batch_size=2,
        n_samples_per_prompt=1,
        ci_test=False,
        log_multi_turn=False,
        log_correct_samples=False,
        opd_fkl_entropy_gate=False,
    )
    rollout_data = {
        "total_lengths": [4, 6],
        "response_lengths": [2, 3],
        "loss_masks": loss_masks,
        "mm_replay_tokens_cpu": [torch.arange(2, 10, 2), torch.arange(6)],
    }

    data_module.log_rollout_data(rollout_id=0, args=args, rollout_data=rollout_data)

    assert requested_devices == ["training-device"]
    assert "total_lengths" in reported and "mm_replay_tokens_cpu" not in reported


def test_concat_rollout_batches_preserves_order_and_scalar_metadata(monkeypatch):
    data_module = _load_data_module(monkeypatch)

    merged = data_module.concat_rollout_batches(
        [
            {
                "tokens": ["a", "b"],
                "total_lengths": [1, 2],
                "scores": torch.tensor([[1], [2]]),
                "weight_version": 7,
            },
            {
                "tokens": ["c"],
                "total_lengths": [3],
                "scores": torch.tensor([[3]]),
                "weight_version": 7,
            },
        ]
    )

    assert merged["tokens"] == ["a", "b", "c"]
    assert merged["total_lengths"] == [1, 2, 3]
    assert torch.equal(merged["scores"], torch.tensor([[1], [2], [3]]))
    assert merged["weight_version"] == 7


def test_get_data_iterator_uses_rollout_mini_boundaries_with_balance_data(monkeypatch):
    data_module = _load_data_module(monkeypatch)
    monkeypatch.setattr(
        data_module.mpu,
        "get_data_parallel_world_size",
        lambda with_context_parallel=False: 2,
        raising=False,
    )
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_group", lambda: object(), raising=False)
    monkeypatch.setattr(data_module.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(data_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(data_module.dist, "all_reduce", lambda tensor, op=None, group=None: None)

    args = Namespace(
        balance_data=True,
        global_batch_size=32,
        micro_batch_size=4,
        use_dynamic_batch_size=False,
        partial_rollout=False,
    )
    rollout_data = {
        "total_lengths": list(range(32)),
        data_module.ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY: [16, 16],
    }

    data_iterators, num_microbatches = data_module.get_data_iterator(args, object(), rollout_data)

    assert num_microbatches == [4, 4]
    iterator = data_iterators[0]
    first_step = [iterator.get_next(["total_lengths"])["total_lengths"] for _ in range(4)]
    second_step = [iterator.get_next(["total_lengths"])["total_lengths"] for _ in range(4)]
    assert first_step[0] == [0, 1, 2, 3]
    assert first_step[-1] == [12, 13, 14, 15]
    assert second_step[0] == [16, 17, 18, 19]
    assert second_step[-1] == [28, 29, 30, 31]


def test_get_data_iterator_balance_data_without_boundaries_uses_regular_steps(monkeypatch):
    data_module = _load_data_module(monkeypatch)
    monkeypatch.setattr(
        data_module.mpu,
        "get_data_parallel_world_size",
        lambda with_context_parallel=False: 2,
        raising=False,
    )
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_group", lambda: object(), raising=False)
    monkeypatch.setattr(data_module.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(data_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(data_module.dist, "all_reduce", lambda tensor, op=None, group=None: None)

    args = Namespace(
        balance_data=True,
        global_batch_size=16,
        micro_batch_size=4,
        use_dynamic_batch_size=False,
        partial_rollout=False,
    )
    rollout_data = {"total_lengths": list(range(16))}

    _, num_microbatches = data_module.get_data_iterator(args, object(), rollout_data)

    assert num_microbatches == [2, 2]


@pytest.mark.parametrize("cp_size", [1, 8])
@pytest.mark.parametrize("text_only", [False, True])
def test_sft_multimodal_metrics_include_text_samples(monkeypatch, cp_size, text_only):
    data_module = _load_data_module(monkeypatch)
    monkeypatch.setattr(data_module.mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(data_module.mpu, "is_pipeline_last_stage", lambda: True, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_context_parallel_world_size", lambda: cp_size, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_group", lambda **kwargs: object(), raising=False)
    monkeypatch.setattr(data_module.device_utils, "make_current_torch_device", lambda: "cpu")
    monkeypatch.setattr(data_module.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(data_module, "maybe_padded_total_lengths", lambda *args, **kwargs: None)
    captured = {}

    def capture(name, args, step, metrics, weights, reductions):
        captured.update(metrics=metrics, weights=weights, reductions=reductions)

    monkeypatch.setattr(data_module, "gather_log_data", capture)
    args = Namespace(
        loss_type="sft",
        sft_chunked_logits=False,
        qkv_format="thd",
        use_opd=False,
        rollout_batch_size=3,
        n_samples_per_prompt=1,
        ci_test=False,
        log_multi_turn=False,
        opd_fkl_entropy_gate=False,
    )
    batch = {
        "total_lengths": [10, 100, 80],
        "response_lengths": [10, 100, 80],
        "loss_masks": [],
        "learn_lengths": [4, 20, 60],
        "non_learn_lengths": [6, 80, 20],
    }
    if not text_only:
        batch["multimodal_train_inputs"] = [
            None,
            {"image_grid_thw": torch.tensor([[1, 14, 24]])},
            {
                "image_grid_thw": torch.tensor([[1, 8, 8], [1, 8, 8]]),
                "video_grid_thw": torch.tensor([[2, 4, 4]]),
                "audio_seqlens": torch.tensor([5]),
            },
        ]
    data_module.log_rollout_data(0, args, batch)

    assert "response_lengths" not in captured["metrics"]
    assert "total_lengths" not in captured["metrics"]
    for name, values in {
        "total_lengths": (10, 190 / 3, 100),
        "learn_lengths": (4, 28, 60),
        "non_learn_lengths": (6, 106 / 3, 80),
    }.items():
        for suffix, value in zip(("min", "mean", "max"), values, strict=True):
            assert captured["metrics"][f"{name}/{suffix}"] == pytest.approx(value)
        assert captured["weights"][f"{name}/mean"] == 3
    expected = {"image_count": (0, 1, 2), "multimodal_token_count": (0, 43, 84)}
    for name, values in expected.items():
        for suffix, value in zip(("min", "mean", "max"), values, strict=True):
            assert captured["metrics"][f"{name}/{suffix}"] == (0 if text_only else value)
        assert captured["weights"][f"{name}/mean"] == 3
        assert captured["reductions"][f"{name}/min"] == "min"
        assert captured["reductions"][f"{name}/max"] == "max"


@pytest.mark.parametrize("cp_size", [1, 8])
def test_gather_multimodal_metrics_weights_dp_samples_and_preserves_extrema(monkeypatch, cp_size):
    data_module = _load_data_module(monkeypatch)
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_rank", lambda **kwargs: 0, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_world_size", lambda **kwargs: 2 * cp_size, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_src_rank", lambda **kwargs: 0, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_group_gloo", lambda **kwargs: "dp_cp", raising=False)
    monkeypatch.setattr(data_module, "compute_rollout_step", lambda args, step: step)
    logged = []
    monkeypatch.setattr(
        data_module.tracking_utils, "log", lambda args, metrics, **kwargs: logged.append(metrics), raising=False
    )
    first = {"image_count/min": 0, "image_count/mean": 0.5, "image_count/max": 1}
    second = {"image_count/min": 3, "image_count/mean": 3, "image_count/max": 3}
    weights = {"image_count/mean": 2}

    def gather(local, output, *, dst, group):
        assert group == "dp_cp"
        output[:] = [(first, weights)] * cp_size + [(second, {"image_count/mean": 1})] * cp_size

    monkeypatch.setattr(data_module.dist, "gather_object", gather)
    result = data_module.gather_log_data(
        "rollout",
        Namespace(),
        2,
        first,
        weights,
        {"image_count/min": "min", "image_count/max": "max"},
    )
    assert result["rollout/image_count/min"] == 0
    assert result["rollout/image_count/mean"] == pytest.approx(4 / 3)
    assert result["rollout/image_count/max"] == 3
    assert logged == [result]


@pytest.mark.parametrize("first_stage", [True, False])
def test_native_vision_thd_keeps_image_spans_across_cp_and_text_samples(monkeypatch, first_stage):
    data = _load_data_module(monkeypatch)
    args = Namespace(
        loss_type="sft",
        is_vl_model=True,
        multimodal_input_packer_path="relax.models.deepseekv41.thd.images.pack_image_inputs",
        cp_partition_mode="contiguous",
    )
    monkeypatch.setattr(data, "get_args", lambda: args)
    monkeypatch.setattr(data, "PackedSeqParams", types.SimpleNamespace)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda: 1, raising=False)
    monkeypatch.setattr(data.mpu, "is_pipeline_first_stage", lambda: first_stage, raising=False)

    # The image starts at global row 4 and crosses the contiguous CP boundary at row 8.
    rows = [torch.arange(3), torch.tensor([11] + [99] * 8 + [13, 14])]
    pixels = torch.randn(25, 3, 14, 14)
    sample = {
        "image_grid_hws": torch.tensor([[5, 5]]),
        "image_spans": torch.tensor([[1, 8]]),
    }
    if first_stage:
        sample["pixel_values"] = pixels
    batch = {
        "tokens": rows,
        "total_lengths": [3, 11],
        "response_lengths": [3, 11],
        "loss_masks": [torch.tensor([0, 1, 1]), torch.tensor([0] * 9 + [1, 1])],
        "multimodal_train_inputs": [None, sample],
    }
    out = data.get_batch(iter([(batch, None)]), ["tokens"], pad_multiplier=2, allgather_cp=True, is_vl_model=True)
    assert "unsplit_tokens" not in out and "vlm_packed_seq_params" not in out
    assert out["packed_seq_params"].valid_seqlens_q_cpu == [3, 11]
    torch.testing.assert_close(out["tokens"], torch.tensor([[99, 99, 99, 99, 13, 14, 0, 0]]))
    mm = out["multimodal_train_inputs"]
    assert mm["image_spans"] == ((4, 8),)
    assert mm["image_grid_hws"] == ((5, 5),)
    if first_stage:
        torch.testing.assert_close(mm["pixel_values"], pixels)
    else:
        assert "pixel_values" not in mm


def test_bshd_allgather_ingestion_and_batch_share_physical_cp_length(monkeypatch):
    from relax.utils.data import stream_dataloader

    data = _load_data_module(monkeypatch)
    args = Namespace(
        train_backend="megatron",
        qkv_format="bshd",
        data_pad_size_multiplier=1,
        allgather_cp=True,
        use_opd=False,
        use_rollout_indexer_replay=False,
    )
    monkeypatch.setattr(data, "get_args", lambda: args)
    monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda: 1, raising=False)
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(stream_dataloader, "mpu", data.mpu)
    monkeypatch.setattr(stream_dataloader.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    batch = {
        "tokens": [torch.arange(3), torch.arange(10, 16)],
        "total_lengths": [3, 6],
        "response_lengths": [2, 3],
        "loss_masks": [[1, 1], [1, 1, 1]],
        "rollout_log_probs": [[-1, -2], [-3, -4, -5]],
    }
    stream_dataloader.post_process_rollout_data(args, batch)
    result = data.get_batch(iter([(batch, None)]), list(batch), pad_multiplier=1, qkv_format="bshd", allgather_cp=True)
    assert result["max_seq_lens"] == [8, 8]
    assert result["tokens"].tolist() == [[0, 0, 0, 0], [14, 15, 0, 0]]
    assert result["full_loss_masks"].tolist() == [[0, 0, 0, 0], [1, 0, 0, 0]]
    assert [values.tolist() for values in result["rollout_log_probs"]] == [[], [-3, -4, -5]]


@pytest.mark.parametrize(
    "enabled,targets,alignment,expected_lengths",
    [
        (False, None, None, [40, 88]),
        (True, None, 128, [128, 128]),
        (False, ["routed-experts"], None, [40, 88]),
        (False, ["attention", "routed-experts"], 32, [64, 96]),
    ],
)
def test_vl_cp_fp8_padding_preserves_supervised_tokens(monkeypatch, enabled, targets, alignment, expected_lengths):
    data_module = _load_data_module(monkeypatch)
    args = Namespace(
        qwen38_sft_mok_packing=enabled,
        moe_megakernel_backend="mok",
        fp8=None if targets else "e4m3",
        fp8_target_modules=targets,
        fp8_recipe="tensorwise" if targets else "mxfp8",
        enable_mtp_training=True,
        loss_type="sft",
    )
    monkeypatch.setattr(data_module, "get_args", lambda: args)
    monkeypatch.setattr(data_module, "PackedSeqParams", types.SimpleNamespace)
    monkeypatch.setattr(data_module.mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_context_parallel_world_size", lambda: 4, raising=False)
    lengths = [37, 83]
    supervised = []
    for rank in range(4):
        monkeypatch.setattr(data_module.mpu, "get_context_parallel_rank", lambda: rank, raising=False)
        tokens = [torch.arange(n) + 1000 * i for i, n in enumerate(lengths)]
        raw = dict(
            tokens=tokens,
            total_lengths=lengths,
            response_lengths=lengths,
            loss_masks=[torch.ones(n, dtype=torch.int) for n in lengths],
        )
        batch = data_module.get_batch(
            iter([(raw, None)]), list(raw), is_vl_model=True, pack_device=torch.device("cpu")
        )
        assert batch["padded_total_lengths"] == expected_lengths
        assert batch["unsplit_attention_mask"].sum(dim=1).tolist() == lengths
        assert batch["vlm_packed_seq_params"].qsa_select_offsets_cpu == (0, expected_lengths[0], sum(expected_lengths))
        params = batch["vlm_packed_seq_params"]
        assert getattr(params, "qwen38_sft_document_alignment", None) == alignment
        labels = batch["unsplit_mtp_labels"]
        mask = batch["unsplit_mtp_loss_mask"].bool()
        assert labels.shape == mask.shape == (1, sum(expected_lengths) // 4)
        supervised.extend(labels[mask].tolist())
    # Each true next-token target occurs exactly once across CP ranks; pads
    # contribute neither labels nor loss weight, even when a rank is all pad.
    expected = list(range(1, 37)) + list(range(1001, 1083))
    assert sorted(supervised) == expected


@pytest.mark.parametrize("enabled,expected_batches", [(True, 2), (False, 1)])
def test_vl_cp_mxfp8_planning_accounts_for_physical_padding(monkeypatch, enabled, expected_batches):
    data_module = _load_data_module(monkeypatch)
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_world_size", lambda **kwargs: 1, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_data_parallel_group", lambda: object(), raising=False)
    monkeypatch.setattr(data_module.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_context_parallel_world_size", lambda: 4, raising=False)
    monkeypatch.setattr(data_module.mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(data_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(data_module.dist, "all_reduce", lambda tensor, op=None, group=None: None)
    args = Namespace(
        qwen38_sft_mok_packing=enabled,
        balance_data=False,
        global_batch_size=3,
        use_dynamic_batch_size=True,
        partial_rollout=False,
        max_tokens_per_gpu=64,
        allgather_cp=False,
        sft_packing_strategy="binpack",
        qkv_format="thd",
        is_vl_model=True,
        moe_megakernel_backend="mok",
        fp8="e4m3",
        fp8_recipe="mxfp8",
    )
    iterators, counts = data_module.get_data_iterator(args, object(), {"total_lengths": [37, 83, 97]})
    assert counts == [expected_batches]
    batches = [iterators[0].get_next(["total_lengths"])["total_lengths"] for _ in range(expected_batches)]
    assert sorted(length for batch in batches for length in batch) == [37, 83, 97]
    # Each document occupies 32 local rows after MXFP8 alignment. Three
    # documents fit by raw lengths but exceed this 64-row physical budget.
    if enabled:
        assert all(len(batch) * 32 <= 64 for batch in batches)


@pytest.mark.parametrize("cp,budget", [(2, 65536), (4, 32768), (2, 65537)])
def test_mimo_cp_planning_includes_document_and_local_tail_padding(monkeypatch, cp, budget):
    data = _load_data_module(monkeypatch)
    for method, value in (
        ("get_data_parallel_world_size", 1),
        ("get_data_parallel_group", None),
        ("get_virtual_pipeline_model_parallel_world_size", None),
        ("get_context_parallel_world_size", cp),
        ("get_tensor_model_parallel_world_size", 2),
    ):
        monkeypatch.setattr(data.mpu, method, lambda value=value, **kwargs: value, raising=False)
    monkeypatch.setattr(data.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(data.dist, "all_reduce", lambda tensor, op=None, group=None: None)
    lengths = [4095, 4097] + [4096] * 30
    args = Namespace(
        balance_data=False,
        global_batch_size=len(lengths),
        use_dynamic_batch_size=True,
        partial_rollout=False,
        max_tokens_per_gpu=budget,
        allgather_cp=False,
        data_pad_size_multiplier=128,
        sft_packing_strategy="binpack",
        qkv_format="thd",
        mimo_local_image_cp=True,
    )
    assert data._get_micro_batch_token_capacity(args, budget, cp) == cp * (budget // 256) * 256
    it, counts = data.get_data_iterator(args, [], {"total_lengths": lengths})
    assert counts == [2]
    for _ in range(counts[0]):
        docs = it[0].get_next(["total_lengths"])["total_lengths"]
        local = sum(2 * ((n + 2 * cp - 1) // (2 * cp)) for n in docs)
        assert (local + 255) // 256 * 256 <= budget
