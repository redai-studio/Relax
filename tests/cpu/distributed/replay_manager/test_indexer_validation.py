# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest

from relax.distributed.replay_manager.validation import validate_indexer_replay_args


@pytest.fixture
def replay_args():
    return SimpleNamespace(
        loss_type="policy_loss",
        train_backend="megatron",
        colocate=True,
        partial_rollout=False,
        fully_async=False,
        hybrid=False,
        use_agentic_rollout=False,
        rollout_function_path="relax.engine.rollout.sglang_rollout.generate_rollout",
        custom_generate_function_path=None,
        qkv_format="thd",
        context_parallel_size=4,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        dynamic_context_parallel=False,
        enable_mtp_training=False,
        sglang_speculative_algorithm=None,
        dsa_indexer_loss_coeff=0,
        recompute_granularity="full",
        recompute_method="uniform",
        allgather_cp=True,
        cp_partition_mode="contiguous",
        sglang_enable_dp_attention=True,
        custom_megatron_init_path=None,
        multimodal_keys=None,
    )


def test_default_indexer_layout_remains_supported(replay_args):
    validate_indexer_replay_args(replay_args, is_offline=False)


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"allgather_cp": False, "cp_partition_mode": "zigzag"}, "non-contiguous"),
        ({"multimodal_keys": {"image": "image"}}, "multimodal model"),
        ({"sglang_enable_dp_attention": False}, "attention TP>1"),
    ],
)
def test_default_indexer_layout_still_rejects_unsupported_settings(replay_args, overrides, reason):
    vars(replay_args).update(overrides)
    with pytest.raises(ValueError, match=reason):
        validate_indexer_replay_args(replay_args, is_offline=False)


def install_validator(monkeypatch, validator):
    # Plugin loading is the boundary; execute the supplied validator normally.
    from relax.utils import misc

    monkeypatch.setattr(misc, "load_function", lambda path: SimpleNamespace(validate_indexer_replay_args=validator))


def test_custom_model_validator_receives_layout_and_can_reject_it(monkeypatch, replay_args):
    seen = []

    def validate(args):
        seen.append((args.cp_partition_mode, args.multimodal_keys))
        return [] if args.cp_partition_mode == "zigzag" else ["custom layout mismatch"]

    install_validator(monkeypatch, validate)
    replay_args.custom_megatron_init_path = "adapter.initialize"
    replay_args.allgather_cp = False
    replay_args.cp_partition_mode = "zigzag"
    replay_args.multimodal_keys = {"image": "image"}
    validate_indexer_replay_args(replay_args, is_offline=False)
    assert seen == [("zigzag", {"image": "image"})]
    replay_args.cp_partition_mode = "contiguous"
    with pytest.raises(ValueError, match="custom layout mismatch"):
        validate_indexer_replay_args(replay_args, is_offline=False)


@pytest.mark.parametrize(
    "field, value",
    [
        ("tensor_model_parallel_size", 2),
        ("dynamic_context_parallel", True),
        ("colocate", False),
        ("partial_rollout", True),
        ("dsa_indexer_loss_coeff", 0.01),
    ],
)
def test_custom_validator_cannot_bypass_shared_constraints(monkeypatch, replay_args, field, value):
    def validate(args):
        pytest.fail("model validator ran before shared constraints passed")

    install_validator(monkeypatch, validate)
    replay_args.custom_megatron_init_path = "adapter.initialize"
    setattr(replay_args, field, value)
    with pytest.raises(ValueError, match="use-rollout-indexer-replay"):
        validate_indexer_replay_args(replay_args, is_offline=False)


def test_invalid_validator_registration_is_an_error(monkeypatch, replay_args):
    install_validator(monkeypatch, True)
    replay_args.custom_megatron_init_path = "adapter.initialize"
    with pytest.raises(TypeError, match="must be callable"):
        validate_indexer_replay_args(replay_args, is_offline=False)


@pytest.fixture
def qwen4_replay_args(monkeypatch, replay_args):
    from relax.distributed.replay_manager import core
    from relax.utils import misc

    config = SimpleNamespace(
        model_type="qwen4_moe_text",
        indexer_compress_ratio=4,
        indexer_budget=2048,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        max_position_embeddings=262144,
    )
    # HF loading is I/O; the real model validator and manager transition run below.
    monkeypatch.setattr(misc, "get_hf_config", lambda path: config)
    monkeypatch.setattr(core, "replay_data_manager", core.ReplayManager())
    for name, value in {
        "RELAX_QWEN38_QSA_COMMUNITY_BACKEND": "mixed",
        "RELAX_QWEN38_QSA_FUSED_ATTENTION": "0",
        "RELAX_QWEN38_QSA_TP_SELECTOR": "1",
        "RELAX_QWEN38_QSA_FUSED_SELECTOR": "0",
        "RELAX_QWEN38_QSA_SELECTOR_BACKEND": "torch",
        "RELAX_REPLAY_REFERENCES": "0",
        "RELAX_REPLAY_RUN_ID": "",
    }.items():
        monkeypatch.setenv(name, value)
    vars(replay_args).update(
        hf_checkpoint="unused-hf-directory",
        context_parallel_size=1,
        pipeline_model_parallel_size=1,
        sglang_context_length=12288,
        sglang_chunked_prefill_size=4096,
        custom_megatron_init_path="relax.models.qwen4.replay.initialize",
    )
    return replay_args, config


def test_qwen4_cp1_validator_enables_reference_delivery(monkeypatch, qwen4_replay_args):
    import os

    from relax.distributed.replay_manager import core

    args, _ = qwen4_replay_args
    validate_indexer_replay_args(args, is_offline=False)
    assert core.replay_data_manager.uses_references
    assert core.replay_data_manager.config.run_id == os.environ["RELAX_REPLAY_RUN_ID"]
    assert os.environ["RELAX_REPLAY_REFERENCES"] == "1"


@pytest.mark.parametrize(
    "target,field,value,reason",
    [
        ("env", "RELAX_QWEN38_QSA_SELECTOR_BACKEND", "dosa", "torch/radix"),
        ("args", "sglang_chunked_prefill_size", 0, "chunked prefill"),
        ("config", "indexer_compress_ratio", 8, "R4/budget2048"),
        ("config", "model_type", "qwen3_5", "requires Qwen4"),
        ("args", "context_parallel_size", 2, "CP1/PP1"),
        ("args", "tensor_model_parallel_size", 2, "TP>1/sequence parallel"),
    ],
)
def test_qwen4_unsupported_layout_fails_before_reference_initialization(
    monkeypatch,
    qwen4_replay_args,
    target,
    field,
    value,
    reason,
):
    from relax.distributed.replay_manager import core

    args, config = qwen4_replay_args
    if target == "env":
        monkeypatch.setenv(field, value)
    else:
        setattr(args if target == "args" else config, field, value)
    with pytest.raises(ValueError, match=reason):
        validate_indexer_replay_args(args, is_offline=False)
    assert not core.replay_data_manager.uses_references
