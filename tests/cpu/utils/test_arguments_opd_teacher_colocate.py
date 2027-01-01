# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture()
def arguments_module(monkeypatch):
    router_pkg = ModuleType("sglang_router")
    launch_router = ModuleType("sglang_router.launch_router")
    launch_router.RouterArgs = object
    monkeypatch.setitem(sys.modules, "sglang_router", router_pkg)
    monkeypatch.setitem(sys.modules, "sglang_router.launch_router", launch_router)

    sglang_arguments = ModuleType("relax.backends.sglang.arguments")
    sglang_arguments.sglang_parse_args = lambda: None
    sglang_arguments.validate_args = lambda args: args
    monkeypatch.setitem(sys.modules, "relax.backends.sglang.arguments", sglang_arguments)

    device = ModuleType("relax.utils.device")
    device.get_dist_backend = lambda: "gloo"
    monkeypatch.setitem(sys.modules, "relax.utils.device", device)

    eval_config = ModuleType("relax.utils.training.eval_config")
    eval_config.EvalDatasetConfig = dict
    eval_config.build_eval_dataset_configs = lambda args, datasets_config, defaults: []
    eval_config.build_named_prompt_data_configs = lambda values: []
    eval_config.ensure_dataset_list = lambda values: values or []
    monkeypatch.setitem(sys.modules, "relax.utils.training.eval_config", eval_config)

    sys.modules.pop("relax.utils.arguments", None)
    module = importlib.import_module("relax.utils.arguments")
    yield module
    sys.modules.pop("relax.utils.arguments", None)


@pytest.mark.parametrize("megatron_registers_flag", [False, True])
def test_transpose_cache_opt_out_survives_partial_cli_parsing(arguments_module, megatron_registers_flag):
    parser = argparse.ArgumentParser()
    flag = "--disable-parameter-transpose-cache"
    if megatron_registers_flag:
        parser.add_argument(flag, action="store_true")
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    arguments_module.get_slime_extra_args_provider()(parser)

    args, unknown = parser.parse_known_args([flag, "--sglang-disable-overlap-schedule"])
    assert unknown == ["--sglang-disable-overlap-schedule"]
    assert args.disable_parameter_transpose_cache
    assert not parser.parse_args([]).disable_parameter_transpose_cache


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], True),
        (["--recompute-loss-function-use-reentrant"], True),
        (["--no-recompute-loss-function-use-reentrant"], False),
    ],
)
def test_recompute_loss_function_use_reentrant_option(arguments_module, argv, expected):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = argparse.ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)

    args = parser.parse_args(argv)

    assert args.recompute_loss_function_use_reentrant is expected


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], "error"),
        (["--sft-invalid-multimodal-strategy", "skip"], "skip"),
    ],
)
def test_sft_invalid_multimodal_strategy_option(arguments_module, argv, expected):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = argparse.ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)

    args = parser.parse_args(argv)

    assert args.sft_invalid_multimodal_strategy == expected


def _opd_args() -> SimpleNamespace:
    return SimpleNamespace(
        dump_agentic_obs=None,
        mtp_detach_paths=("embedding", "backbone", "lm-head"),
        sft_training_mode="sft",
        genrm_instances=None,
        autoscaler_config=None,
        s3_model_shm_root="/dev/shm",
        selective_offload=False,
        agentic_custom_advantage_path=None,
        generation_task=None,
        mtp_only_training=False,
        custom_rm_path=None,
        ref_update_interval=None,
        loss_type="grpo",
        calculate_per_token_loss=False,
        lora_rank=0,
        lora_target_modules=None,
        lora_scope="all",
        lora_merge_mode=False,
        lora_adapter_mode=False,
        task_type="causal_lm",
        num_labels=None,
        eval_config=None,
        eval_prompt_data=None,
        disable_thinking=False,
        max_staleness=0,
        sft_max_in_flight_steps=None,
        sft_tq_timeout_minutes=None,
        use_agentic_rollout=False,
        agentic_runtime_groups=None,
        agentic_prepare_groups=16,
        partial_rollout=False,
        use_rollout_routing_replay=False,
        distributed_timeout_minutes=30,
        kl_coef=0.0,
        kl_loss_coef=0.0,
        use_kl_loss=False,
        dpo_beta=0.1,
        rollout_temperature=1.0,
        ref_load="/student",
        opd_teacher_timeout_s=600,
        opd_log_prob_top_k=0,
        opd_token_selection="student_sampled",
        opd_student_eos_token_id=None,
        opd_kl_type="reverse_kl",
        use_opd=True,
        opd_fkl_entropy_gate=False,
        opd_kl_coef=1.0,
        opd_loss_coef=0.0,
        opd_teacher_prompt_key=None,
        opd_teacher_image_key=None,
        opd_teacher_delta_dir=None,
        opd_teacher_key=None,
        opd_teacher_eos_token_id=None,
        opd_teacher_response_prefix_token_ids=None,
        opd_teacher_routes=None,
        teacher_num_gpus_per_engine=None,
        opd_teacher_video_key=None,
        opd_teacher_audio_key=None,
        multimodal_keys=None,
        opd_per_token_clip=None,
        opd_is_clip=None,
        opd_mask_on_success=False,
        opd_only_reward=False,
        opd_log_prob_dump_dir=None,
        opd_type="sglang",
        opd_teacher_load=None,
        sft_async_prepack=False,
        qwen38_sft_mok_packing=False,
        sft_train_data_prefetch=False,
        teacher_hf_checkpoint="/teacher",
        resource={"actor": [1, 8], "rollout": [1, 4], "teacher": [1, 4]},
        opd_teacher_url=None,
        rm_url="http://teacher/generate",
        megatron_to_hf_mode="bridge",
        load=None,
        hf_checkpoint="/student",
        eval_interval=None,
        eval_size=None,
        custom_dataset_class_path=None,
        custom_megatron_init_path=None,
        ref_ckpt_step=None,
        sampling_config=None,
        dump_agentic_obs_media=False,
        apply_chat_template_kwargs={},
        conversation_key_map=None,
        custom_reward_post_process_path=None,
        sft_cpt_template="raw",
        sft_ignore_empty_think=False,
        sft_loss_last_turn_only=False,
        sft_mask_reasoning=False,
        sft_dp_balance_strategy="kk",
        sft_wholepack=False,
        system_prompt=None,
        train_env_vars={},
        use_unbiased_kl=False,
        save_interval=None,
        save_lora_only=False,
        save=None,
        sft_predict_interval=None,
        advantage_estimator="grpo",
        normalize_advantages=False,
        rewards_normalization=True,
        rollout_batch_size=4,
        n_samples_per_prompt=8,
        global_batch_size=32,
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_tis=False,
        get_mismatch_metrics=False,
        use_dynamic_batch_size=False,
        max_tokens_per_gpu=None,
        log_probs_max_tokens_per_gpu=None,
        eps_clip_high=None,
        eps_clip=0.2,
        eval_reward_key=None,
        reward_key="reward",
        rm_type_fallback=None,
        dump_details=None,
        load_debug_rollout_data=None,
        critic_num_gpus_per_node=None,
        critic_num_nodes=None,
        critic_load=None,
        critic_lr=None,
        lr=1e-6,
        offload=False,
        only_load_weight=False,
        train_memory_margin_bytes=0,
        debug_rollout_only=False,
        debug_train_only=False,
        balance_data=False,
        genrm_model_path=None,
        rollout_num_gpus=4,
        actor_num_gpus_per_node=8,
        actor_num_nodes=1,
        offload_train=None,
        offload_rollout=None,
        rollout_function_path="relax.engine.rollout.generate_rollout",
        eval_function_path=None,
        num_steps_per_rollout=None,
        data_pad_size_multiplier=128,
        over_sampling_batch_size=None,
        num_epoch=None,
        num_rollout=1,
        rollout_global_dataset=True,
        enable_mtp_training=False,
        mtp_num_layers=None,
        use_routing_replay=False,
        custom_config_path=None,
        use_swanlab=False,
        eval_max_context_len=None,
        rollout_max_context_len=None,
        rollout_max_prompt_len=None,
        qkv_format="sbhd",
        train_backend="megatron",
        only_train_params_name_list=None,
        freeze_params_name_list=None,
        rotate_ckpt=False,
        async_save=False,
        genrm_engine_config=None,
        genrm_sampling_config=None,
        colocate=False,
        colocate_expert_weight_routing=False,
        hybrid=False,
        fully_async=False,
        sft_chunked_logits=False,
        save_hf=None,
        save_hf_dtype="bf16",
        save_hf_fp8_quant_mode="block",
        save_hf_fp8_block_size=None,
        save_hf_post_hook_path=None,
        use_rollout_indexer_replay=False,
        use_rollout_mm_embedding_replay=False,
    )


def test_opd_sampled_token_loss_is_accepted(arguments_module):
    args = _opd_args()
    args.opd_kl_coef = 0.0
    args.opd_loss_coef = 1.0
    args.opd_token_selection = "student_sampled"

    # student_sampled + loss mode is supported via the 1D reverse-KL path
    # (see compute_policy_opd_loss); validation must not reject it.
    arguments_module.relax_validate_args(args)


def _opd_kl_args(selection: str, kl_type: str, *, eopd: bool) -> SimpleNamespace:
    args = _opd_args()
    args.opd_token_selection = selection
    args.opd_log_prob_top_k = 2
    args.opd_kl_type = kl_type
    args.opd_jsd_alpha = 0.5
    args.opd_norm_mode = "norm"
    args.opd_log_prob_min_clamp = None
    args.opd_loss_coef = 1.0 if eopd else 0.0
    args.opd_fkl_entropy_gate = eopd
    return args


@pytest.mark.parametrize(
    ("selection", "kl_type", "eopd"),
    [("teacher_topk", "forward_kl", True), ("union", "jsd", True), ("student_sampled", "jsd", False)],
)
def test_opd_rejects_distribution_kl_for_sampled_advantages(arguments_module, selection, kl_type, eopd):
    args = _opd_kl_args(selection, kl_type, eopd=eopd)

    with pytest.raises(ValueError, match="opd-kl-type"):
        arguments_module.relax_validate_args(args)


@pytest.mark.parametrize(
    ("selection", "kl_type", "eopd"),
    [
        ("teacher_topk", "reverse_kl", True),
        ("union", "low_var_kl", True),
        ("teacher_topk", "forward_kl", False),
        ("union", "jsd", False),
    ],
)
def test_opd_accepts_kl_for_effective_advantage_path(arguments_module, selection, kl_type, eopd):
    args = _opd_kl_args(selection, kl_type, eopd=eopd)

    arguments_module.relax_validate_args(args)


@pytest.mark.parametrize(
    ("selection", "eopd", "override", "match"),
    [
        ("teacher_topk", True, "opd_kl_type: jsd", "opd-kl-type"),
        ("student_sampled", False, "opd_kl_type: forward_kl", "opd-kl-type"),
        ("union", False, "opd_fkl_entropy_gate: true", "requires both"),
    ],
)
def test_opd_revalidates_yaml_overrides_at_startup(arguments_module, tmp_path, selection, eopd, override, match):
    args = _opd_kl_args(selection, "reverse_kl", eopd=eopd)
    if not eopd:
        args.opd_kl_coef = 0.0
        args.opd_loss_coef = 1.0
    config = tmp_path / "override.yaml"
    config.write_text(override + "\n")
    args.custom_config_path = str(config)

    with pytest.raises(ValueError, match=match):
        arguments_module.relax_validate_args(args)


@pytest.mark.parametrize(("selection", "eopd"), [("teacher_topk", True), ("student_sampled", False)])
def test_opd_rejects_jsd_before_updating_sampled_advantages(selection, eopd):
    import torch

    from relax.utils.opd.opd_utils import apply_opd_to_advantages

    args = _opd_kl_args(selection, "jsd", eopd=eopd)
    data = {
        "rollout_log_probs": [torch.tensor([-1.0, -2.0])],
        "teacher_log_probs": [torch.tensor([-2.0, -1.0])],
    }
    advantages = [torch.tensor([1.0, -1.0])]
    original = advantages[0].clone()

    with pytest.raises(ValueError, match="opd-kl-type"):
        apply_opd_to_advantages(args, data, advantages)
    assert torch.equal(advantages[0], original)


def test_opd_rejects_jsd_before_reducing_sampled_loss():
    import torch

    from relax.utils.opd.opd_utils import compute_policy_opd_loss

    args = _opd_kl_args("student_sampled", "jsd", eopd=False)
    args.opd_kl_coef = 0.0
    args.opd_loss_coef = 1.0
    log_probs = torch.tensor([-1.0, -2.0])
    batch = {
        "teacher_log_probs": [torch.tensor([-2.0, -1.0])],
        "response_lengths": [2],
        "loss_masks": [torch.ones(2)],
    }

    with pytest.raises(ValueError, match="opd-kl-type"):
        compute_policy_opd_loss(
            args=args,
            batch=batch,
            metric_reducer=torch.mean,
            log_probs=log_probs,
            old_log_probs=log_probs,
            log_probs_and_entropy={},
        )


def test_managed_opd_teacher_colocate_preserves_rollout_resource_split(arguments_module):
    args = _opd_args()
    args.colocate = True

    arguments_module.relax_validate_args(args)

    assert args.rollout_num_gpus == 4


@pytest.mark.parametrize("rollout_gpus", [None, 4])
def test_rollout_only_preserves_multi_teacher_gpu_split(arguments_module, rollout_gpus: int | None) -> None:
    args = _opd_args()
    args.debug_rollout_only = args.colocate = True
    args.teacher_hf_checkpoint = None
    args.opd_teacher_routes = '{"math": "/math", "code": "/code"}'
    args.rollout_num_gpus = rollout_gpus

    arguments_module.relax_validate_args(args)

    assert args.colocate
    assert args.rollout_num_gpus == 4
    assert args.actor_num_gpus_per_node * args.actor_num_nodes == 8
    assert args.offload_rollout is False


def test_rollout_only_with_external_teacher_uses_student_gpus(arguments_module) -> None:
    args = _opd_args()
    args.debug_rollout_only = args.colocate = True
    args.teacher_hf_checkpoint = None
    args.opd_teacher_url = "http://teacher/generate"
    del args.resource["teacher"]

    arguments_module.relax_validate_args(args)

    assert not args.colocate
    assert args.actor_num_gpus_per_node * args.actor_num_nodes == args.rollout_num_gpus == 4


def test_sequence_classification_accepts_multimodal_keys(arguments_module):
    args = _opd_args()
    args.loss_type = "sft"
    args.task_type = "seq_cls"
    args.label_key = "label"
    args.prompt_data = ["/train.jsonl"]
    args.num_labels = 3
    args.classification_threshold = 0.5
    args.multimodal_keys = {"image": "images"}
    args.use_dynamic_batch_size = True
    args.max_tokens_per_gpu = 4096
    args.sft_chunked_logits = False
    args.allgather_cp = False
    args.sft_oversize_strategy = "keep"
    args.custom_dataset_class_path = None
    args.save_hf = None

    arguments_module.relax_validate_args(args)

    assert args.multimodal_keys == {"image": "images"}


def test_arguments_dynamic_context_parallel_allows_sft_eval(arguments_module):
    args = _opd_args()
    args.loss_type = "sft"
    args.dynamic_context_parallel = True
    args.eval_interval = 10
    args.eval_size = 0.1
    args.prompt_data = ["/train.jsonl"]
    args.sft_oversize_strategy = "drop"
    args.sft_oversize_custom_function_path = None
    args.use_dynamic_batch_size = True
    args.max_tokens_per_gpu = 4096
    args.rollout_max_context_len = 4096

    arguments_module.relax_validate_args(args)

    assert args.dynamic_context_parallel is True
    assert args.eval_interval == 10
    assert args.eval_size == 0.1
