# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise the native CP2 pack exception and the vocabulary workspace it
needs."""

from types import SimpleNamespace

import pytest
import torch

from relax.models.qwen4.policy_scores import uses_chunked_response_head
from relax.utils.train_infer_bitwise import configure_train_infer_bitwise
from tests.cpu.backends.megatron.test_rloo_policy_loss_dispatch import loss_module
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture
from tests.cpu.utils.test_arguments_rloo import _rloo_args


arguments_module = _arguments_module_fixture


def _native_args(**overrides):
    args = _rloo_args(
        advantage_estimator="grpo",
        loss_type="policy_loss",
        use_opd=False,
        opd_kl_coef=0.0,
        opd_loss_coef=0.0,
        train_infer_bitwise=False,
        batch_invariant_mode=False,
        sglang_enable_deterministic_inference=False,
        tensor_model_parallel_size=1,
        context_parallel_size=2,
        pipeline_model_parallel_size=1,
        linear_cp_mode="headwise",
        dynamic_context_parallel=False,
        allgather_cp=False,
        qkv_format="thd",
        bf16=True,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=16384,
        log_probs_max_tokens_per_gpu=32768,
        rollout_max_context_len=65536,
        seq_length=65536,
        log_probs_chunk_size=2,
        entropy_coef=0.0,
        rollout_temperature=1.0,
    )
    vars(args).update(overrides)
    return args


def test_native_cp2_singleton_uses_bounded_head_with_native_scores(arguments_module, monkeypatch):
    monkeypatch.setattr("relax.utils.misc.get_hf_config", lambda _: SimpleNamespace(model_type="qwen4_moe"))
    args = _native_args()
    arguments_module.relax_validate_args(args)
    assert uses_chunked_response_head(args)
    assert not args.batch_invariant_mode and not args.sglang_enable_deterministic_inference
    assert (args.max_tokens_per_gpu, args.log_probs_max_tokens_per_gpu, args.rollout_max_context_len) == (
        16384,
        32768,
        65536,
    )

    # With 12 physical rows, rank 1 owns rows 3..8 and predicts tokens 4..9.
    # The first document's only target belongs to rank 0.
    monkeypatch.setattr(loss_module.mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    hidden = torch.arange(12, dtype=torch.bfloat16).reshape(1, 6, 2).div(8).requires_grad_()
    weight = torch.tensor([[0.25, -0.5], [0.5, 0.75], [-0.75, 0.0]], requires_grad=True)
    labels = torch.tensor([0, 2, 1, 0, 1, 2])

    def head(block):
        assert block.shape[0] <= args.log_probs_chunk_size
        # Keep a float master for dW accumulation and return BF16 logits.
        return torch.nn.functional.linear(block.float(), weight).bfloat16(), None

    def score():
        _, result = loss_module.get_log_probs_and_entropy(
            hidden,
            args=args,
            unconcat_tokens=[torch.zeros(12, dtype=torch.long), torch.cat((torch.zeros(4, dtype=torch.long), labels))],
            total_lengths=[12, 10],
            response_lengths=[1, 6],
            padded_total_lengths=[12, 12],
            dynamic_cp_size=2,
            dynamic_cp_rank=1,
            cp_output_is_zigzag=True,
            response_only_logits=True,
            lm_head_forward=head,
            with_entropy=True,
        )
        assert result["log_probs"][0].numel() == 0
        return result["log_probs"][1], result["entropy"][1]

    expected = torch.log_softmax((hidden[0].float() @ weight.T).bfloat16().float(), dim=-1)
    target = expected[torch.arange(6), labels]
    with torch.no_grad():
        old, _ = score()
    current, entropy = score()
    torch.testing.assert_close(old, target)
    torch.testing.assert_close(current, target)
    torch.testing.assert_close(entropy, -(expected.exp() * expected).sum(-1))
    current.sum().backward()
    torch.testing.assert_close((hidden.grad, weight.grad), torch.autograd.grad(target.sum(), (hidden, weight)))


@pytest.mark.parametrize(
    ("model_type", "overrides"),
    [
        ("qwen3_5_moe", {}),
        ("qwen4_moe", {"allgather_cp": True}),
        ("qwen4_moe", {"train_env_vars": {"RELAX_QWEN38_CP_QUAD_ZIGZAG": "1"}}),
        ("qwen4_moe", {"log_probs_chunk_size": 0}),
        ("qwen4_moe", {"batch_invariant_mode": True}),
        ("qwen4_moe", {"log_probs_max_tokens_per_gpu": 16384}),
    ],
)
def test_native_cp2_singleton_rejects_unsupported_heads(arguments_module, monkeypatch, model_type, overrides):
    monkeypatch.setattr("relax.utils.misc.get_hf_config", lambda _: SimpleNamespace(model_type=model_type))
    with pytest.raises(ValueError, match="must be >= rollout_max_context_len"):
        arguments_module.relax_validate_args(_native_args(**overrides))


def test_bitwise_rejects_unsupported_layout_and_indexer_precision(monkeypatch):
    monkeypatch.setattr("relax.utils.misc.get_hf_config", lambda _: SimpleNamespace(model_type="qwen4_moe"))
    args = _native_args(
        train_infer_bitwise=True,
        expert_tensor_parallel_size=1,
        expert_model_parallel_size=8,
        rollout_num_gpus_per_engine=4,
        sglang_dp_size=1,
        sglang_attn_dp_size=2,
        sglang_pp_size=1,
        sglang_ep_size=1,
        rollout_external=False,
        sglang_config=None,
        prefill_num_servers=None,
        sglang_kv_cache_dtype="auto",
        sglang_mamba_ssm_dtype=None,
        qsa_indexer_loss_coeff=0,
    )
    monkeypatch.setenv("RELAX_QWEN38_CP_QUAD_ZIGZAG", "1")
    with pytest.raises(ValueError, match="CP_QUAD_ZIGZAG"):
        configure_train_infer_bitwise(args)
    monkeypatch.delenv("RELAX_QWEN38_CP_QUAD_ZIGZAG")
    with pytest.raises(ValueError, match="attention DP1"):
        configure_train_infer_bitwise(args)
    args.sglang_attn_dp_size = 1
    args.sglang_qsa_indexer_dtype = "fp8_e4m3"
    with pytest.raises(ValueError, match="BF16 QSA indexer"):
        configure_train_infer_bitwise(args)
    args.sglang_qsa_indexer_dtype = "auto"
    configure_train_infer_bitwise(args)
    assert not args.batch_invariant_mode and args.sglang_enable_deterministic_inference
    assert args.train_env_vars["RELAX_TRAIN_INFER_BITWISE"] == "1"
    args.batch_invariant_mode = True
    with pytest.raises(ValueError, match="--batch-invariant-mode"):
        configure_train_infer_bitwise(args)
