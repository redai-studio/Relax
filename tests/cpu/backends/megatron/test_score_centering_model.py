# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""RL selective logits use the original head for GRPO and Score Centering."""

from argparse import Namespace

import pytest

from relax.backends.megatron.model import _use_rl_selective_logits


def _args(**overrides):
    values = dict(
        loss_type="policy_loss",
        advantage_estimator="score_centering",
        recompute_loss_function=True,
        recompute_loss_function_use_reentrant=True,
    )
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize(
    "option",
    [
        "overlap_grad_reduce",
        "defer_embedding_wgrad_compute",
        "overlap_moe_expert_parallel_comm",
        "enable_mtp_training",
        "fp8",
        "fp4",
    ],
)
def test_sc_response_head_rejects_incompatible_schedule(monkeypatch, option):
    monkeypatch.setenv("RELAX_SCORE_CENTERING_RESPONSE_ONLY_LM_HEAD", "1")
    with pytest.raises(ValueError, match=option):
        _use_rl_selective_logits(_args(**{option: True}))


@pytest.mark.parametrize("option", ["recompute_loss_function", "recompute_loss_function_use_reentrant"])
def test_sc_response_head_requires_reentrant_checkpoint(monkeypatch, option):
    monkeypatch.setenv("RELAX_SCORE_CENTERING_RESPONSE_ONLY_LM_HEAD", "1")
    with pytest.raises(ValueError, match="reentrant loss recomputation"):
        _use_rl_selective_logits(_args(**{option: False}))


def test_sc_response_head_is_opt_in_and_leaves_other_algorithms_unchanged(monkeypatch):
    monkeypatch.delenv("RELAX_RL_SELECTIVE_LOGITS", raising=False)
    monkeypatch.delenv("RELAX_GRPO_CHUNKED_LM_HEAD", raising=False)
    monkeypatch.delenv("RELAX_SCORE_CENTERING_RESPONSE_ONLY_LM_HEAD", raising=False)
    assert not _use_rl_selective_logits(_args())
    monkeypatch.setenv("RELAX_SCORE_CENTERING_RESPONSE_ONLY_LM_HEAD", "1")
    assert _use_rl_selective_logits(_args())
    assert not _use_rl_selective_logits(_args(advantage_estimator="grpo"))
    monkeypatch.setenv("RELAX_RL_SELECTIVE_LOGITS", "0")
    assert not _use_rl_selective_logits(_args())
    monkeypatch.setenv("RELAX_RL_SELECTIVE_LOGITS", "1")
    assert not _use_rl_selective_logits(_args(loss_type="sft"))


def test_combined_schedule_is_rejected_at_train_entry_before_mutation(monkeypatch):
    from relax.backends.megatron import model as module

    monkeypatch.setenv("RELAX_SCORE_CENTERING_RESPONSE_ONLY_LM_HEAD", "1")
    args = _args(overlap_moe_expert_parallel_comm=True)
    monkeypatch.setattr(module, "get_args", lambda: args)

    class Untouched:
        def __getattr__(self, name):
            pytest.fail(f"invalid schedule mutated training state through {name}")

    with pytest.raises(ValueError, match="overlap_moe_expert_parallel_comm"):
        module.train_one_step(args, 0, 0, [], [Untouched()], Untouched(), Untouched(), 1, 1)


@pytest.mark.parametrize("algorithm", ["score_centering", "grpo"])
def test_response_head_obeys_native_model_forward_signature(monkeypatch, algorithm):
    from types import SimpleNamespace

    import torch

    from relax.backends.megatron import model as module

    monkeypatch.setenv("RELAX_RL_SELECTIVE_LOGITS", "1")
    args = _args(
        advantage_estimator=algorithm,
        task_type="causal_lm",
        untie_embeddings_and_output_weights=True,
        bf16=algorithm == "grpo",
        fp16=False,
        allgather_cp=False,
        custom_megatron_before_log_prob_hook_path=None,
        data_pad_size_multiplier=1,
        empty_unused_memory_level=0,
        micro_batch_size=1,
        qkv_format="thd",
        seq_length=8,
        use_dynamic_batch_size=False,
        use_rollout_entropy=False,
    )
    batch = dict(
        unconcat_tokens=[torch.tensor([1, 2, 3])],
        tokens=torch.tensor([[1, 2, 3]]),
        packed_seq_params=None,
        total_lengths=[3],
        response_lengths=[2],
        full_loss_masks=None,
    )

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, 2))
            self.sequence_parallel = False
            self.tp_group = object()

        def forward(self, values, weight=None, runtime_gather_output=None):
            return values @ (self.weight if weight is None else weight).T, None

    class NativeSignatureModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = Head()

        def forward(self, input_ids, position_ids, attention_mask, labels, packed_seq_params, loss_mask):
            # FP32 GPTModel accepts no Float16Module-only fp32_output keyword.
            hidden = torch.ones((input_ids.shape[1], input_ids.shape[0], 2))
            return self.output_layer(hidden)[0].transpose(0, 1)

    class Iterator:
        micro_batch_indices = [[0]]

        def reset(self):
            pass

    def score(hidden, *, lm_head_forward, **kwargs):
        logits, _ = lm_head_forward(hidden.transpose(0, 1))
        return torch.empty(0), {"head_sum": [logits.sum().reshape(1)]}

    model = NativeSignatureModel()
    iterator = Iterator()
    monkeypatch.setattr(module, "get_log_probs_and_entropy", score)
    monkeypatch.setattr(module, "get_batch", lambda *a, **kw: batch)
    monkeypatch.setattr(module, "get_model_config", lambda m: SimpleNamespace(timers=None))
    monkeypatch.setattr(module.mpu, "is_pipeline_last_stage", lambda: True)

    def cpu_schedule(**kwargs):
        output, callback = kwargs["forward_step_func"](iterator, model)
        _, result = callback(output)
        return [result]

    monkeypatch.setattr(module, "get_forward_backward_func", lambda: cpu_schedule)
    result = module.forward_only(score, args, [model], [iterator], [1], per_sample_output=False)
    assert result["head_sum"][0].item() == 24
    assert model.training
