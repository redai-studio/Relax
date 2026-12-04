# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Checkpointed output-head gradient policy and state restoration."""

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize("fail", [False, True])
def test_checkpointed_head_disables_fusion_and_restores_state(monkeypatch, fail):
    model_module = pytest.importorskip("relax.backends.megatron.model")
    from relax.backends.megatron import loss as loss_module

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(3, 2))
            self.sequence_parallel = False
            self.gradient_accumulation_fusion = True
            self.tp_group = object()

        def forward(self, value, **kwargs):
            assert not self.gradient_accumulation_fusion
            if fail:
                raise ValueError("head failure")
            return F.linear(value, self.weight), None

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = Head()
            self.config = SimpleNamespace(cross_entropy_loss_fusion=False)
            self.hidden = torch.randn(1, 4, 2, requires_grad=True)

        def zero_grad_buffer(self):
            pass

        def forward(self, **kwargs):
            return self.output_layer(self.hidden)[0]

    args = Namespace(
        loss_type="sft",
        task_type="causal_lm",
        advantage_estimator=None,
        sft_chunked_logits=True,
        sft_logits_chunk_size=2,
        recompute_loss_function=True,
        recompute_loss_function_use_reentrant=True,
        enable_mtp_training=False,
        mtp_only_training=False,
        rollout_temperature=1.0,
        calculate_per_token_loss=False,
        global_batch_size=1,
        seq_length=4,
        micro_batch_size=1,
        decoder_seq_length=None,
        qkv_format="thd",
        allgather_cp=False,
        data_pad_size_multiplier=1,
        fully_async=False,
        hybrid=False,
        use_dynamic_batch_size=False,
        use_rollout_indexer_replay=False,
        use_opd=False,
        bf16=False,
        fp16=False,
        ci_test=False,
        custom_megatron_before_train_step_hook_path=None,
    )
    tokens = torch.tensor([0, 2, 1, 0])
    mask = torch.tensor([1, 1, 1, 0])
    batch = {
        "tokens": tokens[None],
        "unconcat_tokens": [tokens],
        "total_lengths": [len(tokens)],
        "response_lengths": [len(tokens)],
        "loss_masks": [mask],
        "full_loss_masks": mask[None],
        "packed_seq_params": None,
    }
    torch.manual_seed(17)
    model = Model()
    head = model.output_layer
    monkeypatch.setattr(model_module, "get_args", lambda: args)
    monkeypatch.setattr(model_module, "get_batch", lambda *a, **k: batch)
    monkeypatch.setattr(model_module.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(model_module.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(model_module.mpu, "get_tensor_model_parallel_group", lambda: head.tp_group)
    monkeypatch.setattr(model_module.mpu, "get_data_parallel_group", lambda **_: head.tp_group)
    monkeypatch.setattr(model_module.mpu, "get_data_parallel_world_size", lambda **_: 1)
    monkeypatch.setattr(model_module.mpu, "is_pipeline_last_stage", lambda **_: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _: 1)

    # Replace the distributed schedule and vocabulary CE backend. Keep the
    # production forward step, loss dispatch, checkpointing and autograd.
    monkeypatch.setattr(
        loss_module,
        "calculate_log_probs_and_entropy",
        lambda logits, labels, *a, **k: (-F.cross_entropy(logits, labels, reduction="none").unsqueeze(-1), None),
    )

    def forward_backward(*, forward_step_func, data_iterator, model, **_):
        output, loss_callback = forward_step_func(data_iterator[0], model[0])
        loss, _, metrics = loss_callback(output)
        loss.backward()
        return [metrics]

    monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: forward_backward)
    optimizer = SimpleNamespace(zero_grad=Mock(), step=Mock(return_value=(True, 1.0, 0)))
    scheduler = SimpleNamespace(step=Mock())
    step_args = (args, 0, 0, [iter(())], [model], optimizer, scheduler, 1, 1)
    if fail:
        with pytest.raises(ValueError, match="head failure"):
            model_module.train_one_step(*step_args)
    else:
        model_module.train_one_step(*step_args)
        dense_loss = F.cross_entropy(F.linear(model.hidden.detach()[0, :-1], head.weight), tokens[1:])
        (expected_grad,) = torch.autograd.grad(dense_loss, head.weight)
        torch.testing.assert_close(head.weight.grad, expected_grad)

    assert head.gradient_accumulation_fusion
    assert "forward" not in head.__dict__


def test_chunked_adapter_head_matches_dense_forward_and_gradients():
    from copy import deepcopy

    model_module = pytest.importorskip("relax.backends.megatron.model")

    class AdapterHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_wrap = torch.nn.Linear(3, 7, bias=False).requires_grad_(False)
            self.to_wrap.tp_group = object()
            self.adapter = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False), torch.nn.Linear(2, 7, bias=False))

        def forward(self, hidden, **kwargs):
            return self.to_wrap(hidden) + self.adapter(hidden), None

    model = torch.nn.Module()
    model.output_layer = AdapterHead()
    reference = deepcopy(model.output_layer)
    hidden = torch.randn(5, 1, 3, requires_grad=True)
    baseline = hidden.detach().clone().requires_grad_()
    expected, _ = reference(baseline)
    with model_module._bypass_output_layer(model) as head:
        deferred, _ = model.output_layer(hidden)
        actual = torch.cat([head(chunk)[0] for chunk in deferred.split(2)])
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(hidden.grad, baseline.grad)
    for param, ref in zip(model.output_layer.adapter.parameters(), reference.adapter.parameters(), strict=True):
        torch.testing.assert_close(param.grad, ref.grad)
