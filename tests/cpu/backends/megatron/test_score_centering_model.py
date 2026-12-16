# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Score Centering deferred projection through the native model forward."""

from argparse import Namespace


def test_fp32_response_head_obeys_native_model_forward_signature(monkeypatch):
    from types import SimpleNamespace

    import torch

    from relax.backends.megatron import model as module

    args = Namespace(
        response_only_lm_head=True,
        advantage_estimator="score_centering",
        recompute_loss_function=True,
        recompute_loss_function_use_reentrant=True,
        bf16=False,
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
