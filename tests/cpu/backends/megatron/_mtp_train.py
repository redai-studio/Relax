# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-rank CPU setup for the real Megatron train loop and MTP reporting."""

from argparse import Namespace
from contextlib import nullcontext
from types import SimpleNamespace

import torch
from megatron.core.transformer import multi_token_prediction

from relax.backends.megatron import model as model_module


def run_mtp_train(monkeypatch, step, streams, counts, helper, *, enable_mtp=True, per_token=False):
    args = Namespace(
        enable_mtp_training=enable_mtp,
        calculate_per_token_loss=per_token,
        mtp_num_layers=1,
        mtp_loss_scaling_factor=0.1,
        global_batch_size=8,
        use_distributed_optimizer=False,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
        reset_optimizer_states=False,
        ci_test=False,
        ci_save_grad_norm=None,
        ci_load_grad_norm=None,
    )
    logs = []
    monkeypatch.setattr(multi_token_prediction, "MTPLossLoggingHelper", helper)
    monkeypatch.setattr(model_module, "get_args", lambda: args)
    monkeypatch.setattr(model_module, "train_one_step", step)
    monkeypatch.setattr(model_module, "timer", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(model_module, "log_step_peak_memory", lambda *a, allocated_peaks=None: nullcontext())
    monkeypatch.setattr(model_module, "Timer", SimpleNamespace)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda **kw: 0)
    monkeypatch.setattr(
        model_module,
        "mpu",
        SimpleNamespace(
            get_data_parallel_rank=lambda **kw: 0,
            get_tensor_model_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_world_size=lambda: 1,
            get_expert_model_parallel_rank=lambda: 0,
            get_context_parallel_rank=lambda: 0,
            get_data_parallel_group=lambda **kw: "dp",
        ),
    )
    monkeypatch.setattr(model_module.tracking_utils, "log", lambda args, values, **kw: logs.append(values.copy()))
    monkeypatch.setattr(model_module.tracking_utils, "flush_metrics", lambda *a, **kw: None)
    model = torch.nn.Identity()
    model.config = SimpleNamespace()
    optimizer = SimpleNamespace(scale_loss=lambda value: value, param_groups=[])
    model_module.train(0, [model], optimizer, None, streams, counts)
    return logs
