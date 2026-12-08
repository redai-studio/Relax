# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check native HC heads and real checkpoint lifecycle transitions on CUDA."""

import os
from contextlib import contextmanager
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist


@contextmanager
def graph_phase(phase):
    from megatron.core.transformer import cuda_graphs

    if phase == "warmup":
        begin, end = cuda_graphs._set_warmup_start, cuda_graphs._set_warmup_end
    elif phase == "capture_state":
        begin, end = cuda_graphs._set_capture_start, cuda_graphs._set_capture_end
    else:
        yield
        return
    begin()
    try:
        yield
    finally:
        end()


def _check_heads(rendezvous, fused, monkeypatch):
    flag, case = "RELAX_QWEN38_HC_HEAD_RECOMPUTE", "all"
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.tensor_parallel import random as tp_random
    from megatron.core.transformer.hyper_connection import GatedResidualMTPHiddenNorm, GatedResidualOutputMixer
    from megatron.core.transformer.transformer_config import TransformerConfig

    torch.cuda.set_device(0)
    dist.init_process_group("nccl", init_method=rendezvous, rank=0, world_size=1, timeout=timedelta(minutes=3))
    parallel_state.initialize_model_parallel()
    tensor_parallel.model_parallel_cuda_manual_seed(771)
    os.environ["RELAX_QWEN38_HC_FUSED_MIX"] = str(int(fused))
    monkeypatch.setenv("RELAX_QWEN38_HC_RECOMPUTE", "1" if fused else "0")
    from torch.utils import checkpoint as torch_checkpoint

    inner_calls = []
    original_checkpoint = torch_checkpoint.checkpoint

    def observed_checkpoint(*args, **kwargs):
        inner_calls.append(1)
        return original_checkpoint(*args, **kwargs)

    monkeypatch.setattr(torch_checkpoint, "checkpoint", observed_checkpoint)
    os.environ["RELAX_QWEN38_QSA_RECOMPUTE_REPLAY"] = "0"
    results = []
    try:
        for kind in ("mtp_norm", "output_mixer"):
            config = TransformerConfig(
                num_layers=1,
                hidden_size=128,
                num_attention_heads=4,
                bf16=True,
                params_dtype=torch.bfloat16,
                num_residual_streams=4,
                mhc_gated_residual_rank=32,
            )
            model = (
                GatedResidualMTPHiddenNorm(config, 128, 1e-6)
                if kind == "mtp_norm"
                else GatedResidualOutputMixer(config)
            ).cuda()
            with torch.no_grad():
                for p in model.parameters():
                    p.normal_(0, 0.03)
            shape = (19, 2, 4, 128) if kind == "mtp_norm" else (19, 2, 512)
            base = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            cases = (
                ("ordinary", "outer", "warmup", "capture_state", "eval", "no_grad", "detached")
                if case == "all"
                else (case,)
            )
            for current in cases:
                observations = []
                for enabled in (False, True):
                    os.environ[flag] = "1" if enabled else "0"
                    model.train(current != "eval")
                    model.zero_grad(set_to_none=True)
                    x = base.detach().clone().requires_grad_(current != "detached")
                    events = []
                    inner_calls.clear()
                    handle = model.register_forward_pre_hook(lambda *unused: events.append(torch.is_grad_enabled()))
                    try:
                        with graph_phase(current), torch.set_grad_enabled(current != "no_grad"):
                            y = tp_random.checkpoint(model, False, x) if current == "outer" else model(x)
                        if y.requires_grad:
                            # Deterministic nonuniform upstream; do not reduce to all-ones gradient.
                            dy = torch.linspace(-0.2, 0.3, y.numel(), device=y.device).reshape(y.shape).to(y.dtype)
                            y.backward(dy)
                        if fused and kind == "output_mixer" and current == "ordinary":
                            assert len(inner_calls) == (0 if enabled else 1)
                        observations.append(
                            (
                                y.detach().clone(),
                                None if x.grad is None else x.grad.clone(),
                                [None if p.grad is None else p.grad.clone() for p in model.parameters()],
                                events[:],
                            )
                        )
                    finally:
                        handle.remove()
                    assert not tp_random.is_checkpointing()
                plain, recomputed = observations
                for a, b in zip(
                    (plain[0], plain[1], *plain[2]), (recomputed[0], recomputed[1], *recomputed[2]), strict=True
                ):
                    if a is None or b is None:
                        assert a is None and b is None
                    else:
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                expected_calls = 3 if current == "ordinary" else (2 if current == "outer" else 1)
                assert len(recomputed[3]) == expected_calls, (kind, current, recomputed[3])
                if current == "ordinary":
                    assert recomputed[3] == [True, False, True], recomputed[3]
                results.append({"module": kind, "case": current, "hook_grad_modes": recomputed[3], "exact": True})
            # BF16-only opt-in guard; bypass modes should preserve normal module execution.
            if case == "all":
                os.environ[flag] = "1"
                model.train()
                config.bf16 = False
                try:
                    model(base.detach().clone().requires_grad_())
                except ValueError:
                    results.append({"module": kind, "case": "non_bf16_rejected", "passed": True})
                else:
                    raise AssertionError("Enabled recompute must reject non-BF16 config")
                finally:
                    config.bf16 = True
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device for native MCore checkpoint")
@pytest.mark.parametrize("fused", [False, True])
def test_hc_head_recompute_preserves_gradients_and_module_hooks(tmp_path, monkeypatch, fused):
    for key in ("RELAX_QWEN38_HC_HEAD_RECOMPUTE", "RELAX_QWEN38_HC_FUSED_MIX", "RELAX_QWEN38_QSA_RECOMPUTE_REPLAY"):
        monkeypatch.setenv(key, "0")
    _check_heads((tmp_path / "hc-head").as_uri(), fused, monkeypatch)
