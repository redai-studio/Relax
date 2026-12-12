# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Compare selective MTP chunks with the real SP LoRA vocabulary projection."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist


def _worker(rank: int, rendezvous: str) -> None:
    from megatron.bridge.peft.lora import LoRA
    from megatron.core import parallel_state
    from megatron.core.models.common.language_module.language_module import LanguageModule
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig

    from relax.backends.megatron.model import _bypass_output_layer
    from relax.models.common.chunked_mtp_loss import _chunked_head_ce

    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(minutes=2))
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=2)
        model_parallel_cuda_manual_seed(29)
        config = TransformerConfig(
            num_layers=1,
            num_attention_heads=2,
            hidden_size=16,
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            gradient_accumulation_fusion=False,
            params_dtype=torch.float32,
        )
        model = LanguageModule(config)
        model.output_layer = ColumnParallelLinear(16, 32, config=config, init_method=config.init_method, bias=False)
        LoRA(target_modules=["output_layer"], dim=4, alpha=4, dropout=0.0)(model)
        head = model.output_layer
        # Make both adapter gradients observable on the very first backward.
        with torch.no_grad():
            torch.nn.init.normal_(head.adapter.linear_out.weight, std=0.1)
        adapters = (head.adapter.linear_in.weight, head.adapter.linear_out.weight)
        generator = torch.Generator().manual_seed(579)
        hidden = torch.randn(12, 1, 16, generator=generator).cuda().chunk(2)[rank].clone()
        labels = torch.tensor([[1, 29, 14, 6, 21, 8, 18, 2, 26, 9, 4, 22]], device="cuda")
        selected = torch.tensor([0, 2, 3, 6, 8, 9, 11], device="cuda")
        weights = torch.zeros_like(labels, dtype=torch.float32)
        weights[:, selected] = torch.arange(1, 8, device="cuda", dtype=torch.float32)

        reference_inputs = hidden.clone().requires_grad_()
        dense_logits, _ = head(reference_inputs, runtime_gather_output=False)
        dense_losses = model.compute_language_model_loss(labels, dense_logits)
        (dense_losses * weights).sum().backward()
        expected_gradients = [tensor.grad.detach().clone() for tensor in (reference_inputs, *adapters)]
        assert all(torch.count_nonzero(grad) for grad in expected_gradients)
        model.zero_grad(set_to_none=True)

        inputs = hidden.clone().requires_grad_()
        with _bypass_output_layer(model):
            # Seven effective rows split into 3+3+1. Every chunk needs TP padding.
            losses, _, _ = _chunked_head_ce(
                inputs,
                labels,
                head,
                None,
                False,
                model.compute_language_model_loss,
                None,
                3,
                tp_group=model.tp_group,
                selected_rows=selected,
            )
            head(inputs)  # The intercepted main head is consumed after MTP.
        torch.testing.assert_close(losses, dense_losses.detach().masked_fill(weights == 0, 0), rtol=1e-5, atol=1e-6)
        (losses * weights).sum().backward()
        for tensor, expected in zip((inputs, *adapters), expected_gradients, strict=True):
            torch.testing.assert_close(tensor.grad, expected, rtol=1e-4, atol=2e-6)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Sequence-parallel LoRA head parity needs two CUDA GPUs")
def test_chunked_mtp_lora_head_matches_dense_tp2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("megatron.bridge.peft.lora")
    monkeypatch.setenv("RELAX_MTP_CE_IMPL", "native")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
