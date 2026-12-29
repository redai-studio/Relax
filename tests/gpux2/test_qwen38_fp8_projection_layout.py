# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Two Blackwell GPUs, TP2 and the Relax Blackwell TE and Megatron patches."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, rendezvous: str) -> None:
    import transformer_engine.pytorch as te
    from megatron.core.extensions.transformer_engine import TELinear
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig
    from transformer_engine.common.recipe import Float8CurrentScaling, Format

    from relax.backends.megatron.fp8.projection_join import install
    from relax.models.qwen3_8.precision import fp8_layout

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=2, device_id=device, timeout=timedelta(minutes=2)
    )
    try:
        model_parallel_cuda_manual_seed(0, tp_rank=rank, ep_rank=0, etp_rank=0, force_reset_rng=True)
        group = dist.group.WORLD
        config = TransformerConfig(
            num_layers=1,
            hidden_size=2560,
            num_attention_heads=20,
            params_dtype=torch.bfloat16,
            bf16=True,
            sequence_parallel=True,
            tensor_model_parallel_size=2,
            gradient_accumulation_fusion=False,
        )
        widths = (5120, 3072, 24, 24)
        layer = TELinear(
            config.hidden_size,
            2 * sum(widths),
            config=config,
            init_method=torch.nn.init.zeros_,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="column",
            tp_group=group,
        )
        parent = torch.nn.Module()
        parent.config = config
        install({"gdn": parent}, {"gdn.in_proj": layer}, layout=fp8_layout())
        recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
        with torch.no_grad(), te.autocast(enabled=True, recipe=recipe, amax_reduction_group=group):
            # A single nonzero product per output avoids reduction-order differences across GEMM shapes.
            layer.weight[:, 0] = torch.arange(sum(widths), device=device) % 8 + 1
            x = torch.zeros(65536, 1, config.hidden_size, dtype=torch.bfloat16, device=device)
            x[:, 0, 0] = torch.arange(x.size(0), device=device) % 16 + 16 * rank + 1
            native, _ = layer(x)
            packed, split_train = layer._relax_fp8_projection(layer, x)
            layer.eval()
            ordinary, split_eval = layer._relax_fp8_projection(layer, x)
            layer.train()

            # Delay both consumers until after the mode changes. Shapes cannot distinguish the two layouts.
            assert not torch.equal(packed, ordinary)
            reference = native.transpose(0, 1).split(widths, dim=-1)
            for parts in (split_eval(ordinary, widths), split_train(packed, widths)):
                for actual, expected in zip(parts, reference, strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two Blackwell GPUs")
def test_qwen38_fp8_projection_keeps_layout_per_call(tmp_path: Path) -> None:
    if any(torch.cuda.get_device_capability(i)[0] < 10 for i in range(2)):
        pytest.skip("Requires the Blackwell image with the FP8 all-gather GEMM hook")
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2, join=True)
