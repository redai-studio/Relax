# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn

from relax.backends.fsdp_turbo.model_utils import (
    _compact_kimi_image_tokens,
    _select_kimi_offloaded_experts,
    _unpack_kimi_mxfp4,
    load_kimi_k31_weights_sharded,
    sft_microbatch_loss,
    sft_microbatch_nll_stats,
    training_options,
    uses_native_cp,
)


def test_partial_offload_selects_last_moe_layers_only() -> None:
    experts = [nn.Linear(2, 2) for _ in range(3)]
    layers = [SimpleNamespace(block_sparse_moe=SimpleNamespace(experts=module)) for module in experts]
    layers.insert(2, SimpleNamespace(mlp=nn.Linear(2, 2)))
    model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
    assert _select_kimi_offloaded_experts(model, 0) == []
    with pytest.raises(ValueError, match="at most 3"):
        _select_kimi_offloaded_experts(model, 4)
    assert _select_kimi_offloaded_experts(model, 2) == experts[1:]
    assert not getattr(experts[0], "_relax_offload_expert", False)
    assert experts[1]._relax_offload_expert and experts[2]._relax_offload_expert


def test_adjacent_images_keep_one_marker_each() -> None:
    grid = torch.tensor([[1, 2, 4], [1, 6, 2]])
    ids = torch.tensor([1, 9, 9, 9, 9, 9, 2])
    torch.testing.assert_close(_compact_kimi_image_tokens(ids, grid, 9, (2, 2)), torch.tensor([1, 9, 9, 2]))
    with pytest.raises(ValueError, match="Non-contiguous"):
        _compact_kimi_image_tokens(torch.tensor([9, 1, 9, 9, 9, 9]), grid, 9, (2, 2))


class _ImageModel(nn.Module):
    """Only substitute the upstream VLM.

    Use a real linear head and Relax's train/eval loss.
    """

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(1, 2, bias=False)
        self.head.weight.data.copy_(torch.tensor([[0.0], [1.0]]))
        config = SimpleNamespace(media_placeholder_token_id=9, vision_config=SimpleNamespace(merge_kernel_size=(2, 2)))
        self.model = SimpleNamespace(
            config=config, language_model=SimpleNamespace(lm_head=self.head), _relax_kimi_sft=True
        )

    def forward(self, input_ids, attention_mask, pixel_values, grid_thws, **kwargs):
        torch.testing.assert_close(input_ids, torch.tensor([[0, 9, 1, 0]]))
        torch.testing.assert_close(grid_thws, torch.tensor([[1, 2, 4]]))
        torch.testing.assert_close(attention_mask, torch.ones_like(input_ids))
        hidden = torch.arange(5.0).reshape(1, 5, 1)
        return SimpleNamespace(logits=self.head(hidden))


def test_kimi_sft_projects_preceding_expanded_hidden_state() -> None:
    model = _ImageModel()
    batch = {
        "tokens": [torch.tensor([0, 9, 9, 1, 0])],
        "total_lengths": [5],
        "loss_masks": [torch.tensor([0, 0, 0, 1, 0])],
        "multimodal_train_inputs": [{"pixel_values": torch.ones(8, 3), "image_grid_thw": torch.tensor([[1, 2, 4]])}],
    }
    cpu = torch.device("cpu")
    loss, _ = sft_microbatch_loss(model, batch, [0], cpu, 1, per_token_loss=True, step_token_count=2)
    # Position 2 predicts class 1 with logits [0, 2]. A second sample contributes one token elsewhere.
    expected = torch.log1p(torch.exp(torch.tensor(-2.0)))
    torch.testing.assert_close(loss, expected / 2)
    loss.backward()
    grad = torch.sigmoid(torch.tensor(-2.0))
    torch.testing.assert_close(model.head.weight.grad, torch.tensor([[grad], [-grad]]))
    nll, count = sft_microbatch_nll_stats(model, batch, [0], cpu)
    assert nll == pytest.approx(float(expected))
    assert count == 1
    assert model.head(torch.ones(1, 5, 1)).shape == (1, 5, 2)


def test_mxfp4_uses_low_nibble_first_and_block_scales() -> None:
    packed = torch.tensor([[0xA1] * 16 + [0x7F] * 16], dtype=torch.uint8)
    decoded = _unpack_kimi_mxfp4(packed, torch.tensor([[127, 128]], dtype=torch.uint8))
    expected = torch.tensor([[0.5, -1.0] * 16 + [-12.0, 12.0] * 16], dtype=torch.bfloat16)
    torch.testing.assert_close(decoded, expected)


def test_kimi_loads_mixed_expert_shards_and_zero_padded_decay(tmp_path) -> None:
    model = nn.Module()
    model.moe = nn.Module()
    model.moe.experts = nn.Module()
    model.moe.experts.gate_up_proj = nn.Parameter(torch.empty(1, 32, 4))
    model.moe.experts.down_proj = nn.Parameter(torch.empty(1, 2, 32))
    model.moe.A_log = nn.Parameter(torch.empty(96))
    weights = {
        "moe.experts.0.w1.weight_packed": torch.full((2, 16), 0x21, dtype=torch.uint8),
        "moe.experts.0.w1.weight_scale": torch.full((2, 1), 127, dtype=torch.uint8),
        "moe.experts.0.w3.weight": torch.arange(64, dtype=torch.bfloat16).reshape(2, 32),
        "moe.experts.0.w2.weight": torch.arange(64, dtype=torch.bfloat16).reshape(32, 2),
        "moe.A_log": torch.cat((torch.arange(96.0), torch.zeros(32))),
    }
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")})
    )
    load_kimi_k31_weights_sharded(model, str(tmp_path))
    gate, up = model.moe.experts.gate_up_proj[0].chunk(2, dim=1)
    torch.testing.assert_close(gate, torch.tensor([[0.5, 0.5], [1.0, 1.0]] * 16))
    torch.testing.assert_close(up, weights["moe.experts.0.w3.weight"].float().T)
    torch.testing.assert_close(model.moe.experts.down_proj[0], weights["moe.experts.0.w2.weight"].float().T)
    torch.testing.assert_close(model.moe.A_log, torch.arange(96.0))


def _load_ep_efsdp(rank: int, root: Path) -> None:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("efsdp", "ep"))
        model = nn.Module()
        model.moe = nn.Module()
        experts = model.moe.experts = nn.Module()
        for name, shape in (("gate_up_proj", (1, 48, 128)), ("down_proj", (1, 32, 96))):
            local = torch.empty(shape)
            experts.register_parameter(name, nn.Parameter(DTensor.from_local(local, mesh, [Shard(1), Shard(0)])))

        load_kimi_k31_weights_sharded(model, str(root))
        gate, up = experts.gate_up_proj.full_tensor().chunk(2, dim=-1)
        down = experts.down_proj.full_tensor()
        for expert in range(2):
            # Each 48-column shard intersects the middle 32-value MXFP4 block.
            expected = torch.tensor([0.5, 1.0] * 16 + [-2.0, 1.0] * 16 + [6.0, 8.0] * 16)
            torch.testing.assert_close(gate[expert], expected[:, None].expand(96, 64) * (2**expert))
            torch.testing.assert_close(up[expert], torch.arange(96.0)[:, None].expand(96, 64) + expert)
            torch.testing.assert_close(down[expert], torch.arange(64.0)[:, None].expand(64, 96) - expert)
    finally:
        dist.destroy_process_group()


def test_kimi_loads_expert_and_input_shards(tmp_path: Path) -> None:
    weights = {}
    for expert in range(2):
        prefix = f"moe.experts.{expert}"
        codes = torch.tensor([0x21] * 16 + [0x1A] * 16 + [0x43] * 16, dtype=torch.uint8)
        weights[f"{prefix}.w1.weight_packed"] = codes.repeat(64, 1)
        weights[f"{prefix}.w1.weight_scale"] = (
            torch.tensor([[127, 128, 129]], dtype=torch.uint8).repeat(64, 1) + expert
        )
        weights[f"{prefix}.w3.weight"] = (torch.arange(96) + expert).repeat(64, 1).bfloat16()
        weights[f"{prefix}.w2.weight"] = (torch.arange(64) - expert).repeat(96, 1).bfloat16()
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")})
    )
    torch.multiprocessing.spawn(_load_ep_efsdp, args=(tmp_path,), nprocs=4)


def test_model_training_options() -> None:
    assert uses_native_cp(SimpleNamespace(model_type="kimi_k31_pro"))
    assert uses_native_cp(SimpleNamespace(text_config=SimpleNamespace(model_type="qwen4_exp")))
    assert not uses_native_cp(SimpleNamespace(model_type="deepseek_v4"))
    turbo = nn.Module()
    turbo.model = nn.Module()
    turbo.model.visual = nn.Linear(2, 2)
    assert training_options(turbo).requires_visual_alignment
    turbo.model.visual.requires_grad_(False)
    legacy = training_options(turbo)
    assert not legacy.requires_visual_alignment and legacy.post_process and legacy.hf_checkpointing
    turbo.model._relax_kimi_sft = True
    turbo.config = SimpleNamespace(optimizer=SimpleNamespace(optimizer_type="AdamW"))
    smoke = training_options(turbo)
    assert smoke.requires_visual_alignment and not smoke.post_process and not smoke.hf_checkpointing
    assert not smoke.configured_swap


@pytest.mark.parametrize(("kind", "kimi"), [("AdamW", False), ("AdamWSwap", False), ("AdamWSwap", True)])
def test_actor_optimizer_factory(monkeypatch, kind, kimi) -> None:
    from .test_actor_final_eval import _shell

    shell = _shell()
    create_optimizer, legacy_create, schedule, hook = Mock(), Mock(), Mock(), Mock()
    factories = "fsdp_turbo.training.factories"
    monkeypatch.setitem(sys.modules, "fsdp_turbo.quantization.cache", SimpleNamespace(hook_optimizer_step=hook))
    monkeypatch.setitem(
        sys.modules,
        factories,
        SimpleNamespace(
            OptimizerFactory=SimpleNamespace(create=legacy_create), SchedulerFactory=SimpleNamespace(create=schedule)
        ),
    )
    monkeypatch.setitem(
        sys.modules, factories + ".optimizer_factory", SimpleNamespace(create_optimizer=create_optimizer)
    )
    turbo = shell.turbo = nn.Module()
    turbo.model = nn.Linear(2, 2)
    turbo.model.bias.requires_grad_(False)
    if kimi:
        turbo.model._relax_kimi_sft = True
    optimizer = SimpleNamespace(
        optimizer_type=kind,
        prefetch_states_at_backward=None,
        resident_states_ratio=0.3,
        lr=1e-5,
        min_lr=1e-6,
        lr_scheduler_type="CosineAnnealingLR",
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
    )
    config = turbo.config = SimpleNamespace(
        optimizer=optimizer,
        run=SimpleNamespace(max_steps=1000),
        distributed=SimpleNamespace(expert_parallel_size=64),
        dram_pool=object(),
        relax_performance=SimpleNamespace(adamw_fused=kimi or kind == "AdamW", adamw_foreach=None),
    )
    shell._training_options = training_options(turbo)
    shell._init_optimizer(shell.args, config)
    if kimi:
        create_optimizer.assert_called_once_with(turbo, config=optimizer, ep_size=64, dram_pool=config.dram_pool)
        legacy_create.assert_not_called()
        assert shell.optimizer is create_optimizer.return_value
    else:
        create_optimizer.assert_not_called()
        legacy_create.assert_called_once()
        assert shell.optimizer is legacy_create.return_value
        if kind == "AdamWSwap":
            assert legacy_create.call_args.args[1] == [turbo.model.weight]
        else:
            assert legacy_create.call_args.kwargs["fused"]
    hook.assert_called_once_with(turbo, shell.optimizer)
    schedule.assert_called_once_with("CosineAnnealingLR", shell.optimizer, T_max=1000, eta_min=optimizer.min_lr)
