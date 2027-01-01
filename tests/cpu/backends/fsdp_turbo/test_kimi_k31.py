# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from relax.backends.fsdp_turbo import model_utils as mu
from relax.backends.fsdp_turbo.performance_config import PerformanceConfig
from relax.backends.fsdp_turbo.sft_options import set_sft_model_options
from relax.backends.fsdp_turbo.turbo_config_utils import get_turbo_dp_size


def test_kimi_performance_options() -> None:
    assert not PerformanceConfig.from_dict({}).kimi_pairwise_fsdp
    assert PerformanceConfig.from_dict({"kimi_pairwise_fsdp": True}).kimi_pairwise_fsdp
    with pytest.raises(ValueError, match="nonnegative"):
        PerformanceConfig.from_dict({"kimi_offload_expert_layers": -1})


@pytest.mark.parametrize("option", ["use_packing", "sft_length_sorted_rounds"])
def test_kimi_rejects_incompatible_sft_scheduling(option) -> None:
    args = SimpleNamespace(loss_type="sft", micro_batch_size=1)
    config = SimpleNamespace(
        distributed=SimpleNamespace(), relax_performance=PerformanceConfig.from_dict({option: True})
    )
    with pytest.raises(ValueError, match="packing or global SFT scheduling"):
        mu._build_kimi_k31_turbo(args, config, torch.bfloat16)


def test_cp_replicas_share_input_batches():
    # Expert sharding changes weight placement, not the number of independent samples.
    plan = dict(fully_shard_parallel_size=16, expert_parallel_size=8, expert_fully_shard_parallel_size=2)
    args = SimpleNamespace(resource={"actor": [1, 16]}, turbo_config=json.dumps({"distributed": plan}))
    assert get_turbo_dp_size(args) == 16
    plan["ulysses_parallel_size"] = 4
    args.turbo_config = json.dumps({"distributed": plan})
    assert get_turbo_dp_size(args) == 4


def test_partial_offload_selects_last_moe_layers_only() -> None:
    experts = [nn.Linear(2, 2) for _ in range(3)]
    layers = [SimpleNamespace(block_sparse_moe=SimpleNamespace(experts=module)) for module in experts]
    layers.insert(2, SimpleNamespace(mlp=nn.Linear(2, 2)))
    model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
    assert mu._select_kimi_offloaded_experts(model, 0) == []
    with pytest.raises(ValueError, match="at most 3"):
        mu._select_kimi_offloaded_experts(model, 4)
    assert mu._select_kimi_offloaded_experts(model, 2) == experts[1:]
    assert not getattr(experts[0], "_relax_offload_expert", False)
    assert experts[1]._relax_offload_expert and experts[2]._relax_offload_expert


def test_adjacent_images_keep_one_marker_each() -> None:
    grid = torch.tensor([[1, 2, 4], [1, 6, 2]])
    ids = torch.tensor([1, 9, 9, 9, 9, 9, 2])
    torch.testing.assert_close(mu._compact_kimi_image_tokens(ids, grid, 9, (2, 2)), torch.tensor([1, 9, 9, 2]))
    with pytest.raises(ValueError, match="Non-contiguous"):
        mu._compact_kimi_image_tokens(torch.tensor([9, 1, 9, 9, 9, 9]), grid, 9, (2, 2))


class _LanguageModel(nn.Module):
    def __init__(self, width, vocab):
        super().__init__()
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(self, inputs_embeds, **kwargs):
        return inputs_embeds


class _ImageModel(nn.Module):
    """Substitute image expansion while exercising the real Relax loss and
    projection hooks."""

    def __init__(self, hidden, vocab, expected_ids):
        super().__init__()
        self.hidden = nn.Parameter(hidden)
        self.expected_ids = torch.tensor([expected_ids])
        self.language_model = _LanguageModel(hidden.size(-1), vocab)
        config = SimpleNamespace(media_placeholder_token_id=9, vision_config=SimpleNamespace(merge_kernel_size=(2, 2)))
        self.model = SimpleNamespace(config=config, language_model=self.language_model, _relax_kimi_sft=True)

        set_sft_model_options(self.model, mu._kimi_sft_options("AdamWSwap"))

    def forward(self, input_ids, attention_mask, pixel_values, grid_thws, **kwargs):
        torch.testing.assert_close(input_ids, self.expected_ids)
        torch.testing.assert_close(grid_thws, torch.tensor([[1, 2, 4]]))
        torch.testing.assert_close(attention_mask, torch.ones_like(input_ids))
        hidden = self.language_model(inputs_embeds=self.hidden, position_ids=None, attention_mask=None)
        return SimpleNamespace(logits=self.language_model.lm_head(hidden))


def _image_batch(tokens, mask):
    return {
        "tokens": [torch.tensor(tokens)],
        "total_lengths": [len(tokens)],
        "loss_masks": [torch.tensor(mask)],
        "multimodal_train_inputs": [{"pixel_values": torch.ones(8, 3), "image_grid_thw": torch.tensor([[1, 2, 4]])}],
    }


class _MixedModel(nn.Module):
    """One image cell per placeholder, with the same FSDP boundaries as Kimi."""

    def __init__(self):
        super().__init__()
        self._relax_kimi_sft = True
        self.config = SimpleNamespace(
            media_placeholder_token_id=9, vision_config=SimpleNamespace(merge_kernel_size=(2, 2))
        )
        self.embed = nn.Embedding(12, 8)
        self.vision_tower = nn.Linear(12, 8)
        self.vision_tower.patch_size = 1
        self.vision_tower.merge_kernel_size = (2, 2)
        self.mm_projector = nn.Linear(8, 8)
        self.language_model = _LanguageModel(8, 12)
        set_sft_model_options(self, mu._kimi_sft_options("AdamWSwap"))

    def _extract_image_features(self, pixels, grid):
        torch.testing.assert_close(grid, torch.tensor([[1, 2, 2]]))
        return self.vision_tower(pixels.reshape(1, 1, 12))

    def forward(self, input_ids, attention_mask, pixel_values, grid_thws, **kwargs):
        hidden = self.embed(input_ids)
        if pixel_values is not None:
            image = self.mm_projector(self._extract_image_features(pixel_values, grid_thws))
            hidden = torch.cat((hidden[:, :1], image, hidden[:, 2:]), dim=1)
        hidden = self.language_model(inputs_embeds=hidden, attention_mask=attention_mask)
        return SimpleNamespace(logits=self.language_model.lm_head(hidden))


def _mixed_batch():
    return {
        "tokens": [torch.tensor([1, 2, 3, 4]), torch.tensor([1, 9, 3, 4])],
        "total_lengths": [4, 4],
        "loss_masks": [torch.tensor([0, 0, 1, 1])] * 2,
        "multimodal_train_inputs": [
            None,
            {"pixel_values": torch.ones(4, 3, 1, 1), "image_grid_thw": torch.tensor([[1, 2, 2]])},
        ],
    }


def test_kimi_text_has_unchanged_loss_and_zero_vision_gradients() -> None:
    model = _MixedModel()
    batch = _mixed_batch()
    expected = F.cross_entropy(
        model.language_model.lm_head(model.embed(batch["tokens"][0][1:3])), torch.tensor([3, 4])
    )
    ref = torch.autograd.grad(expected, (model.embed.weight, model.language_model.lm_head.weight))
    loss, _ = mu.sft_microbatch_loss(model, batch, [0], torch.device("cpu"), 1)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(model.embed.weight.grad, ref[0])
    torch.testing.assert_close(model.language_model.lm_head.weight.grad, ref[1])
    for module in (model.vision_tower, model.mm_projector):
        for p in module.parameters():
            torch.testing.assert_close(p.grad, torch.zeros_like(p))
    model.zero_grad()
    image_loss, _ = mu.sft_microbatch_loss(model, batch, [1], torch.device("cpu"), 1)
    image_loss.backward()
    assert model.mm_projector.weight.grad.abs().sum() > 0


def test_kimi_sft_projects_preceding_expanded_hidden_state(monkeypatch) -> None:
    monkeypatch.setattr(mu, "_ulysses_cp_context", lambda: (object(), 0, 1))
    model = _ImageModel(torch.arange(5.0).reshape(1, 5, 1), vocab=2, expected_ids=[0, 9, 1, 0])
    head = model.language_model.lm_head
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.0], [1.0]]))
    batch = _image_batch([0, 9, 9, 1, 0], [0, 0, 0, 1, 0])
    cpu = torch.device("cpu")
    loss, _ = mu.sft_microbatch_loss(model, batch, [0], cpu, 1, per_token_loss=True, step_token_count=2)
    # Position 2 predicts class 1 with logits [0, 2]. A second sample contributes one token elsewhere.
    expected = torch.log1p(torch.exp(torch.tensor(-2.0)))
    torch.testing.assert_close(loss, expected / 2)
    loss.backward()
    grad = torch.sigmoid(torch.tensor(-2.0))
    torch.testing.assert_close(head.weight.grad, torch.tensor([[grad], [-grad]]))
    nll, count = mu.sft_microbatch_nll_stats(model, batch, [0], cpu)
    assert nll == pytest.approx(float(expected))
    assert count == 1
    assert head(torch.ones(1, 5, 1)).shape == (1, 5, 2)


def test_kimi_chunked_ce_matches_full_loss_and_gradients(monkeypatch) -> None:
    monkeypatch.setattr(mu, "_NLL_CHUNK_ROWS", 2)
    model = _ImageModel(torch.randn(1, 6, 3), vocab=3, expected_ids=[0, 9, 1, 0, 2])
    data = _image_batch([0, 9, 9, 1, 0, 2], [0, 0, 0, 1, 1, 1])
    logits = model.language_model.lm_head(model.hidden[0, 2:5])
    expected = F.cross_entropy(logits, torch.tensor([1, 0, 2]))
    actual, _ = mu.sft_microbatch_loss(model, data, [0], torch.device("cpu"), 1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, tuple(model.parameters())),
        torch.autograd.grad(expected, tuple(model.parameters())),
    )


def test_kimi_empty_supervision_participates_in_backward() -> None:
    model = _ImageModel(torch.arange(5.0).reshape(1, 5, 1), vocab=2, expected_ids=[0, 9, 1, 0])
    batch = _image_batch([0, 9, 9, 1, 0], [0] * 5)
    head = model.language_model.lm_head
    projected = []
    head.register_forward_hook(lambda _, inputs, output: projected.append(output.size(1)))
    loss, _ = mu.sft_microbatch_loss(
        model, batch, [0], torch.device("cpu"), 1, per_token_loss=True, step_token_count=2
    )
    loss.backward()
    assert projected == [1] and loss.item() == 0
    torch.testing.assert_close(head.weight.grad, torch.zeros_like(head.weight))


def test_mxfp4_uses_low_nibble_first_and_block_scales() -> None:
    packed = torch.tensor([[0xA1] * 16 + [0x7F] * 16], dtype=torch.uint8)
    decoded = mu._unpack_kimi_mxfp4(packed, torch.tensor([[127, 128]], dtype=torch.uint8))
    expected = torch.tensor([[0.5, -1.0] * 16 + [-12.0, 12.0] * 16], dtype=torch.bfloat16)
    torch.testing.assert_close(decoded, expected)


def _save_checkpoint(tmp_path, weights):
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")})
    )


def test_kimi_loads_mixed_expert_shards_and_zero_padded_decay(tmp_path) -> None:
    class ExportModel(nn.Module):
        def state_dict(self, *args, **kwargs):
            # Turbo's external export returns copies instead of live parameters.
            return {name: value.clone() for name, value in super().state_dict(*args, **kwargs).items()}

    model = ExportModel()
    model.moe = nn.Module()
    model.moe.experts = nn.Module()
    model.moe.experts.gate_up_proj = nn.Parameter(torch.empty(1, 32, 4))
    model.moe.experts.down_proj = nn.Parameter(torch.empty(1, 2, 32))
    model.moe.A_log = nn.Parameter(torch.empty(96))
    model.moe.register_buffer("bias", torch.empty(2))
    model.moe.register_buffer("time_weight", torch.ones(2), persistent=False)
    weights = {
        "moe.experts.0.w1.weight_packed": torch.full((2, 16), 0x21, dtype=torch.uint8),
        "moe.experts.0.w1.weight_scale": torch.full((2, 1), 127, dtype=torch.uint8),
        "moe.experts.0.w3.weight": torch.arange(64, dtype=torch.bfloat16).reshape(2, 32),
        "moe.experts.0.w2.weight": torch.arange(64, dtype=torch.bfloat16).reshape(32, 2),
        "moe.bias": torch.tensor([2.0, 3.0]),
        "moe.A_log": torch.cat((torch.arange(96.0), torch.zeros(32))),
    }
    _save_checkpoint(tmp_path, weights)
    mu.load_kimi_k31_weights_sharded(model, str(tmp_path))
    gate, up = model.moe.experts.gate_up_proj[0].chunk(2, dim=1)
    torch.testing.assert_close(gate, torch.tensor([[0.5, 0.5], [1.0, 1.0]] * 16))
    torch.testing.assert_close(up, weights["moe.experts.0.w3.weight"].float().T)
    torch.testing.assert_close(model.moe.experts.down_proj[0], weights["moe.experts.0.w2.weight"].float().T)
    torch.testing.assert_close(model.moe.A_log, torch.arange(96.0))
    torch.testing.assert_close(model.moe.bias, weights["moe.bias"])
    torch.testing.assert_close(model.moe.time_weight, torch.ones(2))


def _gloo_worker(rank, root, check):
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=4, timeout=timedelta(seconds=75)
    )
    try:
        check(rank, root)
    finally:
        dist.destroy_process_group()


def _run_distributed(tmp_path, check):
    torch.multiprocessing.spawn(_gloo_worker, args=(tmp_path, check), nprocs=4)


def _load_ep_efsdp(_rank: int, root: Path) -> None:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("efsdp", "ep"))
    model = nn.Module()
    model.moe = nn.Module()
    experts = model.moe.experts = nn.Module()
    for name, shape in (("gate_up_proj", (1, 48, 128)), ("down_proj", (1, 32, 96))):
        local = torch.empty(shape)
        experts.register_parameter(name, nn.Parameter(DTensor.from_local(local, mesh, [Shard(1), Shard(0)])))

    mu.load_kimi_k31_weights_sharded(model, str(root))
    gate, up = experts.gate_up_proj.full_tensor().chunk(2, dim=-1)
    down = experts.down_proj.full_tensor()
    for expert in range(2):
        # Each 48-column shard intersects the middle 32-value MXFP4 block.
        expected = torch.tensor([0.5, 1.0] * 16 + [-2.0, 1.0] * 16 + [6.0, 8.0] * 16)
        torch.testing.assert_close(gate[expert], expected[:, None].expand(96, 64) * (2**expert))
        torch.testing.assert_close(up[expert], torch.arange(96.0)[:, None].expand(96, 64) + expert)
        torch.testing.assert_close(down[expert], torch.arange(64.0)[:, None].expand(64, 96) - expert)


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
    _save_checkpoint(tmp_path, weights)
    _run_distributed(tmp_path, _load_ep_efsdp)


def test_kimi_pairwise_collectives(tmp_path: Path) -> None:
    from torch.distributed.fsdp import FSDPModule

    if not hasattr(FSDPModule, "set_custom_all_gather") or not hasattr(dist, "all_gather_single"):
        pytest.skip("The Kimi pairwise recipe requires PyTorch 2.13 collective APIs")
    _run_distributed(tmp_path, _check_collectives)


def _check_collectives(rank, _root):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from relax.backends.fsdp_turbo.performance_ops.pairwise_fsdp import (
        _PairwiseGather,
        _PairwiseScatter,
        configure_pairwise_fsdp,
    )

    group = dist.group.WORLD
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("side", "pair"))
    side, pair = mesh.get_group("side"), mesh.get_group("pair")
    gather = _PairwiseGather(side, pair)
    scatter = _PairwiseScatter(side, pair)
    for pg in (group, pair):
        x = torch.arange(3.0) + rank * 3
        actual = torch.empty(3 * pg.size())
        expected = torch.empty_like(actual)
        dist.all_gather_single(expected, x, group=pg)
        gather(actual, x, pg, async_op=True).wait()
        torch.testing.assert_close(actual, expected)
        y = torch.empty_like(x)
        scatter(y, actual + rank, pg, dist.ReduceOp.SUM, async_op=True).wait()
        torch.testing.assert_close(y, x * pg.size() + sum(dist.get_process_group_ranks(pg)))

    product = torch.empty(1)
    scatter(product, torch.full((4,), rank + 1.0), group, dist.ReduceOp.PRODUCT, async_op=True).wait()
    torch.testing.assert_close(product, torch.tensor([24.0]))

    # Check that native FSDP uses the callbacks and still averages gradients exactly once.
    torch.manual_seed(42)
    ref = nn.Linear(8, 16)
    model = nn.Linear(8, 16)
    model.load_state_dict(ref.state_dict())
    fully_shard(model, mesh=init_device_mesh("cpu", (4,), mesh_dim_names=("fsdp",)))
    configure_pairwise_fsdp(SimpleNamespace(model=model), 4, "cpu")
    inputs = torch.randn(5, 8) + rank
    expected_y = ref(inputs)
    output = model(inputs)
    torch.testing.assert_close(output, expected_y)
    expected_y.square().sum().backward()
    output.square().sum().backward()
    for param, sharded in zip(ref.parameters(), model.parameters(), strict=True):
        dist.all_reduce(param.grad, group=group)
        torch.testing.assert_close(param.grad / 4, sharded.grad.full_tensor())
