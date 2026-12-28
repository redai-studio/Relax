# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import sys
import types
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from relax.backends.fsdp_turbo.model_utils import sft_microbatch_loss, sft_microbatch_nll_stats
from relax.backends.fsdp_turbo.models.glm5_next import (
    adapter as glm5_next_adapter,
)
from relax.backends.fsdp_turbo.models.glm5_next import (
    ensure_glm5_kda_backend,
    is_glm5_next,
    load_glm5_next_shards,
    normalize_glm5_next_layer_types,
    resolve_glm5_ce_chunk_rows,
    unwrap_local_and_global_slices,
)
from relax.backends.fsdp_turbo.optimizer import build_megatron_decay_param_groups, is_megatron_no_decay_param
from relax.backends.fsdp_turbo.sft_options import SFTModelOptions, get_sft_model_options, set_sft_model_options


def test_is_glm5_next_and_layer_type_normalization() -> None:
    assert is_glm5_next(SimpleNamespace(model_type="glm5_next"))
    assert not is_glm5_next(SimpleNamespace(model_type="qwen4_exp"))
    assert not is_glm5_next(SimpleNamespace())
    assert normalize_glm5_next_layer_types(
        ["linear_attention", "full_attention", "indexed_attention", "deepseek_sparse_attention"]
    ) == [
        "linear_attention",
        "deepseek_sparse_attention",
        "deepseek_sparse_attention",
        "deepseek_sparse_attention",
    ]
    with pytest.raises(ValueError, match="Unsupported GLM-5.3-Flash layer_types"):
        normalize_glm5_next_layer_types(["linear_attention", "unknown_attention"])


class _FakeSequencePartitionPlan:
    """Minimal copy of FSDPTurbo's contiguous CP partition plan."""

    def __init__(self, global_length: int, cp_size: int, rank: int, zigzag: bool = False) -> None:
        assert not zigzag
        self.global_length = global_length
        self.cp_size = cp_size
        self.rank = rank
        self.padded_length = (global_length + cp_size - 1) // cp_size * cp_size
        width = self.padded_length // cp_size
        self._owned_intervals = ((rank * width, (rank + 1) * width),)

    @property
    def owned_intervals(self) -> tuple[tuple[int, int], ...]:
        return self._owned_intervals


def _fake_pad_tensor_to_length(
    tensor: torch.Tensor, dim: int, padded_length: int, pad_value: float = 0
) -> torch.Tensor:
    pad_size = padded_length - tensor.size(dim)
    if pad_size < 0:
        raise ValueError("padded_length must not be shorter than the input axis.")
    if pad_size == 0:
        return tensor
    shape = list(tensor.shape)
    shape[dim] = padded_length
    output = torch.full(shape, pad_value, dtype=tensor.dtype, device=tensor.device)
    output.narrow(dim, 0, tensor.size(dim)).copy_(tensor)
    return output


def _fake_pad_tensor_to_group(tensor: torch.Tensor, group, dim: int, pad_value: float = 0) -> torch.Tensor:
    world_size = dist.get_world_size(group)
    padded_length = (tensor.size(dim) + world_size - 1) // world_size * world_size
    return _fake_pad_tensor_to_length(tensor, dim, padded_length, pad_value)


def _fake_split_tensor_to_group(tensor: torch.Tensor, group, dim: int = 1) -> torch.Tensor:
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    width = tensor.size(dim) // world_size
    return tensor.narrow(dim, rank * width, width).clone()


class _FakeAllReduceForwardBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group) -> torch.Tensor:
        ctx.group = group
        output = tensor.clone()
        dist.all_reduce(output, op=dist.ReduceOp.SUM, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * dist.get_world_size(ctx.group), None


def _cp_fake_modules() -> dict[str, types.ModuleType]:
    """Register minimal FSDPTurbo CP helpers when the package is absent."""

    def module(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        mod.__path__ = []  # type: ignore[attr-defined]
        return mod

    root = module("fsdp_turbo")
    distributed = module("fsdp_turbo.distributed")
    context_parallel = module("fsdp_turbo.distributed.context_parallel")
    sequence_partition = module(
        "fsdp_turbo.distributed.context_parallel.sequence_partition",
        SequencePartitionPlan=_FakeSequencePartitionPlan,
        pad_tensor_to_length=_fake_pad_tensor_to_length,
    )
    batch = module(
        "fsdp_turbo.distributed.context_parallel.batch",
        pad_tensor_to_group=_fake_pad_tensor_to_group,
        split_tensor_to_group=_fake_split_tensor_to_group,
    )
    loss = module(
        "fsdp_turbo.distributed.context_parallel.loss",
        cp_all_reduce_forward_backward=lambda tensor, group: _FakeAllReduceForwardBackward.apply(tensor, group),
    )
    root.distributed = distributed
    distributed.context_parallel = context_parallel
    context_parallel.sequence_partition = sequence_partition
    context_parallel.batch = batch
    context_parallel.loss = loss
    return {
        root.__name__: root,
        distributed.__name__: distributed,
        context_parallel.__name__: context_parallel,
        sequence_partition.__name__: sequence_partition,
        batch.__name__: batch,
        loss.__name__: loss,
    }


class _Glm5NextStub(nn.Module):
    """Minimal FSDPTurbo-like wrapper around a real linear lm_head."""

    def __init__(self, hidden_dim: int = 1, vocab_size: int = 2, *, cp_size: int = 1, cp_rank: int = 0) -> None:
        super().__init__()
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        if hidden_dim == 1 and vocab_size == 2:
            self.lm_head.weight.data.copy_(torch.tensor([[0.0], [1.0]]))
        self.visual_param = nn.Parameter(torch.ones(1, dtype=torch.bfloat16), requires_grad=False)
        visual = nn.Module()
        visual.register_parameter("proj", self.visual_param)
        self.cp_size = cp_size
        self.cp_rank = cp_rank
        self.seen_pixel_dtypes: list[torch.dtype] = []
        self.head_input_shapes: list[tuple[int, ...]] = []

        self.model = SimpleNamespace(
            lm_head=self.lm_head,
            model=SimpleNamespace(visual=visual),
            config=SimpleNamespace(text_config=SimpleNamespace(eos_token_id=0)),
        )
        set_sft_model_options(
            self.model,
            SFTModelOptions(use_supervised_projection=True, visual_dtype=torch.bfloat16),
        )

    def forward(self, input_ids, attention_mask, pixel_values=None, image_grid_thw=None, **kwargs):
        if pixel_values is not None:
            self.seen_pixel_dtypes.append(pixel_values.dtype)
        bsz, seqlen = input_ids.shape
        hidden_dim = self.lm_head.in_features
        hidden = (
            torch.arange(bsz * seqlen, dtype=torch.float32)
            .reshape(bsz, seqlen, 1)
            .expand(bsz, seqlen, hidden_dim)
            .clone()
        )
        if self.cp_size > 1:
            from fsdp_turbo.distributed.context_parallel.sequence_partition import (
                SequencePartitionPlan,
                pad_tensor_to_length,
            )

            plan = SequencePartitionPlan(seqlen, self.cp_size, self.cp_rank)
            hidden = pad_tensor_to_length(hidden, 1, plan.padded_length)
            start, end = plan.owned_intervals[0]
            hidden = hidden[:, start:end].contiguous()
        logits = self.lm_head(hidden)
        self.head_input_shapes.append(tuple(logits.shape))
        return SimpleNamespace(logits=logits)


def test_glm5_next_sft_projects_only_supervised_tokens_and_casts_pixels() -> None:
    model = _Glm5NextStub()
    batch = {
        "tokens": [torch.tensor([0, 1, 1, 1, 0])],
        "total_lengths": [5],
        "loss_masks": [torch.tensor([0, 0, 0, 1, 0])],
        "multimodal_train_inputs": [
            {"pixel_values": torch.ones(4, 3, dtype=torch.float32), "image_grid_thw": torch.tensor([[1, 2, 2]])}
        ],
    }
    cpu = torch.device("cpu")
    loss, _ = sft_microbatch_loss(model, batch, [0], cpu, 1, per_token_loss=True, step_token_count=2)
    # Position 2 predicts class 1 with logits [0, 2]; only 1 position enters lm_head.
    expected = torch.log1p(torch.exp(torch.tensor(-2.0)))
    torch.testing.assert_close(loss, expected / 2)
    assert model.head_input_shapes[-1] == (1, 1, 2)
    assert model.seen_pixel_dtypes[-1] == torch.bfloat16
    loss.backward()
    grad = torch.sigmoid(torch.tensor(-2.0))
    torch.testing.assert_close(model.lm_head.weight.grad, torch.tensor([[grad], [-grad]]))

    nll, count = sft_microbatch_nll_stats(model, batch, [0], cpu)
    assert nll == pytest.approx(float(expected))
    assert count == 1
    # Forward pre-hook must be removed after the call, including on forward failure.
    assert model.lm_head(torch.ones(1, 5, 1)).shape == (1, 5, 2)

    orig_forward = model.forward

    def _boom(*_a, **_k):
        raise RuntimeError("boom during forward")

    model.forward = _boom
    with pytest.raises(RuntimeError, match="boom during forward"):
        sft_microbatch_loss(model, batch, [0], cpu, 1, per_token_loss=True, step_token_count=2)
    assert model.lm_head(torch.ones(1, 5, 1)).shape == (1, 5, 2)

    model.forward = lambda input_ids, attention_mask, **_k: SimpleNamespace(logits=torch.zeros(1, 1, 2))
    with pytest.raises(RuntimeError, match="lm_head pre-hook to execute once"):
        sft_microbatch_loss(model, batch, [0], cpu, 1, per_token_loss=True, step_token_count=2)
    model.forward = orig_forward


def test_glm5_next_sft_supports_multibatch_right_padding_and_chunked_ce(monkeypatch) -> None:
    monkeypatch.setattr(glm5_next_adapter, "_CE_CHUNK_ROWS", 2)
    model = _Glm5NextStub()
    batch = {
        "tokens": [torch.tensor([0, 1, 0, 1]), torch.tensor([1, 0, 1])],
        "total_lengths": [4, 3],
        "loss_masks": [torch.tensor([0, 1, 0, 1]), torch.tensor([0, 1, 1])],
    }
    cpu = torch.device("cpu")
    loss, _ = sft_microbatch_loss(model, batch, [0, 1], cpu, 2, per_token_loss=True, step_token_count=4)
    # Row 0 (len 4): hidden values [0, 1, 2, 3], supervised pos 0->tok 1, pos 2->tok 1
    # Row 1 (len 3, padded to 4): hidden values [4, 5, 6, 7], supervised pos 0->tok 0, pos 1->tok 1
    ref_weight = model.lm_head.weight.detach().clone().requires_grad_(True)
    ref_hidden = torch.tensor([[0.0], [2.0], [4.0], [5.0]])
    targets_expected = torch.tensor([1, 1, 0, 1])
    expected_nll = F.cross_entropy(F.linear(ref_hidden, ref_weight), targets_expected, reduction="sum")
    torch.testing.assert_close(loss, expected_nll / 4)
    loss.backward()
    (expected_nll / 4).backward()
    torch.testing.assert_close(model.lm_head.weight.grad, ref_weight.grad)
    assert model.head_input_shapes[-1] == (1, 4, 2)
    nll, count = sft_microbatch_nll_stats(model, batch, [0, 1], cpu)
    assert nll == pytest.approx(float(expected_nll.item()))
    assert count == 4


def test_glm5_next_zero_supervised_tokens_preserves_grad_graph() -> None:
    model = _Glm5NextStub()
    batch = {
        "tokens": [torch.tensor([0, 1, 0])],
        "total_lengths": [3],
        "loss_masks": [torch.tensor([0, 0, 0])],
    }
    cpu = torch.device("cpu")
    loss, _ = sft_microbatch_loss(model, batch, [0], cpu, 1, per_token_loss=True, step_token_count=1)
    assert float(loss.item()) == 0.0
    assert loss.requires_grad
    loss.backward()
    torch.testing.assert_close(model.lm_head.weight.grad, torch.zeros_like(model.lm_head.weight))
    assert model.head_input_shapes[-1] == (1, 1, 2)


def test_glm5_next_cp_aligns_local_targets_with_padded_shards(monkeypatch) -> None:
    for name, module in _cp_fake_modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    from relax.backends.fsdp_turbo import model_utils

    torch.manual_seed(5)
    ref = _Glm5NextStub(hidden_dim=4, vocab_size=11)
    models = [_Glm5NextStub(hidden_dim=4, vocab_size=11, cp_size=2, cp_rank=rank) for rank in range(2)]
    for model in models:
        model.lm_head.weight.data.copy_(ref.lm_head.weight.data)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    attention_mask = torch.ones_like(input_ids)
    targets = torch.full((1, 6), -100, dtype=torch.long)
    targets[0, [0, 2, 4, 5]] = torch.tensor([2, 4, 6, 7])
    cpu = torch.device("cpu")

    monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda: (None, 0, 1))
    full_nll = glm5_next_adapter.glm5_next_token_nll(ref, input_ids, attention_mask, targets, {}, cpu)
    assert full_nll.shape == (1, 6)
    assert ref.head_input_shapes[-1] == (1, 4, 11)

    local_nlls = []
    for rank, model in enumerate(models):
        monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda rank=rank: (None, rank, 2))
        local_nll = glm5_next_adapter.glm5_next_token_nll(model, input_ids, attention_mask, targets, {}, cpu)
        assert local_nll.shape == (1, 4)
        assert model.head_input_shapes[-1] == (1, 2, 11)
        local_nlls.append(local_nll.detach())
    # The odd sequence length is padded to the CP multiple on both ranks and
    # the two local shards reassemble the full-target NLL.
    combined = torch.cat(local_nlls, dim=1)
    torch.testing.assert_close(combined, F.pad(full_nll.detach(), (0, 2), value=0.0), atol=1e-5, rtol=1e-5)


def test_glm5_next_cp_zero_supervised_rank_returns_local_shape(monkeypatch) -> None:
    for name, module in _cp_fake_modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    from relax.backends.fsdp_turbo import model_utils

    torch.manual_seed(5)
    ref = _Glm5NextStub(hidden_dim=4, vocab_size=11)
    models = [_Glm5NextStub(hidden_dim=4, vocab_size=11, cp_size=2, cp_rank=rank) for rank in range(2)]
    for model in models:
        model.lm_head.weight.data.copy_(ref.lm_head.weight.data)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    attention_mask = torch.ones_like(input_ids)
    targets = torch.full((1, 6), -100, dtype=torch.long)
    targets[0, [0, 2]] = torch.tensor([2, 4])
    cpu = torch.device("cpu")

    monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda: (None, 0, 1))
    full_nll = glm5_next_adapter.glm5_next_token_nll(ref, input_ids, attention_mask, targets, {}, cpu)

    monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda: (None, 0, 2))
    rank0_nll = glm5_next_adapter.glm5_next_token_nll(models[0], input_ids, attention_mask, targets, {}, cpu)
    monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda: (None, 1, 2))
    rank1_nll = glm5_next_adapter.glm5_next_token_nll(models[1], input_ids, attention_mask, targets, {}, cpu)
    assert rank1_nll.shape == (1, 4)
    assert rank1_nll.requires_grad
    assert models[1].head_input_shapes[-1] == (1, 1, 11)
    torch.testing.assert_close(rank1_nll, torch.zeros_like(rank1_nll))
    rank1_nll.sum().backward()
    torch.testing.assert_close(models[1].lm_head.weight.grad, torch.zeros_like(models[1].lm_head.weight))
    combined = torch.cat([rank0_nll.detach(), rank1_nll.detach()], dim=1)
    torch.testing.assert_close(combined, F.pad(full_nll.detach(), (0, 2), value=0.0), atol=1e-5, rtol=1e-5)


def _glm5_next_cp_sft_worker(rank: int, world_size: int, store_uri: str) -> None:
    dist.init_process_group(
        "gloo", init_method=store_uri, rank=rank, world_size=world_size, timeout=timedelta(seconds=60)
    )
    try:
        sys.modules.update(_cp_fake_modules())
        from relax.backends.fsdp_turbo import model_utils
        from relax.backends.fsdp_turbo.sft_options import SFTModelOptions, set_sft_model_options

        group = dist.group.WORLD
        torch.manual_seed(7)
        ref_model = _Glm5NextStub(hidden_dim=4, vocab_size=11)
        cp_model = _Glm5NextStub(hidden_dim=4, vocab_size=11, cp_size=world_size, cp_rank=rank)
        cp_model.lm_head.weight.data.copy_(ref_model.lm_head.weight.data)
        options = SFTModelOptions(use_supervised_projection=True, visual_dtype=torch.bfloat16)
        set_sft_model_options(ref_model.model, options)
        set_sft_model_options(cp_model.model, options)
        batch = {
            "tokens": [
                torch.tensor([1, 2, 3, 4, 5, 6, 7]),
                torch.tensor([2, 3, 4, 5, 6]),
            ],
            "total_lengths": [7, 5],
            "loss_masks": [
                torch.tensor([0, 1, 1, 1, 0, 1, 1], dtype=torch.float32),
                torch.tensor([0, 0, 1, 1, 1], dtype=torch.float32),
            ],
        }
        cpu = torch.device("cpu")
        step_tokens = model_utils.sft_step_supervised_tokens(batch)
        assert step_tokens > 0

        model_utils._ulysses_cp_context = lambda: (None, 0, 1)
        ref_loss, ref_metrics = sft_microbatch_loss(
            ref_model, batch, [0, 1], cpu, 2, per_token_loss=True, step_token_count=step_tokens
        )
        ref_loss.backward()
        ref_grad = ref_model.lm_head.weight.grad.detach().clone()
        ref_nll, ref_count = sft_microbatch_nll_stats(ref_model, batch, [0, 1], cpu)

        model_utils._ulysses_cp_context = lambda: (group, rank, world_size)
        cp_loss, cp_metrics = sft_microbatch_loss(
            cp_model, batch, [0, 1], cpu, 2, per_token_loss=True, step_token_count=step_tokens
        )
        torch.testing.assert_close(cp_loss.detach(), ref_loss.detach(), atol=1e-5, rtol=1e-5)
        assert cp_metrics["nll_sum"] == pytest.approx(ref_metrics["nll_sum"])
        assert cp_metrics["token_count"] == pytest.approx(ref_metrics["token_count"])
        cp_loss.backward()
        grad = cp_model.lm_head.weight.grad.detach().clone()
        # FSDP averages parameter gradients across the CP ranks; sum then
        # divide by the world size to reconstruct the full-sequence gradient.
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=group)
        grad /= world_size
        torch.testing.assert_close(grad, ref_grad, atol=1e-5, rtol=1e-5)

        cp_nll, cp_count = sft_microbatch_nll_stats(cp_model, batch, [0, 1], cpu)
        assert cp_nll == pytest.approx(ref_nll)
        assert cp_count == ref_count
    finally:
        dist.destroy_process_group()


def test_glm5_next_sft_cp_matches_full_loss_and_gradients(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(
        _glm5_next_cp_sft_worker,
        args=(2, (tmp_path / "store").as_uri()),
        nprocs=2,
    )


def test_glm5_next_config_validation_allows_ulysses_cp() -> None:
    def _config(*, chunk_loss: bool = False, **distributed_overrides: Any) -> SimpleNamespace:
        distributed = {
            "tensor_parallel_size": 1,
            "ulysses_parallel_size": 2,
            "expert_parallel_size": 16,
            "expert_fully_shard_parallel_size": 1,
        }
        distributed.update(distributed_overrides)
        return SimpleNamespace(
            distributed=SimpleNamespace(**distributed),
            model=SimpleNamespace(skip_weight_load=False, mtp_num_layers=0),
            memory=SimpleNamespace(chunk_loss=chunk_loss),
        )

    args = SimpleNamespace(loss_type="sft")
    assert glm5_next_adapter._validate_glm5_next_config(args, _config()) == 1
    with pytest.raises(ValueError, match="requires TP=1"):
        glm5_next_adapter._validate_glm5_next_config(args, _config(tensor_parallel_size=2))
    with pytest.raises(ValueError, match="ulysses_parallel_size >= 1"):
        glm5_next_adapter._validate_glm5_next_config(args, _config(ulysses_parallel_size=0))
    with pytest.raises(ValueError, match="does not support memory.chunk_loss"):
        glm5_next_adapter._validate_glm5_next_config(args, _config(chunk_loss=True))


def test_validate_turbo_config_accepts_glm5_native_cp() -> None:
    from relax.backends.fsdp_turbo.turbo_config_utils import validate_turbo_config

    config = SimpleNamespace(
        distributed=SimpleNamespace(ulysses_parallel_size=2, tensor_parallel_size=1),
        module_patches=[],
        model=SimpleNamespace(mtp_num_layers=0),
        memory=SimpleNamespace(chunk_loss=False),
        relax_performance=SimpleNamespace(use_packing=False),
    )
    with pytest.raises(ValueError, match="module_patches"):
        validate_turbo_config(config, allow_cp=True, native_cp=False)
    validate_turbo_config(config, allow_cp=True, native_cp=is_glm5_next(SimpleNamespace(model_type="glm5_next")))


def _build_tiny_glm5_model() -> nn.Module:
    model = nn.Module()
    model.lm_head = nn.Linear(4, 6, bias=False)
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    layers = nn.ModuleList()

    # Layer 0: linear_attention + dense MLP
    layer0 = nn.Module()
    layer0.attn_hc = nn.Module()
    layer0.attn_hc.register_parameter("base", nn.Parameter(torch.empty(4)))
    layer0.attn_hc.register_parameter("fn", nn.Parameter(torch.empty(4)))
    layer0.attn_hc.register_parameter("scale", nn.Parameter(torch.empty(())))
    layer0.self_attn = nn.Module()
    layer0.self_attn.qkv_proj = nn.Linear(4, 6, bias=False)
    layer0.self_attn.conv1d = nn.Conv1d(6, 6, kernel_size=2, groups=6, bias=False)
    layer0.self_attn.forget_gate = nn.Module()
    layer0.self_attn.forget_gate.register_parameter("A_log", nn.Parameter(torch.empty(2)))
    layer0.self_attn.forget_gate.f_a_proj = nn.Linear(4, 2, bias=False)
    layer0.mlp = nn.Module()
    layer0.mlp.gate_up_proj = nn.Linear(4, 6, bias=False)
    layer0.mlp.down_proj = nn.Linear(3, 4, bias=False)
    layers.append(layer0)

    # Layer 1: MoE layer with shared experts, router bias buffer, and 2 routed experts
    layer1 = nn.Module()
    layer1.ffn_hc = nn.Module()
    layer1.ffn_hc.register_parameter("base", nn.Parameter(torch.empty(4)))
    layer1.mlp = nn.Module()
    layer1.mlp.gate = nn.Module()
    layer1.mlp.gate.register_parameter("weight", nn.Parameter(torch.empty(2, 4)))
    layer1.mlp.gate.register_buffer("e_score_correction_bias", torch.empty(2))
    layer1.mlp.shared_experts = nn.Module()
    layer1.mlp.shared_experts.gate_up_proj = nn.Linear(4, 6, bias=False)
    layer1.mlp.shared_experts.down_proj = nn.Linear(3, 4, bias=False)
    layer1.mlp.experts = nn.Module()
    layer1.mlp.experts.register_parameter("gate_up_proj", nn.Parameter(torch.empty(2, 6, 4)))
    layer1.mlp.experts.register_parameter("down_proj", nn.Parameter(torch.empty(2, 4, 3)))
    layers.append(layer1)

    model.model.language_model.layers = layers
    return model


def test_glm5_next_loads_unfused_hf_checkpoint_and_prefused_single_file(tmp_path: Path) -> None:
    model = _build_tiny_glm5_model()
    p0 = "model.language_model.layers.0."
    p1 = "model.language_model.layers.1."
    weights = {
        "lm_head.weight": torch.arange(24, dtype=torch.bfloat16).reshape(6, 4),
        p0 + "hc_attn_base": torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16),
        p0 + "hc_attn_fn": torch.tensor([5.0, 6.0, 7.0, 8.0], dtype=torch.bfloat16),
        p0 + "hc_attn_scale": torch.tensor(0.5, dtype=torch.bfloat16),
        p0 + "self_attn.q_proj.weight": torch.full((2, 4), 1.0, dtype=torch.bfloat16),
        p0 + "self_attn.k_proj.weight": torch.full((2, 4), 2.0, dtype=torch.bfloat16),
        p0 + "self_attn.v_proj.weight": torch.full((2, 4), 3.0, dtype=torch.bfloat16),
        p0 + "self_attn.q_conv1d.weight": torch.full((2, 1, 2), 4.0, dtype=torch.bfloat16),
        p0 + "self_attn.k_conv1d.weight": torch.full((2, 1, 2), 5.0, dtype=torch.bfloat16),
        p0 + "self_attn.v_conv1d.weight": torch.full((2, 1, 2), 6.0, dtype=torch.bfloat16),
        p0 + "self_attn.A_log": torch.tensor([-1.0, -2.0], dtype=torch.float32),
        p0 + "self_attn.f_a_proj.weight": torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),
        p0 + "mlp.gate_proj.weight": torch.full((3, 4), 7.0, dtype=torch.bfloat16),
        p0 + "mlp.up_proj.weight": torch.full((3, 4), 8.0, dtype=torch.bfloat16),
        p0 + "mlp.down_proj.weight": torch.arange(12, dtype=torch.bfloat16).reshape(4, 3),
        p1 + "hc_ffn_base": torch.tensor([9.0, 10.0, 11.0, 12.0], dtype=torch.bfloat16),
        p1 + "mlp.gate.weight": torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),
        p1 + "mlp.gate.e_score_correction_bias": torch.tensor([0.25, -0.25], dtype=torch.float32),
        p1 + "mlp.shared_experts.gate_proj.weight": torch.full((3, 4), 13.0, dtype=torch.bfloat16),
        p1 + "mlp.shared_experts.up_proj.weight": torch.full((3, 4), 14.0, dtype=torch.bfloat16),
        p1 + "mlp.shared_experts.down_proj.weight": torch.arange(12, dtype=torch.bfloat16).reshape(4, 3),
        p1 + "mlp.experts.0.gate_proj.weight": torch.full((3, 4), 20.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.0.up_proj.weight": torch.full((3, 4), 21.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.0.down_proj.weight": torch.full((4, 3), 22.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.1.gate_proj.weight": torch.full((3, 4), 30.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.1.up_proj.weight": torch.full((3, 4), 31.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.1.down_proj.weight": torch.full((4, 3), 32.0, dtype=torch.bfloat16),
    }

    unfused_dir = tmp_path / "unfused"
    unfused_dir.mkdir()
    save_file(weights, unfused_dir / "model.safetensors")
    (unfused_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")})
    )
    load_glm5_next_shards(model, str(unfused_dir))

    layer0 = model.model.language_model.layers[0]
    layer1 = model.model.language_model.layers[1]
    torch.testing.assert_close(layer0.self_attn.qkv_proj.weight[:2], torch.full((2, 4), 1.0))
    torch.testing.assert_close(layer0.self_attn.qkv_proj.weight[2:4], torch.full((2, 4), 2.0))
    torch.testing.assert_close(layer0.self_attn.qkv_proj.weight[4:], torch.full((2, 4), 3.0))
    torch.testing.assert_close(layer0.self_attn.conv1d.weight[4:], torch.full((2, 1, 2), 6.0))
    torch.testing.assert_close(layer0.self_attn.forget_gate.A_log, torch.tensor([-1.0, -2.0]))
    torch.testing.assert_close(layer0.attn_hc.scale, torch.tensor(0.5))
    torch.testing.assert_close(layer1.mlp.gate.e_score_correction_bias, torch.tensor([0.25, -0.25]))
    torch.testing.assert_close(layer1.mlp.experts.gate_up_proj[0, :3], torch.full((3, 4), 20.0))
    torch.testing.assert_close(layer1.mlp.experts.gate_up_proj[1, 3:], torch.full((3, 4), 31.0))
    torch.testing.assert_close(layer1.mlp.experts.down_proj[1], torch.full((4, 3), 32.0))
    torch.testing.assert_close(model.lm_head.weight, torch.arange(24, dtype=torch.float32).reshape(6, 4))
    torch.testing.assert_close(layer0.mlp.gate_up_proj.weight[:3], torch.full((3, 4), 7.0))
    torch.testing.assert_close(layer0.mlp.gate_up_proj.weight[3:], torch.full((3, 4), 8.0))
    torch.testing.assert_close(layer1.mlp.shared_experts.gate_up_proj.weight[:3], torch.full((3, 4), 13.0))
    torch.testing.assert_close(layer1.mlp.shared_experts.gate_up_proj.weight[3:], torch.full((3, 4), 14.0))

    # Re-save the already-fused state_dict as a single model.safetensors without index.json and reload.
    prefused_dir = tmp_path / "prefused"
    prefused_dir.mkdir()
    fused_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    save_file(fused_state, prefused_dir / "model.safetensors")
    reloaded = _build_tiny_glm5_model()
    load_glm5_next_shards(reloaded, str(prefused_dir))
    for key, expected in fused_state.items():
        torch.testing.assert_close(reloaded.state_dict()[key], expected)


def _load_glm5_ep_efsdp(rank: int, root: Path) -> None:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("efsdp", "ep"))
        model = nn.Module()
        model.mlp = nn.Module()
        experts = model.mlp.experts = nn.Module()
        # Global gate_up_proj: [2, 12, 8] -> local [1, 6, 8] (efsdp shards dim 1 across gate & up)
        # Global down_proj: [2, 8, 6] -> local [1, 4, 6]
        for name, local_shape in (("gate_up_proj", (1, 6, 8)), ("down_proj", (1, 4, 6))):
            local = torch.empty(local_shape)
            experts.register_parameter(name, nn.Parameter(DTensor.from_local(local, mesh, [Shard(1), Shard(0)])))
        # Global qkv_proj.weight: [6, 8] from three [2, 8] tensors -> Shard(0) splits across k_proj boundary
        model.self_attn = nn.Module()
        model.self_attn.qkv_proj = nn.Module()
        qkv_local = torch.empty(3, 8)
        efsdp_mesh = mesh["efsdp"]
        model.self_attn.qkv_proj.register_parameter(
            "weight", nn.Parameter(DTensor.from_local(qkv_local, efsdp_mesh, [Shard(0)]))
        )

        load_glm5_next_shards(model, str(root))
        gate_up = experts.gate_up_proj.full_tensor()
        down = experts.down_proj.full_tensor()
        qkv = model.self_attn.qkv_proj.weight.full_tensor()
        for expert in range(2):
            expected_gate = (torch.arange(6, dtype=torch.float32)[:, None].expand(6, 8)) + 10.0 * expert
            expected_up = (torch.arange(6, dtype=torch.float32)[:, None].expand(6, 8)) + 100.0 + 10.0 * expert
            expected_down = (torch.arange(8, dtype=torch.float32)[:, None].expand(8, 6)) - 5.0 * expert
            torch.testing.assert_close(gate_up[expert, :6], expected_gate)
            torch.testing.assert_close(gate_up[expert, 6:], expected_up)
            torch.testing.assert_close(down[expert], expected_down)
        torch.testing.assert_close(qkv[:2], torch.full((2, 8), 1.0))
        torch.testing.assert_close(qkv[2:4], torch.full((2, 8), 2.0))
        torch.testing.assert_close(qkv[4:], torch.full((2, 8), 3.0))
    finally:
        dist.destroy_process_group()


def test_glm5_next_loads_expert_and_efsdp_shards(tmp_path: Path) -> None:
    weights = {
        "self_attn.q_proj.weight": torch.full((2, 8), 1.0, dtype=torch.bfloat16),
        "self_attn.k_proj.weight": torch.full((2, 8), 2.0, dtype=torch.bfloat16),
        "self_attn.v_proj.weight": torch.full((2, 8), 3.0, dtype=torch.bfloat16),
    }
    for expert in range(2):
        prefix = f"mlp.experts.{expert}"
        weights[f"{prefix}.gate_proj.weight"] = (
            torch.arange(6, dtype=torch.bfloat16)[:, None].expand(6, 8)
        ) + 10 * expert
        weights[f"{prefix}.up_proj.weight"] = (
            (torch.arange(6, dtype=torch.bfloat16)[:, None].expand(6, 8)) + 100 + 10 * expert
        )
        weights[f"{prefix}.down_proj.weight"] = (
            torch.arange(8, dtype=torch.bfloat16)[:, None].expand(8, 6)
        ) - 5 * expert
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")})
    )
    torch.multiprocessing.spawn(_load_glm5_ep_efsdp, args=(tmp_path,), nprocs=4)


def test_glm5_next_optimizer_param_groups_matches_megatron_semantics() -> None:
    assert is_megatron_no_decay_param("layers.0.input_layernorm.weight", (4096,))
    assert is_megatron_no_decay_param("layers.0.attn_hc.scale", (3,))
    assert is_megatron_no_decay_param("layers.0.self_attn.forget_gate.A_log", (64,))
    assert is_megatron_no_decay_param("layers.0.self_attn.indexer.k_norm.bias", (128,))
    assert is_megatron_no_decay_param("layers.0.custom.bias", (2, 4))
    assert is_megatron_no_decay_param("layers.0.scalar.bias", ())
    assert not is_megatron_no_decay_param("layers.0.scalar_gain", ())
    assert not is_megatron_no_decay_param("layers.0.mlp.gate.weight", (288, 4096))
    assert not is_megatron_no_decay_param("layers.0.mlp.experts.gate_up_proj", (288, 4096, 4096))

    inner = nn.Module()
    inner.visual = nn.Module()
    inner.visual.register_parameter("weight", nn.Parameter(torch.ones(4, 4), requires_grad=False))
    inner.visual.register_parameter("bias", nn.Parameter(torch.ones(4), requires_grad=False))
    inner.ln = nn.Module()
    inner.ln.register_parameter("weight", nn.Parameter(torch.ones(4), requires_grad=True))
    inner.ln.register_parameter("bias", nn.Parameter(torch.ones(4), requires_grad=True))
    inner.proj = nn.Linear(4, 4, bias=True)
    inner.register_parameter("scalar_gain", nn.Parameter(torch.tensor(1.0), requires_grad=True))
    inner.experts = nn.Module()
    inner.experts.register_parameter("gate_up_proj", nn.Parameter(torch.ones(2, 4, 4), requires_grad=True))
    # Simulate an FSDP wrapper whose outer module is `turbo.model = inner` and where
    # an unsharded 2D parameter was flattened/reshaped on a wrapped view, ensuring
    # grouping trusts `_relax_unsharded_param_shapes`.
    inner.register_parameter("sharded_2d_as_1d", nn.Parameter(torch.ones(8), requires_grad=True))
    inner._relax_unsharded_param_shapes = {
        "visual.weight": (4, 4),
        "visual.bias": (4,),
        "ln.weight": (4,),
        "ln.bias": (4,),
        "proj.weight": (4, 4),
        "proj.bias": (4,),
        "scalar_gain": (),
        "experts.gate_up_proj": (2, 4, 4),
        "sharded_2d_as_1d": (2, 4),
    }

    turbo_wrapper = nn.Module()
    turbo_wrapper.model = inner
    groups, stats = build_megatron_decay_param_groups(turbo_wrapper, weight_decay=0.01)

    assert stats == {"decay": 4, "no_decay": 3, "excluded_frozen": 2}
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == pytest.approx(0.01)
    assert groups[1]["weight_decay"] == 0.0
    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    assert decay_ids == {
        id(inner.proj.weight),
        id(inner.scalar_gain),
        id(inner.experts.gate_up_proj),
        id(inner.sharded_2d_as_1d),
    }
    assert no_decay_ids == {id(inner.ln.weight), id(inner.ln.bias), id(inner.proj.bias)}
    assert id(inner.visual.weight) not in decay_ids | no_decay_ids
    assert id(inner.visual.bias) not in decay_ids | no_decay_ids


def test_glm5_next_optimizer_dispatch_and_adamw_weight_decay_step() -> None:
    """Verify Megatron-aligned AdamW grouping and decoupled decay without
    optional runtime deps."""

    def _make_turbo() -> tuple[nn.Module, nn.Module]:
        inner = nn.Module()
        inner.ln = nn.Parameter(torch.full((4,), 2.0), requires_grad=True)
        inner.proj = nn.Linear(4, 4, bias=True)
        with torch.no_grad():
            inner.proj.weight.fill_(2.0)
            inner.proj.bias.fill_(2.0)
        inner.frozen = nn.Parameter(torch.full((2, 2), 3.0), requires_grad=False)
        turbo = nn.Module()
        turbo.model = inner
        return turbo, inner

    # Default SFTModelOptions leaves megatron_weight_decay disabled so non-GLM models keep single-group AdamW.
    default_turbo, default_inner = _make_turbo()
    assert get_sft_model_options(default_turbo).megatron_weight_decay is False
    default_opt = torch.optim.AdamW(default_turbo.parameters(), lr=0.1, weight_decay=0.01)
    assert len(default_opt.param_groups) == 1
    for p in (default_inner.ln, default_inner.proj.weight, default_inner.proj.bias):
        p.grad = torch.zeros_like(p)
    default_opt.step()
    # Under default single-group AdamW, 1D norm & bias also experience decoupled weight decay.
    assert torch.allclose(default_inner.ln, torch.full_like(default_inner.ln, 2.0 * (1.0 - 0.1 * 0.01)))
    assert torch.allclose(default_inner.proj.bias, torch.full_like(default_inner.proj.bias, 2.0 * (1.0 - 0.1 * 0.01)))
    assert torch.equal(default_inner.frozen, torch.full_like(default_inner.frozen, 3.0))

    # Megatron-aligned grouping splits into decay (wd=0.01) + no-decay (wd=0.0) and excludes frozen params.
    glm_turbo, glm_inner = _make_turbo()
    glm_groups, glm_stats = build_megatron_decay_param_groups(glm_turbo, weight_decay=0.01)
    assert glm_stats == {"decay": 1, "no_decay": 2, "excluded_frozen": 1}
    assert isinstance(glm_groups, list) and len(glm_groups) == 2
    glm_opt = torch.optim.AdamW(glm_groups, lr=0.1, weight_decay=0.01)
    assert glm_opt.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    assert glm_opt.param_groups[1]["weight_decay"] == 0.0
    all_opt_ids = {id(p) for g in glm_opt.param_groups for p in g["params"]}
    assert all_opt_ids == {id(glm_inner.proj.weight), id(glm_inner.proj.bias), id(glm_inner.ln)}
    assert id(glm_inner.frozen) not in all_opt_ids

    for p in (glm_inner.ln, glm_inner.proj.weight, glm_inner.proj.bias):
        p.grad = torch.zeros_like(p)
    glm_opt.step()
    # Only the 2D non-bias trainable weight decays; 1D norm, bias, and frozen tensor remain exact.
    assert torch.allclose(glm_inner.proj.weight, torch.full_like(glm_inner.proj.weight, 2.0 * (1.0 - 0.1 * 0.01)))
    assert torch.equal(glm_inner.ln, torch.full_like(glm_inner.ln, 2.0))
    assert torch.equal(glm_inner.proj.bias, torch.full_like(glm_inner.proj.bias, 2.0))
    assert torch.equal(glm_inner.frozen, torch.full_like(glm_inner.frozen, 3.0))


_OPTIONAL_ACTOR_RUNTIME_PKGS = frozenset(
    {"ray", "transfer_queue", "tensordict", "transformers", "sglang", "megatron", "pybase64"}
)


def test_actor_init_optimizer_only_groups_glm5_next(monkeypatch) -> None:
    """Test FSDPTurboTrainRayActor._init_optimizer with real actor imports and
    patched fsdp_turbo factories.

    Skips only when a known optional external runtime package is absent;
    unexpected or local ``relax.*`` import failures always re-raise.
    """
    import sys
    import types

    try:
        from relax.backends.fsdp_turbo.actor import FSDPTurboTrainRayActor
    except ModuleNotFoundError as exc:
        top_pkg = (exc.name or "").split(".", 1)[0]
        if top_pkg in _OPTIONAL_ACTOR_RUNTIME_PKGS:
            pytest.skip(f"Real actor import requires optional external runtime dependency: {exc.name}")
        raise

    captured: list[object] = []

    class _FakeOptimizerFactory:
        @staticmethod
        def create(_opt_type, params, **kwargs):
            captured.append(params)
            return torch.optim.AdamW(params, lr=kwargs["lr"], weight_decay=kwargs["weight_decay"])

    class _FakeSchedulerFactory:
        @staticmethod
        def create(_sched_type, optimizer, **_kwargs):
            return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)

    cache_mod = types.ModuleType("fsdp_turbo.quantization.cache")
    cache_mod.hook_optimizer_step = lambda _turbo, _opt: None
    factories_mod = types.ModuleType("fsdp_turbo.training.factories")
    factories_mod.OptimizerFactory = _FakeOptimizerFactory
    factories_mod.SchedulerFactory = _FakeSchedulerFactory
    for mod_name in ("fsdp_turbo", "fsdp_turbo.quantization", "fsdp_turbo.training"):
        monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(sys.modules, "fsdp_turbo.quantization.cache", cache_mod)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.training.factories", factories_mod)

    def _make_actor(is_glm5: bool):
        actor = object.__new__(FSDPTurboTrainRayActor)
        actor._sft_options = SFTModelOptions(megatron_weight_decay=is_glm5)
        inner = nn.Module()
        inner.ln = nn.Parameter(torch.ones(4), requires_grad=True)
        inner.weight = nn.Parameter(torch.ones(4, 4), requires_grad=True)
        inner.frozen = nn.Parameter(torch.ones(2, 2), requires_grad=False)
        turbo = nn.Module()
        turbo.model = inner
        actor.turbo = turbo
        return actor, inner

    turbo_cfg = SimpleNamespace(
        optimizer=SimpleNamespace(
            optimizer_type="AdamW",
            lr=1e-5,
            weight_decay=0.01,
            adam_beta1=0.9,
            adam_beta2=0.999,
            adam_epsilon=1e-8,
            lr_scheduler_type="CosineAnnealingLR",
            min_lr=1e-5,
            warmup_ratio=0.0,
        ),
        run=SimpleNamespace(max_steps=14),
        relax_performance=SimpleNamespace(adamw_fused=False, adamw_foreach=None),
    )
    args = SimpleNamespace(num_rollout=14)

    non_glm_actor, _ = _make_actor(is_glm5=False)
    non_glm_actor._init_optimizer(args, turbo_cfg)
    assert not isinstance(captured[-1], list)
    assert len(non_glm_actor.optimizer.param_groups) == 1

    glm_actor, glm_inner = _make_actor(is_glm5=True)
    glm_actor._init_optimizer(args, turbo_cfg)
    assert isinstance(captured[-1], list)
    assert len(glm_actor.optimizer.param_groups) == 2
    assert glm_actor.optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    assert glm_actor.optimizer.param_groups[1]["weight_decay"] == 0.0
    all_opt_ids = {id(p) for g in glm_actor.optimizer.param_groups for p in g["params"]}
    assert all_opt_ids == {id(glm_inner.weight), id(glm_inner.ln)}
    assert id(glm_inner.frozen) not in all_opt_ids

    swap_cfg = SimpleNamespace(
        optimizer=SimpleNamespace(**vars(turbo_cfg.optimizer) | {"optimizer_type": "AdamWSwap"}),
        run=turbo_cfg.run,
        relax_performance=turbo_cfg.relax_performance,
    )
    non_glm_swap, non_glm_swap_inner = _make_actor(is_glm5=False)
    non_glm_swap._init_optimizer(args, swap_cfg)
    assert isinstance(captured[-1], list)
    assert {id(p) for p in captured[-1]} == {id(non_glm_swap_inner.weight), id(non_glm_swap_inner.ln)}
    assert id(non_glm_swap_inner.frozen) not in {id(p) for p in captured[-1]}

    glm_swap, glm_swap_inner = _make_actor(is_glm5=True)
    glm_swap._init_optimizer(args, swap_cfg)
    assert isinstance(captured[-1], list)
    assert len(glm_swap.optimizer.param_groups) == 2
    assert {id(p) for g in glm_swap.optimizer.param_groups for p in g["params"]} == {
        id(glm_swap_inner.weight),
        id(glm_swap_inner.ln),
    }


def test_glm5_next_ce_chunk_size_matches_full_ce(monkeypatch) -> None:
    from relax.backends.fsdp_turbo import model_utils

    # Parser defaults sft_logits_chunk_size=1024 even when omitted; keep 4096 unless opted in.
    assert resolve_glm5_ce_chunk_rows(SimpleNamespace(sft_chunked_logits=False, sft_logits_chunk_size=1024)) == 4096
    assert resolve_glm5_ce_chunk_rows(SimpleNamespace(sft_chunked_logits=True, sft_logits_chunk_size=1024)) == 1024
    for bad in (0, -4):
        with pytest.raises(ValueError, match="must be positive"):
            resolve_glm5_ce_chunk_rows(SimpleNamespace(sft_chunked_logits=True, sft_logits_chunk_size=bad))

    torch.manual_seed(7)
    stub_full = _Glm5NextStub(hidden_dim=4, vocab_size=11)
    stub_chunk = _Glm5NextStub(hidden_dim=4, vocab_size=11)
    stub_chunk.lm_head.weight.data.copy_(stub_full.lm_head.weight.data)
    set_sft_model_options(
        stub_full.model,
        SFTModelOptions(use_supervised_projection=True, ce_chunk_rows=4096, visual_dtype=torch.bfloat16),
    )
    set_sft_model_options(
        stub_chunk.model,
        SFTModelOptions(use_supervised_projection=True, ce_chunk_rows=3, visual_dtype=torch.bfloat16),
    )

    real_ce = model_utils._fp32_token_cross_entropy
    seen_chunks: list[int] = []

    def _spy_ce(logits_t, targets_t):
        seen_chunks.append(int(logits_t.shape[0]))
        return real_ce(logits_t, targets_t)

    monkeypatch.setattr(model_utils, "_fp32_token_cross_entropy", _spy_ce)
    rollout_data = {
        "tokens": [torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.long)],
        "total_lengths": [10],
        "loss_masks": [torch.tensor([0, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.float32)],
    }
    loss_full, _ = sft_microbatch_loss(stub_full, rollout_data, [0], torch.device("cpu"), num_local_samples=1)
    assert seen_chunks == [9]
    seen_chunks.clear()
    loss_chunk, _ = sft_microbatch_loss(stub_chunk, rollout_data, [0], torch.device("cpu"), num_local_samples=1)
    assert seen_chunks == [3, 3, 3]

    ref_weight = stub_full.lm_head.weight.detach().clone().requires_grad_(True)
    ref_hidden = torch.arange(9, dtype=torch.float32).reshape(9, 1).expand(9, 4)
    ref_targets = torch.tensor([2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.long)
    ref_loss = F.cross_entropy(F.linear(ref_hidden, ref_weight), ref_targets, reduction="mean")

    torch.testing.assert_close(loss_full, ref_loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(loss_chunk, ref_loss, atol=1e-6, rtol=1e-6)
    loss_full.backward()
    loss_chunk.backward()
    ref_loss.backward()
    torch.testing.assert_close(stub_full.lm_head.weight.grad, ref_weight.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(stub_chunk.lm_head.weight.grad, ref_weight.grad, atol=1e-6, rtol=1e-6)


def test_glm5_next_loader_ignores_unused_mtp_draft_keys(tmp_path: Path) -> None:
    model = nn.Module()
    model.embed = nn.Parameter(torch.empty(4, 3))
    ckpt = {
        "embed": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "model.language_model.layers.45.eh_proj.weight": torch.ones(2, 2),
        "model.language_model.layers.45.mlp.experts.0.down_proj.weight": torch.ones(2, 2),
    }
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file(ckpt, str(shard))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(ckpt.keys(), shard.name)})
    )
    load_glm5_next_shards(model, str(tmp_path))
    assert torch.equal(model.embed, ckpt["embed"])


def test_glm5_next_128die_config_and_build_guards(monkeypatch, tmp_path: Path) -> None:
    import importlib.util
    import sys
    import types

    from relax.backends.fsdp_turbo.models.glm5_next import build_glm5_next_turbo
    from relax.backends.fsdp_turbo.turbo_config_utils import get_turbo_dp_size

    root = Path(__file__).resolve().parents[5]
    cfg_path = root / "configs/turbo_config/glm5_3_flash/128die.yaml"

    # Exercise Relax's real config-to-DP resolution on 128die.yaml without fsdp_turbo.
    assert get_turbo_dp_size(SimpleNamespace(turbo_config=str(cfg_path), resource={"actor": [1, 128]})) == 128
    with pytest.raises(ValueError, match="divisible"):
        get_turbo_dp_size(SimpleNamespace(turbo_config=str(cfg_path), resource={"actor": [1, 64]}))

    # When fsdp_turbo is installed, also verify derived parser fields before installing stubs.
    if importlib.util.find_spec("fsdp_turbo") is not None:
        from relax.backends.fsdp_turbo.turbo_config_utils import load_turbo_config

        monkeypatch.setenv("WORLD_SIZE", "128")
        parsed_cfg = load_turbo_config(str(cfg_path))
        assert parsed_cfg.distributed.ep_plan.gradient_divide_factor == 128

    ckpt = {
        "lm_head.weight": torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),
        "model.visual.proj.weight": torch.ones(2, 2, dtype=torch.bfloat16),
    }
    save_file(ckpt, tmp_path / "model.safetensors")

    class _TinyGlm5(nn.Module):
        def __init__(self, _arch) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 2, bias=False)
            self.model = nn.Module()
            self.model.visual = nn.Module()
            self.model.visual.proj = nn.Linear(2, 2, bias=False)
            self.model.language_model = nn.Module()

    class _ValidSwapManager:
        def step_end(self) -> None:
            return None

    state: dict[str, Any] = {"ckpt_layers": 45, "swap_manager": _ValidSwapManager(), "layer_types": None}

    class _FakeGlm5Config:
        @classmethod
        def from_pretrained(cls, _path: str):
            layers = state["ckpt_layers"]
            layer_types = (
                list(state["layer_types"])
                if state["layer_types"] is not None
                else ["linear_attention" if i % 4 else "full_attention" for i in range(layers)]
            )
            text_cfg = SimpleNamespace(
                num_hidden_layers=layers,
                n_routed_experts=288,
                moe_intermediate_size=2048,
                hidden_size=4096,
                num_attention_heads=64,
                linear_num_heads=64,
                layer_types=layer_types,
                num_nextn_predict_layers=1,
                index_share_for_mtp_iteration=True,
                output_router_logits=True,
                router_aux_loss_coef=0.05,
            )
            state["last_text_cfg"] = text_cfg
            return SimpleNamespace(text_config=text_cfg, vision_config=SimpleNamespace())

    class _FakeTurbo(nn.Module):
        def __init__(self, *, config, model) -> None:
            super().__init__()
            self.config = config
            self.model = model
            self.swap_manager = state["swap_manager"]

    for mod_name in (
        "fsdp_turbo",
        "fsdp_turbo.fsdp_turbo",
        "fsdp_turbo.models",
        "fsdp_turbo.models.glm5_next",
        "fsdp_turbo.models.glm5_next.configuration_glm5_next",
        "fsdp_turbo.models.glm5_next.modeling_glm5_next",
        "fsdp_turbo.utils",
        "fsdp_turbo.utils.dtype",
    ):
        monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    sys.modules["fsdp_turbo.fsdp_turbo"].FSDPTurbo = _FakeTurbo
    sys.modules["fsdp_turbo.models.glm5_next"].register_glm5_next = lambda: None
    sys.modules["fsdp_turbo.models.glm5_next.configuration_glm5_next"].Glm5NextConfig = _FakeGlm5Config
    sys.modules["fsdp_turbo.models.glm5_next.modeling_glm5_next"].Glm5NextForConditionalGeneration = _TinyGlm5
    sys.modules["fsdp_turbo.models.glm5_next.modeling_glm5_next"].Glm5NextTextExperts = type("_Experts", (), {})
    sys.modules["fsdp_turbo.models.glm5_next.modeling_glm5_next"].Glm5NextVisionRotaryEmbedding = type("_RoPE", (), {})
    sys.modules["fsdp_turbo.utils.dtype"].get_dtype = lambda _name: torch.bfloat16
    monkeypatch.setattr(glm5_next_adapter, "ensure_glm5_kda_backend", lambda **_k: "stub")
    monkeypatch.setattr("relax.utils.device.make_current_torch_device", lambda: torch.device("cpu"))

    def _make_cfg(*, num_layers: int = 45, ep: int = 16, efsdp: int = 8, swap_inputs: bool = True, cp: int = 1):
        return SimpleNamespace(
            model=SimpleNamespace(
                num_hidden_layers=num_layers,
                skip_weight_load=False,
                mtp_num_layers=0,
                use_fused_clipped_swiglu=False,
            ),
            distributed=SimpleNamespace(
                ulysses_parallel_size=cp,
                tensor_parallel_size=1,
                expert_parallel_size=ep,
                expert_fully_shard_parallel_size=efsdp,
                fsdp_plan=SimpleNamespace(ignored_modules=[], param_dtype="bf16", cpu_offload=True),
            ),
            memory=SimpleNamespace(
                recompute_plan=SimpleNamespace(swap_inputs=swap_inputs, flatten_inputs=swap_inputs)
            ),
        )

    args = SimpleNamespace(
        loss_type="sft",
        hf_checkpoint=str(tmp_path),
        only_train_params_name_list=None,
        freeze_params_name_list=[r"^model[.]visual[.]"],
        sft_chunked_logits=True,
        sft_logits_chunk_size=1024,
    )

    state["ckpt_layers"] = 16
    with pytest.raises(ValueError, match="num_hidden_layers=45"):
        build_glm5_next_turbo(args, _make_cfg(num_layers=45), torch.float32)

    state["ckpt_layers"] = 45
    with pytest.raises(ValueError, match="must divide n_routed_experts=288"):
        build_glm5_next_turbo(args, _make_cfg(ep=128, efsdp=1), torch.float32)

    with pytest.raises(ValueError, match="Expert FSDP 3 must divide"):
        build_glm5_next_turbo(args, _make_cfg(ep=16, efsdp=3), torch.float32)

    state["layer_types"] = ["linear_attention", "full_attention"]
    with pytest.raises(ValueError, match="layer_types length"):
        build_glm5_next_turbo(args, _make_cfg(num_layers=45, ep=16, efsdp=8, swap_inputs=True), torch.float32)
    state["layer_types"] = None

    with pytest.raises(ValueError, match="ulysses_parallel_size 3 must divide num_attention_heads=64"):
        build_glm5_next_turbo(args, _make_cfg(cp=3), torch.float32)

    state["swap_manager"] = None
    with pytest.raises(RuntimeError, match="turbo.swap_manager with step_end"):
        build_glm5_next_turbo(args, _make_cfg(swap_inputs=True), torch.float32)

    state["swap_manager"] = object()
    with pytest.raises(RuntimeError, match="turbo.swap_manager with step_end"):
        build_glm5_next_turbo(args, _make_cfg(swap_inputs=True), torch.float32)

    state["swap_manager"] = _ValidSwapManager()
    valid_cfg = _make_cfg(num_layers=45, ep=16, efsdp=8, swap_inputs=True)
    turbo = build_glm5_next_turbo(args, valid_cfg, torch.float32)
    sft_opts = get_sft_model_options(turbo.model)
    assert sft_opts == SFTModelOptions(
        enable_hf_checkpointing=False,
        frozen_visual_eval=True,
        megatron_weight_decay=True,
        use_supervised_projection=True,
        ce_chunk_rows=1024,
        visual_dtype=torch.bfloat16,
    )
    assert "model.visual" in valid_cfg.distributed.fsdp_plan.ignored_modules
    assert not turbo.model.model.visual.proj.weight.requires_grad
    assert turbo.model.lm_head.weight.requires_grad
    assert state["last_text_cfg"].num_nextn_predict_layers == 0
    assert state["last_text_cfg"].output_router_logits is False
    assert state["last_text_cfg"].router_aux_loss_coef == 0.0
    torch.testing.assert_close(turbo.model.lm_head.weight, ckpt["lm_head.weight"].float())


def _worker_ep_efsdp_8rank(rank: int, world_size: int, store_uri: str, ckpt_dir: str, ep: int, efsdp: int) -> None:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    dist.init_process_group(
        backend="gloo",
        init_method=store_uri,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh_2d = init_device_mesh("cpu", (efsdp, ep), mesh_dim_names=("efsdp", "ep"))
        mesh_1d = init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp_fsdp",))

        full_dense = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
        full_gate = torch.arange(8 * 8 * 4, dtype=torch.float32).reshape(8, 8, 4)
        full_down = torch.arange(8 * 8 * 4, dtype=torch.float32).reshape(8, 8, 4) * 0.5
        full_bias = torch.arange(16, dtype=torch.float32) * 0.25

        dense_dt = distribute_tensor(torch.empty_like(full_dense), mesh_1d, [Shard(0)])
        bias_dt = distribute_tensor(torch.empty_like(full_bias), mesh_1d, [Shard(0)])
        gate_dt = distribute_tensor(torch.empty_like(full_gate), mesh_2d, [Shard(1), Shard(0)])
        down_dt = distribute_tensor(torch.empty_like(full_down), mesh_2d, [Shard(1), Shard(0)])

        experts = nn.Module()
        experts.register_parameter("gate_up_proj", nn.Parameter(gate_dt))
        experts.register_parameter("down_proj", nn.Parameter(down_dt))
        mlp = nn.Module()
        mlp.experts = experts
        layer = nn.Module()
        layer.mlp = mlp
        layer.register_parameter("dense_proj", nn.Parameter(dense_dt))
        layer.register_parameter("dense_bias", nn.Parameter(bias_dt))
        layer._relax_unsharded_param_shapes = {
            "dense_proj": tuple(full_dense.shape),
            "dense_bias": tuple(full_bias.shape),
            "mlp.experts.gate_up_proj": tuple(full_gate.shape),
            "mlp.experts.down_proj": tuple(full_down.shape),
        }

        load_glm5_next_shards(layer, ckpt_dir)
        ep_rank = rank % ep
        efsdp_rank = rank // ep
        e_chunk = 8 // ep
        r_chunk = 8 // efsdp
        d_chunk = 16 // world_size
        exp_dense = full_dense[rank * d_chunk : (rank + 1) * d_chunk]
        exp_bias = full_bias[rank * d_chunk : (rank + 1) * d_chunk]
        exp_gate = full_gate[
            ep_rank * e_chunk : (ep_rank + 1) * e_chunk,
            efsdp_rank * r_chunk : (efsdp_rank + 1) * r_chunk,
            :,
        ]
        exp_down = full_down[
            ep_rank * e_chunk : (ep_rank + 1) * e_chunk,
            efsdp_rank * r_chunk : (efsdp_rank + 1) * r_chunk,
            :,
        ]
        assert torch.equal(layer.dense_proj.to_local(), exp_dense)
        assert torch.equal(layer.dense_bias.to_local(), exp_bias)
        assert torch.equal(layer.mlp.experts.gate_up_proj.to_local(), exp_gate)
        assert torch.equal(layer.mlp.experts.down_proj.to_local(), exp_down)

        groups, stats = build_megatron_decay_param_groups(layer, weight_decay=0.01)
        assert stats == {"decay": 3, "no_decay": 1, "excluded_frozen": 0}
        assert len(groups) == 2
        assert {id(p) for p in groups[0]["params"]} == {
            id(layer.dense_proj),
            id(layer.mlp.experts.gate_up_proj),
            id(layer.mlp.experts.down_proj),
        }
        assert {id(p) for p in groups[1]["params"]} == {id(layer.dense_bias)}
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(("ep", "efsdp"), [(2, 4), (4, 2)])
def test_glm5_next_ep_efsdp_8rank_load_and_optimizer_groups(tmp_path: Path, ep: int, efsdp: int) -> None:
    import torch.multiprocessing as mp

    full_dense = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
    full_gate = torch.arange(8 * 8 * 4, dtype=torch.float32).reshape(8, 8, 4)
    full_down = torch.arange(8 * 8 * 4, dtype=torch.float32).reshape(8, 8, 4) * 0.5
    full_bias = torch.arange(16, dtype=torch.float32) * 0.25
    ckpt = {
        "dense_proj": full_dense,
        "dense_bias": full_bias,
        "mlp.experts.gate_up_proj": full_gate,
        "mlp.experts.down_proj": full_down,
        "model.language_model.layers.45.eh_proj.weight": torch.zeros(2, 2),
    }
    shard = tmp_path / f"ep{ep}_efsdp{efsdp}.safetensors"
    save_file(ckpt, str(shard))
    ckpt_dir = tmp_path / f"ckpt_ep{ep}_efsdp{efsdp}"
    ckpt_dir.mkdir()
    (ckpt_dir / shard.name).write_bytes(shard.read_bytes())
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(ckpt.keys(), shard.name)})
    )
    store_uri = (tmp_path / f"store_ep{ep}_efsdp{efsdp}").as_uri()
    mp.spawn(_worker_ep_efsdp_8rank, args=(8, store_uri, str(ckpt_dir), ep, efsdp), nprocs=8, join=True)


def test_actor_train_step_calls_swap_manager_step_end(monkeypatch) -> None:
    import sys
    import types

    try:
        from relax.backends.fsdp_turbo.actor import FSDPTurboTrainRayActor
    except ModuleNotFoundError as exc:
        top_pkg = (exc.name or "").split(".", 1)[0]
        if top_pkg in _OPTIONAL_ACTOR_RUNTIME_PKGS:
            pytest.skip(f"Real actor import requires optional external runtime dependency: {exc.name}")
        raise

    import relax.backends.fsdp_turbo.actor as actor_mod

    class _FakeSwapManager:
        def __init__(self) -> None:
            self.calls = 0

        def step_end(self) -> None:
            self.calls += 1

    class _FakeOpt:
        def __init__(self) -> None:
            self.param_groups = [{"lr": 1e-5}]
            self.steps = 0
            self.zeros = 0

        def step(self) -> None:
            self.steps += 1

        def zero_grad(self) -> None:
            self.zeros += 1

    class _FakeScheduler:
        def __init__(self) -> None:
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    clip_mod = types.ModuleType("fsdp_turbo.training.clip_grads")
    clip_mod.clip_grad_norm = lambda *a, **k: torch.tensor(1.0)
    for mod_name in ("fsdp_turbo", "fsdp_turbo.training"):
        monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(sys.modules, "fsdp_turbo.training.clip_grads", clip_mod)
    fake_timer = SimpleNamespace(start_time={}, start=lambda *a, **k: None, end=lambda *a, **k: None)
    monkeypatch.setattr(actor_mod, "Timer", lambda: fake_timer)
    monkeypatch.setattr(actor_mod, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(actor_mod, "get_gloo_group", lambda: None)
    monkeypatch.setattr(actor_mod.dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(actor_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(actor_mod.dist, "get_rank", lambda *a, **k: 1)
    monkeypatch.setattr(actor_mod, "should_save_checkpoint", lambda *a, **k: False)
    monkeypatch.setattr(actor_mod, "should_run_sft_eval", lambda *a, **k: False)
    monkeypatch.setattr(actor_mod, "evaluation_step_for_rollout", lambda *a, **k: None)
    monkeypatch.setattr(actor_mod, "is_sft_mode", lambda *a, **k: True)

    for skip_step, clip_val, with_sm in (
        (False, 1.0, True),
        (False, float("inf"), True),
        (True, 1.0, True),
        (False, 1.0, False),
    ):
        clip_mod.clip_grad_norm = lambda *a, _v=clip_val, **k: torch.tensor(_v)
        actor = object.__new__(FSDPTurboTrainRayActor)
        actor.args = SimpleNamespace(
            max_tokens_per_gpu=32,
            num_rollout=5,
            num_epoch=1,
            rollout_batch_size=1,
            sft_eval_interval=0,
            sft_predict_interval=0,
            sft_eval_on_epoch_end=False,
        )
        actor._dp_size = 1
        actor._phase_offload = False
        actor._turbo_profiler = SimpleNamespace(start_step=lambda: None, finish_step=lambda **_k: None)
        actor._turbo_memory_snapshot = SimpleNamespace(start_step=lambda _s: None, finish_step=lambda _s: None)
        actor._manual_gc = None
        actor.rollout_manager = None
        actor._log_rollout_and_perf = lambda *a, **k: None
        actor._sft_options = SFTModelOptions()
        actor._aligned_microbatches = lambda lengths, max_t, **_k: [[0]]
        actor._mean_data_count = lambda count, dev: float(count)
        actor._train_sft = lambda *a, _s=skip_step, **k: ({"loss": 1.0}, _s)
        actor.optimizer = _FakeOpt()
        actor.lr_scheduler = _FakeScheduler()
        sm = _FakeSwapManager() if with_sm else None
        actor.turbo = SimpleNamespace(
            swap_manager=sm,
            config=SimpleNamespace(optimizer=SimpleNamespace(clip_grad=1.0, clip_grad_norm_type=2.0)),
        )
        actor._train_actor(0, {"total_lengths": [8]})
        if sm is not None:
            assert sm.calls == 1
        expect_step = (not skip_step) and (clip_val == 1.0)
        assert actor.optimizer.steps == (1 if expect_step else 0)
        assert actor.lr_scheduler.steps == (1 if expect_step else 0)
        assert actor.optimizer.zeros == 1


def test_glm5_next_kda_backend_idempotent_fallback_and_arg_forwarding(monkeypatch) -> None:
    import importlib.util
    import sys
    import types

    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def _make_kernel(name: str):
        def _kernel(q, k, v, g, beta, scale=None, **kwargs):
            calls.append((name, (q, k, v, g, beta, scale), dict(kwargs)))
            return (name, scale, kwargs)

        return _kernel

    for mod_name in list(sys.modules):
        if mod_name.startswith(("triton_ascend_kernels", "fsdp_turbo.ops.npu", "fla", "fla_npu")):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    def _clear_synthetic_aliases() -> None:
        for mod_name in list(sys.modules):
            if mod_name.startswith("triton_ascend_kernels"):
                sys.modules.pop(mod_name, None)

    try:
        orig_find_spec = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a, **k: None if name == "triton_ascend_kernels" else orig_find_spec(name, *a, **k),
        )

        for pkg_name in (
            "fla",
            "fla.ops",
            "fla.ops.kda",
            "fla.ops.kda.chunk",
            "fla.ops.kda.gate",
            "fla.ops.kda.wy_fast",
            "fla.ops.utils",
            "fsdp_turbo",
            "fsdp_turbo.ops",
            "fsdp_turbo.ops.npu",
        ):
            monkeypatch.setitem(sys.modules, pkg_name, types.ModuleType(pkg_name))
        sys.modules["fla.ops.kda"].chunk_kda = _make_kernel("fla")

        npu_kda_mod = types.ModuleType("fsdp_turbo.ops.npu.chunk_kda")
        npu_kda_mod._chunk_kda_impl = None
        npu_kda_mod._CHUNK_KDA_BACKEND = None
        ascendc_mod = types.ModuleType("fsdp_turbo.ops.npu.chunk_kda_ascendc")
        ascendc_mod.chunk_kda_ascendc = _make_kernel("ascendc")
        monkeypatch.setitem(sys.modules, "fsdp_turbo.ops.npu.chunk_kda", npu_kda_mod)
        monkeypatch.setitem(sys.modules, "fsdp_turbo.ops.npu.chunk_kda_ascendc", ascendc_mod)
        monkeypatch.setitem(sys.modules, "fla_npu", types.ModuleType("fla_npu"))

        # Repeated calls must be idempotent, wire parent attributes, and set valid ModuleSpec.
        assert ensure_glm5_kda_backend(prefer_ascendc=True) == "ascendc"
        ascendc_wrapper = npu_kda_mod._chunk_kda_impl
        assert ensure_glm5_kda_backend(prefer_ascendc=True) == "ascendc"
        assert npu_kda_mod._chunk_kda_impl is ascendc_wrapper
        root_alias = sys.modules["triton_ascend_kernels"]
        assert root_alias.__spec__ is not None
        assert root_alias.attention.fla.kda.chunk is sys.modules["fla.ops.kda.chunk"]
        assert root_alias.attention.fla.kda.cumsum_kda is sys.modules["fla.ops.utils"]

        # Forwarding a 6th positional arg and bf16 A_log/dt_bias + skip_recompute must work cleanly.
        res = npu_kda_mod._chunk_kda_impl(
            "q",
            "k",
            "v",
            "g",
            "beta",
            0.5,
            skip_recompute=True,
            A_log=torch.ones(2, dtype=torch.bfloat16),
            dt_bias=torch.ones(2, dtype=torch.bfloat16),
        )
        assert res[0] == "ascendc" and res[1] == 0.5
        assert res[2]["disable_recompute"] is True
        assert res[2]["A_log"].dtype == torch.float32
        assert res[2]["dt_bias"].dtype == torch.float32

        # Missing fla_npu falls back to FLA Triton and repeated calls with the same preference stay idempotent.
        monkeypatch.delitem(sys.modules, "fla_npu", raising=False)
        monkeypatch.setattr(npu_kda_mod, "_relax_glm5_kda_backend", None, raising=False)
        orig_import = importlib.import_module
        fla_npu_attempts = 0

        def _missing_fla_npu(name: str, *a, **k):
            nonlocal fla_npu_attempts
            if name == "fla_npu":
                fla_npu_attempts += 1
                raise ModuleNotFoundError("No module named 'fla_npu'", name="fla_npu")
            return orig_import(name, *a, **k)

        monkeypatch.setattr(importlib, "import_module", _missing_fla_npu)
        assert ensure_glm5_kda_backend(prefer_ascendc=True) == "fla_triton_ascend"
        fallback_wrapper = npu_kda_mod._chunk_kda_impl
        assert ensure_glm5_kda_backend(prefer_ascendc=True) == "fla_triton_ascend"
        assert fla_npu_attempts == 1
        assert npu_kda_mod._chunk_kda_impl is fallback_wrapper
        fla_res = npu_kda_mod._chunk_kda_impl(
            "q", "k", "v", "g", "beta", 0.25, disable_recompute=True, skip_recompute=True
        )
        assert fla_res[0] == "fla" and fla_res[1] == 0.25 and fla_res[2]["disable_recompute"] is True

        # Extension ABI ImportError, unrelated ModuleNotFoundError, and RuntimeError must propagate
        # and roll back synthetic sys.modules aliases instead of silently falling back.
        for exc_factory, expected_exc, match in (
            (lambda: ImportError("libascend.so: undefined symbol"), ImportError, "undefined symbol"),
            (
                lambda: ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep"),
                ModuleNotFoundError,
                "missing_dep",
            ),
            (lambda: RuntimeError("broken ABI"), RuntimeError, "broken ABI"),
        ):
            _clear_synthetic_aliases()
            monkeypatch.setattr(npu_kda_mod, "_relax_glm5_kda_backend", None, raising=False)

            def _failing_import(name: str, *a, _factory=exc_factory, **k):
                if name == "fla_npu":
                    raise _factory()
                return orig_import(name, *a, **k)

            monkeypatch.setattr(importlib, "import_module", _failing_import)
            with pytest.raises(expected_exc, match=match):
                ensure_glm5_kda_backend(prefer_ascendc=True)
            assert not any(m.startswith("triton_ascend_kernels") for m in sys.modules)
    finally:
        _clear_synthetic_aliases()


def test_glm5_next_loader_rejects_unsupported_placements_and_mismatched_fused_rows(tmp_path: Path) -> None:
    from torch.distributed.tensor import DTensor, Partial, Shard

    class _FakeStridedShard(Shard):
        pass

    for bad_placement in (Partial(), _FakeStridedShard(0)):

        class _BadDTensor(DTensor):
            def __new__(cls):
                return torch.Tensor._make_subclass(cls, torch.empty(4, 4), require_grad=False)

            def __init__(self) -> None:
                pass

            @property
            def placements(self):
                return (bad_placement,)

            @property
            def device_mesh(self):
                return None

            @property
            def _local_tensor(self):
                return torch.empty(2, 4)

        with pytest.raises(ValueError, match="Unsupported DTensor placement"):
            unwrap_local_and_global_slices(_BadDTensor())

    # Mismatched dense gate/up rows (2 + 4 == 6 total, but not equal 3 + 3) must fail fast.
    dense_model = nn.Module()
    dense_model.mlp = nn.Module()
    dense_model.mlp.gate_up_proj = nn.Linear(4, 6, bias=False)
    bad_dense = {
        "mlp.gate_proj.weight": torch.ones(2, 4),
        "mlp.up_proj.weight": torch.ones(4, 4),
    }
    dense_dir = tmp_path / "bad_dense"
    dense_dir.mkdir()
    save_file(bad_dense, dense_dir / "model.safetensors")
    with pytest.raises(ValueError, match="Invalid dim-0 size for mlp.gate_proj.weight: 2, expected 3"):
        load_glm5_next_shards(dense_model, str(dense_dir))

    # Mismatched routed expert gate/up rows must fail fast as well.
    expert_model = nn.Module()
    expert_model.mlp = nn.Module()
    expert_model.mlp.experts = nn.Module()
    expert_model.mlp.experts.register_parameter("gate_up_proj", nn.Parameter(torch.empty(1, 6, 4)))
    bad_expert = {
        "mlp.experts.0.gate_proj.weight": torch.ones(4, 4),
        "mlp.experts.0.up_proj.weight": torch.ones(2, 4),
    }
    expert_dir = tmp_path / "bad_expert"
    expert_dir.mkdir()
    save_file(bad_expert, expert_dir / "model.safetensors")
    with pytest.raises(ValueError, match="Invalid dim-0 size for mlp.experts.0.gate_proj.weight: 4, expected 3"):
        load_glm5_next_shards(expert_model, str(expert_dir))


def test_sft_microbatch_nll_stats_preserves_zero_padding_for_non_glm() -> None:
    seen_input_ids: list[torch.Tensor] = []

    class _PlainModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(eos_token_id=99)
            self.head = nn.Linear(1, 100, bias=False)

        def forward(self, input_ids, attention_mask, **_kwargs):
            seen_input_ids.append(input_ids.detach().clone())
            bsz, seqlen = input_ids.shape
            logits = self.head(torch.zeros(bsz, seqlen, 1))
            return SimpleNamespace(logits=logits)

    model = _PlainModel()
    batch = {
        "tokens": [torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6])],
        "total_lengths": [4, 2],
        "loss_masks": [torch.tensor([0, 1, 1, 1]), torch.tensor([0, 1])],
    }
    sft_microbatch_loss(model, batch, [0, 1], torch.device("cpu"), num_local_samples=2)
    assert seen_input_ids[-1][1, 2:].tolist() == [99, 99]

    sft_microbatch_nll_stats(model, batch, [0, 1], torch.device("cpu"))
    assert seen_input_ids[-1][1, 2:].tolist() == [0, 0]


def test_actor_set_train_mode_respects_frozen_visual_eval_option() -> None:
    try:
        from relax.backends.fsdp_turbo.actor import FSDPTurboTrainRayActor
    except ModuleNotFoundError as exc:
        top_pkg = (exc.name or "").split(".", 1)[0]
        if top_pkg in _OPTIONAL_ACTOR_RUNTIME_PKGS:
            pytest.skip(f"Real actor import requires optional external runtime dependency: {exc.name}")
        raise

    def _make(frozen_visual_eval: bool, has_trainable_visual: bool):
        actor = object.__new__(FSDPTurboTrainRayActor)
        actor._sft_options = SFTModelOptions(frozen_visual_eval=frozen_visual_eval)
        actor._has_trainable_visual = has_trainable_visual
        visual = nn.Linear(2, 2)
        backbone = nn.Module()
        backbone.visual = visual
        inner = nn.Module()
        inner.model = backbone
        turbo = nn.Module()
        turbo.model = inner
        actor.turbo = turbo
        return actor, visual

    glm_frozen, vis_frozen = _make(frozen_visual_eval=True, has_trainable_visual=False)
    glm_frozen._set_train_mode()
    assert glm_frozen.turbo.training is True
    assert vis_frozen.training is False

    glm_trainable, vis_trainable = _make(frozen_visual_eval=True, has_trainable_visual=True)
    glm_trainable._set_train_mode()
    assert vis_trainable.training is True

    plain_frozen, vis_plain = _make(frozen_visual_eval=False, has_trainable_visual=False)
    plain_frozen._set_train_mode()
    assert vis_plain.training is True


def test_restore_glm5_next_buffers_migrates_all_buffers_when_visual_unfrozen() -> None:
    class _VisionRoPE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.theta = 10000.0
            self.dim = 4
            self.register_buffer("inv_freq", torch.zeros(2, dtype=torch.bfloat16), persistent=False)

    def _build_turbo() -> nn.Module:
        visual = nn.Module()
        visual.rope = _VisionRoPE()
        visual.register_buffer("mean", torch.ones(2, dtype=torch.float32))
        visual.register_buffer("index_table", torch.tensor([1, 2], dtype=torch.int64))
        visual.proj = nn.Linear(2, 2, bias=False)

        lm = nn.Module()
        lm.register_buffer("e_score_correction_bias", torch.ones(4, dtype=torch.bfloat16))
        lm.register_buffer("scale_buf", torch.ones(2, dtype=torch.float32))

        backbone = nn.Module()
        backbone.visual = visual
        backbone.language_model = lm

        inner = nn.Module()
        inner.model = backbone
        inner.register_buffer("top_level_buf", torch.ones(2, dtype=torch.float32))
        turbo = nn.Module()
        turbo.model = inner
        return turbo

    # Unfrozen visual (visual_excluded=False): all buffers across visual, language_model,
    # and top-level must still be migrated/cast while visual remains in train mode.
    turbo_unfrozen = _build_turbo()
    glm5_next_adapter._restore_glm5_next_buffers(
        turbo_unfrozen,
        device=torch.device("cpu"),
        compute_dtype=torch.bfloat16,
        visual_excluded=False,
        vision_rope_cls=_VisionRoPE,
    )
    inner_u = turbo_unfrozen.model
    assert inner_u.model.visual.training is True
    assert inner_u.model.visual.proj.weight.requires_grad is True
    assert inner_u.model.visual.proj.weight.dtype == torch.float32
    assert inner_u.model.visual.rope.inv_freq.dtype == torch.float32
    assert inner_u.model.visual.mean.dtype == torch.bfloat16
    assert inner_u.model.visual.index_table.dtype == torch.int64
    assert inner_u.model.language_model.e_score_correction_bias.dtype == torch.float32
    assert inner_u.model.language_model.scale_buf.dtype == torch.bfloat16
    assert inner_u.top_level_buf.dtype == torch.bfloat16

    # Frozen visual (visual_excluded=True): visual params are frozen/cast and visual enters eval().
    turbo_frozen = _build_turbo()
    glm5_next_adapter._restore_glm5_next_buffers(
        turbo_frozen,
        device=torch.device("cpu"),
        compute_dtype=torch.bfloat16,
        visual_excluded=True,
        vision_rope_cls=_VisionRoPE,
    )
    inner_f = turbo_frozen.model
    assert inner_f.model.visual.training is False
    assert inner_f.model.visual.proj.weight.requires_grad is False
    assert inner_f.model.visual.proj.weight.dtype == torch.bfloat16
    assert inner_f.model.visual.mean.dtype == torch.bfloat16


def test_load_turbo_config_preserves_glm5_model_flags_on_inline_json_and_yaml(monkeypatch, tmp_path: Path) -> None:
    import sys
    import types

    from relax.backends.fsdp_turbo.turbo_config_utils import load_turbo_config

    class _StrictModelConfig:
        def __init__(self, num_hidden_layers: int | None = None) -> None:
            self.num_hidden_layers = num_hidden_layers

    class _FakeTurboConfig:
        def __init__(self, model: _StrictModelConfig) -> None:
            self.model = model
            self.optimizer = SimpleNamespace()

    def _drop_unknown_dict_to_dc(_cls, payload: dict[str, Any]) -> _FakeTurboConfig:
        model_cfg = payload.get("model") or {}
        return _FakeTurboConfig(_StrictModelConfig(num_hidden_layers=model_cfg.get("num_hidden_layers")))

    fake_cfg_mod = types.ModuleType("fsdp_turbo.fsdp_turbo_config")
    fake_cfg_mod.FSDPTurboConfig = _FakeTurboConfig
    fake_cfg_mod._dict_to_dataclass = _drop_unknown_dict_to_dc
    fake_cfg_mod.load_config_from_yaml = lambda _path: _FakeTurboConfig(_StrictModelConfig(num_hidden_layers=45))
    monkeypatch.setitem(sys.modules, "fsdp_turbo", types.ModuleType("fsdp_turbo"))
    monkeypatch.setitem(sys.modules, "fsdp_turbo.fsdp_turbo_config", fake_cfg_mod)

    payload = {
        "model": {
            "num_hidden_layers": 45,
            "dsa_implementation": "sfa",
            "indexer_implementation": "triton",
            "npu_fused_attention": 1,
            "use_fused_clipped_swiglu": True,
        }
    }
    json_cfg = load_turbo_config(json.dumps(payload))
    assert json_cfg.model.dsa_implementation == "sfa"
    assert json_cfg.model.indexer_implementation == "triton"
    assert json_cfg.model.npu_fused_attention is True
    assert json_cfg.model.use_fused_clipped_swiglu is True

    yaml_path = tmp_path / "glm5.yaml"
    yaml_path.write_text(
        "model:\n"
        "  num_hidden_layers: 45\n"
        "  dsa_implementation: sfa\n"
        "  indexer_implementation: triton\n"
        "  npu_fused_attention: 0\n"
        "  use_fused_clipped_swiglu: false\n",
        encoding="utf-8",
    )
    yaml_cfg = load_turbo_config(str(yaml_path))
    assert yaml_cfg.model.dsa_implementation == "sfa"
    assert yaml_cfg.model.indexer_implementation == "triton"
    assert yaml_cfg.model.npu_fused_attention is False
    assert yaml_cfg.model.use_fused_clipped_swiglu is False
