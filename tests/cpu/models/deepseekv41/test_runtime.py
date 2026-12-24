# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU state-transport tests; run in the remote Megatron/Bridge environment."""

from __future__ import annotations

from math import prod
from types import SimpleNamespace

import pytest
import torch.nn.functional as F


torch = pytest.importorskip("torch")
pytest.importorskip("megatron.bridge.models.conversion.model_bridge")

from megatron.core.transformer.transformer_layer import HyperConnectionTransformerLayer  # noqa: E402

from relax.models.deepseekv41.model import V41TransformerLayer  # noqa: E402
from relax.models.deepseekv41.ops import compressor  # noqa: E402
from relax.models.deepseekv41.runtime import (  # noqa: E402
    V41CarryPlan,
    V41IdsOnlyPlan,
    V41Runtime,
    v41_pack_carry,
    v41_unpack_carry,
)
from relax.models.deepseekv41.thd.layout import ThdLayout  # noqa: E402
from relax.models.deepseekv41.thd.runtime import StageCarry  # noqa: E402


@pytest.fixture
def runtime_config() -> SimpleNamespace:
    return SimpleNamespace(
        num_layers=8,
        hidden_size=8,
        num_residual_streams=4,
        csa_compress_ratios=[0, 2, 2, 2, 1, 1, 1, 1],
        v41_kv_source_layer_ids=(1, 4),
        v41_index_source_layer_ids=(1, 4, 6),
        v41_engram_layer_ids=(0, 5),
        v41_candidate_source_layer_id=4,
        v41_candidate_block_size=2,
        sequence_parallel=False,
        tensor_model_parallel_size=1,
        context_parallel_size=1,
        kv_lora_rank=16,
        dsa_indexer_head_dim=6,
        dsa_indexer_topk=3,
    )


def _populate(
    plan: V41CarryPlan, s: int, b: int, *, gradients: bool = False, layout: ThdLayout | None = None
) -> V41Runtime:
    runtime = V41Runtime(thd_layout=layout)
    for section in plan.sections(s, b, layout):
        if section.encoding == "pre":
            value = torch.randn(section.shape, dtype=torch.float32, requires_grad=gradients)
        elif section.encoding == "int":
            value = torch.arange(prod(section.shape), dtype=torch.int64).view(section.shape)
            value = value.remainder(7) - 1
        elif section.encoding == "candidate":
            shape = (
                *section.shape[:-1],
                (section.shape[-1] + plan.candidate_block_size - 1) // plan.candidate_block_size,
            )
            value = torch.randint(0, 2, shape, dtype=torch.bool)
            value = value.repeat_interleave(plan.candidate_block_size, dim=-1)[..., : section.shape[-1]]
        else:
            value = torch.randn(section.shape, dtype=torch.bfloat16, requires_grad=gradients)
        if section.key is None:
            setattr(runtime, section.name, value)
        else:
            getattr(runtime, section.name)[section.key] = value
    return runtime


def _assert_state_equal(expected: V41Runtime, actual: V41Runtime) -> None:
    assert actual.thd_layout is expected.thd_layout
    if expected.pre is None:
        assert actual.pre is None
    else:
        torch.testing.assert_close(actual.pre, expected.pre, atol=2e-5, rtol=2e-5)
    for name in ("input_ids", "topk", "candidates"):
        value = getattr(expected, name)
        if value is None:
            assert getattr(actual, name) is None
        else:
            assert torch.equal(getattr(actual, name), value)
    for name in ("latent", "index_k"):
        wanted = getattr(expected, name)
        got = getattr(actual, name)
        assert got.keys() == wanted.keys()
        for key in wanted:
            assert torch.equal(got[key], wanted[key])


@pytest.mark.parametrize(
    "sp,tp,cp,s,b", [(False, 1, 1, 3, 1), (False, 2, 2, 5, 2), (True, 2, 1, 3, 1), (True, 2, 2, 5, 2)]
)
def test_runtime_carry_roundtrip_parallel_shapes(runtime_config, sp, tp, cp, s, b) -> None:
    runtime_config.sequence_parallel = sp
    runtime_config.tensor_model_parallel_size = tp
    runtime_config.context_parallel_size = cp
    plan = V41CarryPlan(runtime_config, 4)
    hidden = torch.randn(s, b, plan.base_cols, dtype=torch.bfloat16)
    original = _populate(plan, s, b)
    restored = V41Runtime()
    packed = v41_pack_carry(hidden, original, plan)
    result = v41_unpack_carry(packed, restored, plan)
    assert torch.equal(hidden, result)
    _assert_state_equal(original, restored)
    local_length = s * tp if sp else s
    assert restored.input_ids.shape == (b, local_length)
    assert restored.pre.shape == (s, b, 4)
    assert restored.latent[4].shape == (b, local_length * cp, 16)
    assert restored.index_k[4].shape == (b, local_length * cp, 6)
    assert restored.topk.shape == (b, local_length, 3)


def test_runtime_encoded_int32_extremes_are_bit_exact(runtime_config) -> None:
    plan = V41IdsOnlyPlan(runtime_config)
    ids = torch.tensor([[0, -1, -(2**31), 2**31 - 1, 128799]], dtype=torch.int64)
    hidden = torch.zeros(5, 1, plan.base_cols, dtype=torch.bfloat16)
    restored = V41Runtime()
    v41_unpack_carry(v41_pack_carry(hidden, V41Runtime(input_ids=ids), plan), restored, plan)
    assert torch.equal(restored.input_ids, ids)


@pytest.mark.parametrize(
    "tp,cp,rank,local_length,expected_rows", [(1, 2, 0, 3, 1), (2, 2, 1, 4, 1), (2, 3, 2, 4, 0), (1, 6, 0, 1, 0)]
)
@pytest.mark.parametrize("local_carry", [False, True])
def test_runtime_thd_carry_uses_segment_compression_and_preserves_gradients(
    runtime_config, tp, cp, rank, local_length, expected_rows, local_carry
) -> None:
    runtime_config.sequence_parallel = tp > 1
    runtime_config.tensor_model_parallel_size = tp
    runtime_config.context_parallel_size = cp
    runtime_config.v41_candidate_source_layer_id = 1
    runtime_config.v41_index_source_layer_ids = (1, 3, 4, 6)
    metadata = SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q_cpu=(0, 3, 6),
        cu_seqlens_q_padded_cpu=(0, 3, cp * local_length),
        valid_seqlens_q_cpu=(3, 3),
        cp_partition_mode="contiguous",
    )
    layout = ThdLayout.from_packed_seq_params(metadata, cp_rank=rank, cp_size=cp, seqlen_local=local_length)
    plan = V41CarryPlan(runtime_config, 1)
    s = local_length // tp
    original = _populate(plan, s, 1, gradients=True, layout=layout)
    hidden = torch.randn(s, 1, plan.base_cols, dtype=torch.bfloat16, requires_grad=True)
    restored = V41Runtime(thd_layout=layout, latent={99: torch.ones(1)})
    if local_carry:
        stage = StageCarry(runtime_config.num_residual_streams)
        packed, latent = stage.save(2, hidden, original, plan)
        assert latent is original.latent[1]
        assert packed.shape[-1] == plan.base_cols + 2 * runtime_config.num_residual_streams
        result = stage.restore(2, packed, latent, restored)
    else:
        result = v41_unpack_carry(v41_pack_carry(hidden, original, plan), restored, plan)
    assert torch.equal(result, hidden)
    _assert_state_equal(original, restored)
    # A rank with no queries or no completed groups does not need compressed rows.
    assert layout.compressed_count(2) == 2
    assert restored.latent[1].shape == (1, expected_rows, runtime_config.kv_lora_rank)
    assert restored.index_k[1].shape == (1, expected_rows, runtime_config.dsa_indexer_head_dim)
    assert restored.input_ids.shape == (1, local_length)
    assert restored.topk.shape == (1, local_length, runtime_config.dsa_indexer_topk)
    assert restored.candidates.shape == (1, local_length, expected_rows)
    assert 99 not in restored.latent
    (result.float().sum() + 3 * restored.pre.sum() + 2 * restored.latent[1].float().sum()).backward()
    assert torch.equal(hidden.grad, torch.ones_like(hidden))
    assert torch.equal(original.pre.grad, torch.full_like(original.pre, 3))
    assert torch.equal(original.latent[1].grad, torch.full_like(original.latent[1], 2))
    restored.reset()
    assert restored.thd_layout is None


@pytest.fixture
def model_config() -> SimpleNamespace:
    return SimpleNamespace(
        num_layers=3,
        hidden_size=2,
        num_residual_streams=4,
        csa_compress_ratios=[0, 0, 0],
        v41_kv_source_layer_ids=(),
        v41_index_source_layer_ids=(),
        v41_engram_layer_ids=(),
        v41_candidate_source_layer_id=-1,
        v41_candidate_block_size=2,
        sequence_parallel=False,
        tensor_model_parallel_size=1,
        context_parallel_size=1,
        pipeline_model_parallel_size=1,
        experimental_attention_variant=None,
        recompute_granularity=None,
        enable_hyper_connections=True,
        kv_lora_rank=16,
        dsa_indexer_head_dim=6,
        dsa_indexer_topk=3,
        layernorm_epsilon=1e-20,
        v41_hc_eps=1e-6,
    )


def _fake_layer_init(self, config, submodules, layer_number=1, **kwargs) -> None:
    torch.nn.Module.__init__(self)
    self.config = config
    self.layer_number = layer_number
    self.pg_collection = kwargs.get("pg_collection", SimpleNamespace(tp=None, cp=None))


def _fake_layer_forward(self, hidden_states, *args, **kwargs):
    self.v41_runtime.pre = torch.sigmoid(hidden_states.float().mean(-1, keepdim=True)).expand(
        *hidden_states.shape[:2], self.config.num_residual_streams
    )
    return hidden_states * 2, kwargs.get("context")


def test_ultraep_skips_restore_only_for_a_single_matching_replay_slot() -> None:
    from weakref import WeakMethod

    from relax.models.deepseekv41.model import _finish_ultraep

    ultra_ep = pytest.importorskip("megatron.core.transformer.moe.ultra_ep")
    balance = ultra_ep.ExpertBalance.__new__(ultra_ep.ExpertBalance)
    restores = []
    balance.manager = SimpleNamespace(weight_sync=lambda slot, async_finish: restores.append(slot))
    finish = WeakMethod(balance.finish)
    record = (balance, 3, object())
    for replay, slots in ((True, [record]), (True, [record, record]), (False, [record]), (True, [(balance, 4, None)])):
        state = ultra_ep._checkpoint_placement
        token = state.set(SimpleNamespace(replay=replay, slots=slots, replicas=None))
        try:
            x = torch.tensor(1.0, requires_grad=True)
            _finish_ultraep(finish, 3, x).backward()
            assert x.grad.item() == 1.0
        finally:
            state.reset(token)
    assert restores == [3, 3, 3]


def test_combine_replay_uses_each_microbatch_output_and_fresh_dispatch_handle(monkeypatch) -> None:
    from megatron.core.transformer.moe import fused_a2a

    from relax.models.deepseekv41.model import V41MoELayer

    layer = V41MoELayer.__new__(V41MoELayer)
    torch.nn.Module.__init__(layer)
    layer.v41_runtime = V41Runtime()
    manager = SimpleNamespace(group=object())
    calls = []

    def combine(x):
        calls.append(x.item())
        return x * 3

    def backward(ctx, grad):
        assert ctx.group is manager.group and ctx.handle is handle
        assert ctx.async_finish and ctx.allocate_on_comm_stream
        return (grad * 3,)

    layer.token_dispatcher = SimpleNamespace(token_combine=combine, shared_experts=None, _comm_manager=manager)
    monkeypatch.setattr(fused_a2a.FusedCombine, "backward", staticmethod(backward))
    stages = [StageCarry(4), StageCarry(4)]
    with torch.no_grad():
        for i, stage in enumerate(stages):
            layer.v41_runtime.stage = stage
            layer.combine(torch.tensor(float(i))).add_(10)
    for i in (1, 0):
        layer.v41_runtime.stage = stages[i]
        manager.handle = handle = object()
        manager.dispatched_indices = manager.dispatched_probs = object()
        x = torch.tensor(float(i), requires_grad=True)
        y = layer.combine(x)
        assert y.item() == 3 * i
        y.backward()
        assert x.grad.item() == 3
        assert not stages[i].combined
        assert manager.handle is manager.dispatched_indices is manager.dispatched_probs is None
    assert layer.combine(torch.tensor(2.0)).item() == 6
    assert calls == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("qkv_format", ["bshd", "thd"])
def test_model_layer_recompute_restores_state_after_another_microbatch(model_config, monkeypatch, qkv_format) -> None:
    import torch.utils.checkpoint

    monkeypatch.setattr(HyperConnectionTransformerLayer, "__init__", _fake_layer_init)
    monkeypatch.setattr(HyperConnectionTransformerLayer, "forward", _fake_layer_forward)
    model_config.recompute_granularity = "full"
    model_config.v41_qkv_format = qkv_format
    metadata = (
        SimpleNamespace(
            qkv_format="thd",
            cu_seqlens_q_cpu=(0, 1, 3),
            cu_seqlens_q_padded_cpu=(0, 1, 3),
            valid_seqlens_q_cpu=(1, 2),
        )
        if qkv_format == "thd"
        else None
    )
    runtime = V41Runtime()
    layer = V41TransformerLayer(model_config, None, runtime, layer_number=1)
    hidden = torch.randn(3, 1, 8, dtype=torch.bfloat16, requires_grad=True)
    output = torch.utils.checkpoint.checkpoint(
        lambda value: layer.forward(value, packed_seq_params=metadata)[0], hidden, use_reentrant=True
    )
    restored = V41Runtime(thd_layout=runtime.thd_layout)
    result = v41_unpack_carry(output, restored, V41CarryPlan(model_config, 0))
    loss = result.float().sum() + restored.pre.sum()
    runtime.reset()
    if qkv_format == "thd":
        other_metadata = SimpleNamespace(
            qkv_format="thd",
            cu_seqlens_q_cpu=(0, 2, 3),
            cu_seqlens_q_padded_cpu=(0, 2, 3),
            valid_seqlens_q_cpu=(2, 1),
        )
        layer.forward(hidden.detach(), packed_seq_params=other_metadata)
        assert runtime.thd_layout.seq_lens == (2, 1)
    runtime.pre = torch.zeros(99)
    loss.backward()
    if qkv_format == "thd":
        assert runtime.thd_layout.seq_lens == (1, 2)
    actual = hidden.grad.clone()
    reference = hidden.detach().clone().requires_grad_()
    raw, _ = layer.forward(reference, packed_seq_params=metadata)
    state = V41Runtime(thd_layout=runtime.thd_layout)
    unpacked = v41_unpack_carry(raw, state, V41CarryPlan(model_config, 0))
    (unpacked.float().sum() + state.pre.sum()).backward()
    assert torch.equal(actual, reference.grad)


def _params(**overrides: object) -> SimpleNamespace:
    values = dict(
        qkv_format="thd",
        cu_seqlens_q_cpu=[0, 3, 4, 9],
        valid_seqlens_q_cpu=[3, 1, 5],
        cu_seqlens_q_padded_cpu=(0, 3, 4, 16),
        cp_partition_mode="contiguous",
        num_valid_tokens=9,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_cp_layout_keeps_real_sample_boundaries_separate_from_physical_tail() -> None:
    layouts = [ThdLayout.from_packed_seq_params(_params(), cp_rank=rank, cp_size=4) for rank in range(4)]
    assert [(layout.global_start, layout.local_length) for layout in layouts] == [(0, 4), (4, 4), (8, 4), (12, 4)]
    assert [layout.candidate_width(1) for layout in layouts] == [3, 4, 5, 0]
    assert [layout.candidate_width(2) for layout in layouts] == [1, 2, 2, 0]
    assert [
        (span.seq_index, span.local_start, span.local_end, span.position_start) for span in layouts[2].spans()
    ] == [(2, 0, 1, 4)]
    assert layouts[3].spans() == ()
    for layout in layouts:
        assert layout.seq_starts == (0, 3, 4)
        assert layout.seq_lens == (3, 1, 5)
        assert layout.compressed_offsets(2) == (0, 1, 1, 3)
        assert layout.compressed_count(1) == 9
        assert layout.compressed_count(2) == 3
        assert layout.total_tokens == 16


def test_padding_only_segments_do_not_own_positions_keys_or_candidates() -> None:
    torch = pytest.importorskip("torch")
    params = _params(
        cu_seqlens_q_cpu=[0, 8],
        valid_seqlens_q_cpu=[0],
        cu_seqlens_q_padded_cpu=(0, 8),
        num_valid_tokens=0,
    )
    layout = ThdLayout.from_packed_seq_params(params, cp_rank=1, cp_size=2)
    assert layout.seq_lens == layout.spans() == ()
    assert layout.compressed_offsets(2) == (0,)
    assert layout.compressed_count(2) == layout.candidate_width(2) == 0
    torch.testing.assert_close(layout.positions("cpu"), torch.zeros(4, dtype=torch.int64))
    assert not layout.valid_mask("cpu").any()


def _compressor_reference(
    x: torch.Tensor, wkv: torch.Tensor, wgate: torch.Tensor | None, norm: torch.Tensor, ratio: int, eps: float
) -> torch.Tensor:
    if ratio == 1:
        values = F.linear(x, wkv)
    else:
        groups = x.shape[0] // ratio
        # One FP32 view per input/weight: sum group gradients in
        # FP32 before a single CastBackward converts them to the BF16 leaf.
        tokens32 = x[: groups * ratio].float()
        wkv32, wgate32 = wkv.float(), wgate.float()
        parts = []
        for group in range(groups):
            tokens = tokens32[group * ratio : (group + 1) * ratio]
            projected = F.linear(tokens, wkv32)
            scores = F.linear(tokens, wgate32)
            parts.append((projected * scores.softmax(dim=0)).sum(dim=0))
        values = torch.stack(parts).to(wkv.dtype)
    values32 = values.float()
    normalized = values32 * torch.rsqrt(values32.square().mean(-1, keepdim=True) + eps)
    return (normalized * norm).to(values.dtype)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compressor_matches_per_group_reference_and_gradients(ratio: int, dtype: torch.dtype) -> None:
    torch.manual_seed(11)
    config = SimpleNamespace(hidden_size=4, params_dtype=dtype, layernorm_epsilon=1e-6)
    module = compressor.DeepSeekV41Compressor(config, 3, ratio)
    x = torch.randn(5, 2, 4, dtype=dtype, requires_grad=True)
    parameters = [module.linear_wkv.weight]
    if ratio == 2:
        parameters.append(module.linear_wgate.weight)
    parameters.append(module.norm.weight)
    actual = module(x)
    actual_gradients = torch.autograd.grad(actual.float().sum(), [x, *parameters])
    reference_inputs = [tensor.detach().clone().requires_grad_() for tensor in [x, *parameters]]
    reference_x, wkv = reference_inputs[:2]
    wgate = reference_inputs[2] if ratio == 2 else None
    expected = _compressor_reference(reference_x, wkv, wgate, reference_inputs[-1], ratio, config.layernorm_epsilon)
    expected_gradients = torch.autograd.grad(expected.float().sum(), reference_inputs)
    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(
            actual_gradient,
            expected_gradient,
            atol=0.016 if dtype == torch.bfloat16 else 1e-6,
            rtol=0.016 if dtype == torch.bfloat16 else 1e-5,
        )
    assert module.norm.weight.dtype == torch.float32
    if ratio == 2:
        assert torch.count_nonzero(actual_gradients[0][-1]) == 0
    else:
        assert not hasattr(module, "linear_wgate")
