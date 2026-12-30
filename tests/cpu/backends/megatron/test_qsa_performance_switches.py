# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU control-flow tests; kernel arithmetic requires the separate GPU
gates."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    "bf16_products,override,block_k", [(True, False, 64), (True, False, 16), (True, True, 64), (False, True, 64)]
)
def test_backward_launch_override_preserves_forward(monkeypatch, bf16_products, override, block_k):
    from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped

    calls = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def invoke(*args, **kwargs):
                calls.append((self.name, grid, kwargs))
                for output in args[4:6] if self.name == "forward" else args[7:10]:
                    output.zero_()

            return invoke

    monkeypatch.setattr(grouped, "_forward", Kernel("forward"))
    monkeypatch.setattr(grouped, "_backward", Kernel("backward"))
    for key, value in (("BLOCK_K", "32"), ("WARPS", "4"), ("STAGES", "3")):
        key = "RELAX_QWEN38_QSA_GROUPED_BACKWARD_" + key
        if override:
            monkeypatch.setenv(key, value)
        else:
            monkeypatch.delenv(key, raising=False)
    q = torch.zeros(7, 12, 256, dtype=torch.bfloat16)
    kv = torch.zeros(7, 1, 256, dtype=torch.bfloat16)
    indices = torch.full((7, 2052), -1, dtype=torch.int32)
    ctx = SimpleNamespace(needs_input_grad=(True, True, True, False, False, False, False, False))
    ctx.save_for_backward = lambda *values: setattr(ctx, "saved_tensors", values)
    out = grouped._Grouped.forward(ctx, q, kv, kv, indices, 0.0625, bf16_products, block_k, None)
    grads = grouped._Grouped.backward(ctx, torch.ones_like(out))
    forward, backward = calls
    assert forward[0] == "forward" and backward[0] == "backward"
    assert (forward[2]["BK"], forward[2]["num_warps"], forward[2]["num_stages"]) == (
        block_k,
        4,
        1 if bf16_products else 3,
    )
    assert (backward[2]["BK"], backward[2]["num_warps"], backward[2]["num_stages"]) == (
        32 if override and bf16_products else block_k,
        4,
        3 if override or not bf16_products else 1,
    )
    assert [value.shape for value in grads[:3]] == [q.shape, kv.shape, kv.shape]


class _PretendCudaTensor(torch.Tensor):
    """Allow CPU-only exercise of forward's control flow, never kernel
    numerics."""

    @property
    def is_cuda(self):
        return True


@pytest.fixture
def selector_inputs(monkeypatch):
    from megatron.core.models.common.embeddings import rope_utils

    from relax.models.qwen3_8.ops.qsa_mixed_ops import selector

    monkeypatch.setattr(selector.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(selector.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(rope_utils, "_apply_rotary_pos_emb_bshd", lambda tensor, *_args, **_kwargs: tensor)
    config = SimpleNamespace(
        context_parallel_size=1,
        qsa_indexer_loss_coeff=0,
        layernorm_zero_centered_gamma=True,
        sequence_parallel=False,
        rotary_interleaved=False,
        mrope_section=None,
        layernorm_epsilon=1e-6,
    )
    model = SimpleNamespace(
        config=config,
        parameters=lambda: (),
        n_heads=4,
        kv_heads=1,
        head_dim=128,
        compress_ratio=4,
        token_budget=4,
        block_topk=1,
        pg_collection=SimpleNamespace(tp=object(), cp=object()),
        index_qk_proj=lambda hidden: (torch.ones(hidden.shape[0], 640, dtype=torch.bfloat16), None),
        q_layernorm=SimpleNamespace(weight=torch.zeros(128)),
        k_layernorm=SimpleNamespace(weight=torch.zeros(128)),
    )
    hidden = torch.zeros(8, 1, 4, dtype=torch.bfloat16).as_subclass(_PretendCudaTensor)
    freqs = torch.zeros(8, 1, 1, 128)
    return selector, model, hidden, freqs


@pytest.mark.parametrize("enabled", [None, "0", "1"])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("initial_flag", [False, True])
def test_selector_compile_branch_restores_global_reduction(monkeypatch, selector_inputs, enabled, fail, initial_flag):
    selector, model, hidden, freqs = selector_inputs
    if enabled is None:
        monkeypatch.delenv("RELAX_QWEN38_QSA_SELECTOR_COMPILE", raising=False)
    else:
        monkeypatch.setenv("RELAX_QWEN38_QSA_SELECTOR_COMPILE", enabled)
    seen = []

    def compiled(query, keys, positions, topk):
        seen.append("compiled")
        assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        if fail:
            raise RuntimeError("injected compile failure")
        return torch.full((query.shape[0], topk), -1, dtype=torch.int32)

    def eager(query, keys):
        seen.append("eager")
        if fail:
            raise RuntimeError("injected eager failure")
        return torch.zeros(query.shape[0], keys.shape[0], 4)

    monkeypatch.setattr(selector, "compiled_score_topk", compiled)
    monkeypatch.setattr(selector, "index_scores", eager)
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = initial_flag
        if fail:
            with pytest.raises(RuntimeError, match="injected"):
                selector.forward(model, hidden, freqs, output_format="ids")
        else:
            selector.forward(model, hidden, freqs, output_format="ids")
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == initial_flag
        assert seen == ["compiled" if enabled == "1" else "eager"]
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


@pytest.mark.parametrize("attribute,value", [("head_dim", 64), ("compress_ratio", 2), ("n_heads", 8)])
def test_selector_rejects_geometry_before_compiled_kernel(monkeypatch, selector_inputs, attribute, value):
    selector, model, hidden, freqs = selector_inputs
    monkeypatch.setenv("RELAX_QWEN38_QSA_SELECTOR_COMPILE", "1")
    setattr(model, attribute, value)

    def forbidden(*_args):
        pytest.fail("Unsupported geometry reached compiled scoring")

    monkeypatch.setattr(selector, "compiled_score_topk", forbidden)
    with pytest.raises(NotImplementedError, match="4Q/1KV/D128"):
        selector.forward(model, hidden, freqs, output_format="ids")


@pytest.mark.parametrize(
    ("major", "bf16_products", "forward_launch", "dkv_launch"),
    [
        (9, True, (32, 4, 2), (64, 4)),
        (8, True, (64, 4, 1), (0, 0)),
        (9, False, (64, 4, 3), (64, 4)),
    ],
)
def test_grouped_forward_bf16_out_strided_kv_and_launch_defaults(
    monkeypatch, major, bf16_products, forward_launch, dkv_launch
):
    from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped, grouped_csr_bwd

    calls = []

    class _Kernel:
        def __getitem__(self, grid):
            def invoke(*args, **kwargs):
                calls.append((grid, args, kwargs))
                args[4].zero_()
                args[5].zero_()

            return invoke

    monkeypatch.setattr(grouped, "_forward", _Kernel())
    # Exercise the real capability lookup while keeping the kernel inputs on CPU.
    cuda = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (major, 0))
    assert grouped_csr_bwd._default_dkv_launch_config(cuda) == dkv_launch
    is_hopper = grouped_csr_bwd._is_hopper_sm90
    monkeypatch.setattr(grouped_csr_bwd, "_is_hopper_sm90", lambda device: is_hopper(cuda))

    q = torch.zeros(4, 16, 256, dtype=torch.bfloat16)
    kv = torch.zeros(8, 4, 256, dtype=torch.bfloat16)
    k, v = kv.split(2, dim=-2)
    assert not k.is_contiguous()
    indices = torch.full((4, 16), -1, dtype=torch.int32)

    ctx = SimpleNamespace(save_for_backward=lambda *values: None)
    grouped._Grouped.forward(ctx, q, k, v, indices, 0.0625, bf16_products, 64, None)
    _, args, kwargs = calls[-1]
    assert kwargs["BF16_OUT"] is bf16_products
    assert args[4].dtype == (torch.bfloat16 if bf16_products else torch.float32)
    assert kwargs["K_STRIDE_T"] == k.stride(0) and kwargs["V_STRIDE_T"] == v.stride(0)
    assert args[1].data_ptr() == k.data_ptr() and args[2].data_ptr() == v.data_ptr()
    assert (kwargs["BK"], kwargs["num_warps"], kwargs["num_stages"]) == forward_launch


def test_grouped_prepare_kv_materializes_broadcast_token_stride():
    from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped import _prepare_kv

    buf = torch.arange(8 * 2 * 256).reshape(8, 2, 256).to(torch.bfloat16)
    expanded = buf[:1].expand_as(buf)
    for view in (expanded, expanded[:1]):
        assert view.stride(0) == 0
        prepared, stride = _prepare_kv(view)
        assert prepared.is_contiguous() and prepared.data_ptr() != view.data_ptr()
        assert stride == prepared.stride(0) == 2 * 256
        torch.testing.assert_close(prepared, view)


def test_grouped_bq_rejects_unsupported_dq_block_size(monkeypatch):
    from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped_bq import attention_bq_from_selection

    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K", "128")
    q = torch.zeros(2, 16, 256, dtype=torch.bfloat16)
    kv = torch.zeros(8, 2, 256, dtype=torch.bfloat16)
    positions = torch.arange(2, dtype=torch.int32)
    selection = SimpleNamespace(
        compress_ratio=4, selected_ids=torch.full((2, 16), -1, dtype=torch.int32), positions=positions
    )
    with pytest.raises(ValueError, match=r"BQ=2 dQ.*backward_block_k.*16, 32, 64.*128"):
        attention_bq_from_selection(q, kv, kv, selection, positions, 0.0625)


@pytest.mark.parametrize(
    ("csr", "g", "s_blk", "block_k", "reason"),
    [
        ("1", 8, 16, 64, None),
        ("0", 8, 16, 64, "CSR_BACKWARD"),
        ("1", 12, 16, 64, "G=12"),
        ("1", 8, 12, 64, "s_blk=12"),
        ("1", 8, 16, 128, "BACKWARD_BLOCK_K=128"),
    ],
)
def test_cp_core_forward_bq_dispatch_and_non_pow2_fallback(monkeypatch, csr, g, s_blk, block_k, reason):
    from relax.models.qwen3_8.ops.qsa_cute import cp
    from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped, grouped_bq, routes

    monkeypatch.setenv("RELAX_QWEN38_QSA_MIXED_LONG_BACKEND", "grouped_cp")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", csr)
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CP_BF16", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K", str(block_k))
    messages = []
    cp._log_bq_fallback.cache_clear()
    monkeypatch.setattr(cp.logger, "info", lambda fmt, *args: messages.append(fmt % args))
    monkeypatch.setattr(cp.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(cp, "gather_sequence", lambda tensor, group, reorder: tensor)

    seen_bq: list[dict] = []
    seen_grouped: list[tuple] = []

    def _fake_bq(q, k, v, selection, q_pos, scale, **kwargs):
        seen_bq.append(kwargs)
        return torch.zeros_like(q)

    def _fake_routes(selection, batch, t_q, query_positions=None):
        return torch.full((batch, t_q, 4), -1, dtype=torch.int32)

    def _fake_grouped_bf16(q, k, v, indices, scale, **kwargs):
        seen_grouped.append((q.shape, kwargs))
        return torch.zeros_like(q)

    monkeypatch.setattr(grouped_bq, "attention_bq_from_selection", _fake_bq)
    monkeypatch.setattr(routes, "token_routes", _fake_routes)
    monkeypatch.setattr(grouped, "attention_bf16", _fake_grouped_bf16)

    t_q, hq, hk, d = 8, 2 * g, 2, 256
    q = torch.zeros(t_q, hq, d, dtype=torch.bfloat16).as_subclass(_PretendCudaTensor)
    k = torch.zeros(t_q, hk, d, dtype=torch.bfloat16).as_subclass(_PretendCudaTensor)
    v = torch.zeros(t_q, hk, d, dtype=torch.bfloat16).as_subclass(_PretendCudaTensor)
    selection = SimpleNamespace(
        compress_ratio=4,
        selected_ids=torch.full((t_q, s_blk), -1, dtype=torch.int32),
        positions=torch.arange(t_q, dtype=torch.int32).unsqueeze(0),
        _relax_qsa_mixed_bounds=(0, 16),
        _relax_qsa_query_positions=torch.arange(t_q, dtype=torch.int32),
        _relax_qsa_key_reorder=None,
    )
    packed = SimpleNamespace(qkv_format="thd")
    module = SimpleNamespace(pg_collection=SimpleNamespace(cp=object()), softmax_scale=d**-0.5)

    for _ in range(2):
        out = cp.core_forward(module, q, k, v, selection, packed)
        assert out.shape == (t_q, hq * d)
    if reason is None:
        assert len(seen_bq) == 2
        assert seen_bq[0]["bq"] == 2
        assert seen_bq[0]["bounds_aligned_4"] is True
        assert seen_bq[0]["replay_owner"] is module
        assert not seen_grouped and not messages
    else:
        assert not seen_bq
        assert len(seen_grouped) == 2
        assert len(messages) == 1 and "BQ=1" in messages[0] and reason in messages[0]
