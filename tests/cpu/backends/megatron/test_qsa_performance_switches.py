# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU control-flow tests; kernel arithmetic requires the separate GPU
gates."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("bf16_products,override", [(True, False), (True, True), (False, True)])
def test_backward_launch_override_preserves_forward(monkeypatch, bf16_products, override):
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
    out = grouped._Grouped.forward(ctx, q, kv, kv, indices, 0.0625, bf16_products, 64, None)
    grads = grouped._Grouped.backward(ctx, torch.ones_like(out))
    forward, backward = calls
    assert forward[0] == "forward" and backward[0] == "backward"
    assert (forward[2]["BK"], forward[2]["num_warps"], forward[2]["num_stages"]) == (64, 4, 1 if bf16_products else 3)
    assert (backward[2]["BK"], backward[2]["num_warps"], backward[2]["num_stages"]) == (
        32 if override and bf16_products else 64,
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


def test_grouped_forward_bf16_out_strided_kv_and_launch_defaults(monkeypatch):
    """Verify unset new env vars keep FP32 out and contiguous KV, while opt-in
    flags allocate BF16 out and keep strided split KV views."""
    from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped

    calls = []

    class _Kernel:
        def __getitem__(self, grid):
            def invoke(*args, **kwargs):
                calls.append((grid, args, kwargs))
                args[4].zero_()
                args[5].zero_()

            return invoke

    monkeypatch.setattr(grouped, "_forward", _Kernel())
    for key in (
        "RELAX_QWEN38_QSA_GROUPED_FORWARD_BLOCK_K",
        "RELAX_QWEN38_QSA_GROUPED_FORWARD_WARPS",
        "RELAX_QWEN38_QSA_GROUPED_FORWARD_STAGES",
        "RELAX_QWEN38_QSA_GROUPED_BF16_OUT",
        "RELAX_QWEN38_QSA_GROUPED_STRIDED_KV",
    ):
        monkeypatch.delenv(key, raising=False)

    q = torch.zeros(4, 16, 256, dtype=torch.bfloat16)
    kv = torch.zeros(8, 4, 256, dtype=torch.bfloat16)
    k, v = kv.split(2, dim=-2)
    assert not k.is_contiguous()
    indices = torch.full((4, 16), -1, dtype=torch.int32)

    ctx_default = SimpleNamespace(needs_input_grad=(True, True, True, False, False, False, False, False))
    ctx_default.save_for_backward = lambda *values: setattr(ctx_default, "saved_tensors", values)
    grouped._Grouped.forward(ctx_default, q, k, v, indices, 0.0625, True, 64, None)
    _, args_default, kw_default = calls[-1]
    assert kw_default["BF16_OUT"] is False
    assert args_default[4].dtype == torch.float32
    assert kw_default["K_STRIDE_T"] == 2 * 256
    assert args_default[1].data_ptr() != k.data_ptr()
    assert (kw_default["BK"], kw_default["num_warps"], kw_default["num_stages"]) == (64, 4, 1)

    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_BF16_OUT", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_STRIDED_KV", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_FORWARD_BLOCK_K", "32")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_FORWARD_WARPS", "8")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_FORWARD_STAGES", "2")
    ctx_opt = SimpleNamespace(needs_input_grad=(True, True, True, False, False, False, False, False))
    ctx_opt.save_for_backward = lambda *values: setattr(ctx_opt, "saved_tensors", values)
    grouped._Grouped.forward(ctx_opt, q, k, v, indices, 0.0625, True, 64, None)
    _, args_opt, kw_opt = calls[-1]
    assert kw_opt["BF16_OUT"] is True
    assert args_opt[4].dtype == torch.bfloat16
    assert kw_opt["K_STRIDE_T"] == int(k.stride(0))
    assert args_opt[1].data_ptr() == k.data_ptr()
    assert (kw_opt["BK"], kw_opt["num_warps"], kw_opt["num_stages"]) == (32, 8, 2)


@pytest.mark.parametrize(
    ("fwd_bq", "s_blk", "expect_bq"),
    [
        (None, 16, False),
        ("2", 16, True),
        ("2", 12, False),
        ("4", 24, False),
    ],
    ids=["default_off", "bq2_pow2", "bq2_non_pow2_fallback", "bq4_non_pow2_fallback"],
)
def test_cp_core_forward_bq_dispatch_and_non_pow2_fallback(monkeypatch, fwd_bq, s_blk, expect_bq):
    """Verify cp.core_forward respects default BQ=1, routes power-of-2
    block_topk to attention_bq_from_selection with replay_owner=self, and falls
    back cleanly on non-power-of-2 block_topk (e.g. token_budget=1536)."""
    from relax.models.qwen3_8.ops.qsa_cute import cp
    from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped, grouped_bq, routes

    monkeypatch.setenv("RELAX_QWEN38_QSA_MIXED_LONG_BACKEND", "grouped_cp")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CP_BF16", "1")
    if fwd_bq is None:
        monkeypatch.delenv("RELAX_QWEN38_QSA_GROUPED_FORWARD_BQ", raising=False)
    else:
        monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_FORWARD_BQ", fwd_bq)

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

    t_q, hq, hk, d = 8, 16, 2, 256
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

    out = cp.core_forward(module, q, k, v, selection, packed)
    assert out.shape == (t_q, hq * d)
    if expect_bq:
        assert len(seen_bq) == 1
        assert seen_bq[0]["bq"] == int(fwd_bq)
        assert seen_bq[0]["bounds_aligned_4"] is True
        assert seen_bq[0]["replay_owner"] is module
        assert not seen_grouped
    else:
        assert not seen_bq
        assert len(seen_grouped) == 1
