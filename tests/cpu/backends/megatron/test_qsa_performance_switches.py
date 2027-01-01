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


@pytest.mark.parametrize("attribute,value", [("head_dim", 64), ("compress_ratio", 2), ("n_heads", 8)])
def test_selector_rejects_geometry_before_compiled_kernel(
    monkeypatch: pytest.MonkeyPatch, attribute: str, value: int
) -> None:
    from relax.models.qwen3_8.ops.qsa_mixed_ops import selector

    model = SimpleNamespace(
        config=SimpleNamespace(context_parallel_size=1, qsa_indexer_loss_coeff=0, layernorm_zero_centered_gamma=True),
        parameters=lambda: (),
        n_heads=4,
        kv_heads=1,
        head_dim=128,
        compress_ratio=4,
        token_budget=4,
    )
    hidden = torch.zeros(8, 1, 4, dtype=torch.bfloat16)
    freqs = torch.zeros(8, 1, 1, 128)
    monkeypatch.setenv("RELAX_QWEN38_QSA_SELECTOR_COMPILE", "1")
    setattr(model, attribute, value)

    def forbidden(*_args):
        pytest.fail("Unsupported geometry reached compiled scoring")

    monkeypatch.setattr(selector, "compiled_score_topk", forbidden)
    with pytest.raises(NotImplementedError, match="4Q/1KV/D128"):
        selector.forward(model, hidden, freqs, output_format="ids")
