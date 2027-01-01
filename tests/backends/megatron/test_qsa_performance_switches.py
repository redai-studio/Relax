# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CUDA tests for QSA selector dispatch and BF16 reduction state."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def selector_inputs(monkeypatch: pytest.MonkeyPatch) -> tuple:
    from relax.models.qwen3_8.ops.qsa_mixed_ops import selector

    monkeypatch.setattr(selector.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(selector.dist, "get_rank", lambda group: 0)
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
        index_qk_proj=lambda hidden: (hidden.new_ones(hidden.shape[0], 640), None),
        q_layernorm=SimpleNamespace(weight=torch.zeros(128, device="cuda")),
        k_layernorm=SimpleNamespace(weight=torch.zeros(128, device="cuda")),
    )
    hidden = torch.zeros(8, 1, 4, dtype=torch.bfloat16, device="cuda")
    freqs = torch.zeros(8, 1, 1, 128, device="cuda")
    return selector, model, hidden, freqs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="QSA selector dispatch requires CUDA")
@pytest.mark.parametrize("enabled", [None, "0", "1"])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("initial_flag", [False, True])
def test_selector_compile_branch_restores_global_reduction(
    monkeypatch: pytest.MonkeyPatch, selector_inputs: tuple, enabled: str | None, fail: bool, initial_flag: bool
) -> None:
    selector, model, hidden, freqs = selector_inputs
    monkeypatch.setenv("RELAX_QWEN38_QSA_SELECTOR_BACKEND", "torch")
    if enabled is None:
        monkeypatch.delenv("RELAX_QWEN38_QSA_SELECTOR_COMPILE", raising=False)
    else:
        monkeypatch.setenv("RELAX_QWEN38_QSA_SELECTOR_COMPILE", enabled)
    seen = []
    compiled_score_topk = selector.compiled_score_topk
    index_scores = selector.index_scores

    def compiled(query: torch.Tensor, keys: torch.Tensor, positions: torch.Tensor, topk: int) -> torch.Tensor:
        seen.append("compiled")
        assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        if fail:
            raise RuntimeError("injected compile failure")
        return compiled_score_topk(query, keys, positions, topk)

    def fail_mm(*_args: object, **_kwargs: object) -> None:
        assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        raise RuntimeError("injected eager failure")

    def eager(query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        seen.append("eager")
        if fail:
            # index_scores changes the flag just before calling mm.
            monkeypatch.setattr(torch, "mm", fail_mm)
        return index_scores(query, keys)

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
