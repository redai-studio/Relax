# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check Kimi's packed embedding call against the pinned Bridge helper."""

from importlib import metadata
from types import SimpleNamespace

import pytest
import torch
from packaging.version import Version


try:
    _sglang_version = metadata.version("sglang")
except metadata.PackageNotFoundError:
    pytest.skip("SGLang is not installed", allow_module_level=True)
pytestmark = pytest.mark.skipif(Version(_sglang_version) < Version("0.5.21"), reason="CUDA 13 SGLang 0.5.21 image")


@pytest.mark.parametrize("tp,cp,rank", [(2, 2, 1)])
@pytest.mark.parametrize("mask_dtype", [torch.bool])
def test_kimi_packed_call_preserves_sequence_first_cp_layout(
    tp: int, cp: int, rank: int, mask_dtype, monkeypatch
) -> None:
    from megatron.bridge.models.kimi_vl import modeling_kimi_k25_vl
    from megatron.core import parallel_state
    from megatron.core.packed_seq_params import PackedSeqParams

    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(parallel_state, "get_context_parallel_world_size", lambda: cp)
    monkeypatch.setattr(parallel_state, "get_context_parallel_rank", lambda: rank)

    preprocess = modeling_kimi_k25_vl.preprocess_packed_seqs
    packed_params = []

    def capture_packing(*args, **kwargs):
        result = preprocess(*args, **kwargs)
        packed_params.append(result[1])
        return result

    monkeypatch.setattr(modeling_kimi_k25_vl, "preprocess_packed_seqs", capture_packing)

    # Run Bridge's actual forward and packing helper with a decoder that echoes
    # its input. This isolates the GPU decoder and preserves the SBH contract.
    model = modeling_kimi_k25_vl.KimiK25VLModel.__new__(modeling_kimi_k25_vl.KimiK25VLModel)
    torch.nn.Module.__init__(model)
    model.pre_process = True
    model.config = SimpleNamespace(sequence_parallel=False)
    model.language_model = SimpleNamespace(forward=lambda **kwargs: kwargs["decoder_input"])

    inputs = torch.arange(1, 37, dtype=torch.float32).reshape(2, 6, 3)
    mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 0, 0, 0, 0]], dtype=mask_dtype)
    output = model(
        inputs_embeds=inputs,
        attention_mask=mask,
        packed_seq_params=PackedSeqParams(qkv_format="thd"),
    )
    align = tp * cp * 2 if cp > 1 else tp
    expected = []
    padded_lengths = []
    for row, length in zip(inputs, [5, 2], strict=True):
        padded = ((length + align - 1) // align) * align
        padded_lengths.append(padded)
        full = torch.cat((row[:length], torch.zeros(padded - length, 3)))
        if cp > 1:
            chunks = full.chunk(2 * cp)
            full = torch.cat((chunks[rank], chunks[2 * cp - rank - 1]))
        expected.append(full)
    expected = torch.cat(expected).unsqueeze(1)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert output.is_contiguous()
    assert output.shape[0] % tp == 0
    [params] = packed_params
    assert params.qkv_format == "thd"
    assert params.cu_seqlens_q.tolist() == [0, padded_lengths[0], sum(padded_lengths)]
    assert params.cu_seqlens_kv.tolist() == params.cu_seqlens_q.tolist()


@pytest.mark.parametrize("cp,has_labels,has_mask", [(2, True, True), (2, True, False), (1, False, False)])
def test_kimi_forward_returns_mask_only_when_present(cp: int, has_labels: bool, has_mask: bool, monkeypatch) -> None:
    modeling_kimi_k25_vl = pytest.importorskip("megatron.bridge.models.kimi_vl.modeling_kimi_k25_vl")
    from megatron.core import parallel_state

    monkeypatch.setattr(parallel_state, "get_context_parallel_world_size", lambda: cp)
    monkeypatch.setattr(parallel_state, "get_context_parallel_rank", lambda: 0)

    seq_len = 4
    output = torch.randn(2, seq_len // cp, 4, requires_grad=True)
    labels = torch.arange(2 * seq_len, dtype=torch.long).reshape(2, seq_len) if has_labels else None
    mask = torch.arange(1, 2 * seq_len + 1, dtype=torch.float32).reshape(2, seq_len) if has_mask else None
    captured = {}

    def language_forward(**kwargs):
        captured.update(kwargs)
        return output

    model = modeling_kimi_k25_vl.KimiK25VLModel.__new__(modeling_kimi_k25_vl.KimiK25VLModel)
    torch.nn.Module.__init__(model)
    model.pre_process = False
    model.config = SimpleNamespace(sequence_parallel=False)
    model.language_model = SimpleNamespace(forward=language_forward)

    result = model(
        inputs_embeds=torch.zeros(seq_len, 2, 4),
        position_ids=None,
        attention_mask=None,
        labels=labels,
        loss_mask=mask,
        runtime_gather_output=False,
        packed_seq_params=None,
    )
    expected_labels = labels[:, [0, 3]] if (cp > 1 and labels is not None) else labels
    expected_mask = mask[:, [0, 3]] if (cp > 1 and mask is not None) else mask
    if cp > 1 and has_mask:
        assert isinstance(result, tuple) and len(result) == 2
        assert result[0] is output
        assert result[1] is captured["loss_mask"]
        torch.testing.assert_close(result[1], expected_mask, rtol=0, atol=0)
        logits_or_loss = result[0]
    else:
        assert result is output
        logits_or_loss = result
    if expected_labels is None:
        assert captured["labels"] is None
    else:
        torch.testing.assert_close(captured["labels"], expected_labels, rtol=0, atol=0)
    if expected_mask is None:
        assert captured["loss_mask"] is None
    else:
        torch.testing.assert_close(captured["loss_mask"], expected_mask, rtol=0, atol=0)
    logits_or_loss.sum().backward()
    torch.testing.assert_close(output.grad, torch.ones_like(output))
