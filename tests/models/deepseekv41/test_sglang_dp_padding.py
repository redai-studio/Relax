# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the real SGLang V4.1 source entry without allocating model
weights."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("num_tokens", [0, 8])
def test_sglang_v41_idle_engram_preserves_padding_and_history(num_tokens):
    device = "cuda"
    from sglang.srt.layers.engram import EngramHasher
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    history = torch.arange(20, dtype=torch.int32, device=device).reshape(5, 4)
    hasher = EngramHasher.__new__(EngramHasher)
    torch.nn.Module.__init__(hasher)
    hasher.max_ngram_size = history.shape[1] + 1
    hasher.primes = torch.empty(2, 4, 8, device=device)
    hasher.offsets = torch.empty(2, 32, device=device)
    hasher.history = history
    batch = SimpleNamespace(forward_mode=ForwardMode.IDLE)
    result = hasher(torch.zeros(num_tokens, dtype=torch.int64, device=device), batch)
    assert result.shape == (num_tokens, 2, 32)
    assert result.dtype == torch.int64
    assert result.device == history.device
    torch.testing.assert_close(result, torch.zeros_like(result))
    torch.testing.assert_close(history, torch.arange(20, dtype=torch.int32, device=device).reshape(5, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("lengths,padded,graph_capable", [([2, 3], 8, False), ([2, 3], 8, True), ([8], 8, False)])
def test_sglang_v41_dp_prefill_sources_ignore_padding(monkeypatch, lengths, padded, graph_capable):
    device = "cuda"
    from sglang.srt.layers.attention import deepseek_v4_backend as backend
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    monkeypatch.setattr(backend, "get_parallel", lambda: SimpleNamespace(attn_dp_size=4))
    monkeypatch.setattr(backend, "dsa_use_prefill_cp", lambda batch: False)
    slots = [11, 17][: len(lengths)]
    req = torch.tensor(slots, device=device)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        req_pool_indices=req,
        seq_lens_cpu=torch.tensor(lengths, device="cpu"),
        positions=torch.arange(padded, device=device),
        extend_seq_lens=torch.tensor(lengths, device=device),
        extend_seq_lens_cpu=lengths,
        extend_num_tokens=padded,
        encoder_swa_replay=False,
    )
    calls = []

    def compress(layer, x, req, pos, forward_batch):
        calls.append(("compress", x.shape[0], pos.shape[0], req))

    def index(layer, x, q_lora, req, pos, forward_batch):
        calls.append(("index", x.shape[0], q_lora.shape[0], req))

    # Exercise SGLang's actual graph-context check in eager mode on both hardware paths.
    monkeypatch.setattr(backend.DeepseekV4AttnBackend, "low_ratio_prefill_graph", graph_capable)
    instance = object.__new__(backend.DeepseekV4AttnBackend)
    instance.tail_source_kv_layer_id = None
    instance.low_ratios = (1, 2)
    instance.req_to_token = torch.arange((max(slots) + 1) * padded, device=device).view(-1, padded)
    instance.forward_metadata = SimpleNamespace()
    # Eager prefill publishes live token rows once, before any layer consumes them.
    instance._snapshot_low_ratio_k_slots(batch, instance.forward_metadata, publish_rows=True)
    instance._low_ratio_compress = compress
    instance._low_ratio_index_topk = index
    instance.forward_low_ratio_sources(
        layer=SimpleNamespace(layer_id=0, compressor=object(), indexer=object()),
        x=torch.zeros(padded, 4, device=device),
        q_lora=torch.zeros(padded, 2, device=device),
        positions=batch.positions,
        forward_batch=batch,
    )
    expected = torch.repeat_interleave(req, torch.tensor(lengths, device=device))
    assert [call[0] for call in calls] == ["compress", "index"]
    for _, x_rows, other_rows, actual in calls:
        assert x_rows == other_rows == sum(lengths)
        torch.testing.assert_close(actual, expected)
    assert batch.extend_num_tokens == padded
