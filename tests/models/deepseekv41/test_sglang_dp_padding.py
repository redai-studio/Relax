# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the real SGLang V4.1 source entry without allocating model
weights."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from relax.backends.sglang.deepseekv41.patch import apply_dp_prefill_padding_patch, apply_engram_idle_patch


def test_sglang_v41_hook_does_not_import_training_extensions():
    # Import order matters: the training and bundled inference FlashMLA
    # extensions export conflicting native symbols in the current image.
    source = """
import sys
from argparse import Namespace
from relax.backends.sglang import model_launch_adapters

for adapter in model_launch_adapters():
    adapter.configure_policy(Namespace(hf_checkpoint=None), {"model_path": None}, (), [], {})

assert "sglang.srt.models.deepseek_v4" not in sys.modules
from relax.backends.sglang.deepseekv41 import model
assert model.EntryClass[0].__name__ == "DeepseekV4ForCausalLM"
assert not {"relax.models", "megatron.core", "flash_mla"} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("num_tokens", [0, 8])
def test_sglang_v41_idle_engram_preserves_padding_and_history(num_tokens):
    device = "cuda"
    from sglang.srt.layers.engram import EngramHasher
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    apply_engram_idle_patch()
    history = torch.arange(20, dtype=torch.int32, device=device).reshape(5, 4)
    hasher = SimpleNamespace(
        primes=torch.empty(2, 4, 8, device=device),
        offsets=torch.empty(2, 32, device=device),
        history=history,
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.IDLE)
    result = EngramHasher.forward(hasher, torch.zeros(num_tokens, dtype=torch.int64, device=device), batch)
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

    apply_dp_prefill_padding_patch()
    monkeypatch.setattr(backend, "get_parallel", lambda: SimpleNamespace(attn_dp_size=4))
    monkeypatch.setattr(backend, "dsa_use_prefill_cp", lambda batch: False)
    req = torch.tensor([11, 17][: len(lengths)], device=device)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        req_pool_indices=req,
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
    instance.forward_metadata = SimpleNamespace()
    instance._low_ratio_compress = compress
    instance._low_ratio_index_topk = index
    instance.forward_low_ratio_sources(
        layer=SimpleNamespace(compressor=object(), indexer=object()),
        x=torch.zeros(padded, 4, device=device),
        q_lora=torch.zeros(padded, 2, device=device),
        positions=torch.arange(padded, device=device),
        forward_batch=batch,
    )
    expected = torch.repeat_interleave(req, torch.tensor(lengths, device=device))
    assert [call[0] for call in calls] == ["compress", "index"]
    for _, x_rows, other_rows, actual in calls:
        assert x_rows == other_rows == sum(lengths)
        torch.testing.assert_close(actual, expected)
    assert batch.extend_num_tokens == padded
