# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check the diffusion scheduler's control routing without starting GPU
workers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_tensor_lora_updates_every_diffusion_replica():
    pytest.importorskip("sglang", minversion="1.0.0", reason="SGLang 0.5.21 has no diffusion replica routing")
    from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import SetLoraFromTensorReqInput
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
    from sglang.multimodal_gen.runtime.scheduler_client import AsyncSchedulerClient

    client = AsyncSchedulerClient()
    client.context = object()
    client.request_logger = Mock()
    client.server_args = SimpleNamespace(scheduler_endpoints=["first", "second"])
    calls = []

    async def send(endpoint, request, timeout_ms):
        calls.append((endpoint, request))
        if endpoint == "second" and request is update:
            return OutputBatch(error="adapter rejected")
        return OutputBatch(output={"success": True})

    # Keep the real routing and error aggregation. Replace only the socket I/O.
    client._forward_one = send
    update = SetLoraFromTensorReqInput(serialized_tensors=b"adapter")
    result = asyncio.run(client.forward(update))
    assert calls == [("first", update), ("second", update)]
    assert result.error == "adapter rejected"

    calls.clear()
    first, second = object(), object()
    asyncio.run(client.forward(first))
    asyncio.run(client.forward(second))
    assert calls == [("first", first), ("second", second)]


def test_qwen_image_packed_lora_tracks_all_three_text_projections():
    pytest.importorskip("sglang", minversion="1.0.0", reason="v1 packs the Qwen-Image text projections")
    import torch
    from sglang.multimodal_gen.configs.models.dits.qwenimage import QwenImageDitConfig
    from sglang.multimodal_gen.runtime.layers.lora.linear import _compute_lora_delta
    from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline

    config = QwenImageDitConfig()
    pipe = SimpleNamespace(
        server_args=SimpleNamespace(pipeline_config=SimpleNamespace(dit_config=config)),
        modules={"transformer": SimpleNamespace(lora_param_names_mapping={})},
        lora_adapters={},
        loaded_adapter_alphas={},
        device="cpu",
    )
    prefix = "transformer_blocks.0.attn."
    packed = prefix + "to_added_qkv"

    def ingest(tensors):
        return LoRAPipeline._ingest_lora_state_dict(pipe, tensors, "default", target_layers={packed})

    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    tensors, parts = {}, []
    for i, suffix in enumerate(("add_q_proj", "add_k_proj", "add_v_proj"), start=1):
        name = prefix + suffix
        a = tensors[name + ".lora_A.weight"] = torch.arange(8, dtype=torch.float32).reshape(2, 4) + i
        b = tensors[name + ".lora_B.weight"] = torch.arange(6, dtype=torch.float32).reshape(3, 2) - i
        tensors[name + ".alpha"] = torch.tensor(2 * i, dtype=torch.float32)
        parts.append(i * (x @ a.T @ b.T))

    assert ingest(tensors) == 2  # One physical linear covers two additional source projections.
    live = pipe.lora_adapters["default"]
    a, b = live[packed + ".lora_A"], live[packed + ".lora_B"]
    scale = live[packed + ".alpha"] / a.shape[-2]
    torch.testing.assert_close(scale * _compute_lora_delta(x, a, b), torch.cat(parts, dim=-1))
    # A matching pair of Q and K alone must not count as a complete packed linear.
    tensors = {key: value for key, value in tensors.items() if "add_v_proj" not in key}
    with pytest.raises(ValueError, match="Incomplete fused LoRA"):
        ingest(tensors)
    assert pipe.lora_adapters["default"] is live
