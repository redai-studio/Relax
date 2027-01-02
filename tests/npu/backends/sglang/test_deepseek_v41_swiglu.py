# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires one Ascend NPU")
@pytest.mark.parametrize("backend", ["ascend_ops", "deepep", "none"])
@torch.inference_mode()
def test_deepseek_v41_bf16_routed_experts_clip_before_silu(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.utils import MoeA2ABackend
    from sglang.srt.layers.quantization.unquant import NPUUnquantMoEMethod

    if not torch.npu.get_device_name(0).startswith("Ascend910_93"):
        pytest.skip("Requires Ascend 910C")

    # Initialize SGLang quantization before loading its Ascend runner.
    from sglang.srt.layers.moe.moe_runner import ascend

    monkeypatch.setattr(ascend, "get_moe_a2a_backend", lambda: MoeA2ABackend(backend))
    layer = SimpleNamespace(w13_kernel=NPUUnquantMoEMethod(), w2_kernel=NPUUnquantMoEMethod())
    runner = ascend.AscendRunnerCore(MoeRunnerConfig(layer=layer, params_dtype=torch.bfloat16, swiglu_limit=10.0))

    # Identity projections expose the routed activation. At 1.046875, clipping after SiLU rounds one BF16 ULP higher.
    gate = torch.tensor([32.0, -12.0, 1.0, 12.0]).repeat(4, 64)
    up = torch.tensor([1.046875, -17.0, 24.0, -26.0]).repeat(4, 64)
    inputs = ascend.AscendRunnerInput(
        hidden_states=torch.cat((gate, up), dim=-1).bfloat16().to("npu"),
        hidden_states_scale=None,
        expert_tokens=torch.tensor([1, 3], dtype=torch.int64, device="npu"),
        group_list_type=1,
    )
    identity = torch.eye(512).bfloat16().repeat(2, 1, 1)
    weights = ascend.AscendQuantInfo(
        w13_weight=identity.to("npu"),
        w2_weight=identity[:, :, :256].contiguous().to("npu"),
    )
    actual = runner.run(inputs, weights, {}).hidden_states.cpu()
    expected = torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
    torch.testing.assert_close(actual[:, :256], expected.bfloat16(), atol=0, rtol=0)
