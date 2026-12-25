# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check a local expert in every layer after the first two refits."""

from collections.abc import Iterable, Iterator
from typing import Any

import torch
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration as BaseQwen4
from sglang.srt.runtime_context import get_model

from relax.utils.logging_utils import get_logger
from relax.utils.quant_cast.routed_fp8 import ROUTED_EXPERT_TENSOR


logger = get_logger(__name__)


class Qwen4ExpForConditionalGeneration(BaseQwen4):
    _refit = 0
    _samples: dict[tuple[int, str, str], torch.Tensor] | None = None

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        quantization = getattr(config, "quantization_config", None)
        if quantization and quantization.get("routed_experts_only"):
            for name, parameter in self.named_parameters():
                if parameter.dtype == torch.float8_e4m3fn and ".mlp.experts." not in name:
                    raise ValueError(f"Unexpected FP8 parameter outside routed experts: {name}")

    def begin_weight_update(self) -> None:
        self._samples = {} if self._refit < 2 else None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Any:
        if self._samples is None:
            return super().load_weights(weights)

        def capture() -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                if self._ple_loaded and ".ngram_embedding." in name:
                    raise ValueError(f"Unexpected frozen PLE synchronization: {name}")
                if match := ROUTED_EXPERT_TENSOR.fullmatch(name):
                    layer, expert, projection, kind = match.groups()
                    moe = self.model.layers[int(layer)].mlp.experts
                    if int(expert) == moe.moe_ep_rank * moe.num_local_experts:
                        self._samples[int(layer), projection, kind] = tensor.detach().clone()
                yield name, tensor

        return super().load_weights(capture())

    def end_weight_update(self) -> None:
        if self._samples is None:
            return
        try:
            self._verify_refit()
            self._refit += 1
        finally:
            self._samples = None

    @torch.no_grad()
    def _verify_refit(self) -> None:
        fp8 = get_model().quantization == "fp8"
        dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
        checks = []
        for i, layer in enumerate(self.model.layers):
            moe = layer.mlp.experts
            pairs = [("weight", moe.w13_weight, moe.w2_weight, dtype)]
            if fp8:
                pairs.append(("weight_scale_inv", moe.w13_weight_scale_inv, moe.w2_weight_scale_inv, torch.float32))
            for kind, w13, w2, target in pairs:
                gate, up = w13[0].chunk(2, dim=0)
                down = w2[0]
                for proj, actual in (("gate", gate), ("up", up), ("down", down)):
                    expected = self._samples.get((i, proj, kind))
                    if expected is None:
                        raise ValueError(f"Missing Qwen4 refit tensor for layer {i}: {proj}_proj.{kind}")
                    if expected.dtype != target or actual.dtype != target or actual.shape != expected.shape:
                        raise ValueError(f"Invalid Qwen4 refit layout for layer {i} {proj} {kind}")
                    checks.append((actual.view(torch.uint8) == expected.view(torch.uint8)).all())
                    if kind == "weight_scale_inv":
                        checks.append((torch.isfinite(actual) & (actual > 0)).all())
        if not torch.stack(checks).all():
            raise ValueError(f"Qwen4 refit mismatch at step {self._refit}")
        logger.info("Qwen4 refit verified step=%d tensors=%d dtype=%s", self._refit, len(self._samples), dtype)


EntryClass = Qwen4ExpForConditionalGeneration
