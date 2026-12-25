# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Small weight-loading fixtures shared between host and CUDA tests."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import torch


def empty_module(cls: type[torch.nn.Module]) -> Any:
    """Bypass the distributed model constructor, keeping all installed
    hooks."""
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    return module


@contextmanager
def cpu_weight_runner(model: torch.nn.Module) -> Iterator[Any]:
    """Initialize the installed weight updater without launching a distributed model."""
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.runtime_context import get_context, get_parallel

    runner = ModelRunner.__new__(ModelRunner)
    runner.device = "cpu"
    runner.gpu_id = 0
    runner.model_config = None
    runner.model = model
    with (
        get_context().override_server_args(weight_cache_mode="off", custom_weight_loader=[]),
        get_parallel().override(tp_rank=0),
    ):
        runner.init_weight_updater()
        yield runner


def qwen38_ple_model(
    weight: torch.Tensor,
    *,
    start: int = 4,
    org_vocab_size: int | None = None,
    split_ngram_parts: int | None = None,
    pinned_host: bool = False,
) -> tuple[Any, Any]:
    """Build a minimal Qwen4Exp model wired for real PLE shard loading."""
    from sglang.srt.models.qwen4_exp import (
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpNGramEmbedding,
        Qwen4ExpPinnedHostEmbedding,
    )

    total_rows = start + weight.shape[0] if org_vocab_size is None else org_vocab_size
    parts = total_rows if split_ngram_parts is None else split_ngram_parts
    model = empty_module(Qwen4ExpForConditionalGeneration)
    model.config = SimpleNamespace(num_experts=None, split_ngram_parts=parts, tie_word_embeddings=False)
    model.ple = empty_module(Qwen4ExpNGramEmbedding)
    emb = empty_module(Qwen4ExpPinnedHostEmbedding) if pinned_host else torch.nn.Module()
    emb.weight = torch.nn.Parameter(weight, requires_grad=False)
    emb.org_vocab_size = total_rows
    emb.shard_indices = SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=start + weight.shape[0])
    model.ple.ngram_embedding = emb
    return model, emb


def qwen38_model(device: str) -> Any:
    from sglang.srt.layers.hyperconnection import GatedResidual
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration, Qwen4ExpNGramEmbedding

    model = empty_module(Qwen4ExpForConditionalGeneration)
    model.ple = empty_module(Qwen4ExpNGramEmbedding)
    model.ple.ngram_embedding = torch.nn.Embedding(4, 4, device=device, dtype=torch.bfloat16)
    model.ple.ngram_embedding.register_buffer("weight_scale", torch.ones(1, device=device, dtype=torch.bfloat16))
    gdn = model.gdn = empty_module(Qwen3_5GatedDeltaNet)
    gdn.in_proj_qkvz = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16, device=device)
    gdn.in_proj_ba = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16, device=device)
    for projection in (gdn.in_proj_qkvz, gdn.in_proj_ba):
        projection.quant_method = UnquantizedLinearMethod()
    gdn._fused_in_proj_weight = None
    gdn._fused_in_proj_qkvz_width = 0

    # The split-K cache layout is a pure tensor transform. Exercise the hook
    # with a small table independently of the device-specific GEMM.
    hc = model.hc = empty_module(GatedResidual)
    hc.input_mix_weight_up = torch.nn.Linear(4, 4, bias=False, device=device, dtype=torch.bfloat16)
    hc.hc_count = 2
    hc._jit_mix_ok = True
    hc._mix_up_weight_padded = None
    return model


@contextmanager
def triton_experts(device: str) -> Iterator[tuple[Any, torch.nn.Module]]:
    """Use the v1 MXFP4 Triton fallback and its real dequantization path."""
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from sglang.srt.model_loader.weight_utils import initialize_dummy_weights
    from sglang.srt.runtime_context import create_context, use_context
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(model_path="dummy", device=device, moe_runner_backend="triton")
    with use_context(create_context(args, role="scheduler")) as ctx:
        ctx.flags.moe.runner_backend = MoeRunnerBackend.TRITON
        method = Mxfp4MoEMethod("experts")
        layer = torch.nn.Module()
        layer.num_local_experts = 2
        with torch.device(device):
            method.create_weights(layer, 2, 256, 128, torch.bfloat16, weight_loader="loader sentinel")
        initialize_dummy_weights(layer)
        load_triton_weights(method, layer, 0x22, 127)
        yield method, layer


def load_triton_weights(method: Any, layer: torch.nn.Module, byte: int, exponent: int) -> None:
    method.restore_weights_before_loading(layer)
    for stem, bits in (("w13", byte), ("w2", byte | 0x88)):
        weight = getattr(layer, f"{stem}_weight")
        scale = getattr(layer, f"{stem}_weight_scale")
        assert weight.dtype == scale.dtype == torch.uint8
        assert weight.weight_loader == scale.weight_loader == "loader sentinel"
        weight.fill_(bits)
        scale.fill_(exponent)
    # A second bucket must not erase the first one.
    method.restore_weights_before_loading(layer)
    method.process_weights_after_loading(layer)


def repack_method(backend: str) -> Any:
    """Use the real reload hooks with a stand-in for device-specific repacking.

    This isolates allocation/alias handling from hardware-dependent expert
    kernels. The Triton cases above use the native packer on both CPU and CUDA.
    """
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

    method = Mxfp4MoEMethod.__new__(Mxfp4MoEMethod)
    method.with_bias = False
    method.use_mega_moe = backend == "megamoe"
    method.use_deep_gemm = backend in ("deep_gemm", "megamoe")
    method.use_flashinfer = backend == "sm90"

    def pack(layer: torch.nn.Module) -> None:
        for prefix in ("w13", "w2"):
            weight = getattr(layer, f"{prefix}_weight")
            scale = getattr(layer, f"{prefix}_weight_scale")
            if method.use_deep_gemm:
                # DeepGEMM mutates Parameter.data, changing dtype/shape/stride.
                weight.data = weight.data.view(torch.int8)
                scale.data = scale.sum(dim=-1, keepdim=True, dtype=torch.int32).transpose(1, 2)
                if backend == "megamoe":
                    weight.data = weight.transpose(1, 2).contiguous()
            else:
                # SM90/Marlin replace Parameters; AITER also mutates bytes.
                weight.add_(1)
                layer.register_parameter(
                    f"{prefix}_weight", torch.nn.Parameter(weight.float() * 2, requires_grad=False)
                )
        layer.register_parameter(
            "swiglu_alpha", torch.nn.Parameter(torch.ones(2, device=scale.device), requires_grad=False)
        )
        layer.workspace = torch.zeros(4, dtype=torch.int32, device=scale.device)

    method._process_mxfp4_weights_after_loading = pack
    return method


def packed_layer(device: str = "cpu") -> torch.nn.Module:
    layer = torch.nn.Module()
    for prefix in ("w13", "w2"):
        for suffix, shape, value, dtype in (
            ("weight", (2, 4, 16), 1, torch.uint8),
            ("weight_scale", (2, 4, 4), 127, torch.uint8),
            ("weight_bias", (2, 4), 0, torch.bfloat16),
        ):
            param = torch.nn.Parameter(torch.full(shape, value, dtype=dtype, device=device), requires_grad=False)
            param.weight_loader = "loader sentinel"
            layer.register_parameter(f"{prefix}_{suffix}", param)
    return layer


def reload_packed_weights(method: Any, layer: torch.nn.Module, value: int) -> None:
    method.restore_weights_before_loading(layer)
    for prefix in ("w13", "w2"):
        weight = getattr(layer, f"{prefix}_weight")
        scale = getattr(layer, f"{prefix}_weight_scale")
        assert weight.dtype == scale.dtype == torch.uint8
        assert weight.shape == (2, 4, 16)
        assert scale.shape == (2, 4, 4)
        assert weight.weight_loader == scale.weight_loader == "loader sentinel"
        weight.fill_(value)
        scale.fill_(128 + value)
    # A duplicate restore must not erase weights already loaded by a bucket.
    method.restore_weights_before_loading(layer)
    assert torch.all(layer.w13_weight == value)
