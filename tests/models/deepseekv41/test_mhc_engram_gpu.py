# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GPU numerical regressions for mHC and single-rank Engram THD execution.

Run on the training image, with TF32 disabled and synthetic frozen FP8 tables.
The references below use independent equations, never replacement kernels.
Two-rank Engram CP and TP-SP cases live in
tests/gpux2/models/deepseekv41/test_mhc_engram_parallel_gpu.py.
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("megatron.core")

from megatron.core import parallel_state  # noqa: E402
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from tokenizers.models import WordLevel  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from relax.models.deepseekv41.engram import DeepSeekV41Engram  # noqa: E402
from relax.models.deepseekv41.model import V41HyperConnection  # noqa: E402
from relax.models.deepseekv41.runtime import V41Runtime  # noqa: E402


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the remote training GPU image")


def _close(actual: torch.Tensor, expected: torch.Tensor, name: str, *, atol: float, rtol: float) -> None:
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=lambda msg: f"{name}: {msg}")


@pytest.fixture(autouse=True)
def gpu_seed() -> None:
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.manual_seed(41017)
    torch.cuda.manual_seed(41017)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _sinkhorn(logits: torch.Tensor, steps: int, epsilon: float) -> torch.Tensor:
    probabilities = torch.exp(logits - logits.max(dim=-1, keepdim=True).values)
    probabilities = probabilities / probabilities.sum(-1, keepdim=True) + epsilon
    for step in range(steps):
        if step:
            probabilities = probabilities / (probabilities.sum(-1, keepdim=True) + epsilon)
        probabilities = probabilities / (probabilities.sum(-2, keepdim=True) + epsilon)
    return probabilities


def _mhc_reference(
    module: V41HyperConnection, hidden: torch.Tensor, pre: torch.Tensor | None
) -> tuple[torch.Tensor, ...]:
    streams = hidden.float().unflatten(-1, (module.n, module.hidden_size))
    # The mapping is one FP32 branch: cast its combined gradient only once.
    mapping_input = hidden.float()
    rms = mapping_input.square().mean(-1, keepdim=True).sqrt() + module.norm_eps
    projection = torch.nn.functional.linear(mapping_input, module.mapping_proj.weight) / rms
    pre_logits = projection[..., : module.n] * module.alpha_pre + module.bias[: module.n]
    post_logits = projection[..., module.n : 2 * module.n] * module.alpha_post + module.bias[module.n : 2 * module.n]
    residual_logits = projection[..., 2 * module.n :] * module.alpha_res + module.bias[2 * module.n :]
    next_pre = pre_logits.sigmoid() + module.compute_h_eps
    post = 2 * post_logits.sigmoid()
    mixing = _sinkhorn(
        residual_logits.unflatten(-1, (module.n, module.n)), module.sinkhorn_iterations, module.sinkhorn_eps
    )
    aggregate = streams[..., 0, :] if pre is None else (streams * pre.unsqueeze(-1)).sum(-2)
    return aggregate.to(hidden.dtype), mixing, post, hidden, next_pre


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [1.0, 1e-5])
def test_mhc_gpu_previous_pre_sinkhorn_and_gradients(dtype: torch.dtype, scale: float) -> None:
    config = TransformerConfig(
        num_layers=1,
        num_residual_streams=4,
        hidden_size=32,
        num_attention_heads=4,
        enable_hyper_connections=True,
        mhc_sinkhorn_iterations=5,
        mhc_init_gating_factor=0.3,
        use_fused_mhc=False,
        layernorm_epsilon=1e-6,
    )
    config.v41_hc_eps = 1e-4
    runtime = V41Runtime()
    module = V41HyperConnection(config, 1, runtime).cuda()
    with torch.no_grad():
        module.bias.copy_(torch.linspace(-0.9, 0.8, module.bias.numel(), device="cuda"))
    hidden = (torch.randn(7, 2, 128, device="cuda", dtype=dtype) * scale).requires_grad_()
    previous_pre = torch.rand(7, 2, 4, device="cuda", requires_grad=True)
    runtime.pre = previous_pre
    actual = (*module(hidden), runtime.pre)
    expected = _mhc_reference(module, hidden, previous_pre)
    for index, (result, reference) in enumerate(zip(actual, expected)):
        _close(result, reference, f"mhc/{dtype}/{scale}/out{index}", atol=2e-6, rtol=2e-5)
    cotangents = [torch.randn_like(value) for value in actual]
    inputs = (hidden, previous_pre, *module.parameters())
    actual_grad = torch.autograd.grad(sum((x.float() * g.float()).sum() for x, g in zip(actual, cotangents)), inputs)
    expected_grad = torch.autograd.grad(
        sum((x.float() * g.float()).sum() for x, g in zip(expected, cotangents)), inputs
    )
    for index, (result, reference) in enumerate(zip(actual_grad, expected_grad)):
        tolerance = 0.02 if dtype == torch.bfloat16 and index == 0 else 5e-4
        _close(
            result,
            reference,
            f"mhc/{dtype}/{scale}/grad{index}",
            atol=tolerance,
            rtol=0.015 if dtype == torch.bfloat16 else 3e-4,
        )
    runtime.pre = None
    _close(module(hidden.detach())[0], hidden.detach()[..., :32], "mhc/initial_stream", atol=0, rtol=0)
    output = torch.randn(7, 2, 32, device="cuda", dtype=dtype, requires_grad=True)
    mixing, post = actual[1].detach().requires_grad_(), actual[2].detach().requires_grad_()
    mixed = module.fused_h_res_h_post_bda(mixing, hidden, post, (output, None), 0, True, False)
    streams = hidden.float().view(7, 2, 4, 32)
    reference = (
        (torch.matmul(mixing.transpose(-1, -2), streams) + post.unsqueeze(-1) * output.float().unsqueeze(-2))
        .flatten(-2)
        .to(dtype)
    )
    _close(mixed, reference, "mhc/residual_orientation", atol=0, rtol=0)
    mix_inputs = (hidden, mixing, post, output)
    cotangent = torch.randn_like(mixed)
    for result, reference_grad in zip(
        torch.autograd.grad(mixed, mix_inputs, cotangent), torch.autograd.grad(reference, mix_inputs, cotangent)
    ):
        _close(result, reference_grad, "mhc/residual_gradient", atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("length", [7, 37])
def test_four_stream_post_mix_matches_fp32_equation_and_gradients(length: int) -> None:
    """The small module fixture uses the eager fallback.

    Exercise the BF16 kernel with a strided gradient.
    """
    from relax.models.deepseekv41.ops.kernels.mhc import PostMix

    width = 5120
    matrix = torch.randn(length, 2, 4, 4, device="cuda").softmax(-1).requires_grad_()
    weights = torch.rand(length, 2, 4, device="cuda", requires_grad=True)
    residual = torch.randn(length, 2, 4 * width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    branch = torch.randn(length, 2, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    inputs = matrix, residual, weights, branch
    result = PostMix.apply(*inputs)
    grad = torch.randn(length, 2, 4 * width + 32, device="cuda", dtype=torch.bfloat16)[..., : 4 * width]

    def reference(values: tuple[torch.Tensor, ...], dy: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Keep the independent eager equation and its gradients in FP32 until comparison.
        m, x, w, b = (value.detach().float().requires_grad_() for value in values)
        mixed = torch.einsum("sbij,sbid->sbjd", m, x.unflatten(-1, (4, width)))
        out = (mixed + w.unsqueeze(-1) * b.unsqueeze(2)).flatten(-2)
        return (out.detach(), *torch.autograd.grad(out, (m, x, w, b), dy.float()))

    actual = (result, *torch.autograd.grad(result, inputs, grad))
    expected = reference(inputs, grad)
    # With absolute inputs the same equation gives the sum of absolute products,
    # even where cancellation makes the signed result close to zero.
    scales = reference(tuple(value.detach().abs() for value in inputs), grad.abs())
    names = ("output", "grad_matrix", "grad_residual", "grad_weights", "grad_branch")
    for name, value, target, scale in zip(names, actual, expected, scales, strict=True):
        if name in ("grad_matrix", "grad_weights"):
            _close(value, target, name, atol=2e-6, rtol=2e-5)
            continue
        # Each path has at most five FP32 roundings per term. With unit roundoff
        # u = eps/2, the combined error factor 2 * (5u / (1 - 5u)) is below 6 eps.
        error = 6 * torch.finfo(torch.float32).eps * scale
        lower, upper = (target - error).bfloat16(), (target + error).bfloat16()
        assert value.dtype == torch.bfloat16 and value.shape == target.shape, name
        outside = ~((value >= lower) & (value <= upper))
        if outside.any():
            indices = outside.nonzero()
            index = tuple(indices[0].tolist())
            raise AssertionError(
                f"{name}: {indices.size(0)} values outside the BF16 rounding interval. "
                f"First at {index}: actual={value[index].item()}, "
                f"interval=[{lower[index].item()}, {upper[index].item()}], fp32_target={target[index].item()}"
            )


def test_mhc_checkpoint_projection_replays_each_microbatch_with_exact_gradients() -> None:
    from megatron.core.transformer.hyper_connection import _proj_rms_impl

    from relax.models.deepseekv41.ops.kernels.mhc import checkpoint_projection

    torch.manual_seed(41)
    weight = torch.randn(24, 20480, device="cuda", requires_grad=True)
    # In-flight microbatches share the module, but each has its own checkpoint closure.
    pending = []
    for rows in (37, 4096):
        x = torch.randn(rows, 20480, device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        cache = {}
        with torch.no_grad():
            saved = checkpoint_projection(x, weight, 1e-6, cache, 0)
        pending.append((x.requires_grad_(), saved, cache))

    for x, saved, cache in reversed(pending):
        expected = _proj_rms_impl(x, weight, 1e-6)
        replay = checkpoint_projection(x, weight, 1e-6, cache, 0)
        assert not cache
        grads = tuple(torch.randn_like(t) for t in expected)
        torch.testing.assert_close(saved, expected, atol=0, rtol=0)
        torch.testing.assert_close(replay, expected, atol=0, rtol=0)
        torch.testing.assert_close(
            torch.autograd.grad(replay, (x, weight), grads),
            torch.autograd.grad(expected, (x, weight), grads),
            atol=0,
            rtol=0,
        )


def test_mhc_sm90_backward_kernels_across_sm_counts() -> None:
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("These mHC kernels target SM90")

    from relax.models.deepseekv41.ops.kernels import mhc

    # Exercise the specialized kernels even when production dispatch selects cuBLAS.
    # Integer inputs keep all GEMM partial sums <= 5120 * 4 < 2**24, so different
    # split-K and reduction orders must still agree exactly in FP32.
    rows, width = 4096, 20480
    x = torch.randint(-2, 3, (rows, width), device="cuda", dtype=torch.bfloat16)
    grad = torch.randint(-2, 3, (rows, 24), device="cuda", dtype=torch.float32)
    partial = grad.new_empty((7, 24, width))
    dw = grad.new_empty((24, width))
    mhc._projection_dw_kernel[(width // 128, 7)](x, grad, partial, rows)
    mhc._projection_dw_reduce[(dw.numel() // 512,)](partial, dw)
    _close(dw, grad.t() @ x.float(), "mhc/projection_dw", atol=0, rtol=0)

    # dX and the mixing matrix gradient are independent per row.
    x, grad = x[:128], grad[:128]
    weight = torch.randint_like(dw, -2, 3)
    l2 = x.float().norm(dim=-1, keepdim=True)
    dx = torch.empty_like(x)
    mhc._projection_dx_kernel[(width // 64, 2)](x, l2, torch.ones_like(l2), grad, weight, dx, enable_fp_fusion=False)
    _close(dx, (grad @ weight + x.float() / l2).bfloat16(), "mhc/projection_dx", atol=0, rtol=0)

    dy, residual = x.view(128, 4, 5120).chunk(2)
    product = grad.new_empty((64, 4, 4))
    mhc._mix_matrix_grad_kernel[(128,)](dy, residual, product, num_warps=1, enable_fp_fusion=False)
    _close(product, torch.bmm(dy.float(), residual.float().transpose(1, 2)), "mhc/mix_matrix", atol=0, rtol=0)


def test_engram_gate_preserves_chunked_weight_gradients() -> None:
    from relax.models.deepseekv41.engram import _engram_gate, engram_gate

    torch.manual_seed(42)
    x = torch.randn(4097, 1, 4, 5120, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    kv = torch.randn(4097, 1, 25600, dtype=x.dtype, device=x.device)
    kv[::9] = 0
    kv.requires_grad_()
    q, k = (torch.randn(4, 5120, device=x.device, requires_grad=True) for _ in range(2))
    expected = torch.cat([_engram_gate(a, b, q, k, 1e-6, 1e-6) for a, b in zip(x.split(4096), kv.split(4096))])
    actual = engram_gate(x, kv, q, k, 1e-6, 1e-6)
    assert torch.equal(expected, actual)
    grad = torch.randn_like(actual)
    ref = torch.autograd.grad(expected, (x, kv, q, k), grad)
    got = torch.autograd.grad(actual, (x, kv, q, k), grad)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)


def test_mhc_pre_mix_matches_four_stream_aggregation_and_gradients() -> None:
    from relax.models.deepseekv41.runtime import v41_aggregate

    torch.manual_seed(41)
    hidden = torch.randn(37, 1, 4 * 5120, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    pre = torch.randn(37, 1, 4, device="cuda", requires_grad=True)
    actual = v41_aggregate(hidden, pre, 4)
    expected = (hidden.float().view(37, 1, 4, 5120) * pre.unsqueeze(-1)).sum(2).bfloat16()
    grad = torch.randn_like(actual)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (hidden, pre), grad),
        torch.autograd.grad(expected, (hidden, pre), grad),
        atol=0,
        rtol=0,
    )


def _gate_reference(x: torch.Tensor, kv: torch.Tensor, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    streams, width = x.shape[-2:]
    key = kv[..., : streams * width].float().reshape(*x.shape)
    value = kv[..., streams * width :].float()
    query = x.float() / (x.float().square().mean(-1, keepdim=True) + 1e-6).sqrt()
    key = key / (key.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    score = ((query * q) * (key * k)).sum(-1) / width**0.5
    transformed = torch.where(score < 0, -score.abs().clamp_min(1e-6).sqrt(), score.abs().clamp_min(1e-6).sqrt())
    return (x.float() + transformed.sigmoid().unsqueeze(-1) * value.unsqueeze(-2)).to(x.dtype)


@pytest.fixture(scope="module")
def process_group(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    rendezvous = tmp_path_factory.mktemp("engram_dist") / "rendezvous"
    torch.distributed.init_process_group(
        "nccl", init_method=f"file://{rendezvous}", rank=0, world_size=1, timeout=timedelta(seconds=90)
    )
    try:
        yield
    finally:
        parallel_state.destroy_model_parallel()
        torch.distributed.destroy_process_group()


def _checkpoint(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    vocabulary = {"<unk>": 0, "<pad>": 1, "a": 2, "b": 3, "c": 4, "d": 5, "e": 6, "f": 7}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="<unk>")), unk_token="<unk>", pad_token="<pad>"
    )
    tokenizer.save_pretrained(path)
    values = (torch.arange(36 * 32).reshape(36, 32) % 29 - 14).float().div(8).to(torch.float8_e4m3fn).view(torch.uint8)
    scales = (torch.arange(36).remainder(5) + 125).to(torch.uint8).view(36, 1)
    tensors = {"layers.0.engram.embed.weight": values, "layers.0.engram.embed.scale": scales}
    save_file(tensors, path / "table.safetensors")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "table.safetensors" for name in tensors}})
    )
    return values, scales


def _decoded_table(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    bits = values.int()
    exponent, mantissa = (bits >> 3) & 15, bits & 7
    magnitude = torch.where(
        exponent == 0, mantissa.float() * 2**-9, (1 + mantissa.float() / 8) * torch.pow(2.0, exponent - 7)
    )
    scale = torch.pow(2.0, scales.int() - 127).repeat_interleave(32, dim=-1)
    return (torch.where(bits & 128 != 0, -magnitude, magnitude) * scale).bfloat16()


def _engram_config(path: Path, tp: int, cp: int) -> TransformerConfig:
    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=2,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=tp,
        context_parallel_size=cp,
        sequence_parallel=tp > 1,
        gradient_accumulation_fusion=False,
        hidden_dropout=0,
        attention_dropout=0,
    )
    for name, value in dict(
        num_residual_streams=4,
        v41_hf_checkpoint=str(path),
        v41_engram_layer_ids=(0,),
        v41_engram_num_embeddings=(36,),
        v41_engram_max_ngram_size=3,
        v41_engram_vocab_size=5,
        v41_engram_compressed_vocab_size=8,
        v41_engram_n_heads=2,
        v41_engram_head_dim=32,
        v41_engram_pad_token_id=1,
    ).items():
        setattr(config, name, value)
    return config


def _check_engram_thd(path: Path, mode: str, segments: tuple[int, ...]) -> None:
    """Check one Engram THD case in an initialized local or two-rank group."""
    from relax.models.deepseekv41.thd.layout import ThdLayout

    world = torch.distributed.get_world_size()
    expected_world = 1 if mode == "local" else 2
    if world != expected_world:
        raise ValueError(f"Engram THD mode {mode!r} requires {expected_world} worker(s), got {world}")
    tp, cp = (2 if mode == "tp_sp" else 1), (2 if mode == "cp" else 1)
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=tp, context_parallel_size=cp)
    try:
        model_parallel_cuda_manual_seed(41017)
        values, scales = _checkpoint(path)
        config = _engram_config(path, tp, cp)
        module = DeepSeekV41Engram(
            config, 0, parallel_state.get_tensor_model_parallel_group(), parallel_state.get_context_parallel_group()
        ).cuda()
        with torch.no_grad():
            module.linear_wkv.weight.copy_(
                torch.linspace(-0.08, 0.11, module.linear_wkv.weight.numel(), device="cuda").reshape_as(
                    module.linear_wkv.weight
                )
            )
            module.q_weight.copy_(torch.linspace(-0.9, 1.2, 128, device="cuda").view(4, 32))
            module.k_weight.copy_(torch.linspace(0.2, 1.1, 128, device="cuda").view(4, 32))
        total = 32
        offsets = [0]
        for length in segments:
            offsets.append(offsets[-1] + length)
        params = SimpleNamespace(
            qkv_format="thd",
            cu_seqlens_q_cpu=offsets,
            valid_seqlens_q_cpu=segments,
            cu_seqlens_q_padded_cpu=(*offsets[:-1], total),
            cp_partition_mode="contiguous",
        )
        cp_rank = parallel_state.get_context_parallel_rank()
        layout = ThdLayout.from_packed_seq_params(params, cp_rank=cp_rank, cp_size=cp)
        token_ids = (torch.arange(total, device="cuda").remainder(6) + 2).unsqueeze(0)
        token_ids[:, offsets[-1] :] = 1
        generator = torch.Generator(device="cuda").manual_seed(8071)
        full_hidden = torch.randn(total, 1, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
        cotangent = torch.randn(full_hidden.shape, generator=generator, device="cuda", dtype=torch.bfloat16)
        rank = torch.distributed.get_rank()
        chunk = slice(rank * (total // world), (rank + 1) * (total // world))
        hidden = full_hidden[chunk].clone().requires_grad_()
        input_ids = token_ids[:, chunk].contiguous() if mode == "cp" else token_ids
        actual = module(hidden, input_ids, thd_layout=layout)

        # Run each sample's hash independently: no THD helper participates in
        # this reference. Padding retains only the residual, not a lookup value.
        expected_hidden = full_hidden.clone().requires_grad_()
        table = _decoded_table(values, scales).cuda()
        pieces = []
        for begin, end in zip(offsets, offsets[1:]):
            hashes = module.hash_ids(token_ids[:, begin:end]).transpose(0, 1)
            decoded = table[hashes].flatten(-2)
            kv = torch.nn.functional.linear(decoded, module.linear_wkv.weight)
            pieces.append(
                _gate_reference(
                    expected_hidden[begin:end].view(end - begin, 1, 4, 32), kv, module.q_weight, module.k_weight
                ).flatten(-2)
            )
        expected = torch.cat([*pieces, expected_hidden[offsets[-1] :]], dim=0)
        label = f"engram/thd/{mode}/{segments}"
        _close(actual, expected[chunk], label + "/forward", atol=0.016, rtol=0.01)
        actual_grad = torch.autograd.grad(actual, (hidden, *module.parameters()), cotangent[chunk])
        expected_grad = torch.autograd.grad(expected, (expected_hidden, *module.parameters()), cotangent)
        _close(actual_grad[0], expected_grad[0][chunk], label + "/hidden_grad", atol=0.016, rtol=0.015)
        for index, (result, reference) in enumerate(zip(actual_grad[1:], expected_grad[1:])):
            if mode == "cp":
                torch.distributed.all_reduce(result, group=parallel_state.get_context_parallel_group())
            _close(
                result,
                reference,
                label + f"/param_grad{index}",
                atol=0.15 if result.dtype == torch.bfloat16 else 0.02,
                rtol=0.025,
            )
    finally:
        parallel_state.destroy_model_parallel()


@pytest.mark.parametrize("segments", [(7, 1, 11), (3, 1, 5)], ids=["cross_cp_boundary", "padding_only_rank"])
def test_engram_thd_gpu_forward_and_gradients(process_group: None, tmp_path: Path, segments: tuple[int, ...]) -> None:
    _check_engram_thd(tmp_path, "local", segments)
