# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real GPU attention kernels against dense and independently run per-sample
references."""

import os
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import Tensor


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
cuda_capability = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
supports_e4m3 = cuda_capability >= (8, 9)
requires_e4m3 = pytest.mark.skipif(not supports_e4m3, reason="Triton E4M3 conversion requires SM89 or newer")


@pytest.fixture(autouse=True)
def disable_tf32() -> Iterator[None]:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _compare(actual: Tensor, expected: Tensor, name: str, tolerance: float) -> None:
    difference = actual.double() - expected.double()
    error, norm = difference.norm().item(), expected.double().norm().item()
    assert torch.isfinite(actual).all(), name
    assert error <= tolerance * norm + 1e-7, name


def _dense_sparse_oracle(q: Tensor, kv: Tensor, indices: Tensor, sink: Tensor) -> Tensor:
    """Explicit selected-key softmax, including the zero-valued sink column."""
    batch, seq, heads, dim = q.shape
    keys = torch.stack([kv[b, indices[b, :, 0].clamp_min(0), 0] for b in range(batch)])
    logits = torch.einsum("bshd,bskd->bshk", q, keys) * dim**-0.5
    logits = logits.masked_fill(indices[:, :, 0].unsqueeze(2) < 0, -torch.inf)
    logits = torch.cat((logits, sink.view(1, 1, heads, 1).expand(batch, seq, -1, -1)), dim=-1)
    weights = logits.softmax(-1)[..., :-1]
    return torch.einsum("bshk,bskd->bshd", weights, keys)


@pytest.mark.skipif(cuda_capability != (9, 0), reason="Vision RMSNorm fusion requires SM90")
def test_vision_rms_norm_matches_eager() -> None:
    from relax.models.deepseekv41.ops.kernels import vision
    from relax.models.deepseekv41.vision import VisionRMSNorm

    torch.manual_seed(311)
    norm = VisionRMSNorm(1024).cuda().bfloat16()
    x = torch.randn(37, 1024, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), patch.object(vision, "rms_norm", wraps=vision.rms_norm) as fused:
        norm.weight.normal_()
        actual = norm(x)
        fused.assert_called_once()
    # Enabling gradients selects the eager implementation on the same inputs.
    torch.testing.assert_close(actual, norm(x), atol=0, rtol=0.008)


@pytest.mark.skipif(cuda_capability[0] < 8, reason="Requires CUDA BF16")
@pytest.mark.parametrize("width,heads", [(32, 2), (1024, 16)])
@torch.no_grad()
def test_vision_bf16_query_tiles_match_full_attention(width: int, heads: int) -> None:
    from relax.models.deepseekv41.vision import VisionAttention, VisionConfig

    torch.manual_seed(317)
    config = VisionConfig(width, heads, 64, 1, 2, 10000.0, 2)
    attention = VisionAttention(config).cuda().bfloat16().eval()
    # The last 32 patches must attend to the first 1024 patches and vice versa.
    x = torch.randn(1056, width, device="cuda", dtype=torch.bfloat16)
    cos = torch.ones(len(x), 1, width // heads // 2, device=x.device)
    actual = attention(x, cos, torch.zeros_like(cos))

    # Identity rotation lets us use one full, unchunked FP32 SDPA as the oracle.
    q, k, v = attention.wqkv(x).view(len(x), 3, heads, width // heads).permute(1, 2, 0, 3).float()
    full = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    expected = attention.wo(full.transpose(0, 1).reshape_as(x).bfloat16())
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-2)


@pytest.mark.parametrize("backend,heads,topk", [("tilelang", 8, 65), ("flash_mla", 8, 65), ("flash_mla", 64, 640)])
def test_sparse_attention_matches_dense_formula(backend: str, heads: int, topk: int) -> None:
    from relax.models.deepseekv41.ops.sparse_attention import SparseAttentionConfig, sparse_attention

    if backend == "flash_mla" and cuda_capability[0] not in (9, 10):
        pytest.skip("FlashMLA sparse prefill requires SM9x or SM10x")

    seq, batch = 37, 2
    torch.manual_seed(271)
    q = (torch.randn(batch, seq, heads, 512, device="cuda") * 0.5).bfloat16().requires_grad_()
    kv = (torch.randn(batch, seq + topk, 1, 512, device="cuda") * 0.5).bfloat16().requires_grad_()
    sink = torch.randn(heads, device="cuda", requires_grad=True)
    positions = torch.arange(seq, device="cuda")[:, None]
    # Exercise all prefetched tiles, including invalid positions within a tile.
    if topk == 640:
        selected = positions + torch.arange(topk, device="cuda")
        selected = torch.where(selected % 17 != 0, selected, -1).int()
    else:
        selected = torch.arange(topk, device="cuda")
        selected = torch.where(selected <= positions, selected, -1).int()
    indices = selected[None, :, None].expand(batch, -1, 1, -1).contiguous()
    dout = torch.randn_like(q) * 0.03
    leaves = [value.detach().float().requires_grad_() for value in (q, kv, sink)]
    reference = _dense_sparse_oracle(leaves[0], leaves[1], indices, leaves[2])
    output = sparse_attention(
        q,
        kv,
        indices,
        512**-0.5,
        attn_sink=sink,
        config=SparseAttentionConfig(
            forward_backend=backend,
            forward_threads=128,
            backward_split_store=4 if heads >= 32 else 2,
        ),
    )
    output.backward(dout)
    reference.backward(dout.float())
    prefix = f"sparse/seed271/{backend}/b{batch}s{seq}h{heads}k{topk}"
    _compare(output, reference, prefix + "/output", 0.006)
    for name, actual, expected in zip(("q", "kv", "sink"), (q, kv, sink), leaves, strict=True):
        _compare(actual.grad, expected.grad, prefix + "/" + name, 0.015)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("inverse", [False, True])
def test_rope_tail_matches_complex_formula(dtype: torch.dtype, inverse: bool) -> None:
    from relax.models.deepseekv41.ops.position import apply_rotary_emb, precompute_freqs_cis

    torch.manual_seed(277)
    x = torch.randn(2, 37, 3, 512, device="cuda", dtype=dtype, requires_grad=True)
    reference = x.detach().float().requires_grad_()
    freqs = precompute_freqs_cis(64, 37, 0, 10000.0, 1.0, 32.0, 1.0, x.device)
    frequency = freqs.conj() if inverse else freqs
    pairs = torch.view_as_complex(reference[..., -64:].contiguous().reshape(2, 37, 3, 32, 2))
    expected = torch.cat((reference[..., :-64], torch.view_as_real(pairs * frequency[None, :, None]).flatten(-2)), -1)
    output = x.clone()
    apply_rotary_emb(output[..., -64:], freqs, inverse)
    dout = torch.randn_like(x)
    output.backward(dout)
    expected.backward(dout.float())
    tolerance = 3e-7 if dtype == torch.float32 else 0.004
    _compare(output, expected, f"rope/seed277/{dtype}/{inverse}/output", tolerance)
    _compare(x.grad, reference.grad, f"rope/seed277/{dtype}/{inverse}/grad", tolerance)


@pytest.mark.skipif(cuda_capability[0] < 8, reason="Requires CUDA BF16")
def test_grouped_output_projection_strided_gradient() -> None:
    from relax.models.deepseekv41.ops.position import precompute_freqs_cis
    from relax.models.deepseekv41.thd.attention import _GroupedOutputProjection

    torch.manual_seed(281)
    x = torch.randn(1, 37, 2, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(2, 32, 512, device="cuda", dtype=x.dtype, requires_grad=True)
    freqs = precompute_freqs_cis(64, 37, 0, 10000.0, 1.0, 32.0, 1.0, x.device)
    output = _GroupedOutputProjection.apply(x, weight, freqs)
    grad = torch.randn(*output.shape, 2, device=x.device, dtype=x.dtype)[..., 0]
    expected = torch.autograd.grad(output, (x, weight), grad.contiguous(), retain_graph=True)
    actual = torch.autograd.grad(output, (x, weight), grad)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("heads", [8, 32])
def test_indexer_logits_matches_relu_weighted_formula(heads: int) -> None:
    from relax.models.deepseekv41.ops.indexer import indexer_logits

    torch.manual_seed(283)
    q = torch.randn(2, 37, heads, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 53, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2, 37, heads, device="cuda") * 0.1
    lengths = torch.arange(37, device="cuda")
    actual = indexer_logits(q, k, w, lengths)
    expected = (torch.einsum("bshd,bkd->bshk", q.float(), k.float()).relu() * w[..., None]).sum(2)
    mask = torch.arange(53, device="cuda")[None, None] < lengths[None, :, None]
    assert torch.equal(torch.isneginf(actual), ~mask.expand_as(actual))
    _compare(
        actual[mask.expand_as(actual)], expected[mask.expand_as(expected)], f"indexer/seed283/h{heads}/logits", 2e-5
    )


@pytest.mark.parametrize(
    "kind,block",
    [("fp4", 32), pytest.param("compressed", 16, marks=requires_e4m3), pytest.param("fp8", 64, marks=requires_e4m3)],
)
def test_quantization_matches_codebook_and_straight_through_gradient(kind: str, block: int) -> None:
    from relax.models.deepseekv41.ops.kernels.fake_quant import fake_quant_fp8_block
    from relax.models.deepseekv41.ops.quant import fake_quant_compressed_kv, fake_quant_fp4

    torch.manual_seed(287)
    x = (torch.randn(2, 37, 512, device="cuda") * 2).bfloat16().requires_grad_()
    with torch.no_grad():
        x[0, 0].zero_()
    rows = x.detach().float().reshape(-1, block)
    amax = rows.abs().amax(-1, keepdim=True)
    if kind == "compressed":
        scale = (amax / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn).float()
    else:
        maximum, floor = (6, 6 * 2**-126) if kind == "fp4" else (448, 1e-4)
        scale = 2 ** torch.ceil(torch.log2(amax.clamp_min(floor) / maximum))
    if kind == "fp8":
        expected = (rows / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
        actual = fake_quant_fp8_block(x, block)
    else:
        magnitudes = (rows / scale).abs().clamp_max(6)
        codebook = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
        distances = (magnitudes[..., None] - codebook).abs()
        # E2M1 round-to-nearest-even resolves ties toward an even code index.
        nearest = distances == distances.amin(-1, keepdim=True)
        odd = torch.arange(8, device="cuda") % 2
        priorities = odd * 8 + torch.arange(8, device="cuda")
        code = torch.where(nearest, priorities, 100).argmin(-1)
        expected = codebook[code] * rows.sign() * scale
        actual = fake_quant_fp4(x) if kind == "fp4" else fake_quant_compressed_kv(x)
    _compare(actual, expected.reshape_as(x).to(x.dtype), f"quant/seed287/{kind}/output", 0.0)
    gradient = torch.randn_like(x)
    actual.backward(gradient)
    _compare(x.grad, gradient, f"quant/seed287/{kind}/ste", 0.0)


def _config(ratios: list[int], cp_size: int, tp_size: int = 1, sequence_parallel: bool = False):
    from megatron.core.transformer.transformer_config import TransformerConfig

    config = TransformerConfig(
        num_layers=len(ratios),
        hidden_size=64,
        num_attention_heads=8,
        ffn_hidden_size=128,
        params_dtype=torch.bfloat16,
        bf16=True,
        normalization="RMSNorm",
        gradient_accumulation_fusion=False,
        tensor_model_parallel_size=tp_size,
        sequence_parallel=sequence_parallel,
        context_parallel_size=cp_size,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    for name, value in dict(
        q_lora_rank=32,
        o_lora_rank=32,
        kv_lora_rank=512,
        qk_pos_emb_head_dim=64,
        o_groups=2,
        csa_window_size=128,
        csa_compress_ratios=ratios,
        v41_kv_source_layer_ids=tuple(i for i, ratio in enumerate(ratios) if ratio and ratio not in ratios[:i]),
        v41_index_source_layer_ids=tuple(i for i, ratio in enumerate(ratios) if ratio),
        dsa_indexer_n_heads=8,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=32,
        v41_candidate_source_layer_id=2 if len(ratios) == 4 else -1,
        v41_candidate_topk_blocks=4,
        v41_candidate_block_size=8,
        original_max_position_embeddings=8192,
        rotary_base=10000.0,
        csa_compress_rotary_base=160000.0,
        rotary_scaling_factor=1.0,
        beta_fast=32.0,
        beta_slow=1.0,
    ).items():
        setattr(config, name, value)
    return config


@requires_e4m3
def test_packed_attention_matches_independent_samples_and_gradients(tmp_path: Path) -> None:
    """Compare packed attention with independent BSHD samples, also under
    torchrun."""
    import torch.distributed as dist

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    init_method = (tmp_path / "rendezvous").as_uri() if world == 1 else "env://"
    if world not in (1, 2, 4):
        raise ValueError("The THD attention regression expects one, two or four GPUs.")
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=init_method, rank=rank, world_size=world, timeout=timedelta(seconds=180)
    )
    try:
        _check_packed_attention(rank, world, (37, 158), 256)
    finally:
        dist.destroy_process_group()


def _check_packed_attention(rank: int, world: int, lengths: tuple[int, int], total: int) -> None:
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from torch.utils.checkpoint import checkpoint

    from relax.models.deepseekv41.attention import DeepSeekV41Attention
    from relax.models.deepseekv41.runtime import V41Runtime
    from relax.models.deepseekv41.thd.layout import ThdLayout

    # Spawned CP workers do not inherit the pytest fixture.
    torch.backends.cuda.matmul.allow_tf32 = False
    parallel_state.initialize_model_parallel(context_parallel_size=world)
    try:
        tp, group = parallel_state.get_tensor_model_parallel_group(), dist.group.WORLD
        torch.manual_seed(331)
        model_parallel_cuda_manual_seed(331)
        ratios = [0, 2, 1, 1, 1]
        configs = [_config(ratios, cp) for cp in (1, world)]
        for config in configs:
            config.v41_index_source_layer_ids = (1, 2, 3)
            config.v41_candidate_source_layer_id = 2
        reference_runtime, candidate_runtime = V41Runtime(), V41Runtime()
        modules = []
        for config, runtime, cp in zip(configs, (reference_runtime, candidate_runtime), (None, group), strict=True):
            modules.append(
                torch.nn.ModuleList(
                    [
                        DeepSeekV41Attention(
                            config,
                            runtime,
                            layer_number=i + 1,
                            pg_collection=ProcessGroupCollection(tp=tp, cp=cp),
                        )
                        for i in range(len(ratios))
                    ]
                ).cuda()
            )
        reference, candidate = modules
        with torch.no_grad():
            for layer in reference:
                layer.core_attention.attn_sink.copy_(torch.linspace(-0.5, 0.5, 8, device="cuda"))
        candidate.load_state_dict(reference.state_dict())
        source = torch.randn(total, 1, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        upstream = torch.randn_like(source) * 0.1
        valid_tokens = sum(lengths)
        upstream[valid_tokens:] = 0
        expected = torch.zeros_like(source)
        expected_grad = torch.zeros_like(source)

        def run(module, runtime, value, metadata=None):
            runtime.reset()
            if metadata is not None:
                runtime.thd_layout = ThdLayout.from_packed_seq_params(
                    metadata, cp_rank=rank, cp_size=world, seqlen_local=value.shape[0]
                )
            for layer in module:
                value = value + layer(value, packed_seq_params=metadata)[0]
            return value

        begin = 0
        for length in lengths:
            sample = source[begin : begin + length].detach().requires_grad_()
            result = run(reference, reference_runtime, sample)
            result.backward(upstream[begin : begin + length])
            expected[begin : begin + length] = result[:length].detach()
            expected_grad[begin : begin + length] = sample.grad[:length]
            begin += length
        metadata = SimpleNamespace(
            qkv_format="thd",
            cu_seqlens_q_cpu=(0, lengths[0], valid_tokens),
            valid_seqlens_q_cpu=lengths,
            cu_seqlens_q_padded_cpu=(0, lengths[0], total),
            num_valid_tokens=valid_tokens,
            cp_partition_mode="contiguous",
        )
        local_valid = torch.arange(total // world, device="cuda") + rank * (total // world) < valid_tokens
        for recompute in (False, True):
            candidate.zero_grad(set_to_none=True)
            local = source.chunk(world)[rank].clone().requires_grad_()
            if recompute:
                actual = checkpoint(run, candidate, candidate_runtime, local, metadata, use_reentrant=True)
            else:
                actual = run(candidate, candidate_runtime, local, metadata)
            actual.backward(upstream.chunk(world)[rank].contiguous())
            prefix = f"thd/cp{world}/total{total}/rank{rank}/recompute{recompute}"
            failures = []

            def compare(value, target, name, tolerance):
                try:
                    _compare(value, target, prefix + "/" + name, tolerance)
                except AssertionError:
                    failures.append(name)

            compare(actual * local_valid[:, None, None], expected.chunk(world)[rank], "output", 0.008)
            compare(local.grad, expected_grad.chunk(world)[rank], "input", 0.02)
            try:
                torch.testing.assert_close(actual[~local_valid], local[~local_valid], atol=0, rtol=0)
            except AssertionError:
                failures.append("padding_output")
            for (name, parameter), (_, reference_parameter) in zip(
                candidate.named_parameters(), reference.named_parameters(), strict=True
            ):
                if not parameter.requires_grad:
                    if parameter.grad is not None:
                        failures.append(name + "/frozen_gradient")
                    continue
                if parameter.grad is None or reference_parameter.grad is None:
                    failures.append(name + "/missing_gradient")
                gradient = (
                    torch.zeros_like(parameter, dtype=torch.float32)
                    if parameter.grad is None
                    else parameter.grad.float().clone()
                )
                dist.all_reduce(gradient, group=group)
                if reference_parameter.grad is not None:
                    compare(gradient, reference_parameter.grad, name, 0.02)
            failed = torch.tensor(bool(failures), device="cuda", dtype=torch.int32)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
            assert not failed.item(), f"{prefix}: failed on this or another rank; local failures={failures}"
    finally:
        parallel_state.destroy_model_parallel()
