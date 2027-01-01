# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise real CUDA copies and graph-owned checkpoint payload lifetimes."""

import gc
import weakref

import pytest
import torch

from relax.models.qwen3_8.checkpoint_offload import CheckpointPrefetchState, _PackedBoundary, checkpoint_input_offload


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA pinned transfer execution")


class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.save_for_backward(value)
        return value.square()

    @staticmethod
    def backward(ctx, grad):
        (value,) = ctx.saved_tensors
        return 2 * value * grad


def branch(x, offset, stream, state, refs, hosts, monkeypatch):
    boundary = (x + offset) * 2
    gpu_ref = weakref.ref(boundary)
    original_init = _PackedBoundary.__init__

    def observed_init(entry, *args):
        original_init(entry, *args)
        refs.append(weakref.ref(entry))
        hosts.extend(weakref.ref(host) for host in entry.chunks)

    with monkeypatch.context() as patch:
        patch.setattr(_PackedBoundary, "__init__", observed_init)
        with checkpoint_input_offload(boundary, stream, state, chunk_bytes=4096):
            output = Square.apply(boundary)
    del boundary
    gc.collect()
    assert gpu_ref() is None, "Pack hook closure retained original GPU boundary"
    return output


@pytest.mark.parametrize(("asynchronous", "prefetch"), [(False, False), (True, False), (True, True)])
def test_real_transfers_retain_graph_and_out_of_order(asynchronous, prefetch, monkeypatch):
    stream = torch.cuda.Stream() if asynchronous else None
    state = CheckpointPrefetchState() if prefetch else None
    refs, hosts = [], []
    x = torch.randn(65536, device="cuda", requires_grad=True)
    outputs = [branch(x, k, stream, state, refs, hosts, monkeypatch) for k in range(3)]
    dy = torch.linspace(-0.2, 0.3, x.numel(), device="cuda")
    wanted = torch.zeros_like(x)
    # Repeat unpack from retained graph, and visit branches outside reverse pack order.
    for index, retain in [(0, True), (2, False), (0, False), (1, False)]:
        outputs[index].backward(dy, retain_graph=retain)
        wanted.add_(8 * (x.detach() + index) * dy)
        torch.testing.assert_close(x.grad, wanted, rtol=1e-6, atol=1e-6)
        if state is not None:
            live = [ref() for ref in state.pending if ref() is not None]
            assert sum(holder.restored is not None for holder in live) <= 1
            del live
    del outputs
    gc.collect()
    torch.cuda.synchronize()
    assert all(ref() is None for ref in refs)
    assert all(ref() is None for ref in hosts)
    if state is not None:
        state.prune()
        assert state.pending == [] and state.prefetched is None


def test_drop_prefetched_branch_and_forward_exception_release_payloads(monkeypatch):
    stream, state = torch.cuda.Stream(), CheckpointPrefetchState()
    refs, hosts = [], []
    x = torch.randn(65536, device="cuda", requires_grad=True)
    abandoned = branch(x, 0, stream, state, refs, hosts, monkeypatch)
    first = branch(x, 1, stream, state, refs, hosts, monkeypatch)
    first.sum().backward()  # Stages its preceding boundary, whose graph is still live.
    assert refs[0]() is not None and refs[0]().restored is not None
    gpu_prefetched = weakref.ref(refs[0]().restored)
    del first, abandoned
    gc.collect()
    torch.cuda.synchronize()
    assert gpu_prefetched() is None
    assert all(ref() is None for ref in refs)
    assert all(ref() is None for ref in hosts)

    def rejected_forward():
        _output = branch(x, 2, stream, state, refs, hosts, monkeypatch)
        raise RuntimeError("deliberately abandon a completed checkpoint forward")

    before = len(refs)
    try:
        rejected_forward()
    except RuntimeError as error:
        assert str(error) == "deliberately abandon a completed checkpoint forward"
    else:
        pytest.fail("Expected the deliberate forward exception")
    assert len(refs) == before + 1
    gc.collect()
    torch.cuda.synchronize()
    state.prune()
    assert all(ref() is None for ref in refs)
    assert all(ref() is None for ref in hosts)
    assert state.pending == [] and state.prefetched is None


def test_offload_preserves_real_megatron_checkpoint_gradients():
    from contextlib import nullcontext

    from megatron.core.tensor_parallel.random import checkpoint, model_parallel_cuda_manual_seed

    model_parallel_cuda_manual_seed(123, tp_rank=0, ep_rank=0, etp_rank=0, force_reset_rng=True)
    torch.manual_seed(712)
    layers = (
        torch.nn.ModuleList(
            [torch.nn.Sequential(torch.nn.Linear(128, 128, bias=False), torch.nn.SiLU()) for _ in range(3)]
        )
        .cuda()
        .bfloat16()
    )
    initial = torch.randn(37, 128, device="cuda", dtype=torch.bfloat16)
    derivative = torch.randn_like(initial)
    results = []
    for enabled in (False, True):
        layers.zero_grad(set_to_none=True)
        inputs = initial.detach().clone().requires_grad_()
        hidden = inputs
        stream, state = torch.cuda.Stream(), CheckpointPrefetchState()
        for layer in layers:
            context = checkpoint_input_offload(hidden, stream, state, chunk_bytes=4096) if enabled else nullcontext()
            with context:
                hidden = checkpoint(layer, False, hidden)
        hidden.backward(derivative)
        results.append([hidden.detach().clone(), inputs.grad.clone(), *(p.grad.clone() for p in layers.parameters())])
    for actual, expected in zip(results[1], results[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_prefetch_stays_with_the_backward_microbatch(monkeypatch):
    stream = torch.cuda.Stream()
    x = torch.randn(65536, device="cuda", requires_grad=True)
    states = [CheckpointPrefetchState(), CheckpointPrefetchState()]
    refs, hosts, outputs = [[], []], [[], []], [[], []]
    for batch in range(2):
        for boundary in range(3):
            outputs[batch].append(branch(x, boundary, stream, states[batch], refs[batch], hosts[batch], monkeypatch))
    # 1F1B: B's forward finishes before A's backward starts.
    for batch in range(2):
        for boundary in reversed(range(3)):
            outputs[batch][boundary].sum().backward()
            if boundary:
                assert refs[batch][boundary - 1]().restored is not None
            if batch == 0:
                assert all(ref().restored is None for ref in refs[1])
    torch.testing.assert_close(x.grad, 48 * (x.detach() + 1), rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize(("entry", "span"), [("core_gpt", 2), ("vl_block", 2), ("vl_block", 1)])
def test_model_checkpoint_entry_offloads_per_forward(tmp_path, monkeypatch, entry, span):
    from datetime import timedelta

    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig

    torch.cuda.set_device(0)
    dist.init_process_group(
        "nccl", init_method=(tmp_path / "core-offload").as_uri(), rank=0, world_size=1, timeout=timedelta(minutes=3)
    )
    parallel_state.initialize_model_parallel()
    model_parallel_cuda_manual_seed(771)
    try:
        config = TransformerConfig(
            num_layers=4,
            hidden_size=128,
            num_attention_heads=4,
            ffn_hidden_size=256,
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            gradient_accumulation_fusion=False,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=span,
        )
        spec = get_gpt_layer_with_transformer_engine_spec()
        if entry == "core_gpt":
            model = GPTModel(
                config, spec, vocab_size=128, max_sequence_length=32, position_embedding_type="rope"
            ).cuda()
        else:
            from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import Qwen3VLTransformerBlock

            model = Qwen3VLTransformerBlock(config, spec).cuda()
        hidden = torch.randn(32, 1, 128, device="cuda", dtype=torch.bfloat16)
        tokens = torch.arange(32, device="cuda").view(1, -1)
        positions = torch.arange(32, device="cuda").view(1, -1)
        from relax.models.qwen3_8 import checkpoint_offload as offload

        original_context = offload.checkpoint_input_offload
        states = []

        def observed_context(hidden, stream, state, **kwargs):
            states.append(state)
            return original_context(hidden, stream, state, **kwargs)

        monkeypatch.setattr(offload, "checkpoint_input_offload", observed_context)
        monkeypatch.setenv("RELAX_QWEN38_CHECKPOINT_ASYNC_D2H", "1")
        monkeypatch.setenv("RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH", "1")
        results = []
        for enabled in (False, True):
            monkeypatch.setenv("RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD", str(int(enabled)))
            model.zero_grad(set_to_none=True)
            if entry == "core_gpt":
                first = model(tokens, positions, attention_mask=None)
                second = model((tokens + 1) % 128, positions, attention_mask=None)
            else:
                first = model(hidden.clone().requires_grad_(), attention_mask=None)
                second = model((hidden + 1).requires_grad_(), attention_mask=None)
            if enabled:
                count = config.num_layers // span
                assert len(states) == 2 * count and states[0] is not states[count]
                assert all(state is states[0] for state in states[:count])
                assert all(state is states[count] for state in states[count:])
                assert all(len(state.pending) == count for state in (states[0], states[count]))
            first.float().square().mean().backward()
            if enabled:
                assert all(ref().restored is None for ref in states[count].pending)
            second.float().square().mean().backward()
            results.append([first.detach(), second.detach(), *(p.grad.clone() for p in model.parameters())])
        for actual, expected in zip(results[1], results[0], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
