# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


def _score(logits, labels, start):
    vocab = logits.shape[1]
    local = labels - start
    target = logits.gather(1, local.clamp(0, vocab - 1)[:, None]).squeeze(-1).float()
    target = target.masked_fill((local < 0) | (local >= vocab), 0)
    return torch.stack((logits.float().logsumexp(dim=-1), target))


def _dlogits(logits, labels, lse, upstream, columns, offset):
    with torch.no_grad():
        delta = (logits.float() - lse[:, None]).exp() - (labels[:, None] == (columns + offset)[None, :]).to(
            torch.float32
        )
        return (delta * upstream[:, None]).masked_fill(labels[:, None] == -100, 0).to(logits.dtype)


@triton.jit
def _set_graph_input(pointer, logits):
    tl.store(pointer, logits.to(tl.uint64))


@triton.jit
def _graph_gradient(pointer, labels, lse, upstream, start, result, VOCAB: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    idx = row * VOCAB + cols
    logits = tl.load(pointer).to(tl.pointer_type(tl.bfloat16))
    z = tl.load(logits + idx, cols < VOCAB, other=0).to(tl.float32)
    target = tl.load(labels + row)
    normalizer = tl.load(lse + row)
    grad = tl.load(upstream + row)
    offset = tl.load(start)
    delta = tl.exp(z - normalizer) - (target == cols + offset).to(tl.float32)
    tl.store(result + idx, tl.where(target == -100, 0.0, grad * delta), cols < VOCAB)


def chunk_rows(default, level):
    # A larger graph bucket amortizes TP communication and FP32 wgrad updates.
    return max(default, min(default * 4, 4096)) if level == 4 else default


@torch.no_grad()
def build(weight, rows, level):
    """Compile the shard-local CE math and optionally capture its backward."""
    device = weight.device
    vocab = weight.shape[0]
    from torch._dynamo.backends.registry import lookup_backend

    counts = {"compiled_forward": 0, "compiled_backward": 0, "graph_backward": 0, "fallback": 0}

    def compile_region(fn, counter):
        def backend(graph, inputs):
            compiled = lookup_backend("inductor")(graph, inputs, config_patches={"triton.cudagraphs": False})

            def invoke(*args):
                counts[counter] += 1
                return compiled(*args)

            return invoke

        return torch.compile(fn, fullgraph=True, dynamic=True, backend=backend)

    score = compile_region(_score, "compiled_forward")
    gradient = compile_region(_dlogits, "compiled_backward")
    columns = torch.arange(vocab, device=device, dtype=torch.long)
    scratch = torch.zeros((rows, vocab), device=device, dtype=weight.dtype)
    labels = torch.arange(rows, device=device, dtype=torch.long)
    start = torch.zeros((), device=device, dtype=torch.long)
    lse = torch.full((rows,), float(vocab), device=device).log()
    upstream = torch.ones_like(lse)

    for n in (rows, max(2, rows // 2)):
        got = score(scratch[:n], labels[:n], start)
        expect = _score(scratch[:n], labels[:n], start)
        torch.testing.assert_close(got, expect)
        torch.testing.assert_close(
            gradient(scratch[:n], labels[:n], lse[:n], upstream[:n], columns, start),
            _dlogits(scratch[:n], labels[:n], lse[:n], upstream[:n], columns, start),
        )

    graph = None
    caller = torch.cuda.current_stream(device)
    if level == 4:
        if weight.dtype != torch.bfloat16:
            raise ValueError("Graph-backed linear CE requires BF16 head weights")
        logits_pointer = torch.empty((), dtype=torch.uint64, device=device)
        static_gradient = torch.empty_like(scratch)
        grid = (rows, triton.cdiv(vocab, 4096))

        def launch_graph_kernel():
            _graph_gradient[grid](logits_pointer, labels, lse, upstream, start, static_gradient, vocab, 4096)

        _set_graph_input[(1,)](logits_pointer, scratch)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            for _ in range(3):
                launch_graph_kernel()
        caller.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch_graph_kernel()
        graph.replay()
        torch.testing.assert_close(static_gradient, _dlogits(scratch, labels, lse, upstream, columns, start))

    for name in counts:
        counts[name] = 0
    del scratch
    if level == 3:
        del labels, lse, upstream, start

    def backward_gradient(logits, targets, normalizer, grad, offset):
        if graph is not None and logits.shape[0] == rows and torch.cuda.current_stream(device) == caller:
            _set_graph_input[(1,)](logits_pointer, logits)
            labels.copy_(targets)
            lse.copy_(normalizer)
            upstream.copy_(grad)
            start.copy_(offset)
            graph.replay()
            counts["graph_backward"] += 1
            return static_gradient
        if graph is not None:
            counts["fallback"] += 1
        return gradient(logits, targets, normalizer, grad, columns, offset)

    class LinearCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, resident_weight, targets, group, accumulate):
            from megatron.core.utils import ensure_params_ready

            ensure_params_ready([resident_weight])
            x = hidden.reshape(-1, resident_weight.shape[-1]).to(resident_weight.dtype).contiguous()
            targets = targets.reshape(-1).contiguous()
            rank = dist.get_rank(group) if group is not None else 0
            size = dist.get_world_size(group) if group is not None else 1
            offset = columns[0] + rank * vocab
            logits = x @ resident_weight.T
            local = score(logits, targets, offset)
            if size > 1:
                gathered = torch.empty((size * 2, x.shape[0]), device=device, dtype=torch.float32)
                dist.all_gather_into_tensor(gathered, local.contiguous(), group=group)
                shards = gathered.view(size, 2, x.shape[0])
                global_lse = shards[:, 0].logsumexp(dim=0)
                target = shards[:, 1].sum(dim=0)
            else:
                global_lse, target = local.unbind(0)
            ctx.save_for_backward(x, targets, global_lse, logits)
            ctx.weight = resident_weight
            ctx.group, ctx.size, ctx.rank = group, size, rank
            ctx.accumulate = accumulate
            ctx.hidden_shape, ctx.hidden_dtype = hidden.shape, hidden.dtype
            return (global_lse - target).masked_fill(targets == -100, 0).reshape(hidden.shape[:-1])

        @staticmethod
        @once_differentiable
        def backward(ctx, grad):
            x, targets, normalizer, logits = ctx.saved_tensors
            weight_ref = ctx.weight
            offset = columns[0] + ctx.rank * vocab
            d = backward_gradient(logits, targets, normalizer, grad.reshape(-1).float().contiguous(), offset)
            dx = dw = reduction = None
            if ctx.needs_input_grad[0]:
                dx = d @ weight_ref
                if ctx.size > 1:
                    reduction = dist.all_reduce(dx, group=ctx.group, async_op=True)
            if ctx.needs_input_grad[1]:
                if ctx.accumulate:
                    from megatron.core.tensor_parallel.layers import fused_weight_gradient_mlp_cuda

                    fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(x, d, weight_ref.main_grad)
                    if hasattr(weight_ref, "grad_added_to_main_grad"):
                        dw = (
                            torch.zeros_like(weight_ref)
                            if getattr(weight_ref, "zero_out_wgrad", False)
                            else torch.empty_like(weight_ref)
                        )
                        weight_ref.grad_added_to_main_grad = True
                else:
                    dw = d.T @ x
            if reduction is not None:
                reduction.wait()
            if dx is not None:
                dx = dx.reshape(ctx.hidden_shape).to(ctx.hidden_dtype)
            return dx, dw, None, None, None

    def run(hidden, resident_weight, labels, group, *, temperature, accumulate):
        if temperature != 1.0:
            raise ValueError("Linear CE region requires unit temperature")
        return LinearCE.apply(hidden, resident_weight, labels, group, accumulate)

    def evidence():
        backward_count = counts["compiled_backward"] if level == 3 else counts["graph_backward"]
        return {"executed": counts["compiled_forward"] > 0 and backward_count > 0, **counts}

    return run, evidence
