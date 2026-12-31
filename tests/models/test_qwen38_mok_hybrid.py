# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Numerical contracts for the FP8 MoK kernels on a single CUDA GPU."""

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires one SM100 or SM103 GPU for mixed E5M2 and E4M3 Tensor Core operations",
)
def test_mok_hybrid_grouped_forward_and_gradients_with_empty_expert() -> None:
    from relax.backends.megatron.fp8 import mok_cast, mok_fc1
    from relax.backends.megatron.fp8.mok_gemm import project, wgrad

    # A zero-length middle segment must skip an expert without shifting scales
    # or writing to its gradient buffer. Powers of two keep the reference exact.
    generator = torch.Generator(device="cuda").manual_seed(356)

    def integers(*shape: int) -> torch.Tensor:
        return torch.randint(-2, 3, shape, device="cuda", generator=generator).float()

    x = integers(768, 128)
    w = integers(3, 256, 128)
    dy = integers(768, 256) * 512  # Exceeds E4M3's representable range.
    xs = torch.tensor([0.5, 2.0, 0.125], device="cuda")
    ws = torch.tensor([0.25, 1.0, 0.5], device="cuda")
    dys = torch.tensor([1 / 512, 1 / 1024, 1 / 256], device="cuda")
    ends = torch.tensor([256, 256, 768], device="cuda", dtype=torch.int32)
    qx = x.to(torch.float8_e4m3fn)
    qw = w.to(torch.float8_e4m3fn)
    qdy = dy.to(torch.float8_e5m2)
    y = project(qx, xs, qw, ws, ends)
    dx = project(qdy, dys, qw, ws, ends, transposed=True)
    # Pre-existing main gradients represent an earlier microbatch.
    grads = tuple(torch.ones_like(weight) for weight in w)
    wgrad(qdy, dys, qx, xs, ends, grads)
    torch.testing.assert_close(grads[1], torch.ones_like(grads[1]), rtol=0, atol=0)
    for i, segment in ((0, slice(0, 256)), (2, slice(256, 768))):
        inp = (x[segment] * xs[i]).requires_grad_()
        weight = (w[i] * ws[i]).requires_grad_()
        expected = torch.nn.functional.linear(inp, weight)
        d_input, d_weight = torch.autograd.grad(expected, (inp, weight), dy[segment] * dys[i])
        torch.testing.assert_close(y[segment], expected.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(dx[segment], d_input.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(grads[i], d_weight + 1, rtol=0, atol=0)

    # A non-power-of-two scale exercises BF16 rounding of gate/up before SwiGLU.
    # Checkpoint forward and recomputation must feed identical E4M3 values and scales to FC2.
    fc1_xs = xs * 0.7
    hidden, inverse = mok_fc1.project(qx, fc1_xs, qw, ws, ends)
    recomputed, scales = mok_cast.swiglu(project(qx, fc1_xs, qw, ws, ends), ends)
    torch.testing.assert_close(hidden.view(torch.uint8), recomputed.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(inverse, scales, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="Requires one SM80 or newer GPU for BF16 SwiGLU gradients and E5M2 packing",
)
def test_mok_dglu_uses_joint_scales_for_each_active_expert() -> None:
    from relax.backends.megatron.fp8 import mok_cast

    # At G=0, SiLU' is 1/2. At G=28, sigmoid rounds to 1 in FP32. The
    # largest derivative changes from the gate column to the up column.
    # The last expert's peak occurs only after the first 1,024-row pass.
    gu = torch.full((1536, 1024), 7, device="cuda", dtype=torch.bfloat16)
    gu[:1280, :512] = 0
    gu[1280:, :512] = 28
    dh = torch.ones((1536, 512), device="cuda", dtype=torch.bfloat16)
    ends = torch.tensor([256, 256, 1536], device="cuda", dtype=torch.int32)
    packed, inverse = mok_cast.swiglu_backward(gu, dh, ends, fuse_dglu=True)
    expected_scales = torch.tensor([3.5 / 57344, 1, 28 / 57344], device="cuda")
    torch.testing.assert_close(inverse, expected_scales, rtol=0, atol=0)
    expected = torch.empty_like(gu, dtype=torch.float32)
    expected[:1280, :512] = 3.5
    expected[:1280, 512:] = 0
    expected[1280:, :512] = 7
    expected[1280:, 512:] = 28
    scales = expected_scales.repeat_interleave(torch.tensor([256, 0, 1280], device="cuda"), output_size=1536)
    torch.testing.assert_close(packed.float() * scales[:, None], expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires one SM100 or SM103 GPU for FP8 MoK epilogue and combine",
)
@pytest.mark.parametrize("hidden,topk,compact", [(2560, 2, False), (2048, 8, True)])
def test_mok_packed_routes_preserve_unweighted_output_for_router_gradients(
    hidden: int, topk: int, compact: bool
) -> None:
    """A zero router probability must still receive the original score gradient."""
    from relax.backends.megatron.fp8 import mok_peer
    from relax.backends.megatron.fp8.mok_gemm import project

    # One nonzero contraction lane makes each 128-column block exactly
    # representable. Different block magnitudes reveal scale or slot mixups.
    device = torch.device("cuda")
    tokens = 256
    values = torch.tensor([448, 224, 112, 56, 28], device=device).repeat(4).repeat_interleave(128).float()[:hidden]
    factors = (-2.0) ** torch.arange(topk, device=device)
    x = torch.zeros(topk * tokens, 128, device=device)
    x[:, 0] = factors.repeat_interleave(tokens)
    w = torch.zeros(topk, hidden, 128, device=device)
    w[:, :, 0] = values
    scale = torch.ones(topk, device=device)
    ends = torch.arange(1, topk + 1, dtype=torch.int32, device=device) * tokens
    slots = torch.arange(topk * tokens, device=device, dtype=torch.int32).view(tokens, topk)
    destinations = slots.T.contiguous().flatten()
    rank = torch.zeros_like(destinations)
    rank[-1] = -1
    width = mok_peer.workspace_width(hidden, topk, ep=8) if compact else hidden
    buffer = torch.empty((tokens, topk, width), device=device, dtype=torch.bfloat16)
    pointers = torch.tensor([buffer.data_ptr()], device=device, dtype=torch.int64)
    project(
        x.to(torch.float8_e4m3fn),
        scale,
        w.to(torch.float8_e4m3fn),
        scale,
        ends,
        peer=(rank, destinations, pointers),
        fp8_peer=True,
    )

    top = torch.arange(topk, device=device, dtype=torch.int32).repeat(tokens, 1)
    top[-1, -1] = -1
    probability = (0.5 ** torch.arange(topk, device=device)).repeat(tokens, 1)
    probability[:, 0] = 0
    routes = (factors[:, None] * values).repeat(tokens, 1, 1)
    routes[-1, -1] = 0
    expected = (routes * probability.unsqueeze(-1)).sum(dim=1).bfloat16()
    logical = hidden if compact else None
    torch.testing.assert_close(mok_peer.combine(buffer, top, probability, hidden=logical), expected, rtol=0, atol=0)
    unweighted = mok_peer.combine(buffer, top, hidden=logical)
    torch.testing.assert_close(unweighted, routes.sum(dim=1).bfloat16(), rtol=0, atol=0)
    saved = mok_peer.snapshot(buffer, top, hidden=logical)
    buffer.zero_()
    dy = torch.ones(hidden, tokens, device=device, dtype=torch.bfloat16).T
    torch.testing.assert_close(mok_peer.router_dot(saved, dy, top, probability), routes.sum(dim=2), rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="Requires one SM89 or newer GPU for Triton E4M3 conversion during dispatch",
)
@pytest.mark.parametrize("ep,hidden,backward", [(2, 512, True), (8, 2048, False), (8, 2048, True)])
def test_mok_direct_dispatch_scales_each_active_expert(ep: int, hidden: int, backward: bool) -> None:
    """Each expert scales X or its probability-weighted dY after dispatch."""
    from types import SimpleNamespace

    from relax.backends.megatron.fp8 import mok_cast, mok_peer

    # Independent allocations on one GPU emulate the peers. Each expert gets
    # 256 slots, including one padded route that must not influence its peak.
    tokens, topk = 256 // ep, ep
    width = hidden
    if ep == 8:
        width = mok_peer.workspace_width(hidden, topk, ep)
        assert width < hidden
    pattern = torch.tensor([448, -112, 28, 0, 56, -14, 0, 7], device="cuda").repeat_interleave(64)
    inputs = pattern.bfloat16().repeat(ep, tokens, hidden // 512)
    inputs *= (2.0 ** torch.arange(ep, device="cuda"))[:, None, None]
    inputs[:, 1::2] *= -1
    weights = torch.tensor([[0.99, 0.01], [0.13, 0.87]], device="cuda")
    probabilities = weights[:, None, :].repeat(ep // 2, tokens, topk // 2) / (topk // 2)
    probabilities[-1, -1] = 1.0
    capacity = topk * 256
    peers = []
    for src in inputs:
        buffer = src.new_empty((tokens, width))
        workspace = SimpleNamespace(
            x_buffer=buffer,
            d_y_buffer=buffer,
            ep_size=ep,
            topk=topk,
            num_local_tokens=tokens,
            hidden_size=hidden,
            schedule_capacity=capacity,
        )
        mok_cast.publish(workspace, src, backward=backward, packed=True, direct=True)
        peers.append(buffer)
    addresses = [buf.data_ptr() for buf in peers]
    pointers = torch.tensor(
        [addresses, addresses, [p.data_ptr() for p in probabilities]], dtype=torch.int64, device="cuda"
    )
    rank = torch.arange(ep, device="cuda", dtype=torch.int32).repeat_interleave(tokens).repeat(topk)
    rank[255::256] = -1
    choice = torch.arange(topk, device="cuda", dtype=torch.int32).repeat_interleave(256)
    slot = topk * torch.arange(tokens, device="cuda", dtype=torch.int32).repeat(ep * topk) + choice
    schedule = SimpleNamespace(peer_rank=rank, peer_token_idx=slot)
    ends = torch.arange(1, topk + 1, dtype=torch.int32, device="cuda") * 256
    data, inverse = mok_cast.gather(
        workspace, schedule, pointers, ends, capacity, backward=backward, packed=True, direct=True
    )

    expected = inputs.float().repeat(topk, 1, 1, 1)
    if backward:
        expected = (expected * probabilities.permute(2, 0, 1).unsqueeze(-1)).bfloat16().float()
    expected[:, -1, -1] = 0
    peak = expected.abs().amax(dim=(1, 2, 3))
    dtype = torch.float8_e5m2 if backward else torch.float8_e4m3fn
    gain = torch.full_like(peak, torch.finfo(dtype).max) / peak
    expected = (expected * gain[:, None, None, None]).to(dtype)
    torch.testing.assert_close(data.float(), expected.reshape_as(data).float(), rtol=0, atol=0)
    torch.testing.assert_close(inverse, torch.ones_like(gain) / gain, rtol=0, atol=0)
