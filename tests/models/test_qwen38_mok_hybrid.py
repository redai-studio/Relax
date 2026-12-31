# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Numerical contracts for the FP8 MoK kernels on a single Blackwell GPU."""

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
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires one SM100 or SM103 GPU for E5M2 SwiGLU gradient packing",
)
def test_mok_dglu_uses_joint_scales_for_each_active_expert() -> None:
    from relax.backends.megatron.fp8 import mok_cast

    # At G=0, SiLU' is 1/2. At G=28, sigmoid rounds to 1 in FP32. The
    # largest derivative changes from the gate column to the up column.
    gu = torch.full((768, 1024), 7, device="cuda", dtype=torch.bfloat16)
    gu[:256, :512] = 0
    gu[256:, :512] = 28
    dh = torch.ones((768, 512), device="cuda", dtype=torch.bfloat16)
    ends = torch.tensor([256, 256, 768], device="cuda", dtype=torch.int32)
    packed, inverse = mok_cast.swiglu_backward(gu, dh, ends, fuse_dglu=True)
    expected_scales = torch.tensor([3.5 / 57344, 1, 28 / 57344], device="cuda")
    torch.testing.assert_close(inverse, expected_scales, rtol=0, atol=0)
    expected = torch.empty_like(gu, dtype=torch.float32)
    expected[:256, :512] = 3.5
    expected[:256, 512:] = 0
    expected[256:, :512] = 7
    expected[256:, 512:] = 28
    scales = expected_scales.repeat_interleave(torch.tensor([256, 0, 512], device="cuda"), output_size=768)
    torch.testing.assert_close(packed.float() * scales[:, None], expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires one SM100 or SM103 GPU for FP8 MoK epilogue and combine",
)
def test_mok_packed_routes_preserve_unweighted_output_for_router_gradients() -> None:
    """A zero router probability must still receive the original score
    gradient."""
    from relax.backends.megatron.fp8 import mok_peer
    from relax.backends.megatron.fp8.mok_gemm import project

    # One nonzero contraction lane makes each 128-column block exactly
    # representable. Different block magnitudes reveal scale or slot mixups.
    device = torch.device("cuda")
    tokens, hidden = 256, 2560
    values = torch.tensor([448, 224, 112, 56, 28], device=device).repeat(4).repeat_interleave(128).float()
    x = torch.zeros(2 * tokens, 128, device=device)
    x[:tokens, 0] = 1
    x[tokens:, 0] = -2
    w = torch.zeros(2, hidden, 128, device=device)
    w[:, :, 0] = values
    scale = torch.ones(2, device=device)
    ends = torch.tensor([tokens, 2 * tokens], dtype=torch.int32, device=device)
    destinations = torch.arange(2 * tokens, device=device, dtype=torch.int32).view(tokens, 2).T.contiguous().flatten()
    rank = torch.zeros_like(destinations)
    rank[-1] = -1
    buffer = torch.empty((tokens, 2, hidden), device=device, dtype=torch.bfloat16)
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

    top = torch.tensor([0, 1], device=device, dtype=torch.int32).repeat(tokens, 1)
    top[-1, 1] = -1
    probability = torch.tensor([0.0, 0.5], device=device).repeat(tokens, 1)
    routes = torch.stack([values, -2 * values]).repeat(tokens, 1, 1)
    routes[-1, 1] = 0
    expected = (routes * probability.unsqueeze(-1)).sum(dim=1).bfloat16()
    torch.testing.assert_close(mok_peer.combine(buffer, top, probability), expected, rtol=0, atol=0)
    torch.testing.assert_close(mok_peer.combine(buffer, top), routes.sum(dim=1).bfloat16(), rtol=0, atol=0)
    saved = mok_peer.snapshot(buffer, top)
    buffer.zero_()
    dy = torch.ones(hidden, tokens, device=device, dtype=torch.bfloat16).T
    torch.testing.assert_close(mok_peer.router_dot(saved, dy, top, probability), routes.sum(dim=2), rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires one SM100 or SM103 GPU for the direct E4M3 to E5M2 dispatch path",
)
def test_mok_direct_dispatch_scales_the_weighted_gradient_per_expert() -> None:
    """A token's unweighted peak cannot serve both of its expert routes."""
    from types import SimpleNamespace

    from relax.backends.megatron.fp8 import mok_cast

    # Two independent allocations on one GPU exercise peer offsets. The FP8
    # payloads for both halves are exact with different power-of-two scales.
    tokens, width = 128, 512
    pattern = torch.tensor([448, -112, 28, 0, 56, -14, 0, 7], device="cuda").repeat_interleave(64)
    dy = pattern.bfloat16().repeat(2, tokens, 1)
    dy[1] *= 2
    probabilities = torch.tensor([[0.99, 0.01], [0.13, 0.87]], device="cuda").repeat_interleave(tokens, 0)
    probabilities = probabilities.view(2, tokens, 2)
    probabilities[1, -1] = 1.0
    peers = []
    for src in dy:
        workspace = SimpleNamespace(
            d_y_buffer=torch.empty_like(src),
            ep_size=2,
            topk=2,
            num_local_tokens=tokens,
            hidden_size=width,
            schedule_capacity=512,
        )
        mok_cast.publish(workspace, src, backward=True, packed=True, direct=True)
        peers.append(workspace.d_y_buffer)
    pointers = torch.tensor(
        [[0, 0], [buf.data_ptr() for buf in peers], [p.data_ptr() for p in probabilities]],
        dtype=torch.int64,
        device="cuda",
    )
    rank = torch.arange(2, device="cuda", dtype=torch.int32).repeat_interleave(tokens).repeat(2)
    rank[255::256] = -1
    choice = torch.arange(2, device="cuda", dtype=torch.int32).repeat_interleave(256)
    slot = 2 * torch.arange(tokens, device="cuda", dtype=torch.int32).repeat(4) + choice
    schedule = SimpleNamespace(peer_rank=rank, peer_token_idx=slot)
    ends = torch.tensor([256, 512], dtype=torch.int32, device="cuda")
    data, inverse = mok_cast.gather(workspace, schedule, pointers, ends, 512, backward=True, packed=True, direct=True)

    weighted = (dy.float().unsqueeze(0) * probabilities.permute(2, 0, 1).unsqueeze(-1)).bfloat16().float()
    weighted[:, 1, -1] = 0
    peak = weighted.abs().amax(dim=(1, 2, 3))
    gain = torch.full_like(peak, torch.finfo(torch.float8_e5m2).max) / peak
    expected = (weighted * gain[:, None, None, None]).to(torch.float8_e5m2)
    torch.testing.assert_close(data.float(), expected.reshape_as(data).float(), rtol=0, atol=0)
    torch.testing.assert_close(inverse, torch.ones_like(gain) / gain, rtol=0, atol=0)
