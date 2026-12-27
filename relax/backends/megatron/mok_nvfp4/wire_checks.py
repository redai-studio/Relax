# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Low-overhead per-layer measurement only in qualification steps.

No BF16 weights are recreated.
"""

import torch


def _metrics(st, key, trial, reference):
    # Neither the diagnostic GEMM nor these reductions are part of a measured timing window.
    y = trial.float()
    x = reference.float()
    diff = y - x
    metrics = torch.stack(
        (
            x.square().sum(),
            diff.square().sum(),
            x.abs().amax(),
            diff.abs().amax(),
            ((y == 0) & (x != 0)).float().sum(),
            (x != 0).float().sum(),
        )
    )
    host = torch.empty_like(metrics, device="cpu", pin_memory=True)
    host.copy_(metrics, non_blocking=True)
    st[key] = (torch.cuda.current_stream(y.device).record_event(), host)


def validate_peer(run, a, weights, k, y, *, forward):
    if getattr(run.module, "ddp_nvfp4_compute", False):
        return y

    from mok import ops

    from . import fi_peer
    from .runtime import _fence

    key = "fc2_check" if forward else "dx_check"
    st = run.module._x_replay_stats
    if st["update"] not in (1, 5) or key in st:
        return y
    w = run.w
    previous = run._wire_mode
    _fence(w)
    run._wire_mode = "bf16"
    fi_peer.project(run, a, weights, run.h, k, 3 if forward else 4)
    _fence(w)
    run._wire_mode = previous
    if forward:
        ref = ops.fwd_epilogue(None, w.combine_buffer, w.router_weight_buffer, run.s.top_experts)
    else:
        ref = ops.bwd_epilogue(None, w.d_x_routed_buffer, run.s.top_experts)
    _metrics(st, key, y, ref)
    _fence(w)
    return y


def validate_published(run, dy):
    if getattr(run.module, "ddp_nvfp4_compute", False):
        return
    st = run.module._x_replay_stats
    if st["update"] not in (1, 5) or "dy_check" in st:
        return
    g = run._wire_dy
    mem = run.w.d_y_buffer.reshape(-1)
    nn = dy.numel()
    raw = mem.view(torch.uint8)[:nn].view(torch.float8_e4m3fn).view(-1, g)
    scales = mem[nn // 2 :][: nn // g]
    decoded = (raw.float() * scales.float()[:, None]).bfloat16().view_as(dy)
    _metrics(st, "dy_check", decoded, dy)
