# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Verify pinned and pageable BF16/FP32 transfers during HDO initialization."""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="HDO BF16 offload requires a CUDA device with BF16 support",
)


def _optimizer(param, *, pin_cpu_grads: bool = True, pin_cpu_params: bool = True):
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    return HybridDeviceOptimizer(
        [param],
        cpu_optimizer_cls=torch.optim.AdamW,
        gpu_optimizer_cls=torch.optim.AdamW,
        param_update_in_fp32=True,
        offload_fraction=1.0,
        pin_cpu_grads=pin_cpu_grads,
        pin_cpu_params=pin_cpu_params,
        overlap_cpu_optimizer_d2h_h2d=True,
        lr=0.01,
        foreach=False,
    )


def _record_copies(monkeypatch, optimizer, step, *, transposed=None):
    # Only count the actual mixed-precision device transfers, excluding local
    # copies made by Adam or the random gradient generator.
    copies = {"d2h": [], "h2d": []}
    original = torch.Tensor.copy_

    def copy_(dst, src, non_blocking=False):
        if dst.is_cuda != src.is_cuda and {dst.dtype, src.dtype} == {torch.float32, torch.bfloat16}:
            cpu, gpu = (src, dst) if dst.is_cuda else (dst, src)
            stream = optimizer._h2d_stream if dst.is_cuda else optimizer._d2h_stream
            assert non_blocking
            assert cpu.is_pinned() == (optimizer.pin_cpu_params if dst.is_cuda else optimizer.pin_cpu_grads)
            assert torch.cuda.current_stream(gpu.device) == stream
            if transposed is not None:
                master = optimizer.gpu_params_map_cpu_copy[transposed]
                assert gpu.stride() == transposed.stride() and not gpu.is_contiguous()
                assert gpu.data_ptr() == (transposed if dst.is_cuda else transposed.grad).data_ptr()
                assert cpu.data_ptr() == (master if dst.is_cuda else master.grad).data_ptr()
            copies["h2d" if dst.is_cuda else "d2h"].append(cpu.numel())
        return original(dst, src, non_blocking=non_blocking)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", copy_)
        step()
    return copies


def _run_dummy(monkeypatch, original, limit, *, pin_cpu_grads: bool = True, pin_cpu_params: bool = True):
    from megatron.core.optimizer.cpu_offloading import hybrid_optimizer as hdo

    param = torch.nn.Parameter(original.clone())
    opt = _optimizer(param, pin_cpu_grads=pin_cpu_grads, pin_cpu_params=pin_cpu_params)
    # On an old image the dummy step still runs, exposing the full-size copy.
    monkeypatch.setattr(hdo, "_DUMMY_COPY_BYTES", limit, raising=False)
    torch.cuda.manual_seed(107)
    transposed = None if original.is_contiguous() else param
    copies = _record_copies(monkeypatch, opt, opt.dummy_step, transposed=transposed)
    actual = param.detach().clone()
    torch.cuda.synchronize()
    assert param.grad is None
    master = opt.gpu_params_map_cpu_copy[param]
    state = opt.state[param]
    assert state["step"].item() == 1
    assert actual.stride() == original.stride()
    torch.testing.assert_close(actual, master.to(device="cuda", dtype=torch.bfloat16), rtol=0, atol=0)
    assert master.grad is not None
    assert master.grad.is_pinned() == pin_cpu_grads
    assert master.is_pinned() == pin_cpu_params
    return copies, {
        "parameter": actual,
        "master": master,
        "gradient": master.grad,
        "exp_avg": state["exp_avg"],
        "exp_avg_sq": state["exp_avg_sq"],
        "cuda_rng": torch.cuda.get_rng_state(),
    }


@pytest.mark.parametrize("pin_cpu_grads", [True, False], ids=["pinned-grads", "pageable-grads"])
@pytest.mark.parametrize("pin_cpu_params", [True, False], ids=["pinned-params", "pageable-params"])
def test_bounded_dummy_copy_matches_original(
    monkeypatch: pytest.MonkeyPatch, pin_cpu_grads: bool, pin_cpu_params: bool
) -> None:
    pinning = {"pin_cpu_grads": pin_cpu_grads, "pin_cpu_params": pin_cpu_params}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.cuda.stream(torch.cuda.Stream()):
        original = torch.linspace(-0.5, 0.5, 8195, device="cuda", dtype=torch.bfloat16).reshape(5, -1)
        single, reference = _run_dummy(monkeypatch, original, 512 * 1024**2, **pinning)
        bounded, result = _run_dummy(monkeypatch, original, 16 * 1024, **pinning)

    assert single == {"d2h": [8195], "h2d": [8195]}
    assert bounded == {"d2h": [4096, 4096, 3], "h2d": [4096, 4096, 3]}
    torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_transposed_dummy_step_preserves_layout_and_values(monkeypatch: pytest.MonkeyPatch) -> None:
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.cuda.stream(torch.cuda.Stream()):
        original = torch.linspace(-0.5, 0.5, 8195, device="cuda", dtype=torch.bfloat16).reshape(5, -1).t()
        assert not original.is_contiguous()
        single, reference = _run_dummy(monkeypatch, original, 512 * 1024**2)
        fallback, result = _run_dummy(monkeypatch, original, 16 * 1024)

    assert single == fallback == {"d2h": [8195], "h2d": [8195]}
    torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_failed_dummy_step_does_not_change_training_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    from megatron.core.optimizer.cpu_offloading import hybrid_optimizer as hdo

    def fail():
        raise RuntimeError("simulated initialization failure")

    monkeypatch.setattr(hdo, "_DUMMY_COPY_BYTES", 16 * 1024, raising=False)
    param = torch.nn.Parameter(torch.ones(8195, device="cuda", dtype=torch.bfloat16))
    opt = _optimizer(param)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), monkeypatch.context() as patch:
        patch.setattr(opt, "step", fail)
        with pytest.raises(RuntimeError, match="simulated initialization failure"):
            opt.dummy_step()
    param.grad = torch.ones_like(param)
    copies = _record_copies(monkeypatch, opt, opt.step)
    torch.cuda.synchronize()
    assert copies == {"d2h": [8195], "h2d": [8195]}
