# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.weight_update.train_offload import _SelectiveOffloadStrategy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA D2H/H2D and real Adam state")
def test_gpu_adam_state_restores_across_serial_and_overlapped_transitions(monkeypatch):
    """Compare three updates with an optimizer that never leaves the GPU."""
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    master = torch.nn.Parameter(torch.arange(16, device="cuda", dtype=torch.float32))
    control = torch.nn.Parameter(master.detach().clone())
    optimizer, expected_optimizer = torch.optim.Adam([master]), torch.optim.Adam([control])
    wrapped = object.__new__(DistributedOptimizer)
    wrapped.config = SimpleNamespace(use_precision_aware_optimizer=False)
    wrapped.optimizer = optimizer
    wrapped.shard_fp32_from_float16_groups = [[master]]
    flat = master.detach().to(torch.bfloat16)
    weight = flat.view(4, 4)
    buffer = SimpleNamespace(param_data=flat, grad_data=torch.zeros_like(flat), param_index_map={weight: (0, 16)})
    model = SimpleNamespace(buffers=[buffer], expert_parallel_buffers=[], modules=lambda: [])
    offloader = _SelectiveOffloadStrategy([model], wrapped, SimpleNamespace(optimizer_cpu_offload=False))
    target = torch.empty_like(weight)
    consumer_stream, consumer_done = torch.cuda.Stream(), torch.cuda.Event()
    release = offloader._release_parameter_storage

    def release_after_readers(buffer):
        assert consumer_done.query() and offloader._cpu_backup_done.query()
        release(buffer)

    monkeypatch.setattr(offloader, "_release_parameter_storage", release_after_readers)
    for step, overlap in enumerate((True, False, True)):
        for parameter in (master, control):
            parameter.grad = torch.full_like(parameter, 0.25 + step)
        optimizer.step()
        expected_optimizer.step()
        with torch.no_grad():
            flat.copy_(master)
        torch.cuda.synchronize()
        assert offloader.validate_optimizer_storage_aliases() is None
        expected = flat.cpu().clone()
        offloader.begin_weight_sync({"weight": weight}, overlap=overlap)
        assert flat.untyped_storage().nbytes() > 0
        if not overlap:
            assert offloader._cpu_backup_done.query()
        assert master.device.type == "cpu"
        assert all(optimizer.state[master][name].device.type == "cpu" for name in ("exp_avg", "exp_avg_sq"))
        # Sender ACK waits only for its own reader. finish_weight_sync must
        # independently wait for the D2H reader before releasing shared storage.
        consumer_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(consumer_stream):
            target.copy_(weight)
            consumer_done.record()
        consumer_done.synchronize()
        snapshot = offloader.finish_weight_sync()
        assert flat.untyped_storage().nbytes() == 0
        assert torch.equal(snapshot["weight"].reshape(-1), expected)
        assert torch.equal(target.cpu().reshape(-1), expected)
        offloader.reload()
        assert torch.equal(flat.cpu(), expected)
        assert torch.equal(master, control)
        assert torch.equal(optimizer.state[master]["step"], expected_optimizer.state[control]["step"])
        for name in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(optimizer.state[master][name], expected_optimizer.state[control][name])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA transfers and FusedAdam")
@pytest.mark.parametrize("optimizer_owns_master", [True, False])
def test_chunked_adam_preserves_partial_offload_across_rollouts(optimizer_owns_master):
    chunked = pytest.importorskip(
        "megatron.core.optimizer.cpu_offloading.chunked_optimizer_state_offload", exc_type=ImportError
    )
    te = pytest.importorskip("transformer_engine.pytorch.optimizers", exc_type=ImportError)
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    dtype = torch.bfloat16 if optimizer_owns_master else torch.float32
    params = [torch.nn.Parameter(torch.linspace(-1, 1, 256, dtype=dtype, device="cuda")) for _ in range(2)]
    controls = [torch.nn.Parameter(p.detach().clone()) for p in params]
    options = dict(master_weights=optimizer_owns_master, store_param_remainders=False, use_decoupled_grad=True)
    inner, reference = te.FusedAdam(params, **options), te.FusedAdam(controls, **options)
    masters = [] if optimizer_owns_master else params
    manager = chunked.ChunkedOptimizerStateOffloader(
        optimizer=inner,
        master_params=masters,
        chunk_size_bytes=4096,
        offload_fraction=0.5,
        state_dtypes=(torch.float32, torch.float32),
    )
    wrapped = object.__new__(DistributedOptimizer)
    wrapped.optimizer = inner
    wrapped.shard_fp32_from_float16_groups = [masters]
    wrapped._optimizer_state_offloader = manager
    strategy = _SelectiveOffloadStrategy(None, wrapped, SimpleNamespace())
    selected, resident = params
    assert manager.is_param_offloaded(selected) and not manager.is_param_offloaded(resident)
    keys = ("exp_avg", "exp_avg_sq", "master_param") if optimizer_owns_master else ("exp_avg", "exp_avg_sq")

    for step in range(2):
        manager.prefetch_master_for_step()
        for i, (param, control) in enumerate(zip(params, controls, strict=True)):
            param.decoupled_grad = torch.full_like(control, step + 0.25 * (i + 1), dtype=torch.float32)
            control.decoupled_grad = param.decoupled_grad.clone()
        manager.step()
        reference.step()
        strategy.offload()
        assert all(inner.state[p][key].device.type == "cpu" for p in params for key in keys)
        assert all(master.device.type == "cpu" for master in masters)
        pinned = {key: inner.state[selected][key] for key in keys}
        strategy.reload()
        assert all(t.is_pinned() and inner.state[selected][key] is t for key, t in pinned.items())
        assert all(inner.state[resident][key].is_cuda for key in keys)
        if masters:
            assert selected.is_pinned() and resident.is_cuda
        for param, control in zip(params, controls, strict=True):
            assert torch.equal(param.cpu(), control.cpu())
            for key in keys:
                assert torch.equal(inner.state[param][key].cpu(), reference.state[control][key].cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA D2H from a frozen pipeline stage")
def test_frozen_stage_backs_up_weights_without_ddp_buffers():
    expected = torch.arange(8, dtype=torch.bfloat16)
    weight = torch.nn.Parameter(expected.cuda(), requires_grad=False)
    ddp = SimpleNamespace(buffers=[], expert_parallel_buffers=[])
    offloader = _SelectiveOffloadStrategy([ddp], None, SimpleNamespace(optimizer_cpu_offload=True))

    offloader.begin_weight_sync({"weight": weight}, overlap=True)
    snapshot = offloader.finish_weight_sync()
    torch.testing.assert_close(snapshot["weight"], expected)
    torch.testing.assert_close(weight.cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires resident CUDA parameter and gradient storage")
def test_exported_buffer_aliasing_gradients_is_rejected_before_offload():
    grad = torch.ones(8, device="cuda")
    module = torch.nn.Module()
    module.register_buffer("running_stat", grad[2:6])
    buffer = SimpleNamespace(param_data=torch.zeros_like(grad), grad_data=grad)
    ddp = SimpleNamespace(buffers=[buffer])
    offloader = _SelectiveOffloadStrategy([ddp], None, SimpleNamespace(optimizer_cpu_offload=True))

    with pytest.raises(RuntimeError, match="alias"):
        offloader.begin_weight_sync(dict(module.named_buffers()), overlap=True)

    assert grad.untyped_storage().nbytes() == grad.numel() * grad.element_size()
    torch.testing.assert_close(module.running_stat, torch.ones_like(module.running_stat))
