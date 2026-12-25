# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Sleep/wake offload of an FSDP2-sharded module.

These tests exist because the first implementation reassigned ``param.data``,
which is a silent no-op under ``fully_shard``: ``.data`` on a DTensor parameter
returns a fresh alias whose ``_local_tensor`` is a different object, so nothing
reaches the parameter and the offload freed zero bytes. The colocate memory
time-share depends entirely on this working, so it is asserted in bytes, not in
"the call did not raise".

The naive alternative — rebinding ``_local_tensor`` to a CPU tensor — desyncs
FSDP2's ``FSDPParam._sharded_param_data`` (which aliases the same storage) and
makes the forward read stale weights forever, so parity across a sleep is
asserted too.
"""

from __future__ import annotations

import pytest
import torch


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FSDP2 offload")


@pytest.fixture()
def dist_env(tmp_path):
    """Single-rank NCCL process group, torn down after the test."""
    import torch.distributed as dist

    created = not dist.is_initialized()
    if created:
        store = dist.FileStore(str(tmp_path / "rendezvous"), 1)
        dist.init_process_group("nccl", store=store, rank=0, world_size=1)
    try:
        torch.cuda.set_device(0)
        yield
    finally:
        if created:
            dist.destroy_process_group()


class _Block(torch.nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


def _build_sharded(dim: int, blocks: int, seed: int) -> torch.nn.Module:
    from torch.distributed.fsdp import fully_shard

    torch.manual_seed(seed)
    model = torch.nn.Sequential(*[_Block(dim) for _ in range(blocks)]).cuda()
    for block in model:
        fully_shard(block)
    fully_shard(model)
    return model


@requires_cuda
def test_fsdp_offload_frees_sharded_parameter_memory(dist_env):
    """Offload must release the parameter bytes, not merely run."""
    from relax.backends.fsdp.runtime import offload_module_to_cpu, onload_module_to_device

    dim, blocks = 2048, 4
    expected_bytes = blocks * dim * dim * 4  # fp32 weights dominate; bias is noise
    model = _build_sharded(dim, blocks, seed=0)

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    offload_module_to_cpu(model)
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()

    freed = before - after
    assert freed >= expected_bytes * 0.95, f"offload freed only {freed} bytes, expected ~{expected_bytes}"

    onload_module_to_device(model, torch.device("cuda:0"))
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() >= before * 0.95, "onload did not restore the parameter storage"


@requires_cuda
def test_fsdp_offload_roundtrip_preserves_training(dist_env):
    """A sleep/wake cycle mid-training must not perturb the loss trajectory."""
    from relax.backends.fsdp.runtime import offload_module_to_cpu, onload_module_to_device

    dim, blocks, steps, sleep_at = 512, 2, 4, 2
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    batches = [torch.randn(8, dim, device=device) for _ in range(steps)]

    def run(sleep: bool) -> list[float]:
        model = _build_sharded(dim, blocks, seed=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses = []
        for i, x in enumerate(batches):
            if sleep and i == sleep_at:
                offload_module_to_cpu(model)
                onload_module_to_device(model, device)
            loss = model(x).square().mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(float(loss.detach()))
        return losses

    assert run(sleep=False) == run(sleep=True)


@requires_cuda
def test_fsdp_offload_is_idempotent(dist_env):
    """Double offload / double onload must not corrupt weights or double-
    copy."""
    from relax.backends.fsdp.runtime import offload_module_to_cpu, onload_module_to_device

    model = _build_sharded(256, 2, seed=3)
    reference = [p._local_tensor.detach().clone() for p in model.parameters()]

    offload_module_to_cpu(model)
    offload_module_to_cpu(model)
    onload_module_to_device(model, torch.device("cuda:0"))
    onload_module_to_device(model, torch.device("cuda:0"))

    for expected, param in zip(reference, model.parameters(), strict=True):
        assert torch.equal(expected, param._local_tensor)


@requires_cuda
def test_fsdp_offload_deduplicates_shared_storage():
    """Aliased parameters sharing one CUDA storage must survive batched offload
    without double-copying or corrupting the restored values."""
    from relax.backends.fsdp.runtime import offload_module_to_cpu, onload_module_to_device

    class _TiedModule(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            weight = torch.randn(dim, dim, device="cuda")
            self.first = torch.nn.Parameter(weight)
            # Distinct Parameter object aliasing the exact same storage.
            self.second = torch.nn.Parameter(weight.view(dim, dim))

    torch.manual_seed(11)
    module = _TiedModule(1024)
    expected = module.first.detach().clone()
    expected_bytes = expected.numel() * expected.element_size()

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    offload_module_to_cpu(module)
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()

    assert before - after >= expected_bytes * 0.95
    assert hasattr(module.first, "_relax_cpu_data")
    assert hasattr(module.first, "_relax_offload_bytes")
    assert not hasattr(module.second, "_relax_cpu_data")
    assert not hasattr(module.second, "_relax_offload_bytes")
    onload_module_to_device(module, torch.device("cuda:0"))
    assert torch.equal(module.first, expected)
    assert torch.equal(module.second, expected)


@requires_cuda
def test_fsdp_optimizer_offload_frees_memory_and_reuses_pinned_buffers(dist_env):
    """Optimizer offload must genuinely free CUDA VRAM (including reserved
    cache), reuse pinned host buffers with fresh values across sleep cycles,
    and keep default AdamW's 0-D step counter on CPU."""
    from relax.backends.fsdp.runtime import (
        _PIN_MEMORY,
        offload_optimizer_to_cpu,
        onload_optimizer_to_device,
    )

    dim, blocks = 1024, 4
    expected_opt_bytes = 2 * blocks * dim * dim * 4  # fp32 exp_avg + exp_avg_sq
    device = torch.device("cuda:0")
    model = _build_sharded(dim, blocks, seed=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.manual_seed(5)
    model(torch.randn(4, dim, device=device)).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    before_reserved = torch.cuda.memory_reserved()
    offload_optimizer_to_cpu(optimizer)
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    after_reserved = torch.cuda.memory_reserved()

    freed = before - after
    assert freed >= expected_opt_bytes * 0.95, (
        f"optimizer offload freed only {freed} bytes, expected ~{expected_opt_bytes}"
    )
    reserved_freed = before_reserved - after_reserved
    assert reserved_freed >= expected_opt_bytes * 0.5, (
        f"optimizer offload released only {reserved_freed} reserved bytes, expected >= {expected_opt_bytes * 0.5}"
    )

    first_cpu_ptrs = {}
    for param, state in optimizer.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            local = state[key]._local_tensor
            assert local.device.type == "cpu"
            if _PIN_MEMORY:
                assert local.is_pinned()
            first_cpu_ptrs[(id(param), key)] = local.data_ptr()

    # Onload with device without explicit index must still be idempotent and keep step on CPU.
    onload_optimizer_to_device(optimizer, torch.device("cuda"))
    onload_optimizer_to_device(optimizer, device)
    assert {state["step"].device.type for state in optimizer.state.values()} == {"cpu"}
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() >= before * 0.95

    # Run a second optimizer step and verify the reused pinned buffers receive updated values.
    model(torch.randn(4, dim, device=device)).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    expected_step2 = {
        (id(param), key): state[key]._local_tensor.detach().cpu().clone()
        for param, state in optimizer.state.items()
        for key in ("exp_avg", "exp_avg_sq")
    }

    # Second sleep must reuse the exact same pinned host allocations with step-2 contents.
    offload_optimizer_to_cpu(optimizer)
    offload_optimizer_to_cpu(optimizer)  # idempotent
    for param, state in optimizer.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            local = state[key]._local_tensor
            assert local.data_ptr() == first_cpu_ptrs[(id(param), key)]
            assert torch.equal(local, expected_step2[(id(param), key)])

    onload_optimizer_to_device(optimizer, device)
    for param, state in optimizer.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(state[key]._local_tensor.cpu(), expected_step2[(id(param), key)])


@requires_cuda
@pytest.mark.parametrize("foreach", [None, False])
def test_fsdp_optimizer_offload_roundtrip_and_dcp_save_parity(dist_env, tmp_path, foreach):
    """Combined model+optimizer sleep/wake across multiple cycles (exercising
    pinned buffer reuse) and DCP checkpointing while the optimizer is offloaded
    to CPU must match uninterrupted training exactly."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

    from relax.backends.fsdp.runtime import (
        offload_module_to_cpu,
        offload_optimizer_to_cpu,
        onload_module_to_device,
        onload_optimizer_to_device,
    )

    dim, blocks, steps = 256, 2, 4
    sleep_steps = (1, 2)
    save_at = 2
    device = torch.device("cuda:0")
    torch.manual_seed(19)
    batches = [torch.randn(8, dim, device=device) for _ in range(steps)]
    ckpt_dir = str(tmp_path / "ckpt")

    def run(mode: str) -> list[float]:
        model = _build_sharded(dim, blocks, seed=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=foreach)
        losses = []
        for i, x in enumerate(batches):
            if mode == "sleep_and_save" and i in sleep_steps:
                # Mirror _sync_save_and_release: optimizer offloaded to CPU while DCP saves.
                offload_optimizer_to_cpu(optimizer)
                if i == save_at:
                    model_sd, optim_sd = get_state_dict(
                        model,
                        optimizers=optimizer,
                        options=StateDictOptions(cpu_offload=True),
                    )
                    dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=ckpt_dir)
                offload_module_to_cpu(model)
                onload_module_to_device(model, device)
                onload_optimizer_to_device(optimizer, device)
            loss = model(x).square().mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
        return losses

    baseline = run("none")
    slept = run("sleep_and_save")
    assert slept == baseline

    # Resume a fresh FSDP2 model/optimizer from the checkpoint saved while offloaded.
    resumed_model = _build_sharded(dim, blocks, seed=99)
    resumed_opt = torch.optim.AdamW(resumed_model.parameters(), lr=1e-3, foreach=foreach)
    m_sd, o_sd = get_state_dict(resumed_model, optimizers=resumed_opt, options=StateDictOptions())
    loaded = {"model": m_sd, "optim": o_sd}
    dcp.load(loaded, checkpoint_id=ckpt_dir)
    set_state_dict(
        resumed_model,
        optimizers=resumed_opt,
        model_state_dict=loaded["model"],
        optim_state_dict=loaded["optim"],
        options=StateDictOptions(),
    )
    resumed_losses = []
    for x in batches[save_at:]:
        loss = resumed_model(x).square().mean()
        loss.backward()
        resumed_opt.step()
        resumed_opt.zero_grad(set_to_none=True)
        resumed_losses.append(float(loss.detach()))
    assert resumed_losses == baseline[save_at:]


@requires_cuda
@pytest.mark.parametrize("opt_kwargs", [{"capturable": True}, {"fused": True}])
def test_fsdp_optimizer_offload_restores_cuda_step_for_capturable_and_fused(opt_kwargs):
    """Capturable and fused AdamW keep 0-D ``step`` on CUDA; offload/onload
    must restore ``step`` to the target CUDA device so subsequent steps
    succeed and match uninterrupted training."""
    from relax.backends.fsdp.runtime import offload_optimizer_to_cpu, onload_optimizer_to_device

    device = torch.device("cuda:0")
    torch.manual_seed(23)
    batches = [torch.randn(8, 64, device=device) for _ in range(3)]

    def run(sleep: bool) -> list[float]:
        torch.manual_seed(29)
        model = torch.nn.Linear(64, 64, device=device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, **opt_kwargs)
        losses = []
        for i, x in enumerate(batches):
            if sleep and i > 0:
                offload_optimizer_to_cpu(optimizer)
                assert {state["step"].device.type for state in optimizer.state.values()} == {"cpu"}
                onload_optimizer_to_device(optimizer, device)
                assert {state["step"].device for state in optimizer.state.values()} == {device}
            loss = model(x).square().mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
        return losses

    assert run(sleep=True) == run(sleep=False)


@requires_cuda
def test_fsdp_offload_synchronizes_explicit_cuda_device_and_preserves_state_on_oom(monkeypatch):
    """Batched offload/onload must synchronize each staged CUDA device
    explicitly (not via bare ``torch.cuda.synchronize()``) and must not mark
    parameters as offloaded if staging fails partway through."""
    from relax.backends.fsdp.runtime import (
        offload_module_to_cpu,
        offload_optimizer_to_cpu,
        onload_module_to_device,
        onload_optimizer_to_device,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(31)
    model = torch.nn.Linear(64, 64, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.randn(4, 64, device=device)).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    real_sync = torch.cuda.synchronize
    sync_calls: list[tuple] = []

    def spy_sync(*args, **kwargs):
        sync_calls.append(args)
        return real_sync(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "synchronize", spy_sync)

    offload_module_to_cpu(model)
    assert sync_calls == [(device,)]
    sync_calls.clear()

    onload_module_to_device(model, device)
    assert sync_calls == [(device,)]
    sync_calls.clear()

    offload_optimizer_to_cpu(optimizer)
    assert sync_calls == [(device,)]
    sync_calls.clear()

    onload_optimizer_to_device(optimizer, torch.device("cuda"))
    assert sync_calls == [(device,)]

    monkeypatch.undo()

    # Mid-staging allocation failure must leave already-staged parameters unmarked and intact.
    class _TwoParamModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p1 = torch.nn.Parameter(torch.randn(32, 32, device=device))
            self.p2 = torch.nn.Parameter(torch.randn(32, 32, device=device))

    module = _TwoParamModule()
    expected_p1 = module.p1.detach().clone()
    real_empty_like = torch.empty_like
    calls = 0

    def failing_empty_like(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated pinned OOM")
        return real_empty_like(*args, **kwargs)

    monkeypatch.setattr(torch, "empty_like", failing_empty_like)
    with pytest.raises(RuntimeError, match="simulated pinned OOM"):
        offload_module_to_cpu(module)
    monkeypatch.undo()
    torch.cuda.synchronize(device)

    assert not hasattr(module.p1, "_relax_offload_bytes")
    assert module.p1.untyped_storage().size() > 0
    assert torch.equal(module.p1, expected_p1)
