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
    onload_module_to_device(module, torch.device("cuda:0"))
    assert torch.equal(module.first, expected)
    assert torch.equal(module.second, expected)


@requires_cuda
def test_fsdp_optimizer_offload_frees_memory_and_reuses_pinned_buffers(dist_env):
    """Optimizer offload must genuinely free CUDA VRAM, reuse pinned host
    buffers across sleep cycles, and keep AdamW's 0-D step counter on CPU."""
    from relax.backends.fsdp.runtime import (
        _PIN_MEMORY,
        offload_optimizer_to_cpu,
        onload_optimizer_to_device,
    )

    dim, blocks = 1024, 4
    expected_opt_bytes = 2 * blocks * dim * dim * 4  # fp32 exp_avg + exp_avg_sq
    device = torch.device("cuda:0")
    model = _build_sharded(dim, blocks, seed=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    model(torch.randn(4, dim, device=device)).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    offload_optimizer_to_cpu(optimizer)
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()

    freed = before - after
    assert freed >= expected_opt_bytes * 0.95, (
        f"optimizer offload freed only {freed} bytes, expected ~{expected_opt_bytes}"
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

    # Second sleep must reuse the exact same pinned host allocations.
    offload_optimizer_to_cpu(optimizer)
    offload_optimizer_to_cpu(optimizer)  # idempotent
    for param, state in optimizer.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            assert state[key]._local_tensor.data_ptr() == first_cpu_ptrs[(id(param), key)]


@requires_cuda
def test_fsdp_optimizer_offload_roundtrip_and_dcp_save_parity(dist_env, tmp_path):
    """Combined model+optimizer sleep/wake and DCP checkpointing while the
    optimizer is offloaded to CPU must match uninterrupted training exactly."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

    from relax.backends.fsdp.runtime import (
        offload_module_to_cpu,
        offload_optimizer_to_cpu,
        onload_module_to_device,
        onload_optimizer_to_device,
    )

    dim, blocks, steps, sleep_at = 256, 2, 4, 2
    device = torch.device("cuda:0")
    torch.manual_seed(19)
    batches = [torch.randn(8, dim, device=device) for _ in range(steps)]

    def run(mode: str) -> list[float]:
        model = _build_sharded(dim, blocks, seed=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        losses = []
        for i, x in enumerate(batches):
            if mode == "sleep_and_save" and i == sleep_at:
                # Mirror _sync_save_and_release: optimizer offloaded to CPU while DCP saves.
                offload_optimizer_to_cpu(optimizer)
                model_sd, optim_sd = get_state_dict(
                    model,
                    optimizers=optimizer,
                    options=StateDictOptions(cpu_offload=True),
                )
                dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=str(tmp_path / "ckpt"))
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
    resumed_opt = torch.optim.AdamW(resumed_model.parameters(), lr=1e-3, foreach=False)
    m_sd, o_sd = get_state_dict(resumed_model, optimizers=resumed_opt, options=StateDictOptions())
    loaded = {"model": m_sd, "optim": o_sd}
    dcp.load(loaded, checkpoint_id=str(tmp_path / "ckpt"))
    set_state_dict(
        resumed_model,
        optimizers=resumed_opt,
        model_state_dict=loaded["model"],
        optim_state_dict=loaded["optim"],
        options=StateDictOptions(),
    )
    resumed_losses = []
    for x in batches[sleep_at:]:
        loss = resumed_model(x).square().mean()
        loss.backward()
        resumed_opt.step()
        resumed_opt.zero_grad(set_to_none=True)
        resumed_losses.append(float(loss.detach()))
    assert resumed_losses == baseline[sleep_at:]
