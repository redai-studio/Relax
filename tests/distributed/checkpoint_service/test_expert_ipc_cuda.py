# Copyright (c) 2026 Relax Authors. All Rights Reserved.


"""Physical CUDA IPC bindings and strided copies."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and Triton")
@pytest.mark.parametrize(
    "dtype,bits_dtype",
    [(torch.bfloat16, torch.uint16), (torch.float8_e4m3fn, torch.uint8), (torch.float32, torch.uint32)],
)
def test_batched_copy_preserves_all_bits_and_strided_tail(monkeypatch, dtype, bits_dtype):
    from relax.distributed.checkpoint_service.backends.shard_p2p.rectangle_batch import (
        launch_rectangles,
        rectangle_metadata,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    itemsize = dtype.itemsize
    bits = torch.arange(65536 + 29 * 23, device=device, dtype=torch.int32)
    if itemsize == 4:
        bits = bits * 65537
    bits = bits.to(bits_dtype)
    source = bits.view(dtype)
    dense_bits = torch.zeros(65536, device=device, dtype=bits_dtype)
    tail_bits = torch.full((29 * 19 + 3,), 0x7F, device=device, dtype=bits_dtype)
    targets = {"dense": dense_bits.view(dtype), "tail": tail_bits.view(dtype)}
    writes = [
        dict(
            source_rank=0,
            source="s",
            param="dense",
            rows=1,
            row_bytes=65536 * itemsize,
            src_offset=0,
            dst_offset=0,
            src_stride=65536 * itemsize,
            dst_stride=65536 * itemsize,
        ),
        dict(
            source_rank=0,
            source="s",
            param="tail",
            rows=29,
            row_bytes=17 * itemsize,
            src_offset=(65536 + 2) * itemsize,
            dst_offset=3 * itemsize,
            src_stride=23 * itemsize,
            dst_stride=19 * itemsize,
        ),
    ]
    expected_tail = tail_bits.cpu()
    source_cpu = bits.cpu()
    for row in range(29):
        expected_tail[3 + row * 19 : 3 + row * 19 + 17] = source_cpu[65536 + 2 + row * 23 : 65536 + 2 + row * 23 + 17]
    metadata = []
    try:
        launch_rectangles(rectangle_metadata({(0, "s"): source}, targets, writes), device, metadata)
        torch.cuda.synchronize()
        assert (
            dense_bits.cpu().view(torch.uint8).numpy().tobytes()
            == source_cpu[:65536].view(torch.uint8).numpy().tobytes()
        )
        assert tail_bits.cpu().view(torch.uint8).numpy().tobytes() == expected_tail.view(torch.uint8).numpy().tobytes()
        groups = rectangle_metadata({(0, "s"): source}, targets, writes)
        checks = []
        launch_rectangles(groups, device, metadata, native_checks=checks)
        torch.cuda.synchronize()
        assert checks and not any(check.any().item() for check in checks)
        # Native parity is bitwise, including signed zeros and every NaN bit
        # pattern. A changed final strided element must fail before overwrite.
        tail_bits[3 + 28 * 19 + 16] = 0
        checks = []
        launch_rectangles(groups, device, metadata, native_checks=checks)
        torch.cuda.synchronize()
        assert any(check.any().item() for check in checks)
        from relax.distributed.checkpoint_service.backends.shard_p2p import rectangle_kernel

        monkeypatch.setattr(rectangle_kernel, "launch", lambda *args, **kwargs: None)
        checks = []
        launch_rectangles(groups, device, metadata, native_checks=checks)
        torch.cuda.synchronize()
        assert checks and all(check.all().item() for check in checks)
    finally:
        torch.cuda.synchronize()
        metadata.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires actual CUDA native storage")
def test_packed_host_target_copies_remote_rows_without_overwriting_local_shards():
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote.transport import PersistentPinnedTargets

    target = torch.arange(10, device="cuda", dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    write = dict(id="remote", param="w", dst_offset=2, dst_stride=8, rows=2, row_bytes=4)
    agent = SimpleNamespace(get_reg_descs=lambda values: values, register_memory=lambda descriptors: None)
    pinned = PersistentPinnedTargets(agent, {"w": target}, writes=[write])
    pinned.buffer.view(torch.uint16).copy_(torch.tensor([1, 0x7F81, 0x8000, 0xFFFF], dtype=torch.uint16))
    pinned.copy_to({"w": target})
    expected = torch.tensor([0, 1, 0x7F81, 3, 4, 0x8000, 0xFFFF, 7, 8, 9], dtype=torch.uint16, device="cuda")
    assert torch.equal(target.view(torch.uint16), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires actual CUDA native storage")
@pytest.mark.parametrize("storage_wrapper", ["view", "dlpack"])
@pytest.mark.parametrize("overlap", [False, True])
def test_native_target_physical_aliases_on_cuda(monkeypatch, storage_wrapper, overlap):
    from relax.backends.sglang.shard_p2p_weight_loader import target_shapes
    from relax.distributed.checkpoint_service.backends.shard_p2p import ipc

    geometry = dict(num_experts=1, hidden_size=4, intermediate_size=4, tp_size=2, num_layers=1, source_world_size=1)
    flat = torch.full((7 + 16 + 8,), -3, dtype=torch.bfloat16, device="cuda")
    first = flat.narrow(0, 7, 16).view(1, 4, 4)
    second = flat.narrow(0, 10 if overlap else 23, 8).view(1, 4, 2)
    if storage_wrapper == "dlpack":
        second = torch.from_dlpack(second)
        assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()
    else:
        assert first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
    first_end = first.data_ptr() + first.numel() * first.element_size()
    if overlap:
        assert first.data_ptr() < second.data_ptr() < first_end
        assert second.data_ptr() + second.numel() * second.element_size() <= first_end
    else:
        assert first_end == second.data_ptr()
    prefix = "model.layers.0.mlp.experts."
    parameters = {prefix + "w13_weight": first, prefix + "w2_weight": second}
    writes = [
        dict(
            id=name,
            source_rank=0,
            source=name,
            param=name,
            rows=1,
            row_bytes=value.numel() * 2,
            src_offset=0,
            dst_offset=0,
            src_stride=value.numel() * 2,
            dst_stride=value.numel() * 2,
        )
        for name, value in parameters.items()
    ]
    before = flat.view(torch.uint8).cpu().clone()
    if overlap:
        with pytest.raises(ValueError, match="physically overlap"):
            ipc.validate_targets(writes, parameters, target_shapes(geometry), source_world_size=1)
    else:
        ipc.validate_targets(writes, parameters, target_shapes(geometry), source_world_size=1)
    torch.cuda.synchronize()
    torch.testing.assert_close(flat.view(torch.uint8).cpu(), before, rtol=0, atol=0)
    if not overlap:
        sources = {
            key: torch.arange(1, value.numel() + 1, device=flat.device, dtype=value.dtype).view(1, -1)
            for key, value in parameters.items()
        }
        monkeypatch.setattr(ipc, "import_tensor", lambda payload, device: payload)
        compiled = ipc.CompiledIPC(parameters, writes, geometry, target_shapes=target_shapes(geometry))
        compiled.apply(parameters, {(0, name): value for name, value in sources.items()})
        for name, value in parameters.items():
            torch.testing.assert_close(value.flatten(), sources[name].flatten(), rtol=0, atol=0)
