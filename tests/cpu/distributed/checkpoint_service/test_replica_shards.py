# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from relax.distributed.checkpoint_service.backends.shard_p2p.replicas import partition_writes, wire_writes


@pytest.mark.parametrize("transpose", [False, True])
def test_replica_transfer_reconstructs_partial_rows_and_preserves_fallback(monkeypatch, transpose):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_remote import send_remote_shards
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote.transport import BufferedWriter

    expected = torch.arange(60, dtype=torch.bfloat16).view(10, 6)
    # Live sources have nonzero storage offsets, as Megatron flat buffers do.
    sources = {
        str(rank): torch.cat(
            (torch.zeros(8, dtype=torch.bfloat16), expected[:, rank * 3 : (rank + 1) * 3].reshape(-1))
        )[8:]
        for rank in range(2)
    }
    writes = [
        dict(
            id=str(rank),
            param="w",
            source=str(rank),
            source_rank=rank,
            src_offset=0,
            src_stride=6,
            dst_offset=rank * 6,
            dst_stride=12,
            rows=10,
            row_bytes=6,
        )
        for rank in range(2)
    ]
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    layouts, chunks = {"w": dict(nbytes=120)}, []
    fallback = dict(writes[0], id="native", param="native", rows=1)
    plan = wire_writes(writes, {"w": [10, 6]}) if transpose else writes
    with pytest.raises(ValueError, match="equal BF16"):
        partition_writes(plan, layouts, ["w"], 0, 7)
    transferred = 0
    for replica in range(4):
        target = torch.zeros(120, dtype=torch.uint8)
        writer = object.__new__(BufferedWriter)
        writer.agent = SimpleNamespace(
            add_remote_agent=Mock(return_value="peer"),
            remove_remote_agent=Mock(),
            get_xfer_descs=lambda ranges, _memory_type: ranges,
        )
        writer.targets, writer.target_registration_keys = {}, {}
        writer.peer = writer.generation = writer._active_range_batch = None
        writer.failed, writer._retained_failure = False, False
        writer.profile, writer.timeout = {}, 5
        buffer = torch.empty(48, dtype=torch.uint8)
        writer.acquire = lambda: (0, buffer)
        writer.finish = Mock()

        def write_from_descriptors(requests, _sources, _deadline):
            ((source_ranges, target_ranges, peer),) = requests
            assert peer == "peer"
            for (source_ptr, count, _), (target_ptr, length, device_id) in zip(
                source_ranges, target_ranges, strict=True
            ):
                src, dst = source_ptr - buffer.data_ptr(), target_ptr - target.data_ptr()
                assert count == length and device_id == 0
                assert 0 <= src <= buffer.numel() - count and 0 <= dst <= target.numel() - count
                target[dst : dst + count].copy_(buffer[src : src + count])

        writer._transfer_many = write_from_descriptors
        writer.submit_ranges = lambda _, batch, manifests: writer._write_ranges(batch, manifests, Mock())
        partition = partition_writes([*plan, fallback], layouts, ["w"], replica, 4)
        assert partition[-1] == fallback
        partial = partition[:-1]
        assert len({write["id"] for write in partial}) == len(partial)
        transferred += sum(write["rows"] * write["row_bytes"] for write in partial)
        for owner, source in sources.items():
            owned = dict(writes=[write for write in partial if write["source"] == owner], plan_hash="plan")
            tensor = SimpleNamespace(is_cuda=True, dtype=source.dtype, is_contiguous=lambda: True, view=source.view)
            send_remote_shards(
                {owner: tensor},
                {"0": owned},
                {
                    "0": dict(
                        generation="epoch",
                        agent_metadata="YWdlbnQ=",
                        persistent_registration_key="a",
                        gpu_id=0,
                        target_memory_type="VRAM",
                        target_device_id=0,
                        params={"w": dict(address=target.data_ptr(), nbytes=target.numel())},
                    )
                },
                rank=int(owner),
                version=2,
                writer=writer,
            )
        chunks.append(target[replica * 30 : (replica + 1) * 30])
    wire = torch.cat(chunks).view(torch.bfloat16)
    actual = wire.view(6, 10).t() if transpose else wire.view_as(expected)
    assert torch.equal(actual, expected)
    assert transferred == expected.numel() * expected.element_size()
