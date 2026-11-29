# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the typed seed, owner comparison and actual EP byte collectives on
CPU."""

import weakref
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist


def _worker(rank, rendezvous):
    from relax.backends.megatron.weight_update import hf_weight_iterator_bridge as bridge
    from relax.backends.megatron.weight_update.delta_export import ShardDeltaExporter
    from relax.backends.megatron.weight_update.quantized_shard_source import QuantizedShardSource
    from relax.backends.megatron.weight_update.shard_snapshot import CudaShardInputs
    from relax.distributed.weight_sync.codec import WireBucket, encode, frame_flushes
    from relax.distributed.weight_sync.config import DeltaSyncConfig
    from relax.utils.types import ParamInfo

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        singleton = [dist.new_group([i]) for i in range(2)][rank]
        source_name = lambda i: f"layer.experts.linear_fc1.weight{i}"
        seed = {source_name(rank): torch.ones((4, 32), dtype=torch.bfloat16)}
        current = {k: v.clone() for k, v in seed.items()}
        # Both raw owners changed, but only owner 1 changes a native storage byte.
        current[source_name(rank)][0, 0] = 2 if rank else 1.25
        invalid = False
        probe_inputs = None

        class Converter:
            def for_snapshot(self):
                return Converter()

            def init_tasks(self):
                pass

            def broadcast_and_apply_configs(self):
                pass

            def combined_source_group(self, name):
                return None

            def convert(self, name, x):
                if probe_inputs is not None:
                    assert all(ref() is None for ref in probe_inputs)
                    probe_inputs.append(weakref.ref(x))
                prefix = f"experts.{name[-1]}"
                w1, w3 = f"{prefix}.w1", f"{prefix}.w3"
                result = [
                    (f"{w1}.weight_packed", x.new_zeros((2, 16), dtype=torch.uint8)),
                    (f"{w3}.weight_packed", x.new_ones((2, 16), dtype=torch.uint8)),
                    (f"{w3}.weight_scale", x[2:4, :1].to(torch.uint8)),
                    (f"{w1}.weight_scale", x[:2, :1].to(torch.uint8)),
                ]
                return result[:-1] if invalid and rank == 1 else result

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(bridge.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
            mp.setattr(bridge.device_module, "synchronize", lambda: None)
            mp.setattr(bridge.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
            mp.setattr(bridge.mpu, "get_expert_model_parallel_group", lambda: dist.group.WORLD)
            mp.setattr(bridge.mpu, "get_expert_model_parallel_world_size", lambda: 2)
            mp.setattr(bridge.mpu, "get_expert_tensor_parallel_group", lambda: singleton)
            mp.setattr(bridge.mpu, "get_expert_tensor_parallel_world_size", lambda: 1)
            ep_payloads = []
            broadcast = dist.broadcast

            def record_broadcast(tensor, *args, **kwargs):
                if tensor.dtype == torch.uint8 and kwargs.get("group") == dist.group.WORLD:
                    ep_payloads.append((kwargs["src"], tensor.nbytes))
                return broadcast(tensor, *args, **kwargs)

            mp.setattr(dist, "broadcast", record_broadcast)
            it = object.__new__(bridge.HfWeightIteratorBridge)
            it.quantization_config = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
            it.args = SimpleNamespace(update_weight_buffer_size=1024)
            it.lora_merge_mode = it.lora_adapter_mode = False
            it._vanilla_key_map = {source_name(rank): source_name(rank)}
            attrs = dict(tensor_model_parallel=True, partition_dim=0, partition_stride=1)
            it._expert_buckets = [
                [ParamInfo(source_name(i), torch.bfloat16, (4, 32), attrs, 256, i) for i in range(2)]
            ]
            it._non_expert_buckets = []
            it._expert_broadcast_caches = [({}, {})]
            it._bridge_converter = Converter()
            config = DeltaSyncConfig(
                stream="test", bucket_bytes=1024, staging_budget_bytes=1024, gpu_budget_bytes=8192
            )
            exporter = ShardDeltaExporter(it, snapshot_budget_bytes=4096, config=config)
            source = exporter.sharded = QuantizedShardSource(it)
            exporter.begin(seed)
            seed_rows = list(exporter.export(_owner_group=dist.group.WORLD))
            exporter.commit()
            assert sum(map(len, seed_rows)) == 8
            ep_payloads.clear()

            def update():
                exporter.begin(current)
                return [
                    (d.name, d.values.view(torch.uint8).tolist())
                    for chunk in exporter.export(_owner_group=dist.group.WORLD, emit=rank == 0)
                    for d in chunk
                ]

            # A failed receiver never advances the acknowledged version. The original
            # exporter requires a complete reseed on retry, then the delta is repeatable.
            expected = (
                [("experts.1.w1.weight_packed", [0] * 32), ("experts.1.w1.weight_scale", [2, 1])] if rank == 0 else []
            )
            assert update() == expected
            assert ep_payloads == [(1, 34)]
            if rank == 0:
                assert source.metrics["owner_compared_native_slots"] == 8
                assert source.metrics["owner_broadcast_native_bytes"] == 34
                assert source.metrics["changed_complete_native_storage_bytes"] == 1
                assert source.metrics["changed_complete_native_storage_words"] == 1
            exporter.abort()
            assert torch.equal(exporter._acknowledged[source_name(rank)], seed[source_name(rank)])
            exporter.begin(seed)
            list(exporter.export(_owner_group=dist.group.WORLD))
            exporter.commit()

            invalid = True
            with pytest.raises(RuntimeError, match="differs from seed directory"):
                update()
            exporter.abort()
            invalid = False
            exporter.begin(seed)
            list(exporter.export(_owner_group=dist.group.WORLD))
            exporter.commit()
            assert update() == expected
            fast = source.metrics.copy()
            exporter.abort()

            own = {source_name(i) for i in range(2)}
            assert source._owner_batches(own, 1024, 8) == []
            assert [len(batch) for batch in source._owner_batches(own, 100, 8192)] == [1, 1]
            probe_inputs = []
            ep_payloads.clear()
            # Both raw inputs differ, but all native bytes still match the acknowledged version.
            rounded = {k: v + 0.125 for k, v in seed.items()}
            before = CudaShardInputs(seed, torch.device("cpu"))
            after = CudaShardInputs(rounded, torch.device("cpu"))
            assert not list(
                source.chunks(
                    after,
                    before,
                    full_names=set(),
                    metadata_group=dist.group.WORLD,
                    device="cpu",
                    max_round_bytes=1024,
                    staging_budget_bytes=1024,
                    gpu_budget_bytes=8192,
                )
            )
            assert ep_payloads == [] and all(ref() is None for ref in probe_inputs)
            assert torch.equal(seed[source_name(rank)], torch.ones((4, 32), dtype=torch.bfloat16))
            probe_inputs = None

            # Interleave the two pairs in the original conversion. Both fast and fallback
            # must let w3 close before w1 and omit w3 when only w1's scale changes.
            source._expert_units.clear()
            slow = [
                (d.name, d.values.view(torch.uint8).tolist())
                for chunk in source.chunks(
                    current,
                    seed,
                    full_names=set(),
                    metadata_group=dist.group.WORLD,
                    device="cpu",
                    max_round_bytes=1024,
                    staging_budget_bytes=1024,
                )
                for d in chunk
            ]
            assert slow == expected
            if rank == 0:
                assert (
                    source.metrics["changed_complete_native_storage_bytes"]
                    == fast["changed_complete_native_storage_bytes"]
                )
                assert source.metrics["owner_broadcast_native_bytes"] == 0

            # Use four independent original buckets. The second input changes in BF16
            # but rounds to the seed; it must not flush partially collected expert pairs.
            shared = "layer.shared.weight7"
            infos = [ParamInfo(source_name(i), torch.bfloat16, (4, 32), attrs, 256, i % 2) for i in range(4)]
            it._expert_buckets = [[info] for info in infos]
            it._expert_broadcast_caches = [({}, {}) for _ in infos]
            it._async_weight_gather = False
            it._non_expert_buckets = [
                [ParamInfo(shared, torch.bfloat16, (4, 32), {"tensor_model_parallel": False}, 256, rank)]
            ]
            keys = [i.name for i in infos if i.src_rank == rank] + [shared]
            it._vanilla_key_map = {k: k for k in keys}
            seed = {k: torch.ones((4, 32), dtype=torch.bfloat16) for k in keys}
            current = {k: v.clone() for k, v in seed.items()}
            for k in keys:
                if k != shared:
                    current[k][::2, 0] = 1.25 if k == source_name(1) else 2
            list(source.seed(seed))
            source.prepare(dist.group.WORLD)

            def owner_frames(limit, gpu_budget):
                ep_payloads.clear()
                chunks = list(
                    source.chunks(
                        current,
                        seed,
                        full_names=set(),
                        metadata_group=dist.group.WORLD,
                        device="cpu",
                        max_round_bytes=limit,
                        staging_budget_bytes=1024,
                        gpu_budget_bytes=gpu_budget,
                    )
                )
                assert ep_payloads == [(0, 68), (0, 68), (1, 68)]
                if rank == 0:
                    assert source.metrics["owner_compared_native_slots"] == 16
                    assert source.metrics["owner_broadcast_native_bytes"] == 204
                    expected_rows = [(d.name, d.values.tolist()) for chunk in chunks for d in chunk]
                    for coalesce in (False, True):
                        wire_limit = min(1024, gpu_budget // 8)
                        bucket = WireBucket(wire_limit, arena_bytes=1024, coalesce=coalesce)
                        raw_frames = [
                            bucket.offer(
                                *encode(
                                    [(d.name, d.shape, d.dtype, d.positions, d.values) for d in chunk],
                                    max_bytes=wire_limit,
                                )
                            )
                            for chunk in chunks
                        ]
                        raw_frames.append(bucket.finish())
                        rows = []
                        for frame in filter(None, raw_frames):
                            for spec, _, values in frame_flushes(*frame):
                                for slot in spec["params"]:
                                    rows.append((slot["name"], values[slot["val_start"] : slot["val_end"]].tolist()))
                        assert rows == expected_rows
                else:
                    assert all(not chunk for chunk in chunks)
                return [[(d.name, d.values.view(torch.uint8).tolist()) for d in chunk] for chunk in chunks]

            # The codec may need 8 alignment bytes per descriptor. Each raw EP batch
            # owns four whole views of one 68-byte slab; charge 100 bytes for planning.
            merged = owner_frames(200, 8192)
            boundary = owner_frames(199, 8192)
            assert len(merged) == 2 and len(boundary) == 3
            assert merged == [boundary[0] + boundary[1], boundary[2]]
            if rank == 0:
                assert [row[0] for row in boundary[1]] == [
                    "experts.2.w3.weight_packed",
                    "experts.2.w3.weight_scale",
                    "experts.2.w1.weight_packed",
                    "experts.2.w1.weight_scale",
                ]
                assert source.metrics["changed_complete_native_storage_bytes"] == 6
            # All raw batches individually fit here. Keeping 2*pending + the live
            # outbound WireBucket would exceed the budget, so keep original yields.
            _, retained, scratch = source._expert_sizes[source_name(0)]
            assert owner_frames(200, retained + scratch + 400) == boundary
            current[shared][::2, 0] = 3
            mixed = owner_frames(400, 8192)
            assert len(mixed) == 3 and mixed[:2] == merged
            if rank == 0:
                assert [row[0] for row in mixed[2]] == [
                    name.replace("experts.2", "experts.7") for name, _ in boundary[1]
                ]
                assert source.metrics["changed_complete_native_storage_bytes"] == 8
    finally:
        dist.destroy_process_group()


def test_owner_expert_groups_and_failure_retry(tmp_path):
    torch.multiprocessing.start_processes(
        _worker, args=((tmp_path / "store").as_uri(),), nprocs=2, start_method="fork"
    )


@pytest.mark.parametrize(
    "rows,cols,weight_dtype,scale_dtype",
    [
        (15625, 1024, torch.uint8, torch.uint8),  # One full 16M-word reference quantizer tile.
        (2048, 4096, torch.int8, getattr(torch, "float8_e8m0fnu", None)),  # DeepSeek original HF pair.
        (3072, 3584, torch.uint8, torch.uint8),  # Kimi original HF pair.
        (1, 32_000_000, torch.uint8, torch.uint8),  # A row may exceed the nominal tile size.
    ],
)
def test_owner_budget_includes_reference_mxfp4_temporaries(rows, cols, weight_dtype, scale_dtype):
    from relax.backends.megatron.weight_update.quantized_shard_source import QuantizedShardSource

    if scale_dtype is None:
        pytest.skip("The requested native scale dtype is unavailable")
    names = ["expert.weight_packed", "expert.weight_scale"]
    info = SimpleNamespace(name="fc", size=rows * cols * 2, dtype=torch.bfloat16)
    src = QuantizedShardSource(SimpleNamespace(_expert_buckets=[[info]]))
    src.signatures = {names[0]: ((rows, cols // 2), weight_dtype), names[1]: ((rows, cols // 32), scale_dtype)}
    src.groups = {"expert": set(names)}
    src.group_by_name = dict.fromkeys(names, "expert")
    src._expert_units["fc"], src._expert_sizes["fc"] = src._mxfp4_source(info, names, weight_dtype, scale_dtype)
    src._expert_sources = {"fc"}
    assert src._owner_batches({"fc"}, 512 << 20, 17 * (1 << 30) + (512 << 20)) == [[info]]
    if rows * cols >= 16_000_000:
        # FP32 whole input, normalized, abs and int64 bucketize codes alone
        # exceed this budget. The old raw-plus-packed estimate admitted this shape.
        assert src._owner_batches({"fc"}, 512 << 20, 256 << 20) == []
    src.signatures[names[1]] = ((rows, cols // 16), scale_dtype)
    assert src._mxfp4_source(info, names, weight_dtype, scale_dtype) is None
