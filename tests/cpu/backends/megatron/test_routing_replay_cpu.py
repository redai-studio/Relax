# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise the actor’s dense MoE row packing on CPU."""

from types import SimpleNamespace

import pytest
import torch


_NUM_LAYERS = 8
_TOPK = 2
_TOKEN_LENGTHS = [1, 6, 11, 17]
_MICROBATCHES = [[2, 0], [3, 1]]


class _ReplayIterator:
    def __init__(self, data: dict) -> None:
        self.data = data
        self.offset = 0
        self.resets = 0

    def reset(self) -> None:
        self.offset = 0
        self.resets += 1

    def get_next(self, keys: list[str]) -> dict:
        indices = _MICROBATCHES[self.offset]
        self.offset += 1
        return {key: [self.data[key][index] for index in indices] for key in keys}


class _RecordedLayer:
    def __init__(self, layer_id: int) -> None:
        self.layer_id = layer_id
        self.entries = []

    def record(self, top_indices: torch.Tensor) -> None:
        # The actor must finish layout selection without any CUDA allocation.
        assert top_indices.device.type == "cpu"
        self.entries.append(top_indices.clone())


@pytest.fixture
def replay_method(monkeypatch):
    from megatron.core import mpu

    parallel = SimpleNamespace()
    for name in (
        "get_context_parallel_world_size",
        "get_context_parallel_rank",
        "get_tensor_model_parallel_world_size",
        "get_tensor_model_parallel_rank",
    ):
        monkeypatch.setattr(mpu, name, lambda name=name: getattr(parallel, name)())

    from relax.backends.megatron.actor import MegatronTrainRayActor
    from relax.distributed.replay_manager.backend.megatron import RoutingReplay

    monkeypatch.setattr(RoutingReplay, "all_routing_replays", [])
    fill = MegatronTrainRayActor.fill_routing_replay
    return fill, parallel, RoutingReplay


def _run_fill(
    replay_method,
    *,
    dtype: torch.dtype,
    layout: str,
    cp_size: int,
    cp_rank: int,
    tp_size: int,
    tp_rank: int,
    pp_rank: int,
    sequence_parallel: bool,
    virtual_pipeline: bool,
    moe_layer_freq: int | list[int],
) -> list[_RecordedLayer]:
    fill, parallel, registry = replay_method
    parallel.get_context_parallel_world_size = lambda: cp_size
    parallel.get_context_parallel_rank = lambda: cp_rank
    parallel.get_tensor_model_parallel_world_size = lambda: tp_size
    parallel.get_tensor_model_parallel_rank = lambda: tp_rank

    if virtual_pipeline:
        spans = [(2 * pp_rank, 2 * pp_rank + 2), (2 * pp_rank + 4, 2 * pp_rank + 6)]
    else:
        spans = [(4 * pp_rank, 4 * pp_rank + 4)]
    config = SimpleNamespace(num_layers=_NUM_LAYERS, moe_layer_freq=moe_layer_freq, layer_spans=spans)
    models = [SimpleNamespace(module=SimpleNamespace(config=config)) for _ in spans]
    local_moe_layers = [
        layer_id
        for start, end in spans
        for layer_id in range(start, end)
        if (layer_id % moe_layer_freq == 0 if isinstance(moe_layer_freq, int) else bool(moe_layer_freq[layer_id]))
    ]
    records = [_RecordedLayer(layer_id) for layer_id in local_moe_layers]
    for model, (start, end) in zip(models, spans, strict=True):
        modules = [
            SimpleNamespace(layer_number=r.layer_id + 1, routing_replay=r)
            for r in records
            if start <= r.layer_id < end
        ]
        model.modules = lambda modules=modules: iter(modules)
    registry.all_routing_replays = list(reversed(records))
    data = {
        "tokens": [torch.arange(length) for length in _TOKEN_LENGTHS],
        "rollout_routed_experts": [
            torch.arange((length - 1) * _NUM_LAYERS * _TOPK, dtype=dtype).reshape(length - 1, _NUM_LAYERS * _TOPK)
            + sample_id * 1000
            for sample_id, length in enumerate(_TOKEN_LENGTHS)
        ],
    }
    args = SimpleNamespace(
        num_layers=_NUM_LAYERS,
        moe_router_topk=_TOPK,
        num_experts=65536,
        qkv_format="thd",
        is_vl_model=layout == "vl",
        allgather_cp=layout == "allgather",
        sequence_parallel=sequence_parallel,
        data_pad_size_multiplier=4,
        qwen38_sft_mok_packing=False,
    )
    actor = SimpleNamespace(args=args, model=models)
    iterators = [_ReplayIterator(data) for _ in spans]

    fill(actor, iterators, [1, 1], data)

    assert "rollout_routed_experts" not in data
    assert all(iterator.offset == 0 and iterator.resets == 2 for iterator in iterators)
    assert [record.layer_id for record in records] == local_moe_layers
    assert all(len(record.entries) == len(_MICROBATCHES) for record in records)
    return records


@pytest.mark.parametrize(
    "layout,cp_size,tp_size,sequence_parallel",
    [
        pytest.param("zigzag", 1, 1, False, id="no-parallelism"),
        pytest.param("zigzag", 4, 2, False, id="zigzag-cp"),
        pytest.param("zigzag", 4, 2, True, id="zigzag-cp-tp-sp"),
        pytest.param("allgather", 4, 2, False, id="allgather-cp"),
        pytest.param("allgather", 4, 2, True, id="allgather-cp-tp-sp"),
        pytest.param("vl", 4, 2, False, id="vl-per-sample-padding"),
        pytest.param("vl", 4, 2, True, id="vl-cp-tp-sp"),
    ],
)
@pytest.mark.parametrize("virtual_pipeline", [False, True], ids=["pp", "pp-vpp"])
@pytest.mark.parametrize(
    "moe_layer_freq", [2, [0, 1, 0, 1, 1, 0, 0, 1]], ids=["integer-dense-frequency", "explicit-dense-frequency"]
)
def test_fill_routing_replay_cpu_int32_matches_legacy_int64_layout(
    replay_method,
    layout: str,
    cp_size: int,
    tp_size: int,
    sequence_parallel: bool,
    virtual_pipeline: bool,
    moe_layer_freq: int | list[int],
) -> None:
    # Every local CP/TP/PP coordinate sees the same source batch. The actor
    # must select exactly the same token rows and local MoE layers as before.
    for cp_rank in range(cp_size):
        for tp_rank in range(tp_size):
            for pp_rank in range(2):
                options = dict(
                    layout=layout,
                    cp_size=cp_size,
                    cp_rank=cp_rank,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    pp_rank=pp_rank,
                    sequence_parallel=sequence_parallel,
                    virtual_pipeline=virtual_pipeline,
                    moe_layer_freq=moe_layer_freq,
                )
                legacy = _run_fill(replay_method, dtype=torch.int64, **options)
                compact = _run_fill(replay_method, dtype=torch.int32, **options)

                assert [layer.layer_id for layer in compact] == [layer.layer_id for layer in legacy]
                for old_layer, new_layer in zip(legacy, compact, strict=True):
                    for expected, actual in zip(old_layer.entries, new_layer.entries, strict=True):
                        assert expected.dtype == torch.int64
                        assert actual.dtype == torch.int32
                        assert actual.device.type == "cpu"
                        assert torch.equal(actual.to(torch.int64), expected)


def test_bshd_routing_replay_interleaves_samples_in_local_sequence_order(replay_method):
    from relax.backends.megatron.data import DataIterator

    fill, parallel, _ = replay_method
    parallel.get_context_parallel_world_size = lambda: 2
    parallel.get_context_parallel_rank = lambda: 0
    parallel.get_tensor_model_parallel_world_size = lambda: 1
    layer = _RecordedLayer(0)
    router = SimpleNamespace(layer_number=1, routing_replay=layer)
    args = SimpleNamespace(
        qkv_format="bshd",
        allgather_cp=True,
        sequence_parallel=False,
        num_layers=1,
        num_experts=32,
        moe_router_topk=1,
        qwen38_sft_mok_packing=False,
    )
    actor = SimpleNamespace(args=args, model=[SimpleNamespace(modules=lambda: iter([router]))])
    batch = {
        "tokens": [torch.arange(6), torch.arange(3)],
        "rollout_routed_experts": [torch.tensor(ids).view(-1, 1) for ids in ([10, 11, 12, 13, 14], [20, 21])],
        "max_seq_lens": [8, 8],
    }
    fill(actor, [DataIterator(batch, micro_batch_size=2)], [1], batch)
    assert layer.entries[0][:, 0].tolist() == [10, 20, 11, 21, 12, 0, 13, 1]


def test_hybrid_qwen_replay_uses_global_hf_block_columns(replay_method):
    from relax.distributed.replay_manager.backend.megatron import bind_full_moe_batch, local_moe_routers

    _, parallel, _ = replay_method
    parallel.get_context_parallel_world_size = lambda: 1
    parallel.get_context_parallel_rank = lambda: 0
    parallel.get_tensor_model_parallel_world_size = lambda: 1
    args = SimpleNamespace(
        num_layers=8,
        moe_router_topk=1,
        num_experts=32,
        qkv_format="thd",
        allgather_cp=False,
        sequence_parallel=False,
        data_pad_size_multiplier=1,
    )
    # PP rank 1 of PP2/VPP2 has HF blocks 2, 3 in the first chunk and
    # blocks 6, 7 in the next. Core assigns the routers global physical IDs.
    models = []
    stages = [(6, 8), (14, 16)]
    expected_columns = [(2, 3), (6, 7)]
    all_records = []
    for physical_ids, columns in zip(stages, expected_columns, strict=True):
        records = [_RecordedLayer(index) for index in columns]
        all_records.extend(records)
        modules = [
            SimpleNamespace(layer_number=number, routing_replay=record)
            for number, record in zip(physical_ids, records, strict=True)
        ]
        decoder = SimpleNamespace(config=SimpleNamespace(num_layers=16), layer_type_list=["G", "E", "*", "E"])
        models.append(
            SimpleNamespace(
                module=SimpleNamespace(language_model=SimpleNamespace(decoder=decoder)),
                modules=lambda modules=modules: iter(modules),
            )
        )
    routes = torch.arange(16, dtype=torch.int32).reshape(2, 8)
    bindings = list(local_moe_routers(models, args.num_layers))
    bind_full_moe_batch(args, {"rollout_routed_experts": [routes]}, bindings, [torch.arange(3)])

    for record, column in zip(all_records, (2, 3, 6, 7), strict=True):
        [packed] = record.entries
        torch.testing.assert_close(packed[:2, 0], routes[:, column])


@pytest.mark.parametrize(
    ("decoder_layers", "pattern", "physical_numbers", "route_columns"),
    [
        (86, "WECEHE", (2, 4, 6), (0, 1, 2)),
        (86, "HEWECEHEWE", (78, 80, 82, 84, 86), (38, 39, 40, 41, 42)),
        (43, "", (39, 40, 41, 42, 43), (38, 39, 40, 41, 42)),
    ],
)
def test_dsv4_replay_binds_rollout_columns_on_each_pipeline_stage(
    replay_method, decoder_layers, pattern, physical_numbers, route_columns
):
    from relax.distributed.replay_manager.backend.megatron import bind_full_moe_batch, local_moe_routers

    _, parallel, _ = replay_method
    parallel.get_context_parallel_world_size = lambda: 1
    parallel.get_context_parallel_rank = lambda: 0
    parallel.get_tensor_model_parallel_world_size = lambda: 1
    args = SimpleNamespace(
        num_layers=43,
        moe_router_topk=1,
        num_experts=128,
        qkv_format="thd",
        allgather_cp=False,
        sequence_parallel=False,
        data_pad_size_multiplier=1,
        qwen38_sft_mok_packing=False,
    )
    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    model.decoder.config = SimpleNamespace(num_layers=decoder_layers, experimental_attention_variant="dsv4_hybrid")
    if pattern:
        model.decoder.layer_type_list = list(pattern)
    routers = []
    for index, number in enumerate(physical_numbers):
        router = torch.nn.Module()
        router.layer_number = number
        router.routing_replay = _RecordedLayer(number)
        model.decoder.add_module(f"router{index}", router)
        routers.append(router)
    model.mtp = torch.nn.Module()
    model.mtp.layer_number = 2
    model.mtp.is_mtp_layer = True
    model.mtp.routing_replay = _RecordedLayer(2)

    # Every rollout column has distinct expert IDs, so even a silently
    # in-range physical offset on PP rank 0 produces the wrong expert IDs.
    routes = torch.arange(86, dtype=torch.int32).reshape(2, 43)
    bindings = list(local_moe_routers([model], args.num_layers))
    bind_full_moe_batch(args, {"rollout_routed_experts": [routes]}, bindings, [torch.arange(3)])

    for router, column in zip(routers, route_columns, strict=True):
        [packed] = router.routing_replay.entries
        torch.testing.assert_close(packed[:2, 0], routes[:, column])
    assert model.mtp.routing_replay.entries == []


@pytest.mark.parametrize("cli_num_layers", [45, 90])
def test_glm53_flash_replay_binds_rollout_columns_with_dense_prefix(replay_method, cli_num_layers):
    from relax.distributed.replay_manager.backend.megatron import (
        _moe_capture_layers,
        _moe_layout,
        bind_full_moe_batch,
        local_moe_routers,
    )

    _, parallel, _ = replay_method
    parallel.get_context_parallel_world_size = lambda: 1
    parallel.get_context_parallel_rank = lambda: 0
    parallel.get_tensor_model_parallel_world_size = lambda: 1
    args = SimpleNamespace(
        num_layers=cli_num_layers,
        moe_router_topk=2,
        num_experts=288,
        qkv_format="thd",
        allgather_cp=False,
        sequence_parallel=False,
        data_pad_size_multiplier=1,
        qwen38_sft_mok_packing=False,
    )
    # PP0 VPP0 has 3 leading dense layers (K-K-K-) followed by 4 MoE layers (DEKEKEKE):
    # HF blocks 3..6 map to 1-indexed physical sublayers 8, 10, 12, 14.
    # PP3 VPP1 has DEKEKEKEDEKE (HF blocks 39..44 -> physical sublayers 80..90).
    stages = [
        ("K-K-K-DEKEKEKE", (8, 10, 12, 14), (3, 4, 5, 6)),
        ("DEKEKEKEDEKE", (80, 82, 84, 86, 88, 90), (39, 40, 41, 42, 43, 44)),
    ]
    models = []
    expected = []
    for pattern, physical_ids, columns in stages:
        records = [_RecordedLayer(index) for index in columns]
        expected.extend(zip(records, columns, strict=True))
        modules = [
            SimpleNamespace(layer_number=number, routing_replay=record)
            for number, record in zip(physical_ids, records, strict=True)
        ]
        decoder = SimpleNamespace(config=SimpleNamespace(num_layers=90), layer_type_list=list(pattern))
        models.append(
            SimpleNamespace(
                module=SimpleNamespace(language_model=SimpleNamespace(decoder=decoder)),
                modules=lambda modules=modules: iter(modules),
            )
        )
    capture_layers = _moe_capture_layers(args, models)
    assert capture_layers == 45
    routes = torch.arange(2 * 45 * 2, dtype=torch.int32).reshape(2, 45, 2)
    bindings = list(local_moe_routers(models, capture_layers))
    layout = _moe_layout(
        args,
        [(chunk, layer, SimpleNamespace(channel=record)) for chunk, layer, record in bindings],
        capture_layers=capture_layers,
    )
    assert layout.capture_layers == 45
    bind_full_moe_batch(
        args, {"rollout_routed_experts": [routes]}, bindings, [torch.arange(3)], num_layers=capture_layers
    )

    for record, column in expected:
        [packed] = record.entries
        torch.testing.assert_close(packed[:2], routes[:, column])


def test_glm53_flash_full_delivery_decodes_and_enqueues_logical_layers_after_megatron_expansion(
    replay_method,
) -> None:
    import numpy as np
    import pybase64

    from relax.distributed.replay_manager import ReplayConfig, ReplayManager
    from relax.distributed.replay_manager.backend.megatron import (
        _moe_capture_layers,
        bind_full_moe_batch,
        local_moe_routers,
    )
    from relax.distributed.replay_manager.backend.sglang import SGLangProducer
    from relax.utils.arguments import _normalize_routing_replay_model_shape
    from relax.utils.types import Sample

    _, parallel, _ = replay_method
    parallel.get_context_parallel_world_size = lambda: 1
    parallel.get_context_parallel_rank = lambda: 0
    parallel.get_tensor_model_parallel_world_size = lambda: 1

    args = SimpleNamespace(
        train_backend="megatron",
        use_rollout_routing_replay=True,
        routing_replay_num_layers=None,
        routing_replay_topk=None,
        num_layers=45,
        moe_router_topk=8,
        num_experts=288,
        qkv_format="thd",
        allgather_cp=False,
        sequence_parallel=False,
        data_pad_size_multiplier=1,
        qwen38_sft_mok_packing=False,
    )
    # Relax normalizes logical shape BEFORE Megatron validate_args expands
    # args.num_layers from 45 logical HF blocks to 90 physical split-hybrid sublayers.
    _normalize_routing_replay_model_shape(args)
    assert args.routing_replay_num_layers == 45
    args.num_layers = 90

    raw_routes = (np.arange(2 * 45 * 8, dtype=np.int32) % 288).reshape(2, 45, 8)
    meta = {"routed_experts": pybase64.b64encode(raw_routes.tobytes()).decode("ascii")}
    sample = Sample(tokens=[10, 11, 12], response_length=1, loss_mask=[1], status=Sample.Status.COMPLETED)

    manager = ReplayManager(config=ReplayConfig(delivery="full"))
    producer = SGLangProducer(manager, kinds={"moe"})
    producer.accept_response(sample, meta, args)
    assert sample.rollout_routed_experts is not None
    assert sample.rollout_routed_experts.shape == (2, 45, 8)

    fields = manager.build_tq_fields([sample], required_fields=frozenset({"rollout_routed_experts"}), model_args=args)
    enqueued = fields["rollout_routed_experts"][0]
    assert enqueued.shape == (2, 45, 8)

    record = _RecordedLayer(3)
    decoder = SimpleNamespace(config=SimpleNamespace(num_layers=90), layer_type_list=list("K-K-K-DE"))
    model = SimpleNamespace(
        module=SimpleNamespace(language_model=SimpleNamespace(decoder=decoder)),
        modules=lambda: iter([SimpleNamespace(layer_number=8, routing_replay=record)]),
    )
    capture_layers = _moe_capture_layers(args, [model])
    assert capture_layers == 45
    bindings = list(local_moe_routers([model], capture_layers))
    bind_full_moe_batch(
        args,
        {"rollout_routed_experts": [torch.from_numpy(enqueued.copy())]},
        bindings,
        [torch.tensor([10, 11, 12])],
        num_layers=capture_layers,
    )
    [packed] = record.entries
    torch.testing.assert_close(packed[:2], torch.from_numpy(raw_routes[:, 3, :]))
