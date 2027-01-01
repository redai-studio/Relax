# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU / Gloo tests for trainable PLE shard streaming & reassembly."""

from __future__ import annotations

import queue as queue_mod
import time
import traceback
from contextlib import ExitStack
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.backends.megatron.weight_update.delta_weight_sync.source import BridgeShardSource
from relax.backends.sglang.delta_weight_sync.delta_loader import _get_state, control, encode_command
from relax.backends.sglang.delta_weight_sync.nan_mask import apply_flush
from relax.distributed.delta_weight_sync.codec import DeltaWeight, encode, frame_flushes


class _RecordingPLEModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("anchor", torch.zeros(1, dtype=torch.bfloat16))
        self.calls: list[list[tuple[str, torch.Tensor]]] = []

    def load_weights(self, weights):
        self.calls.append([(name, t.clone()) for name, t in weights])


def test_chunked_dense_encode_and_receiver_reassembly():
    model = _RecordingPLEModel()
    full_shard = torch.arange(24, dtype=torch.bfloat16).view(4, 6)
    flat = full_shard.reshape(-1)
    reassembly: dict[str, tuple[torch.Tensor, int]] = {}

    for lo in (0, 8, 16):
        w = DeltaWeight("model.ple.0.weight", (4, 6), torch.bfloat16, None, flat[lo : lo + 8], slice_start=lo)
        directory, raw = encode([w], max_bytes=256)
        spec, pos, vals = next(frame_flushes(directory, raw))
        apply_flush(model, spec, pos, vals, reassembly=reassembly)
        if lo < 16:
            assert not model.calls and "model.ple.0.weight" in reassembly

    assert reassembly == {} and len(model.calls) == 1
    got_name, got_tensor = model.calls[0][0]
    assert got_name == "model.ple.0.weight" and tuple(got_tensor.shape) == (4, 6)
    assert torch.equal(got_tensor, full_shard)

    bad = DeltaWeight("model.ple.1.weight", (4, 6), torch.bfloat16, None, flat[8:16], slice_start=8)
    bad_dir, bad_raw = encode([bad], max_bytes=256)
    bad_spec, bad_pos, bad_vals = next(frame_flushes(bad_dir, bad_raw))
    with pytest.raises(RuntimeError, match="Out-of-order dense slice"):
        apply_flush(model, bad_spec, bad_pos, bad_vals, reassembly={})

    control(model, encode_command("begin", {"version": "2", "seed": False, "base": None, "verify": False}))
    state = _get_state(model)
    assert state.active is not None
    state.active.reassembly["model.ple.2.weight"] = (torch.zeros((4, 6), dtype=torch.bfloat16), 8)
    with pytest.raises(RuntimeError, match="Incomplete reassembled tensors at finalize"):
        control(
            model, encode_command("finalize", {"version": "2", "frames": 0, "schema_digest": "", "schema_count": 0})
        )


def test_frozen_shards_excludes_trainable_ple_and_large_dense_stays_unsliced():
    class PLENGramEmbeddingMapping:
        pass

    class _Chunk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ple = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16))
            self.linear = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16))

    chunk = _Chunk()
    converter = SimpleNamespace(
        _bridge_task_map={
            "ple": SimpleNamespace(mapping=PLENGramEmbeddingMapping(), param_weight=chunk.ple),
            "linear": SimpleNamespace(mapping=object(), param_weight=chunk.linear),
        }
    )
    src = BridgeShardSource(
        iterator=SimpleNamespace(
            model=[chunk],
            host_ple_sources={},
            _vanilla_key_map={},
            _bridge_converter=converter,
            _hf_weight_fusion_groups=(),
        )
    )
    assert src.frozen_shards() == {"vp_stages.0.ple"}

    medium = torch.ones((16, 32), dtype=torch.bfloat16)
    huge = torch.ones((64, 32), dtype=torch.bfloat16)
    chunks = list(src.dense_chunks([("embed.weight", medium), ("huge.weight", huge)], max_bytes=512))
    assert [(len(b), b[0].name, b[0].slice_start) for b in chunks] == [
        (1, "embed.weight", None),
        (1, "huge.weight", None),
    ]


_OOM_FAIL_MODES = ("recv_alloc", "device_copy", "rep_count", "rep_isfinite")


def _run_trainable_ple_e2e_scenario(rank: int) -> tuple[int, int, list[str]]:
    from megatron.core import parallel_state as mpu

    from relax.backends.sglang.delta_weight_sync.verify import InstalledWeightVerifier

    gloo = dist.new_group(backend="gloo")
    ple_name = "decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    local_ple = torch.arange(32, dtype=torch.bfloat16).view(4, 8) + 2.0
    ordinary_w = torch.ones((2, 2), dtype=torch.bfloat16)

    class PLENGramEmbeddingMapping:
        pass

    class _Chunk(torch.nn.Module):
        def __init__(self, has_ple: bool) -> None:
            super().__init__()
            self.linear = torch.nn.Parameter(ordinary_w.clone())
            if has_ple:
                self.ple = torch.nn.Parameter(local_ple.clone())

    chunk = _Chunk(has_ple=(rank == 1))

    class _FakeConverter:
        def __init__(self) -> None:
            self._bridge_task_map = (
                {
                    ple_name: SimpleNamespace(
                        global_param_name=ple_name, mapping=PLENGramEmbeddingMapping(), param_weight=chunk.ple
                    )
                }
                if rank == 1
                else {}
            )

        def init_tasks(self) -> None:
            return None

        def ple_shard_count(self, name: str) -> int:
            assert name == ple_name
            return 2

        def iter_ple_shards(self, name: str, local_rows: torch.Tensor, *, all_pp_stages: bool = False):
            assert name == ple_name and all_pp_stages is False
            yield ("model.ple.shard_0.weight", local_rows[:2].clone())
            yield ("model.ple.shard_1.weight", local_rows[2:].clone())

    class _FakeFilter:
        active = True
        patterns = ()

        def should_skip(self, _name: str) -> bool:
            return False

    seen_native: list[str] = []

    class _FakeIterator:
        def __init__(self) -> None:
            self.model, self.args = [chunk], SimpleNamespace()
            self.param_filter = _FakeFilter()
            self.host_ple_sources, self._vanilla_key_map = {}, {}
            self._bridge_converter = _FakeConverter()

        def get_hf_weight_chunks(self, _shards, *, backup_done=None):
            assert self.param_filter.should_skip(f"module.module.{ple_name}") is True
            assert self.param_filter.should_skip("module.module.decoder.linear.weight") is False
            seen_native.append("linear")
            yield [("model.linear.weight", ordinary_w)]

    with ExitStack() as stack:
        stack.enter_context(patch.object(mpu, "get_pipeline_model_parallel_rank", lambda: rank))
        stack.enter_context(patch.object(mpu, "get_data_parallel_rank", lambda **_kw: 0))
        stack.enter_context(patch.object(mpu, "get_tensor_model_parallel_rank", lambda: 0))

        src = BridgeShardSource(_FakeIterator(), param_filter=_FakeFilter())
        src.ensure_trainable_ple_exports(gloo)
        assert src.ple_exports == [(ple_name, "vp_stages.0.ple" if rank == 1 else None, rank == 1, rank == 1, 1)]
        current = {"vp_stages.0.ple": chunk.ple} if rank == 1 else {}

        # Seed + cross-PP bounded stream (2 shards x 2 slices = 4 non-empty batches)
        src.param_filter_override(active=False)
        assert len(list(src.seed(current))) == 1
        ple_seed = list(
            src.stream_trainable_ple(
                current, metadata_group=gloo, device=torch.device("cpu"), max_bytes=32, record_schema=True
            )
        )
        src.param_filter_override(active=None)
        assert len([b for b in ple_seed if b]) == (4 if rank == 0 else 0)

        # Verify phase skips native PLE broadcast and replays bounded slices with verify=True
        _ = list(src.native_chunks(current))
        ple_verify = list(
            src.stream_trainable_ple(
                current, metadata_group=gloo, device=torch.device("cpu"), max_bytes=32, verify=True
            )
        )
        if rank == 0:

            class _InstallModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.register_buffer("s0", torch.zeros((2, 8), dtype=torch.bfloat16))
                    self.register_buffer("s1", torch.zeros((2, 8), dtype=torch.bfloat16))
                    self.load_calls = 0

                def load_weights(self, weights):
                    self.load_calls += 1
                    for name, t in weights:
                        (self.s0 if name == "model.ple.shard_0.weight" else self.s1).copy_(t)

            model, reassembly = _InstallModel(), {}
            for batch in (b for b in ple_seed if b):
                d, r = encode(batch, max_bytes=128)
                assert not d.get("verify", False)
                apply_flush(model, *next(frame_flushes(d, r)), reassembly=reassembly)
            assert reassembly == {} and model.load_calls == 2
            assert torch.equal(model.s0, local_ple[:2]) and torch.equal(model.s1, local_ple[2:])

            verifier = InstalledWeightVerifier(model)
            for batch in (b for b in ple_verify if b):
                d, r = encode(batch, max_bytes=128)
                assert d.get("verify") is True
                apply_flush(model, *next(frame_flushes(d, r)), reassembly=reassembly)
            assert reassembly == {} and verifier.finish(model) == 64

        # Nonfinite shard and missing local key raise ValueError uniformly on both ranks
        bad_current = {"vp_stages.0.ple": torch.full_like(local_ple, float("nan"))} if rank == 1 else {}
        with pytest.raises(ValueError, match="Nonfinite trainable PLE shard"):
            list(src.stream_trainable_ple(bad_current, metadata_group=gloo, device=torch.device("cpu"), max_bytes=32))

        p = torch.zeros((2, 4), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="No Actor-local weight"):
            src._prepare_trainable_ple(
                [SimpleNamespace(megatron_name=ple_name, param=p)],
                {id(p): "vp_stages.0.ple"} if rank == 0 else {},
                {},
                lambda _t: (0, 0, 0),
                gloo,
            )

        return (rank, len(seen_native), sorted(src.schema.keys()))


def test_trainable_ple_seed_delta_verify_and_cross_pp_stream_gloo(_gloo_two_rank_results):
    res = sorted(_gloo_two_rank_results["e2e"].values())
    expected = ["model.linear.weight", "model.ple.shard_0.weight", "model.ple.shard_1.weight"]
    assert res == [(0, 2, expected), (1, 2, expected)]


def test_frozen_cpu_ple_not_classified_as_trainable_ple_export(monkeypatch):
    from relax.backends.megatron.weight_update.common import is_host_ple_table

    ple_name = "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    assert is_host_ple_table(ple_name) is True

    ple_buf = torch.zeros((4, 2), dtype=torch.bfloat16)

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("ple_buf", ple_buf)

    class PLENGramEmbeddingMapping:
        num_shards = 2

    m = _FakeModel()
    mapping = PLENGramEmbeddingMapping()
    task = SimpleNamespace(global_param_name=ple_name, mapping=mapping, param_weight=ple_buf)
    conv = SimpleNamespace(
        init_tasks=lambda: None,
        _bridge_task_map={ple_name: task},
        _lookup_task=lambda _n: (ple_name, task),
    )
    it = SimpleNamespace(
        args=SimpleNamespace(),
        model=[m],
        _bridge_converter=conv,
        _vanilla_key_map={f"module.module.{ple_name}": "vp_stages.0.ple_buf"},
        host_ple_sources={f"module.module.{ple_name}": ple_name},
    )
    src = BridgeShardSource(it)
    dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        from megatron.core import parallel_state as mpu

        monkeypatch.setattr(mpu, "get_pipeline_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda **_kw: 0)
        monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
        src.ensure_trainable_ple_exports(dist.group.WORLD)
        assert ple_name in src.frozen_rows
        assert src.ple_exports == []
    finally:
        dist.destroy_process_group()


def _run_ple_oom_scenario(rank: int, fail_mode: str) -> tuple[int, str, str, bool]:
    from megatron.core import parallel_state as mpu

    gloo = dist.new_group(backend="gloo")
    ple_name = "decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    local_ple = torch.arange(16, dtype=torch.bfloat16).view(4, 4) + 1.0

    class _DuckPleMapping:
        num_shards = 1
        pp_group = None

        def megatron_to_hf(self, weight, _mod):
            return {"model.ple.shard_0.weight": weight}

    class _Chunk(torch.nn.Module):
        def __init__(self, has_ple: bool) -> None:
            super().__init__()
            if has_ple:
                self.ple = torch.nn.Parameter(local_ple.clone())

    chunk = _Chunk(has_ple=(rank == 1))

    it_closed = [False]

    class _FakeConverter:
        def __init__(self) -> None:
            self._bridge_task_map = (
                {
                    ple_name: SimpleNamespace(
                        global_param_name=ple_name, mapping=_DuckPleMapping(), param_weight=chunk.ple
                    )
                }
                if rank == 1
                else {}
            )

        def init_tasks(self) -> None:
            return None

        def ple_shard_count(self, _name: str) -> int:
            if rank == 1 and fail_mode == "rep_count":
                raise torch.OutOfMemoryError("injected ple_shard_count OOM")
            return 1

        def iter_ple_shards(self, _name: str, local_rows: torch.Tensor, *, all_pp_stages: bool = False):
            try:
                yield ("model.ple.shard_0.weight", local_rows.clone())
            finally:
                it_closed[0] = True

    class _FakeIterator:
        def __init__(self) -> None:
            self.model, self.args = [chunk], SimpleNamespace()
            self.param_filter = SimpleNamespace(active=False, patterns=(), should_skip=lambda _n: False)
            self.host_ple_sources, self._vanilla_key_map = {}, {}
            self._bridge_converter = _FakeConverter()

    with ExitStack() as stack:
        stack.enter_context(patch.object(mpu, "get_pipeline_model_parallel_rank", lambda: rank))
        stack.enter_context(patch.object(mpu, "get_data_parallel_rank", lambda **_kw: 0))
        stack.enter_context(patch.object(mpu, "get_tensor_model_parallel_rank", lambda: 0))
        src = BridgeShardSource(_FakeIterator())
        src.ensure_trainable_ple_exports(gloo)
        current = {"vp_stages.0.ple": chunk.ple} if rank == 1 else {}

        if rank == 0 and fail_mode == "recv_alloc":
            orig_empty = torch.empty

            def fail_recv_empty(*args, **kwargs):
                if args and args[0] == 8 and kwargs.get("dtype") == torch.bfloat16:
                    raise torch.OutOfMemoryError("injected recv_buf OOM")
                return orig_empty(*args, **kwargs)

            stack.enter_context(patch.object(torch, "empty", side_effect=fail_recv_empty))
        elif rank == 0 and fail_mode == "device_copy":
            orig_to = torch.Tensor.to
            calls = [0]

            def fail_device_to(self_t, *args, **kwargs):
                if kwargs.get("copy") is True and self_t.dtype == torch.bfloat16 and self_t.numel() == 8:
                    calls[0] += 1
                    if calls[0] == 1:
                        raise torch.OutOfMemoryError("injected device copy OOM")
                return orig_to(self_t, *args, **kwargs)

            stack.enter_context(patch.object(torch.Tensor, "to", fail_device_to))
        elif rank == 1 and fail_mode == "rep_isfinite":
            stack.enter_context(
                patch.object(torch, "isfinite", side_effect=torch.OutOfMemoryError("injected isfinite OOM"))
            )

        try:
            list(src.stream_trainable_ple(current, metadata_group=gloo, device=torch.device("cpu"), max_bytes=32))
            return (rank, "ok", "", it_closed[0])
        except Exception as exc:
            return (rank, type(exc).__name__, str(exc), it_closed[0])


@pytest.mark.parametrize("fail_mode", _OOM_FAIL_MODES)
def test_trainable_ple_stream_oom_aborts_both_ranks_without_hang(fail_mode, _gloo_two_rank_results):
    res = {r: (ename, msg, closed) for r, ename, msg, closed in _gloo_two_rank_results[f"oom:{fail_mode}"].values()}
    if fail_mode in ("recv_alloc", "device_copy"):
        assert res[0][0] == "OutOfMemoryError"
        assert res[1][0] == "RuntimeError" and "OutOfMemoryError" in res[1][1]
    else:
        assert res[1][0] == "OutOfMemoryError"
        assert res[0][0] == "RuntimeError" and "OutOfMemoryError" in res[0][1]
        if fail_mode == "rep_isfinite":
            assert res[1][2] is True


def _run_tp2_steady_ple_scenario(rank: int) -> tuple[int, bool]:
    from megatron.core import parallel_state as mpu

    from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter

    gloo = dist.new_group(ranks=[0, 1], backend="gloo")
    tp_group = dist.new_group(ranks=[0, 1], backend="gloo")
    ple_name = "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    # Full table is (6, 4); TP rank 0 holds rows 0..2, TP rank 1 holds rows 3..5.
    # 3 HF shards of 2 rows each so shard_1 spans BOTH TP ranks (row 2 from rank 0, row 3 from rank 1).
    full_r1 = torch.arange(24, dtype=torch.bfloat16).view(6, 4) + 1.0
    full_r2 = full_r1.clone()
    full_r2[3] += 100.0  # non-representative TP rank 1, crosses middle shard_1
    full_r2[5] += 200.0  # non-representative TP rank 1, shard_2

    class _Tp2PleMapping:
        allow_hf_name_mismatch = False
        is_expert = False
        num_shards = 3
        pp_group = None
        hf_param = {f"s{i}": f"model.ple.shard_{i}.weight" for i in range(3)}

        def megatron_to_hf(self, local_rows: torch.Tensor, _mod: Any) -> dict[str, torch.Tensor]:
            row_start = rank * 3
            row_end = row_start + 3
            out: dict[str, torch.Tensor] = {}
            for s_idx in range(3):
                s_lo, s_hi = s_idx * 2, (s_idx + 1) * 2
                buf = torch.zeros((2, 4), dtype=local_rows.dtype)
                ov_lo, ov_hi = max(row_start, s_lo), min(row_end, s_hi)
                if ov_lo < ov_hi:
                    buf[ov_lo - s_lo : ov_hi - s_lo].copy_(local_rows[ov_lo - row_start : ov_hi - row_start])
                dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=tp_group)
                out[f"model.ple.shard_{s_idx}.weight"] = buf
            return out

    class _Chunk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(share_embeddings_and_output_weights=False)
            self.linear = torch.nn.Parameter(torch.ones((2, 2), dtype=torch.bfloat16))
            self.ple = torch.nn.Parameter(full_r1[rank * 3 : (rank + 1) * 3].clone())

    chunk = _Chunk()
    mapping = _Tp2PleMapping()
    conv = BridgeConverter(SimpleNamespace(vocab_size=8), [chunk], quantization_config=None)
    conv._bridge_task_map = {
        ple_name: SimpleNamespace(
            global_param_name=ple_name, mapping=mapping, megatron_module=chunk, param_weight=chunk.ple
        )
    }
    conv._hf_alias_checkpoint_keys = frozenset()

    class _FakeBridge:
        def get_conversion_tasks(self, _m):
            return [conv._bridge_task_map[ple_name]]

    conv._bridge = _FakeBridge()

    class _FakeIterator:
        def __init__(self) -> None:
            self.model, self.args = [chunk], SimpleNamespace(vocab_size=8)
            self.param_filter = SimpleNamespace(active=False, patterns=(), should_skip=lambda _n: False)
            self.host_ple_sources, self._vanilla_key_map = {}, {}
            self._bridge_converter = conv
            self._hf_weight_fusion_groups = ()

        def get_hf_weight_chunks(self, _shards, *, backup_done=None):
            yield []

    with ExitStack() as stack:
        stack.enter_context(patch.object(mpu, "get_pipeline_model_parallel_world_size", lambda: 1))
        stack.enter_context(patch.object(mpu, "get_pipeline_model_parallel_rank", lambda: 0))
        stack.enter_context(patch.object(mpu, "get_tensor_model_parallel_group", lambda: tp_group))
        stack.enter_context(patch.object(mpu, "get_tensor_model_parallel_rank", lambda: rank))
        stack.enter_context(patch.object(mpu, "get_data_parallel_rank", lambda **_kw: 0))
        stack.enter_context(patch.object(mpu, "get_expert_model_parallel_world_size", lambda: 1))
        stack.enter_context(patch.object(mpu, "get_expert_tensor_parallel_world_size", lambda: 1))

        src = BridgeShardSource(_FakeIterator())
        src.ensure_trainable_ple_exports(gloo)
        # Both TP ranks participate (in_tp_group=True); only rank 0 is representative (is_rep=(rank == 0)).
        assert src.ple_exports == [(ple_name, "vp_stages.0.ple", True, rank == 0, 0)]

        # Round 1: establish baseline schema & prepare export index.
        cur_r1 = {"vp_stages.0.ple": chunk.ple}
        list(src.seed(cur_r1))
        list(
            src.stream_trainable_ple(
                cur_r1, metadata_group=gloo, device=torch.device("cpu"), max_bytes=32, record_schema=True
            )
        )
        src.prepare(gloo)
        assert src.index == []

        # Round 2: mutate ONLY non-representative TP rank 1 and export through steady-state chunks().
        if rank == 1:
            with torch.no_grad():
                chunk.ple.copy_(full_r2[3:6])
        cur_r2 = {"vp_stages.0.ple": chunk.ple}
        batches = list(
            src.chunks(
                cur_r2,
                {},
                metadata_group=gloo,
                device=torch.device("cpu"),
                max_round_bytes=1 << 20,
                staging_budget_bytes=32,
            )
        )
        if rank == 0:
            model, reassembly = _RecordingPLEModel(), {}
            for batch in (b for b in batches if b):
                d, r = encode(batch, max_bytes=128)
                apply_flush(model, *next(frame_flushes(d, r)), reassembly=reassembly)
            assert reassembly == {}
            got = [(name, t.clone()) for call in model.calls for name, t in call]
            assert [n for n, _ in got] == [f"model.ple.shard_{i}.weight" for i in range(3)]
            for i, (_, tensor) in enumerate(got):
                assert torch.equal(tensor, full_r2[i * 2 : (i + 1) * 2])
            return (rank, True)
        assert all(b == [] for b in batches)
        return (rank, True)


def _gloo_two_rank_suite_worker(rank: int, init_method: str, result_q: Any) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=50),
    )
    try:
        results: dict[str, Any] = {}
        results["e2e"] = _run_trainable_ple_e2e_scenario(rank)
        dist.barrier()
        for fail_mode in _OOM_FAIL_MODES:
            results[f"oom:{fail_mode}"] = _run_ple_oom_scenario(rank, fail_mode)
            dist.barrier()
        results["tp2_steady"] = _run_tp2_steady_ple_scenario(rank)
        dist.barrier()
        result_q.put(("ok", rank, results))
    except BaseException as exc:
        result_q.put(("error", rank, repr(exc), traceback.format_exc()))
        raise
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def _gloo_two_rank_results(tmp_path_factory) -> dict[str, dict[int, Any]]:
    """Run all 6 two-rank Gloo scenarios sequentially over one fixed 2-rank WORLD."""
    init_method = (tmp_path_factory.mktemp("trainable_ple_gloo") / "gloo").as_uri()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_gloo_two_rank_suite_worker, args=(r, init_method, q)) for r in range(2)]
    for p in procs:
        p.start()
    try:
        deadline = time.monotonic() + 120
        while any(p.is_alive() for p in procs):
            if any(p.exitcode not in (None, 0) for p in procs):
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        failed_early = any(p.exitcode not in (None, 0) for p in procs)
        if failed_early or any(p.is_alive() for p in procs):
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=2)
            errors = []
            while True:
                try:
                    errors.append(q.get_nowait())
                except queue_mod.Empty:
                    break
            if failed_early:
                pytest.fail(f"2-rank Gloo worker failed: exitcodes={[p.exitcode for p in procs]}; errors={errors}")
            pytest.fail(f"2-rank Gloo suite timed out: exitcodes={[p.exitcode for p in procs]}; errors={errors}")
        assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
        by_scenario: dict[str, dict[int, Any]] = {}
        for _ in range(2):
            item = q.get(timeout=5)
            assert item[0] == "ok", item
            _, rank, rank_results = item
            for name, value in rank_results.items():
                by_scenario.setdefault(name, {})[rank] = value
        return by_scenario
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=2)
        q.close()


def test_trainable_ple_tp2_non_rep_rank_steady_chunks_gloo(_gloo_two_rank_results):
    res = sorted(_gloo_two_rank_results["tp2_steady"].values())
    assert res == [(0, True), (1, True)]


def test_delta_seed_summary_tracks_trainable_ple_full_elems(monkeypatch):
    from relax.distributed.delta_weight_sync.config import DeltaSyncConfig
    from relax.distributed.delta_weight_sync.driver import EngineEndpoint, ShardDeltaExporter

    ord_w = torch.ones((2, 2), dtype=torch.bfloat16)
    ple_w = torch.ones((4, 4), dtype=torch.bfloat16)

    class _SeedPleSource:
        ple_exports = [("ple_table", "ple", True, True, 0)]
        schema: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}

        def frozen_shards(self) -> frozenset[str]:
            return frozenset()

        def param_filter_override(self, *, active: bool | None) -> None:
            return None

        def seed(self, _current, *, backup_done=None):
            self.schema = {"model.linear.weight": ((2, 2), torch.bfloat16)}
            yield [("model.linear.weight", ord_w)]

        def dense_chunks(self, hf_chunk, *, verify: bool = False, max_bytes: int = 1 << 20):
            yield [
                DeltaWeight(name, tuple(t.shape), t.dtype, None, t.reshape(-1), verify=verify) for name, t in hf_chunk
            ]

        def stream_trainable_ple(self, _current, *, record_schema: bool = False, **_kw):
            if record_schema:
                self.schema["model.ple.shard_0.weight"] = ((4, 4), torch.bfloat16)
            yield [
                DeltaWeight(
                    "model.ple.shard_0.weight", (4, 4), torch.bfloat16, None, ple_w.reshape(-1), always_full=True
                )
            ]

        def prepare(self, _group) -> None:
            return None

        def preserved_native_names(self) -> set[str]:
            return set()

    class _FakeGroup:
        def broadcast_async(self, _buf):
            return None

    exp = ShardDeltaExporter(
        _SeedPleSource(),
        snapshot_budget_bytes=8 << 20,
        config=DeltaSyncConfig(transport="gloo", auto_select=False, full_only=True),
    )
    ep = EngineEndpoint("e0", "http://127.0.0.1:9300", 1)
    monkeypatch.setattr(exp, "_connect_if_needed", lambda *_a, **_kw: (False, None))
    monkeypatch.setattr(exp, "_submit_rpc", lambda *_a, **_kw: [])
    monkeypatch.setattr(exp, "_await_rpc", lambda *_a, **_kw: [[{"verified_bytes": 0}]])
    exp.sync_group = _FakeGroup()

    dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        summary = exp.synchronize(
            lambda: {"linear": ord_w, "ple": ple_w},
            endpoints=[ep],
            version="1",
            group=dist.group.WORLD,
        )
        assert summary["full"] is True
        assert summary["ple_full_elems"] == 16
        assert summary["changed_elems"] == 4
        assert summary["total_elems"] == 20
        assert summary["change_pct"] == 100.0
    finally:
        dist.destroy_process_group()


def test_iter_ple_shards_releases_previous_shard_before_next_allocation(monkeypatch):
    import weakref

    from relax.backends.megatron.weight_update import bridge_converter
    from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter

    monkeypatch.setattr(bridge_converter.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    prev_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    prev_alive_on_next: list[bool] = []

    class _LazyShards:
        def items(self):
            for idx in range(2):
                if prev_refs:
                    prev_alive_on_next.append(prev_refs[-1]() is not None)
                tensor = torch.full((2, 2), float(idx), dtype=torch.bfloat16)
                prev_refs.append(weakref.ref(tensor))
                yield f"model.ple.shard_{idx}.weight", tensor
                del tensor

    class _LazyMapping:
        num_shards = 2
        pp_group = None

        def megatron_to_hf(self, _local_rows, _mod):
            return _LazyShards()

    ple_name = "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    conv = BridgeConverter(SimpleNamespace(), [], quantization_config=None)
    conv._bridge_task_map = {ple_name: SimpleNamespace(mapping=_LazyMapping(), megatron_module=None)}
    conv._hf_alias_checkpoint_keys = frozenset()

    it = conv.iter_ple_shards(ple_name, torch.zeros((2, 2), dtype=torch.bfloat16))
    for _ in range(2):
        _name, tensor = next(it)
        del tensor
    assert prev_alive_on_next == [False]
