# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import ArgumentParser, Namespace
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.backends.megatron.weight_update.qwen_ple_filter import frozen_qwen_ple_skip_pattern
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


arguments_module = _arguments_module_fixture


def _table_model(*, buffer: bool, frozen: bool = True) -> torch.nn.Module:
    model = torch.nn.Module()
    table = model
    for name in ("per_layer_embedding", "ple_embedding", "ngram_embedding"):
        child = torch.nn.Module()
        table.add_module(name, child)
        table = child
    if buffer:
        table.register_buffer("weight", torch.ones(2, 2))
    else:
        table.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 2), requires_grad=not frozen))
    return model


@pytest.mark.parametrize(
    "offload,buffer,frozen,expected",
    [(False, True, True, False), (True, True, True, True), (True, False, True, True), (True, False, False, False)],
)
def test_qwen_ple_skip_requires_offloaded_frozen_table(monkeypatch, offload, buffer, frozen, expected):
    group = object()

    def reduce(status, *, op, group):
        assert group is process_group

    process_group = group
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1" if offload else "0")
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    pattern = frozen_qwen_ple_skip_pattern([_table_model(buffer=buffer, frozen=frozen)], group)
    assert (pattern is not None) is expected


@pytest.mark.parametrize("wrapped", [False, True])
def test_param_filter_bootstraps_each_consumer(arguments_module, monkeypatch, wrapped):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **kwargs: parser)
    parser = ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    args = parser.parse_args(["--qwen-ple-skip-frozen-sync"])
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    model = _table_model(buffer=True)
    prefix = ""
    if wrapped:
        wrapper = torch.nn.Module()
        wrapper.add_module("language_model", model)
        model = wrapper
        prefix = "language_model."
    policy = WeightSyncFilter(args, [model])
    name = prefix + "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    policy.begin(("rollout",), object())
    assert not policy.should_skip(name)
    policy.complete(("rollout",))
    policy.begin(("rollout",), object())
    assert policy.should_skip(name)
    assert not policy.should_skip("decoder.layers.0.per_layer_embedding.projection.weight")
    policy.begin(("rollout", "raw"), object())
    assert not policy.should_skip(name), "a late raw consumer still needs its first full table"
    policy.complete(("raw",))
    policy.begin(("rollout", "raw"), object())
    assert policy.should_skip(name)
    policy.reset()
    policy.begin(("rollout", "raw"), object())
    assert not policy.should_skip(name)


def test_default_filter_needs_no_extra_collectives(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("the default synchronization path must not add a collective")

    monkeypatch.setattr(torch.distributed, "all_reduce", unexpected)
    policy = WeightSyncFilter(Namespace(), [])
    policy.begin(("rollout",), object())
    assert not policy.should_skip("anything")


def _ple_hf_gloo_worker(rank: int, init_method: str, ckpt_dir: str) -> None:
    import re
    from datetime import timedelta

    import torch.distributed as dist

    from relax.backends.megatron.weight_update.qwen_ple_filter import (
        QWEN_PLE_TABLE_PATTERN,
        try_preload_frozen_ple_on_rollout,
    )
    from relax.backends.sglang.shard_p2p_loader import _handle_load_frozen_ple_from_hf, decode_command

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        torch.manual_seed(2027)
        total_rows, dim, num_shards = 64, 16, 4
        full_table = torch.randn((total_rows, dim), dtype=torch.bfloat16)
        local_rows = full_table[rank * 32 : (rank + 1) * 32].contiguous()
        meg_name = "language_model.decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"

        class _Emb(torch.nn.Module):
            def __init__(self, s: int, e: int):
                super().__init__()
                self.org_vocab_size = total_rows
                self.shard_indices = SimpleNamespace(org_vocab_start_index=s, org_vocab_end_index=e)
                self.weight = torch.nn.Parameter(torch.zeros((e - s, dim), dtype=torch.bfloat16), requires_grad=False)

        class _Wrap(torch.nn.Module):
            def __init__(self, s: int, e: int):
                super().__init__()
                self.ngram_embedding = _Emb(s, e)

        class _Model(torch.nn.Module):
            def __init__(self, s: int, e: int):
                super().__init__()
                self.config = SimpleNamespace(text_config=SimpleNamespace(split_ngram_parts=num_shards))
                self.model = torch.nn.Module()
                l0, l1 = torch.nn.Module(), torch.nn.Module()
                l1.ple = torch.nn.Module()
                l1.ple.ple_embedding = _Wrap(s, e)
                self.model.layers = torch.nn.ModuleList([l0, l1])

        rollout_models = [_Model(r * 16, (r + 1) * 16) for r in range(4)] if rank == 0 else []

        def _dispatch(cmd, _ctx):
            if rank != 0:
                return []
            decoded = decode_command(cmd)
            return [[_handle_load_frozen_ple_from_hf(m, decoded, tp_rank=r) for r, m in enumerate(rollout_models)]]

        # 1. Success across 2 real Gloo Actor ranks (TP=2 -> Rollout TP=4).
        pf = WeightSyncFilter(Namespace(), [])
        pf.patterns.append(re.compile(QWEN_PLE_TABLE_PATTERN))
        ok = try_preload_frozen_ple_on_rollout(
            param_filter=pf,
            consumers=("rollout",),
            hf_checkpoint=ckpt_dir,
            local_weights=[(meg_name, local_rows)],
            tp_rank=rank,
            tp_size=2,
            rank=rank,
            gloo_group=dist.group.WORLD,
            dispatch_control=_dispatch,
        )
        assert ok is True and pf.active is True and "rollout" in pf.completed
        if rank == 0:
            for r, m in enumerate(rollout_models):
                assert torch.equal(
                    m.model.layers[1].ple.ple_embedding.ngram_embedding.weight.data,
                    full_table[r * 16 : (r + 1) * 16],
                )

        # 2. Mismatch on rank 1 cleanly propagates verdict=False to all ranks via Gloo.
        bad_rows = local_rows.clone()
        if rank == 1:
            bad_rows[-1] += 1.0
        pf_bad = WeightSyncFilter(Namespace(), [])
        pf_bad.patterns.append(re.compile(QWEN_PLE_TABLE_PATTERN))
        ok_bad = try_preload_frozen_ple_on_rollout(
            param_filter=pf_bad,
            consumers=("rollout",),
            hf_checkpoint=ckpt_dir,
            local_weights=[(meg_name, bad_rows)],
            tp_rank=rank,
            tp_size=2,
            rank=rank,
            gloo_group=dist.group.WORLD,
            dispatch_control=_dispatch,
        )
        assert ok_bad is False and pf_bad.active is False and "rollout" not in pf_bad.completed
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_frozen_ple_hf_direct_preload_multi_rank_gloo(tmp_path):
    """Real 2-rank Gloo collective regression for Actor TP2 -> Rollout TP4 HF
    PLE preload (success + mismatch verdict broadcast)."""
    import json
    import struct

    import torch.multiprocessing as mp

    torch.manual_seed(2027)
    total_rows, dim, num_shards = 64, 16, 4
    full_table = torch.randn((total_rows, dim), dtype=torch.bfloat16)
    shard_size = total_rows // num_shards
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    header, blobs, offset, weight_map = {}, [], 0, {}
    for s_idx in range(num_shards):
        key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"
        t = full_table[s_idx * shard_size : (s_idx + 1) * shard_size]
        raw = t.contiguous().view(torch.uint8).numpy().tobytes()
        header[key] = {"dtype": "BF16", "shape": list(t.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
        weight_map[key] = "model-00001-of-00001.safetensors"
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(ckpt_dir / "model-00001-of-00001.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in blobs:
            f.write(blob)
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    mp.spawn(_ple_hf_gloo_worker, args=((tmp_path / "gloo_ple_hf").as_uri(), str(ckpt_dir)), nprocs=2, join=True)
