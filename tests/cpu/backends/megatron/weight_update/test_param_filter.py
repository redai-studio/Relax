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
    args.train_backend = "megatron"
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
    policy = WeightSyncFilter(Namespace(train_backend="megatron", qwen_ple_skip_frozen_sync=False), [])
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
        full = torch.randn((64, 16), dtype=torch.bfloat16)
        local = full[rank * 32 : (rank + 1) * 32].contiguous()
        meg = "language_model.decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"

        def _mk(s: int, e: int) -> torch.nn.Module:
            emb, wrap, ple, l0, l1, body, m = (torch.nn.Module() for _ in range(7))
            emb.org_vocab_size, emb.shard_indices = 64, SimpleNamespace(org_vocab_start_index=s, org_vocab_end_index=e)
            emb.weight = torch.nn.Parameter(torch.zeros((e - s, 16), dtype=torch.bfloat16), requires_grad=False)
            wrap.ngram_embedding, ple.ple_embedding, l1.ple = emb, wrap, ple
            body.layers, m.model = torch.nn.ModuleList([l0, l1]), body
            m.config = SimpleNamespace(text_config=SimpleNamespace(split_ngram_parts=4))
            return m

        models = [_mk(r * 16, (r + 1) * 16) for r in range(4)] if rank == 0 else []
        disp = lambda cmd, _c: (
            [[_handle_load_frozen_ple_from_hf(m, decode_command(cmd), tp_rank=r) for r, m in enumerate(models)]]
            if rank == 0
            else []
        )
        for bad, asym_completed in ((False, False), (True, False), (False, True)):
            rows = local.clone()
            if bad and rank == 1:
                rows[-1] += 1.0
            pf = WeightSyncFilter(Namespace(train_backend="megatron", qwen_ple_skip_frozen_sync=False), [])
            pf.patterns.append(re.compile(QWEN_PLE_TABLE_PATTERN))
            if asym_completed and rank == 0:
                pf.complete(("rollout",))
            kw = dict(param_filter=pf, consumers=("rollout",), hf_checkpoint=ckpt_dir, local_weights=[(meg, rows)])
            ok = try_preload_frozen_ple_on_rollout(
                **kw,
                tp_rank=rank,
                tp_size=2,
                rank=rank,
                gloo_group=dist.group.WORLD,
                dispatch_control=disp,
                rollout_tp_size=4,
            )
            assert ok is (not bad) and pf.active is (not bad)
            if not asym_completed:
                assert "rollout" not in pf.completed
            if not bad and rank == 0:
                for r, m in enumerate(models):
                    assert torch.equal(
                        m.model.layers[1].ple.ple_embedding.ngram_embedding.weight.data, full[r * 16 : (r + 1) * 16]
                    )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_frozen_ple_hf_direct_preload_multi_rank_gloo(tmp_path):
    """Real 2-rank Gloo regression for Actor TP2 -> Rollout TP4 HF PLE
    preload."""
    import json
    import struct

    import torch.multiprocessing as mp

    torch.manual_seed(2027)
    full, ckpt = torch.randn((64, 16), dtype=torch.bfloat16), tmp_path / "ckpt"
    ckpt.mkdir()
    hdr, blobs, off, wmap = {}, [], 0, {}
    for s in range(4):
        k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
        raw = full[s * 16 : (s + 1) * 16].contiguous().view(torch.uint8).numpy().tobytes()
        hdr[k], wmap[k] = {"dtype": "BF16", "shape": [16, 16], "data_offsets": [off, off + len(raw)]}, "m.safetensors"
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    (ckpt / "m.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    mp.spawn(_ple_hf_gloo_worker, args=((tmp_path / "gloo_ple_hf").as_uri(), str(ckpt)), nprocs=2, join=True)
