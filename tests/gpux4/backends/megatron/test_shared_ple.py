# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, tmp_path: Path) -> None:
    from megatron.bridge.models.qwen.qwen4_exp_bridge import PLENGramEmbeddingMapping, Qwen4ExpBridge
    from megatron.core import dist_checkpointing, parallel_state
    from megatron.core.transformer.per_layer_embedding import PinnedVocabParallelEmbedding
    from megatron.core.transformer.ple_host_lookup import gather_pinned_rows

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "init").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    parallel_state.initialize_model_parallel()
    try:
        tp = parallel_state.get_tensor_model_parallel_group()
        dp = parallel_state.get_data_parallel_group(with_context_parallel=True)
        config = SimpleNamespace(params_dtype=torch.bfloat16, sequence_parallel=False)
        table = PinnedVocabParallelEmbedding(8, 4, config, tp)
        expected = torch.arange(32, dtype=torch.bfloat16).view(8, 4)
        mapping = PLENGramEmbeddingMapping("weight", "ngram_embedding.shard_{}.weight", 2)
        # Only the leader can read the shards. Exercise the actual Bridge import loop.
        state = dict(zip(mapping.hf_param.values(), expected.chunk(2), strict=True)) if rank == 0 else {}
        bridge = object.__new__(Qwen4ExpBridge)
        task = SimpleNamespace(mapping=mapping, megatron_module=table, param_weight=table.weight)
        bridge.build_conversion_tasks = lambda *_: [task]
        bridge.finalize_hf_import = lambda *_: None
        bridge.load_weights_hf_to_megatron(SimpleNamespace(state=state, model_name_or_path="tiny"), table)
        assert table.weight.is_pinned() and torch.equal(table.weight, expected)
        ids = torch.tensor([[0, 7, 8]], device="cuda")
        rows = gather_pinned_rows(table.weight, ids, 0, 8)
        assert torch.equal(rows.cpu(), torch.cat((expected[[0, 7]], torch.zeros_like(expected[:1]))).unsqueeze(0))

        path = str(tmp_path / "dcp")
        metadata = {"dp_cp_group": dp}
        dist_checkpointing.save(table.sharded_state_dict(metadata=metadata), path)
        restored = PinnedVocabParallelEmbedding(8, 4, config, tp)
        template = restored.sharded_state_dict(metadata={**metadata, "is_loading": True})
        restored.load_state_dict(dist_checkpointing.load(template, path))
        restored.load_state_dict({}, strict=False)  # Adapter-only resume leaves the base intact.
        assert torch.equal(restored(ids[:, :2]).cpu(), expected[[0, 7]].unsqueeze(0))
        restored._detach_shared_ple()
        restored.weight.fill_(rank)
        dist.all_reduce(torch.ones(1), group=dp)
        assert torch.all(restored.weight == rank)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Shared pinned PLE requires two CUDA processes")
def test_shared_ple_hf_and_dcp(tmp_path: Path) -> None:
    (tmp_path / "dcp").mkdir()
    mp.spawn(_worker, args=(tmp_path,), nprocs=2)
