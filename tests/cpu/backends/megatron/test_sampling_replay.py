# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from relax.backends.megatron.sampling_replay import compact_sampling_replay_log_probs
from relax.utils.sampling_mask import RolloutSamplingMask


def _check_replay_shard(rank: int, rendezvous: str) -> None:
    from megatron.core import mpu

    from relax.backends.megatron.loss import get_log_probs_and_entropy

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=60))
    try:
        mpu.initialize_model_parallel(tensor_model_parallel_size=2)
        mask = RolloutSamplingMask.from_rows([[88, 110], [83], [1, 74, 1, 5]])
        tokens = torch.tensor([0, 110, 83, 74])
        args = Namespace(
            advantage_estimator="grpo",
            qkv_format="thd",
            rollout_temperature=0.7,
            allgather_cp=False,
            loss_type="policy_loss",
            log_probs_chunk_size=-1,
            sampling_replay_vocab_size=120,
            sampling_replay_compact_logprobs=True,
        )
        keep = torch.zeros(3, 128, dtype=torch.bool)
        keep[0, [88, 110]] = True
        keep[1, 83] = True
        keep[2, [1, 74, 5]] = True
        saved_widths: set[int] = set()

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.ndim >= 2:
                saved_widths.add(tensor.size(-1))
            return tensor.detach()

        for args.entropy_coef, ids in ((0.0, mask.ids), (0.0, mask.ids.to(torch.uint8)), (0.1, mask.ids)):
            full = torch.arange(512).reshape(1, 4, 128).float().sin().requires_grad_()
            local = full.detach().chunk(2, dim=-1)[rank].contiguous().requires_grad_()
            saved_widths.clear()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                _, result = get_log_probs_and_entropy(
                    local,
                    args=args,
                    unconcat_tokens=[tokens],
                    total_lengths=[4],
                    response_lengths=[3],
                    use_rollout_sampling_replay=True,
                    rollout_sampling_mask_ids=[ids],
                    rollout_sampling_mask_offsets=[mask.offsets],
                    with_entropy=True,
                )
            needs_entropy_grad = args.entropy_coef != 0
            assert result["entropy"][0].requires_grad == needs_entropy_grad
            assert (local.size(-1) in saved_widths) == needs_entropy_grad
            logits = full[0, :3] / args.rollout_temperature
            expected = logits.masked_fill(~keep, -torch.inf).log_softmax(-1)[torch.arange(3), tokens[1:]]
            entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)
            torch.testing.assert_close(result["log_probs"][0], expected)
            torch.testing.assert_close(result["entropy"][0], entropy)
            (result["log_probs"][0] + args.entropy_coef * result["entropy"][0]).sum().backward()
            (expected + args.entropy_coef * entropy).sum().backward()
            torch.testing.assert_close(local.grad, full.grad.chunk(2, dim=-1)[rank])
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


def test_sampling_replay_matches_dense_log_probs_entropy_and_gradients_across_shards(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_check_replay_shard, args=((tmp_path / "tp").as_uri(),), nprocs=2)


def test_sampling_replay_rejects_absent_target() -> None:
    mask = RolloutSamplingMask.from_rows([[2, 3], [4]])
    with pytest.raises(RuntimeError, match="sampled token is absent"):
        compact_sampling_replay_log_probs(
            torch.zeros(2, 64),
            torch.tensor([3, 0]),
            mask.ids,
            mask.offsets,
            torch.arange(2),
            vocab_start=0,
            vocab_size=64,
            tp_group=None,
        )
