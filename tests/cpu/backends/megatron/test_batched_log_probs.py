# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.cpu.backends.megatron.test_score_centering_loss import _backend


def _check_batched_loss(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=45))
    try:
        cp_rank, tp_rank = divmod(rank, 2)
        tp_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        cp_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        tp_group = tp_groups[cp_rank]
        cp_group = cp_groups[tp_rank]
        vocab = slice(4 * tp_rank, 4 * (tp_rank + 1))

        generator = torch.Generator().manual_seed(314)
        hidden = torch.randn(32, 3, generator=generator)
        weight = torch.randn(8, 3, generator=generator)
        dense_logits = F.linear(hidden, weight).requires_grad_()
        tokens = [torch.tensor([3, 6, 2, 0, 4, 2, 7, 0]), torch.tensor([2, 5, 1, 4, 6, 3, 2, 1])]
        masks = [torch.tensor([0, 1, 1, 0, 1, 1, 0, 0]), torch.tensor([1, 0, 0, 1, 0, 1, 1, 0])]
        targets = torch.cat([F.pad(row[1:], (0, 1)) for row in tokens])
        dense_loss = (F.cross_entropy(dense_logits[:16] / 0.8, targets, reduction="none") * torch.cat(masks)).sum()
        dense_loss.backward()

        with pytest.MonkeyPatch.context() as patch:
            loss, _ = _backend(patch, rank=rank, cp_size=2, tp_size=2)
            patch.setattr(loss.mpu, "get_tensor_model_parallel_group", lambda: tp_group)
            patch.setattr(loss.mpu, "get_context_parallel_group", lambda: cp_group)
            patch.setattr(loss.mpu, "get_dynamic_data_context_parallel_groups", lambda group_size: cp_group)
            patch.setattr(loss.mpu, "get_context_parallel_rank", lambda: cp_rank)
            patch.setattr(loss.mpu, "get_data_parallel_world_size", lambda **_: 1, raising=False)

            # The zigzag layout assigns the first and last two rows of each
            # sample to CP rank 0 and the middle four to CP rank 1.
            zigzag_rows = ([0, 1, 6, 7, 8, 9, 14, 15], [2, 3, 4, 5, 10, 11, 12, 13])
            for layout in ("zigzag", "allgather", "allgather_with_padding_rank"):
                allgather_cp = layout != "zigzag"
                span = 16 if layout == "allgather_with_padding_rank" else 8
                rows = list(range(span * cp_rank, span * (cp_rank + 1))) if allgather_cp else zigzag_rows[cp_rank]
                batch = dict(
                    unconcat_tokens=tokens,
                    total_lengths=[8, 8],
                    response_lengths=[8, 8],
                    loss_masks=masks,
                )
                if allgather_cp:
                    batch.update(dynamic_cp_size=2, dynamic_cp_rank=cp_rank)
                for chunked in (False, True):
                    args = SimpleNamespace(
                        loss_type="sft",
                        cross_entropy_backend="native",
                        mtp_only_training=False,
                        task_type="causal_lm",
                        advantage_estimator=None,
                        qkv_format="thd",
                        allgather_cp=allgather_cp,
                        calculate_per_token_loss=True,
                        sft_chunked_logits=chunked,
                        sft_logits_chunk_size=5,
                        log_probs_chunk_size=-1,
                        recompute_loss_function=chunked,
                        rollout_temperature=0.8,
                        global_batch_size=2,
                    )
                    for batched in (False, True):
                        args.batched_log_probs = batched
                        head_rows = []
                        local_weight = weight[vocab].clone().requires_grad_()
                        local_hidden = hidden[rows].unsqueeze(0).clone().requires_grad_()
                        local_logits = dense_logits.detach()[rows, vocab].unsqueeze(0).clone().requires_grad_()

                        def project(values: torch.Tensor) -> tuple[torch.Tensor, None]:
                            head_rows.append(values.size(0))
                            return F.linear(values, local_weight), None

                        value, count, _ = loss.loss_function(
                            args,
                            batch,
                            1,
                            local_hidden if chunked else local_logits,
                            lm_head_forward=project if chunked else None,
                        )
                        if chunked and not allgather_cp:
                            per_sample = 3 + cp_rank
                            if batched:
                                assert sum(head_rows) == 2 * per_sample
                                assert all(0 < size <= args.sft_logits_chunk_size for size in head_rows)
                                assert per_sample not in accumulate(head_rows)
                            else:
                                assert head_rows == [per_sample, per_sample]
                        actual = value.detach().clone()
                        dist.all_reduce(actual, group=cp_group)
                        dist.all_reduce(count, group=cp_group)
                        torch.testing.assert_close(actual, dense_loss.detach())
                        assert count == torch.cat(masks).sum()
                        value.backward()

                        expected_grad = dense_logits.grad[rows, vocab]
                        if chunked:
                            # This local Linear has no TP dgrad reduction. Compare
                            # its contribution from the local vocabulary shard.
                            torch.testing.assert_close(local_hidden.grad[0], expected_grad @ weight[vocab])
                            if layout == "allgather_with_padding_rank" and cp_rank:
                                assert local_weight.grad is None
                            else:
                                torch.testing.assert_close(local_weight.grad, expected_grad.T @ hidden[rows])
                        else:
                            torch.testing.assert_close(local_logits.grad[0], expected_grad)
    finally:
        dist.destroy_process_group()


def test_sft_batched_loss_preserves_tp_cp_loss_and_gradients(tmp_path: Path) -> None:
    mp.spawn(_check_batched_loss, args=(f"file://{tmp_path / 'dist'}",), nprocs=4)


@pytest.mark.parametrize("batched", [True, False])
def test_policy_log_probs_preserve_response_entropy_candidates_and_gradients(monkeypatch, batched):
    loss, _ = _backend(monkeypatch)
    args = SimpleNamespace(
        advantage_estimator="grpo",
        loss_type="policy_loss",
        task_type="causal_lm",
        qkv_format="thd",
        allgather_cp=False,
        batched_log_probs=batched,
        cross_entropy_backend="native",
        rollout_temperature=0.65,
        entropy_coef=0.1,
        log_probs_chunk_size=3,
    )
    tokens = [torch.tensor([3, 2, 4, 1]), torch.tensor([0, 2, 1, 3, 2])]
    candidate_ids = [torch.tensor([[1], [3]]), torch.tensor([[2, 3], [3, 2], [2, 4]])]
    logits = torch.randn(1, 9, 5, generator=torch.Generator().manual_seed(92)).requires_grad_()
    _, actual = loss.get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=tokens,
        total_lengths=[4, 5],
        response_lengths=[2, 3],
        with_entropy=True,
        with_topk=True,
        topk_k=2,
        gather_topk_token_ids=candidate_ids,
    )
    reference = logits.detach().clone().requires_grad_()
    reference_log_probs = (reference[0, [1, 2, 5, 6, 7]] / 0.65).log_softmax(-1)
    expected_scores = []
    actual_scores = []
    for idx, (row, ids, label) in enumerate(
        zip(reference_log_probs.split([2, 3]), candidate_ids, tokens, strict=True)
    ):
        target_lp = row.gather(-1, label[2:, None]).squeeze(-1)
        entropy = -(row.exp() * row).sum(-1)
        candidate_lp = row.gather(-1, ids)
        torch.testing.assert_close(actual["log_probs"][idx], target_lp)
        torch.testing.assert_close(actual["entropy"][idx], entropy)
        torch.testing.assert_close(actual["topk_log_probs"][idx], candidate_lp)
        torch.testing.assert_close(actual["topk_token_ids"][idx], row.topk(k=2, dim=-1).indices)
        expected_scores.append((idx + 1) * target_lp.sum() + entropy.sum() * 0.1 + candidate_lp.sum() * 0.2)
        actual_scores.append(
            (idx + 1) * actual["log_probs"][idx].sum()
            + actual["entropy"][idx].sum() * 0.1
            + actual["topk_log_probs"][idx].sum() * 0.2
        )
    sum(actual_scores).backward()
    sum(expected_scores).backward()
    torch.testing.assert_close(logits.grad, reference.grad)


def test_sft_selective_deferred_head_without_chunked_logits(monkeypatch):
    """Sparse supervision alone defers the head; its BF16 inputs are pre-
    projection and unscaled."""
    loss, _ = _backend(monkeypatch)
    args = SimpleNamespace(
        advantage_estimator=None,
        loss_type="sft",
        task_type="causal_lm",
        qkv_format="thd",
        allgather_cp=False,
        mtp_only_training=False,
        calculate_per_token_loss=True,
        cross_entropy_backend="native",
        sft_chunked_logits=False,
        sft_selective_logits=True,
        recompute_loss_function=False,
        sft_logits_chunk_size=8,
        rollout_temperature=0.75,
        global_batch_size=2,
    )
    tokens = [torch.tensor([0, 4, 3, 1]), torch.tensor([1, 2, 4])]
    batch = {
        "unconcat_tokens": tokens,
        "total_lengths": [4, 3],
        "response_lengths": [4, 3],
        "loss_masks": [torch.tensor([1, 0, 1, 0]), torch.tensor([0, 1, 0])],
        "selective_logit_rows": [(4, torch.tensor([0, 2])), (3, torch.tensor([1]))],
    }
    generator = torch.Generator().manual_seed(118)
    hidden = torch.randn(1, 7, 3, dtype=torch.bfloat16, generator=generator, requires_grad=True)
    weight = torch.randn(5, 3, generator=generator, requires_grad=True)
    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    expected = F.cross_entropy(
        F.linear(ref_hidden[0, [0, 2, 5]].float(), ref_weight) / 0.75,
        torch.tensor([4, 1, 4]),
        reduction="sum",
    )
    projections = []

    def head(rows):
        projections.append(rows.shape[0])
        return F.linear(rows.float(), weight), None

    actual, count, _ = loss.loss_function(args, batch, 1, hidden, lm_head_forward=head)
    assert projections == [3]
    assert count == 3
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(hidden.grad, ref_hidden.grad)
    torch.testing.assert_close(weight.grad, ref_weight.grad)
