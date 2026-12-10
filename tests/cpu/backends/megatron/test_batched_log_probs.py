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

from relax.backends.megatron.selective_logits import prepare_selective_logits_zigzag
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

            zigzag_rows = ([0, 1, 6, 7, 8, 9, 14, 15], [2, 3, 4, 5, 10, 11, 12, 13])
            cases = (
                (None, True, True, False),  # Zigzag: a projected chunk crosses the sample boundary.
                (None, True, False, False),  # The same packed responses scored one sample at a time.
                (None, True, True, True),  # Zigzag: compact each CP shard before projection.
                (8, False, True, False),  # Dense logits, one complete response on each contiguous CP shard.
                (16, True, True, False),  # The second contiguous CP shard is entirely padding.
            )
            for shard_size, chunked, batched, selective in cases:
                batch = dict(unconcat_tokens=tokens, total_lengths=[8, 8], response_lengths=[8, 8], loss_masks=masks)
                if shard_size is None:
                    rows = zigzag_rows[cp_rank]
                else:
                    rows = list(range(shard_size * cp_rank, shard_size * (cp_rank + 1)))
                    batch.update(dynamic_cp_size=2, dynamic_cp_rank=cp_rank)
                args = SimpleNamespace(
                    loss_type="sft",
                    cross_entropy_backend="native",
                    mtp_only_training=False,
                    task_type="causal_lm",
                    advantage_estimator=None,
                    opd_log_prob_top_k=0,
                    qkv_format="thd",
                    allgather_cp=shard_size is not None,
                    calculate_per_token_loss=True,
                    enable_mtp_training=False,
                    sft_chunked_logits=chunked,
                    sft_selective_logits=selective,
                    sft_logits_chunk_size=5,
                    log_probs_chunk_size=-1,
                    recompute_loss_function=chunked,
                    recompute_loss_function_use_reentrant=True,
                    rollout_temperature=0.8,
                    global_batch_size=2,
                    batched_log_probs=batched,
                )
                if selective:
                    batch["packed_seq_params"] = SimpleNamespace(qsa_select_offsets_cpu=(0, 8, 16))
                    prepare_selective_logits_zigzag(batch, args, 2, cp_rank, masks_aligned=True)

                inputs = hidden[rows] if chunked else dense_logits.detach()[rows, vocab]
                inputs = inputs.unsqueeze(0).requires_grad_()
                local_weight = weight[vocab].clone().requires_grad_()
                head_rows = []

                def project(values: torch.Tensor) -> tuple[torch.Tensor, None]:
                    head_rows.append(values.size(0))
                    return F.linear(values, local_weight), None

                head = project if chunked else None
                value, count, _ = loss.loss_function(args, batch, 1, inputs, lm_head_forward=head)
                if selective:
                    assert sum(head_rows) == torch.cat(masks)[rows].sum()
                elif shard_size is None:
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
                    # F.linear returns the local vocabulary shard's contribution to dgrad.
                    torch.testing.assert_close(inputs.grad[0], expected_grad @ weight[vocab])
                    if rows[0] >= targets.numel():
                        assert local_weight.grad is None
                    else:
                        torch.testing.assert_close(local_weight.grad, expected_grad.T @ hidden[rows])
                else:
                    torch.testing.assert_close(inputs.grad[0], expected_grad)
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


@pytest.mark.parametrize("selective", [False, True], ids=["chunked", "selective-without-chunking"])
def test_sft_deferred_head_matches_dense_loss_and_gradients(monkeypatch, selective):
    loss, _ = _backend(monkeypatch)
    args = SimpleNamespace(
        loss_type="sft",
        task_type="causal_lm",
        qkv_format="thd",
        allgather_cp=False,
        advantage_estimator=None,
        opd_log_prob_top_k=0,
        mtp_only_training=False,
        calculate_per_token_loss=True,
        recompute_loss_function=False,
        sft_chunked_logits=not selective,
        sft_selective_logits=selective,
        sft_logits_chunk_size=2,
        rollout_temperature=0.75,
        global_batch_size=2,
    )
    batch = dict(
        unconcat_tokens=[torch.tensor([0, 4, 3, 1]), torch.tensor([1, 2, 4])],
        total_lengths=[4, 3],
        response_lengths=[4, 3],
    )
    generator = torch.Generator().manual_seed(118)
    dtype = torch.bfloat16 if selective else torch.float32
    hidden = torch.randn(1, 7, 3, dtype=dtype, generator=generator, requires_grad=True)
    weight = torch.randn(5, 3, generator=generator, requires_grad=True)
    projected = []

    def head(rows):
        projected.append(len(rows))
        return F.linear(rows.float(), weight), None

    # Shift each document independently. Its last position uses a padding label.
    reference_nll = F.cross_entropy(
        F.linear(hidden[0].float(), weight) / args.rollout_temperature,
        torch.tensor([4, 3, 1, 0, 2, 4, 0]),
        reduction="none",
    )
    if selective:
        batch["loss_masks"] = [torch.tensor([1, 0, 1, 0]), torch.tensor([0, 1, 0])]
        batch["selective_logit_rows"] = [(4, torch.tensor([0, 2])), (3, torch.tensor([1]))]
        actual, count, _ = loss.loss_function(args, batch, 1, hidden, lm_head_forward=head)
        assert sum(projected) == count == 3
        expected = reference_nll[[0, 2, 5]].sum()
    else:
        _, result = loss.get_log_probs_and_entropy(hidden, args=args, lm_head_forward=head, **batch)
        nll = -torch.cat(result["log_probs"])
        torch.testing.assert_close(nll, reference_nll, atol=1e-6, rtol=1e-6)
        weights = torch.tensor([0.25, -0.5, 1.5, 0.75, -1.0, 0.5, 0.25])
        actual, expected = nll @ weights, reference_nll @ weights

    torch.testing.assert_close(actual, expected)
    grads = torch.autograd.grad(actual, (hidden, weight))
    expected_grads = torch.autograd.grad(expected, (hidden, weight))
    for grad, reference in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, reference, atol=1e-6, rtol=1e-6)
