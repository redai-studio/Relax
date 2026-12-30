# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Source metrics must survive masking, CP and accumulation without changing
gradients."""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from relax.utils.training.dataset_metrics import dataset_loss_sums, finalize_dataset_loss_metrics
from relax.utils.training.metadata_metrics import (
    METADATA_GROUP_FIELD,
    align_metadata_step_metrics,
    finalize_metadata_loss_metrics,
    metadata_loss_sums,
)
from tests.cpu.backends.megatron.test_score_centering_loss import _backend


def _args(**overrides):
    values = dict(
        opd_log_prob_top_k=0,
        loss_type="sft",
        task_type="causal_lm",
        advantage_estimator=None,
        qkv_format="thd",
        allgather_cp=False,
        calculate_per_token_loss=True,
        recompute_loss_function=False,
        rollout_temperature=1.0,
        log_probs_chunk_size=-1,
        sft_logits_chunk_size=3,
        sft_chunked_logits=False,
        global_batch_size=3,
        _sft_dataset_names=("general", "code/a", "unused"),
    )
    values.update(overrides)
    values.setdefault("recompute_loss_function_use_reentrant", True)
    values.setdefault("use_rollout_indexer_replay", False)
    return SimpleNamespace(**values, mtp_only_training=False)


def test_source_loss_uses_token_weights_across_microbatches_and_missing_sources():
    names = ("a/b", "a%2Fb", "empty")
    losses = torch.tensor([1.0, 90.0, 3.0, 5.0, 7.0, 11.0], requires_grad=True)
    masks = [torch.tensor([1, 0]), torch.ones(3), torch.ones(1)]
    full = dataset_loss_sums(names, [0, 0, 1], losses, masks, count_samples=True)
    first = dataset_loss_sums(names, [0], losses[:2], masks[:1], count_samples=True)
    second = dataset_loss_sums(names, [0, 1], losses[2:], masks[1:], count_samples=True)
    assert list(full) == list(first) == list(second)
    for key in full:
        assert not full[key].requires_grad
        torch.testing.assert_close(full[key], first[key] + second[key])
    metrics = finalize_dataset_loss_metrics({key: value.item() for key, value in full.items()})
    assert metrics["dataset/a%2Fb/loss"] == 4.0  # (1 + 3 + 5 + 7) / 4
    assert metrics["dataset/a%2Fb/tokens"] == 4
    assert metrics["dataset/a%2Fb/samples"] == 2
    assert metrics["dataset/a%2Fb/token_fraction"] == 0.8
    assert metrics["dataset/a%2Fb/sample_fraction"] == pytest.approx(2 / 3)
    assert metrics["dataset/a%252Fb/loss"] == 11
    assert metrics["dataset/empty/samples"] == 0
    assert "dataset/empty/loss" not in metrics


@pytest.mark.parametrize(
    ("path", "per_token"), [("ordinary", False), ("ordinary", True), ("recomputed", True), ("chunked", True)]
)
def test_source_metrics_preserve_training_loss_and_gradients(monkeypatch, path, per_token):
    loss_module, _ = _backend(monkeypatch)
    loss_module.mpu.get_data_parallel_world_size = lambda **_: 1
    monkeypatch.setenv("RELAX_SFT_FUSED_LINEAR_CE", "0")
    ordinary = path in {"ordinary", "recomputed"}
    args = _args(
        calculate_per_token_loss=per_token,
        sft_chunked_logits=not ordinary,
        recompute_loss_function=path == "recomputed",
    )
    tokens = [torch.tensor([1, 2, 3, 1]), torch.tensor([2, 1, 2]), torch.tensor([1, 3])]
    masks = [torch.tensor([0, 1, 1, 0]), torch.tensor([1, 1, 0]), torch.zeros(2)]
    batch = dict(
        unconcat_tokens=tokens,
        total_lengths=[4, 3, 2],
        response_lengths=[4, 3, 2],
        loss_masks=masks,
        dataset_ids=[0, 1, 0],
    )
    generator = torch.Generator().manual_seed(23)
    base = torch.randn(1, 9, 5, generator=generator)
    weight = torch.randn(7, 5, generator=generator)
    targets = torch.cat([F.pad(row[1:], (0, 1)) for row in tokens])
    reference_nll = F.cross_entropy(F.linear(base.squeeze(0), weight), targets, reduction="none")

    def run(enabled):
        args._sft_dataset_names = ("general", "code/a", "unused") if enabled else ()
        batch[METADATA_GROUP_FIELD] = (
            [{"domain": "general", "channel": "think"}, {"domain": "code/a"}, {"domain": "general"}]
            if enabled
            else None
        )
        hidden = base.clone().requires_grad_()
        head_weight = weight.clone().requires_grad_()

        def head(values):
            return F.linear(values, head_weight), None

        values = F.linear(hidden, head_weight) if ordinary else hidden
        loss, count, log = loss_module.loss_function(
            args, batch, 1, values, lm_head_forward=None if ordinary else head
        )
        loss.backward()
        denominator = count.item() if per_token else len(tokens)
        metrics = loss_module.normalize_reduced_loss_metrics(log["keys"], [denominator, *log["values"].tolist()[1:]])
        return loss.detach(), hidden.grad, head_weight.grad, metrics

    before_loss, before_grad, before_head_grad, before_metrics = run(False)
    after_loss, after_grad, after_head_grad, metrics = run(True)
    torch.testing.assert_close(after_loss, before_loss, rtol=0, atol=0)
    torch.testing.assert_close(after_grad, before_grad, rtol=0, atol=0)
    torch.testing.assert_close(after_head_grad, before_head_grad, rtol=0, atol=0)
    assert metrics["loss"] == before_metrics["loss"]
    assert metrics["dataset/general/loss"] == pytest.approx(reference_nll[1:3].mean().item())
    assert metrics["dataset/code%2Fa/loss"] == pytest.approx(reference_nll[4:6].mean().item())
    assert metrics["dataset/general/samples"] == 2
    assert metrics["dataset/general/tokens"] == 2
    assert metrics["dataset/unused/tokens"] == 0
    assert "dataset/unused/loss" not in metrics
    assert metrics["group/domain/general/loss"] == metrics["dataset/general/loss"]
    assert metrics["group/domain/general/tokens"] == metrics["dataset/general/tokens"]
    assert metrics["group/domain/code%2Fa/loss"] == metrics["dataset/code%2Fa/loss"]
    assert metrics["group/channel/think/tokens"] == 2


def test_dummy_and_fully_masked_source_statistics(monkeypatch):
    loss_module, _ = _backend(monkeypatch)
    args = _args()
    batch = dict(
        unconcat_tokens=[torch.tensor([1, 2])],
        total_lengths=[2],
        response_lengths=[2],
        loss_masks=[torch.zeros(2)],
        dataset_ids=[0],
        sft_metric_groups=[{"domain": "general"}],
    )
    for dummy in (False, True):
        batch["__is_dummy__"] = dummy
        logits = torch.randn(1, 2, 4, requires_grad=True)
        loss, count, log = loss_module.loss_function(args, batch, 1, logits)
        assert count == 0
        loss.backward()
        assert torch.count_nonzero(logits.grad) == 0
        metrics = loss_module.normalize_reduced_loss_metrics(log["keys"], log["values"].tolist())
        assert metrics["dataset/general/samples"] == (0 if dummy else 1)
        assert metrics["dataset/general/tokens"] == 0
        assert metrics["dataset/general/token_fraction"] == 0
        assert metrics["dataset/general/sample_fraction"] == (0 if dummy else 1)
        assert "dataset/general/loss" not in metrics
        assert metrics["group/domain/general/tokens"] == 0
        assert metrics["group/domain/general/samples"] == (0 if dummy else 1)
        assert "group/domain/general/loss" not in metrics


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_masked_nonfinite_source_does_not_abort_step_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad: float
) -> None:
    from relax.utils.training.nonfinite_grad import install_nonfinite_guard
    from tests.cpu.backends.megatron.test_nonfinite_step_skip_cpu import Chunk, adam_chain, gloo_group, run_train_step

    loss_module, _ = _backend(monkeypatch)
    args = _args()
    batch = dict(
        unconcat_tokens=[torch.tensor([1, 2]), torch.tensor([2, 1])],
        total_lengths=[2, 2],
        response_lengths=[2, 2],
        loss_masks=[torch.zeros(2), torch.tensor([1, 0])],
        dataset_ids=[0, 1],
    )
    base = torch.zeros(1, 4, 4)
    base[:, :2] = bad

    def run(enabled):
        args._sft_dataset_names = ("general", "code/a", "unused") if enabled else ()
        batch[METADATA_GROUP_FIELD] = [{"domain": "general"}, {"domain": "code/a"}] if enabled else None
        logits = base.clone().requires_grad_()
        loss, count, log = loss_module.loss_function(args, batch, 1, logits)
        loss.backward()
        grad = logits.grad.clone()
        chunk = Chunk()
        optimizer = adam_chain(logits)
        install_nonfinite_guard(optimizer, [chunk], process_group=dist.group.WORLD)
        scheduler = SimpleNamespace(step=lambda **_: pytest.fail("skipped step must not advance LR"))
        result, _, updated = run_train_step(optimizer, scheduler, chunk, grad)
        assert result["skipped_nonfinite_grad"] and not updated
        assert logits.grad is None and all(not child.optimizer.state for child in optimizer.chained_optimizers)
        torch.testing.assert_close(logits, base, rtol=0, atol=0, equal_nan=True)
        metrics = loss_module.normalize_reduced_loss_metrics(log["keys"], log["values"].tolist())
        return loss.detach(), grad, count, metrics

    with gloo_group(tmp_path):
        before_loss, before_grad, before_count, before_metrics = run(False)
        loss, grad, count, metrics = run(True)
    torch.testing.assert_close(loss, before_loss, equal_nan=True)
    torch.testing.assert_close(grad, before_grad, equal_nan=True)
    torch.testing.assert_close(count, before_count)
    assert not torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.isfinite(torch.tensor(before_metrics["loss"]))
    assert metrics["dataset/general/tokens"] == 0
    assert "dataset/general/loss" not in metrics
    assert metrics["group/domain/general/tokens"] == 0
    assert "group/domain/general/loss" not in metrics
    assert metrics["group/domain/code%2Fa/loss"] == metrics["dataset/code%2Fa/loss"]
    assert metrics["dataset/code%2Fa/loss"] == pytest.approx(torch.log(torch.tensor(4.0)).item())
    # A nonfinite supervised token must remain visible; do not sanitize it.
    sums = dataset_loss_sums(("active",), [0], torch.tensor([bad]), [torch.ones(1)], count_samples=True)
    active = finalize_dataset_loss_metrics({key: value.item() for key, value in sums.items()})
    torch.testing.assert_close(torch.tensor(active["dataset/active/loss"]), torch.tensor(bad), equal_nan=True)


@pytest.mark.parametrize("cp_size", [None, 1, 2], ids=["static", "dynamic-1", "dynamic-2"])
def test_cp_statistics_count_each_source_once(monkeypatch, cp_size):
    loss_module, cp = _backend(monkeypatch, cp_size=4)
    cp.mpu.get_data_parallel_world_size = lambda **_: 1
    args = _args()
    lengths = [8, 7, 6, 5]
    ids = [0, 0, 0, 1]
    masks = [F.pad(torch.ones(n - 1), (0, 1)) for n in lengths]
    logs = []
    for rank in range(4):
        monkeypatch.setattr(cp.mpu, "get_context_parallel_rank", lambda: rank)
        batch = dict(
            total_lengths=lengths.copy(),
            response_lengths=lengths.copy(),
            dataset_ids=ids.copy(),
            loss_masks=masks.copy(),
            row_ids=list(range(4)),
            sft_metric_groups=[{"domain": "general"}] * 3 + [{"domain": "code/a"}],
        )
        cp_kwargs = {}
        if cp_size is not None:
            assert cp.dynamic_cp_split_data(batch, 8 // cp_size) == cp_size
            cp_kwargs = dict(dynamic_cp_size=cp_size, dynamic_cp_rank=rank % cp_size)
            batch.update(cp_kwargs)
        local = [
            cp.slice_log_prob_with_cp(
                torch.full((n,), float(row + 1)),
                n,
                n,
                **cp_kwargs,
            )
            for row, n in zip(batch["row_ids"], batch["total_lengths"], strict=True)
        ]
        logs.append(loss_module._sft_loss_metrics(args, batch, torch.tensor(0.0), torch.cat(local)))
    summed = {key: sum(log.get(key, 0) for log in logs).item() for key in set().union(*logs)}
    metrics = loss_module.normalize_reduced_loss_metrics(list(summed), [22, *summed.values()])
    assert metrics["dataset/general/samples"] == 3
    assert metrics["dataset/code%2Fa/samples"] == 1
    assert metrics["dataset/general/tokens"] == 18
    assert metrics["dataset/code%2Fa/tokens"] == 4
    assert metrics["dataset/general/loss"] == pytest.approx((7 + 2 * 6 + 3 * 5) / 18)
    assert metrics["dataset/code%2Fa/loss"] == 4
    for source in ("general", "code%2Fa"):
        for stat in ("loss", "tokens", "samples"):
            assert metrics[f"group/domain/{source}/{stat}"] == metrics[f"dataset/{source}/{stat}"]


def test_metadata_only_groups_use_supervised_token_weights_and_ignore_missing_labels(monkeypatch):
    loss_module, _ = _backend(monkeypatch)
    args = _args(_sft_dataset_names=())
    batch = dict(
        total_lengths=[2, 3, 1],
        response_lengths=[2, 3, 1],
        loss_masks=[torch.tensor([1, 0]), torch.ones(3), torch.zeros(1)],
        sft_metric_groups=[{"domain": "数学/代数", "channel": "think"}, {"domain": "数学/代数"}, {}],
    )
    raw = loss_module._sft_loss_metrics(
        args, batch, torch.tensor(123.0), torch.tensor([1.0, 90.0, 3.0, 5.0, 7.0, float("nan")])
    )
    metrics = loss_module.normalize_reduced_loss_metrics(list(raw), [4, *[v.item() for v in raw.values()]])
    assert metrics["loss"] == 123 / 4
    from urllib.parse import quote

    domain = quote("数学/代数", safe="")
    assert metrics[f"group/domain/{domain}/loss"] == 4
    assert metrics[f"group/domain/{domain}/tokens"] == 4
    assert metrics[f"group/domain/{domain}/samples"] == 2
    assert metrics["group/channel/think/loss"] == 1
    assert metrics["group/channel/think/tokens"] == 1
    assert not any(key.startswith("dataset/") for key in metrics)


def _metadata_reduction_worker(rank, directory):
    from pathlib import Path

    root = Path(directory)
    dist.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=25)
    )
    try:
        from unittest.mock import patch

        sent = []
        gather = dist.all_gather_object

        def record_gather(output, value, **kwargs):
            sent.append(value)
            return gather(output, value, **kwargs)

        known_keys = ()
        results = []
        rank_labels = (
            [[{"domain": "math"}, {"channel": "think"}], [{}], [{}], [{"domain": "code"}]]
            if rank == 0
            else [[{"domain": "code"}], [{"domain": "physics"}], [{}], [{}]]
        )
        with patch.object(dist, "all_gather_object", side_effect=record_gather):
            for labels in rank_labels:
                batches = []
                for label in labels:
                    sums = metadata_loss_sums(
                        [label], torch.tensor([2.0 if rank == 0 else 5.0]), [torch.ones(1)], count_samples=True
                    )
                    batches.append({"keys": ["loss", *sums], "values": torch.tensor([1.0, 7.0, *sums.values()])})
                keys, values = align_metadata_step_metrics(
                    batches, process_group=dist.group.WORLD, known_keys=known_keys
                )
                known_keys = tuple(keys)
                dist.all_reduce(values, group=dist.group.WORLD)
                raw = dict(zip(keys, values.tolist()[1:], strict=True))
                results.append({"denominator": values[0].item(), **finalize_metadata_loss_metrics(raw), **raw})
        (root / f"rank-{rank}.json").write_text(json.dumps({"metrics": results, "sent": sent}))
    finally:
        dist.destroy_process_group()


def test_metadata_step_reduction_aligns_disjoint_rank_labels_and_resets_counts(tmp_path):
    # Two real Gloo ranks catch length/order mismatches that a mocked collective
    # cannot. Only the detached statistics helper is distributed; no GPU needed.
    mp.spawn(_metadata_reduction_worker, args=(str(tmp_path),), nprocs=2, join=True)
    rank0 = json.loads((tmp_path / "rank-0.json").read_text())
    rank1 = json.loads((tmp_path / "rank-1.json").read_text())
    assert rank0["metrics"] == rank1["metrics"]
    first, introduced, absent, returned = rank0["metrics"]
    assert first["denominator"] == 3 and first["loss"] == 21
    assert first["group/domain/math/loss"] == 2
    assert first["group/domain/code/loss"] == 5
    assert first["group/channel/think/loss"] == 2
    assert first["group/domain/math/tokens"] == first["group/domain/code/tokens"] == 1
    assert introduced["group/domain/physics/loss"] == 5
    assert introduced["group/domain/math/tokens"] == 0
    assert absent["denominator"] == 2 and absent["loss"] == 14
    assert absent["group/domain/math/tokens"] == absent["group/domain/code/tokens"] == 0
    assert "group/domain/math/loss" not in absent
    assert returned["group/domain/code/tokens"] == 1
    assert returned["group/domain/code/loss"] == 2
    assert returned["group/domain/physics/tokens"] == 0
    assert rank0["sent"][1:] == [[], [], []]
    assert rank1["sent"][1:] == [
        [f"_sft_group/domain/physics/{stat}" for stat in ("nll_sum", "samples", "tokens")],
        [],
        [],
    ]
