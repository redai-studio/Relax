# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Dense and distributed oracles for SC scoring and Megatron loss
integration."""

import importlib
import sys
from datetime import timedelta
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


class _TPReduce(torch.autograd.Function):
    """Megatron's forward SUM / backward identity mapping for CPU tests."""

    @staticmethod
    def forward(ctx, value, process_group):
        result = value.clone()
        dist.all_reduce(result, group=process_group)
        return result

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _backend(monkeypatch, *, rank=0, cp_size=1, tp_size=1):
    # Restore both import caches: first imports under the stub must not leave
    # fake process groups in later tests, including real Megatron GPU tests.
    parent = importlib.import_module("relax.backends.megatron")
    for leaf in ("loss", "cp_utils", "score_centering"):
        name = f"relax.backends.megatron.{leaf}"
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
        sys.modules.pop(name)
        monkeypatch.setattr(parent, leaf, None, raising=False)

    tp_group = None
    if dist.is_initialized():
        if tp_size > 1:
            tp_group = dist.group.WORLD
        else:
            groups = [dist.new_group([i]) for i in range(dist.get_world_size())]
            tp_group = groups[rank]
    mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: cp_size,
        get_context_parallel_rank=lambda: rank if cp_size > 1 else 0,
        get_context_parallel_group=lambda: dist.group.WORLD if cp_size > 1 else None,
        get_dynamic_data_context_parallel_groups=lambda group_size: dist.group.WORLD,
        get_tensor_model_parallel_world_size=lambda: tp_size,
        get_tensor_model_parallel_rank=lambda: rank if tp_size > 1 else 0,
        get_tensor_model_parallel_group=lambda: tp_group,
    )
    megatron = ModuleType("megatron")
    core = ModuleType("megatron.core")
    core.mpu = mpu
    mappings = ModuleType("megatron.core.tensor_parallel.mappings")
    mappings.reduce_from_tensor_model_parallel_region = lambda value: _TPReduce.apply(value, tp_group)
    for name, module in (
        ("megatron", megatron),
        ("megatron.core", core),
        ("megatron.core.tensor_parallel.mappings", mappings),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    loss = importlib.import_module("relax.backends.megatron.loss")
    monkeypatch.setattr(loss, "mpu", mpu)
    cp = importlib.import_module("relax.backends.megatron.cp_utils")
    monkeypatch.setattr(cp, "mpu", mpu)
    return loss, cp


def _args(**overrides):
    values = dict(
        opd_norm_mode="tail",
        opd_log_prob_min_clamp=None,
        opd_loss_coef=0.0,
        opd_kl_coef=1.0,
        opd_fkl_entropy_threshold=0.8,
        opd_teacher_key=None,
        advantage_estimator="score_centering",
        loss_type="policy_loss",
        opd_log_prob_top_k=0,
        task_type="causal_lm",
        score_centering_vocab_size=5,
        rollout_temperature=0.7,
        log_probs_chunk_size=-1,
        qkv_format="thd",
        allgather_cp=False,
        entropy_coef=0.1,
        use_kl_loss=False,
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_opsm=False,
        use_tis=False,
        get_mismatch_metrics=False,
        custom_pg_loss_reducer_function_path=None,
        score_centering_is="none",
        mtp_only_training=False,
        score_centering_tis_clip=2.0,
        score_centering_mis_low=0.5,
        score_centering_mis_high=5.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("already_imported", [False, True])
def test_score_centering_backend_restores_import_caches(monkeypatch, already_imported):
    parent = importlib.import_module("relax.backends.megatron")
    originals = {}
    for leaf in ("loss", "cp_utils", "score_centering"):
        name = f"relax.backends.megatron.{leaf}"
        if already_imported:
            originals[leaf] = ModuleType(name)
            originals[leaf].mpu = object()
            monkeypatch.setitem(sys.modules, name, originals[leaf])
            monkeypatch.setattr(parent, leaf, originals[leaf], raising=False)
        else:
            monkeypatch.delitem(sys.modules, name, raising=False)
            monkeypatch.delattr(parent, leaf, raising=False)

    with pytest.MonkeyPatch.context() as isolated:
        loss, cp = _backend(isolated)
        assert loss.mpu is cp.mpu is sys.modules["megatron.core"].mpu
        assert parent.loss is loss and parent.cp_utils is cp
        assert parent.score_centering.mpu is loss.mpu
        assert callable(loss.get_log_probs_and_entropy)

    for leaf in ("loss", "cp_utils", "score_centering"):
        name = f"relax.backends.megatron.{leaf}"
        if already_imported:
            assert sys.modules[name] is originals[leaf]
            assert getattr(parent, leaf) is originals[leaf]
        else:
            assert name not in sys.modules
            assert not hasattr(parent, leaf)


def _score_inputs():
    torch.manual_seed(17)
    logits = torch.randn(1, 8, 8)
    # Padded vocabulary dominates if the scoring path forgets the real size.
    logits[..., 5:] = 30
    tokens = torch.tensor([1, 2, 0, 4, 1, 3, 2, 0])
    ids = torch.tensor([[0, 2], [4, 1], [3, 2], [0, 4], [1, 2], [3, 0]])
    return logits, tokens, ids


def _dense_scoring(logits, tokens, ids, temperature):
    logp = (logits[0, 1:7, :5] / temperature).log_softmax(-1)
    sample = logp.gather(-1, tokens[2:, None]).squeeze(-1)
    head = logp.gather(-1, ids)
    entropy = -(logp.exp() * logp).sum(-1)
    return sample, head, entropy


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_scoring_uses_real_vocab_once_for_sample_head_and_entropy(monkeypatch, dtype):
    loss, _ = _backend(monkeypatch)
    args = _args(log_probs_chunk_size=2)
    base, tokens, ids = _score_inputs()
    base = base.to(dtype)
    logits = base.clone().requires_grad_()
    oracle_logits = base.float().clone().requires_grad_()
    _, result = loss.get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=[tokens],
        total_lengths=[8],
        response_lengths=[6],
        gather_topk_token_ids=[ids],
        with_entropy=True,
        with_topk=True,
        topk_k=3,
    )
    expected = _dense_scoring(oracle_logits, tokens, ids, args.rollout_temperature)
    actual = tuple(result[key][0] for key in ("log_probs", "topk_log_probs", "entropy"))
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference)
    sum(value.sum() for value in actual).backward()
    sum(value.sum() for value in expected).backward()
    torch.testing.assert_close(result["topk_token_ids"][0], oracle_logits[0, 1:7, :5].topk(3).indices)
    torch.testing.assert_close(logits.grad, oracle_logits.grad.to(dtype), atol=1e-6, rtol=1e-3)
    torch.testing.assert_close(logits, base)
    assert torch.count_nonzero(logits.grad[..., 5:]) == 0

    # ActorFwd/reference use the same helper without requesting head candidates.
    _, reference = loss.get_log_probs_and_entropy(
        base,
        args=args,
        unconcat_tokens=[tokens],
        total_lengths=[8],
        response_lengths=[6],
    )
    torch.testing.assert_close(reference["log_probs"][0], expected[0])


@pytest.mark.parametrize("dynamic,zigzag_allgather", [(False, False), (True, False), (False, True)])
def test_scoring_ring_and_dynamic_cp_align_head_rows(monkeypatch, dynamic, zigzag_allgather):
    args = _args(allgather_cp=zigzag_allgather)
    base, tokens, ids = _score_inputs()
    expected = _dense_scoring(base, tokens, ids, args.rollout_temperature)
    for rank in range(2):
        loss, cp = _backend(monkeypatch, rank=rank, cp_size=2)
        # CP=2 owns chunks (rank, 3-rank), each containing two logits.
        owned = torch.cat((torch.arange(2 * rank, 2 * rank + 2), torch.arange(6 - 2 * rank, 8 - 2 * rank)))
        cp_kwargs = {"dynamic_cp_size": 2, "dynamic_cp_rank": rank} if dynamic else {}
        local_ids = cp.slice_log_prob_with_cp(ids, 8, 6, **cp_kwargs)
        _, result = loss.get_log_probs_and_entropy(
            base[:, owned],
            args=args,
            unconcat_tokens=[tokens],
            total_lengths=[8],
            response_lengths=[6],
            gather_topk_token_ids=[local_ids],
            with_entropy=True,
            cp_output_is_zigzag=zigzag_allgather,
            **cp_kwargs,
        )
        for key, reference in zip(("log_probs", "topk_log_probs", "entropy"), expected, strict=True):
            torch.testing.assert_close(result[key][0], cp.slice_log_prob_with_cp(reference, 8, 6, **cp_kwargs))


def test_dynamic_cp_one_skips_static_allgather_redistribution(monkeypatch):
    loss, _ = _backend(monkeypatch, rank=1, cp_size=2)
    base, tokens, ids = _score_inputs()
    args = _args(allgather_cp=True)
    _, result = loss.get_log_probs_and_entropy(
        base,
        args=args,
        unconcat_tokens=[tokens],
        total_lengths=[8],
        response_lengths=[6],
        gather_topk_token_ids=[ids],
        with_entropy=True,
        dynamic_cp_size=1,
        dynamic_cp_rank=0,
    )
    expected = _dense_scoring(base, tokens, ids, args.rollout_temperature)
    for key, reference in zip(("log_probs", "topk_log_probs", "entropy"), expected, strict=True):
        torch.testing.assert_close(result[key][0], reference)


def test_policy_sc_masked_placeholders_and_mismatch_only_preserve_gradient(monkeypatch):
    loss, _ = _backend(monkeypatch)
    base, tokens, ids = _score_inputs()
    mask = torch.tensor([1, 0, 1, 1, 0, 1])
    q_logp = torch.full((6,), -2.0).masked_fill(mask == 0, float("-inf"))
    q_head = torch.full((6, 2), -2.5).masked_fill(mask[:, None] == 0, float("-inf"))
    q_head[0] = torch.tensor([0.3, 0.7]).log()
    q_logp[0] = q_head[0, 0]
    coverage = torch.tensor([True, False, False, False, False, False])
    ids = ids.masked_fill(mask[:, None] == 0, -1)
    monkeypatch.setattr(loss, "compute_policy_opd_loss", lambda **kwargs: (None, {}))
    monkeypatch.setattr(loss, "vanilla_tis_function", lambda **kwargs: pytest.fail("SC entered external TIS"))
    results = []
    for diagnostics in (False, True):
        logits = base.clone().requires_grad_()
        batch = {
            "advantages": [torch.tensor([1.0, float("nan"), -1.0, 2.0, float("nan"), 0.5])],
            "log_probs": [q_logp],
            "rollout_log_probs": [q_logp],
            "rollout_topk_token_ids": [ids],
            "rollout_topk_log_probs": [q_head],
            "rollout_topk_support_complete": [coverage],
            "unconcat_tokens": [tokens],
            "total_lengths": [8],
            "response_lengths": [6],
            "loss_masks": [mask],
        }
        value, metrics = loss.policy_loss_function(
            _args(get_mismatch_metrics=diagnostics), batch, logits, lambda x: (x * mask).sum()
        )
        assert torch.isfinite(value)
        assert all(torch.isfinite(metric) for metric in metrics.values())
        assert metrics["sc_support_aligned"] == 0.25
        value.backward()
        assert torch.isfinite(logits.grad).all()
        results.append((value, logits.grad))
    torch.testing.assert_close(results[0][0], results[1][0])
    torch.testing.assert_close(results[0][1], results[1][1])


def _distributed_scoring_worker(rank, init_file, kind):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            is_cp = kind.startswith("cp")
            loss, cp = _backend(monkeypatch, rank=rank, tp_size=2 if kind == "tp" else 1, cp_size=2 if is_cp else 1)
            bridge_zigzag = kind == "cp_bridge_zigzag"
            args = _args(allgather_cp=is_cp, log_probs_chunk_size=2)
            cp_kwargs = {}
            if kind == "cp_dynamic":
                cp_kwargs = {"dynamic_cp_size": 2, "dynamic_cp_rank": rank}
                # The effective group/rank must win over static max-CP state.
                monkeypatch.setattr(loss.mpu, "get_context_parallel_rank", lambda: 1 - rank)
                monkeypatch.setattr(loss.mpu, "get_context_parallel_world_size", lambda: 4)
            base, tokens, ids = _score_inputs()
            expected_base = base.clone().requires_grad_()
            expected = _dense_scoring(expected_base, tokens, ids, args.rollout_temperature)
            response_length = 1 if kind == "cp_empty_rank" else 6
            if response_length == 1:
                expected = tuple(value[-1:] for value in expected)
                ids = ids[-1:]
            if kind == "tp":
                local = base[..., rank * 4 : (rank + 1) * 4].clone().requires_grad_()
                local_ids = ids
            else:
                owned = (
                    [2 * rank, 2 * rank + 1, 6 - 2 * rank, 7 - 2 * rank]
                    if bridge_zigzag
                    else slice(rank * 4, (rank + 1) * 4)
                )
                local = base[:, owned].clone().requires_grad_()
                local_ids = cp.slice_log_prob_with_cp(ids, 8, response_length, **cp_kwargs)
            _, result = loss.get_log_probs_and_entropy(
                local,
                args=args,
                unconcat_tokens=[tokens],
                total_lengths=[8],
                response_lengths=[response_length],
                gather_topk_token_ids=[local_ids],
                with_entropy=True,
                cp_output_is_zigzag=bridge_zigzag,
                **cp_kwargs,
            )
            actual = tuple(result[key][0] for key in ("log_probs", "topk_log_probs", "entropy"))
            for value, reference in zip(actual, expected, strict=True):
                if is_cp:
                    reference = cp.slice_log_prob_with_cp(reference, 8, response_length, **cp_kwargs)
                torch.testing.assert_close(value, reference)
            # Mirrors loss_function's graph connection for empty CP ranks.
            (sum(value.sum() for value in actual) + 0 * local.sum()).backward()
            sum(value.sum() for value in expected).backward()
            expected_grad = (
                expected_base.grad[..., rank * 4 : (rank + 1) * 4] if kind == "tp" else expected_base.grad[:, owned]
            )
            torch.testing.assert_close(local.grad, expected_grad, atol=1e-6, rtol=1e-5)
    finally:
        dist.destroy_process_group()


def _distributed_scoring_matrix_worker(rank: int, init_dir: str) -> None:
    # Reuse interpreters; keep fresh process groups and monkeypatch scopes per case.
    torch.set_num_threads(1)
    for kind in ("tp", "cp", "cp_empty_rank", "cp_dynamic", "cp_bridge_zigzag"):
        try:
            _distributed_scoring_worker(rank, f"{init_dir}/{kind}", kind)
        except Exception as exc:
            raise RuntimeError(f"SC scenario {kind} failed on rank {rank}") from exc
    for recompute in (False, True):
        _distributed_bshd_scoring_worker(rank, f"{init_dir}/bshd-{recompute}", recompute)


def test_scoring_distributed_selected_probabilities_and_gradients(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("CPU distributed Gloo is unavailable")
    mp.spawn(_distributed_scoring_matrix_worker, args=(str(tmp_path),), nprocs=2, join=True)


def _distributed_bshd_scoring_worker(rank, init_file, recompute):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            loss, cp = _backend(monkeypatch, rank=rank, cp_size=2)
            args = _args(qkv_format="bshd", allgather_cp=True, entropy_coef=0.0 if recompute else 0.1)
            max_seq_len = 16 if recompute else 8
            cp_kwargs = {}
            if recompute:
                cp_kwargs = {"dynamic_cp_size": 2, "dynamic_cp_rank": rank}
                # Effective CP must override static state, including the CP1 fast path.
                monkeypatch.setattr(loss.mpu, "get_context_parallel_world_size", lambda: 1)
                monkeypatch.setattr(loss.mpu, "get_context_parallel_rank", lambda: 1 - rank)
            torch.manual_seed(17)
            base = torch.randn(2, max_seq_len, 8)
            base[..., 5:] = 30
            tokens = [torch.tensor([1, 2, 0, 4, 1, 3]), torch.tensor([1, 2, 0, 4, 1, 3, 2, 0])]
            total_lengths = [6, 8]
            response_lengths = [4, 5]
            ids = [torch.arange(length * 2).reshape(length, 2) % 5 for length in response_lengths]
            local_ids = [
                cp.slice_log_prob_with_cp(row, total, response, "bshd", max_seq_len, **cp_kwargs)
                for row, total, response in zip(ids, total_lengths, response_lengths, strict=True)
            ]
            oracle_logits = base.clone().requires_grad_()
            expected = {key: [] for key in ("log_probs", "topk_log_probs", "entropy", "topk_token_ids")}
            for index, (sample_tokens, total, response, candidates) in enumerate(
                zip(tokens, total_lengths, response_lengths, ids, strict=True)
            ):
                logits = oracle_logits[index, total - response - 1 : total - 1, :5]
                logp = (logits / args.rollout_temperature).log_softmax(-1)
                expected["log_probs"].append(logp.gather(-1, sample_tokens[-response:, None]).squeeze(-1))
                expected["topk_log_probs"].append(logp.gather(-1, candidates))
                expected["entropy"].append(-(logp.exp() * logp).sum(-1))
                expected["topk_token_ids"].append(logp.topk(2, dim=-1).indices)
            start, end = rank * (max_seq_len // 2), (rank + 1) * (max_seq_len // 2)
            local = base[:, start:end].clone().requires_grad_()
            grad_modes = []

            def compute_loss(model_logits):
                grad_modes.append(torch.is_grad_enabled())
                _, result = loss.get_log_probs_and_entropy(
                    model_logits,
                    args=args,
                    unconcat_tokens=tokens,
                    total_lengths=total_lengths,
                    response_lengths=response_lengths,
                    max_seq_lens=[max_seq_len, max_seq_len],
                    gather_topk_token_ids=local_ids,
                    with_entropy=True,
                    with_topk=True,
                    topk_k=2,
                    **cp_kwargs,
                )
                for key, references in expected.items():
                    for actual, reference, total, response in zip(
                        result[key], references, total_lengths, response_lengths, strict=True
                    ):
                        sliced = cp.slice_log_prob_with_cp(
                            reference, total, response, "bshd", max_seq_len, **cp_kwargs
                        )
                        torch.testing.assert_close(actual, sliced)
                        if key == "topk_token_ids":
                            assert actual.dtype == torch.long and not actual.requires_grad
                        elif key == "entropy":
                            assert actual.requires_grad == (torch.is_grad_enabled() and args.entropy_coef != 0)
                keys = ("log_probs", "topk_log_probs") + (("entropy",) if args.entropy_coef != 0 else ())
                return sum(value.sum() for key in keys for value in result[key])

            if recompute:
                from torch.utils.checkpoint import checkpoint

                output = checkpoint(compute_loss, local, use_reentrant=True)
            else:
                output = compute_loss(local)
            output.backward()
            keys = ("log_probs", "topk_log_probs") + (("entropy",) if args.entropy_coef != 0 else ())
            sum(value.sum() for key in keys for value in expected[key]).backward()
            torch.testing.assert_close(local.grad, oracle_logits.grad[:, start:end], atol=1e-6, rtol=1e-5)
            assert grad_modes == ([False, True] if recompute else [True])
    finally:
        dist.destroy_process_group()


def test_scoring_only_normalizes_response_rows_and_builds_one_dense_gradient(monkeypatch):
    from torch.profiler import ProfilerActivity, profile

    loss, _ = _backend(monkeypatch)
    args = _args(qkv_format="bshd", score_centering_vocab_size=64, log_probs_chunk_size=2)
    logits = torch.randn(2, 2048, 64, requires_grad=True)
    total_lengths, response_lengths = [1501, 1777], [5, 3]
    tokens = [torch.zeros(length, dtype=torch.long) for length in total_lengths]
    candidates = [torch.zeros(length, 2, dtype=torch.long) for length in response_lengths]
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True) as profiler:
        _, result = loss.get_log_probs_and_entropy(
            logits,
            args=args,
            unconcat_tokens=tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=[2048, 2048],
            gather_topk_token_ids=candidates,
            with_entropy=True,
        )
        sum(value.sum() for values in result.values() for value in values).backward()

    dense_bytes = logits.numel() * logits.element_size()
    assert not [
        event
        for event in profiler.events()
        if event.name == "SliceBackward0" and event.cpu_memory_usage >= dense_bytes
    ]

    # Normalization and recomputation visit only response rows, even with a
    # long prompt and unequal padded sequences.
    vocab_rows = [
        event.input_shapes[0][0]
        for event in profiler.events()
        if event.name in {"aten::exp", "aten::exp_"}
        and event.input_shapes
        and len(event.input_shapes[0]) == 2
        and event.input_shapes[0][1] == logits.size(-1)
    ]
    assert sum(vocab_rows) == 2 * sum(response_lengths)
    assert max(vocab_rows) <= args.log_probs_chunk_size
    for i, (total, response) in enumerate(zip(total_lengths, response_lengths, strict=True)):
        assert torch.count_nonzero(logits.grad[i, : total - response - 1]) == 0
        assert torch.count_nonzero(logits.grad[i, total - 1 :]) == 0
