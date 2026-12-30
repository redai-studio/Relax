# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run Megatron's training step with CPU AdamW and real Gloo collectives."""

import copy
import math
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from megatron.core.optimizer import OptimizerConfig
from megatron.core.optimizer.optimizer import ChainedOptimizer

from relax.backends.megatron import model as training
from relax.models.qwen3_5.grad_norm import finite_norm
from relax.utils.agentic_obs import train_hooks
from relax.utils.training.nonfinite_grad import (
    NonFiniteGradientNormError,
    configure_nonfinite_guard,
    install_nonfinite_guard,
)
from tests.cpu.backends.megatron.test_zero_token_step import _make_args


@contextmanager
def gloo_group(tmp_path: Path, rank: int = 0, world_size: int = 1) -> Iterator[None]:
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "init").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


class Chunk:
    def __init__(self) -> None:
        self.ddp_config = SimpleNamespace(check_for_nan_in_grad=False)
        self.buffer = torch.zeros(2)
        self.clears = 0

    def zero_grad_buffer(self) -> None:
        self.clears += 1
        self.buffer.zero_()


class _AdamChild:
    """CPU child with its own local norm group for MCore's composite norm path."""

    def __init__(self, config: OptimizerConfig, param: torch.Tensor) -> None:
        self.config = config
        self.param = param
        self.optimizer = torch.optim.AdamW([param], lr=config.lr, weight_decay=config.weight_decay)
        self.param_groups = self.optimizer.param_groups
        self.group = object()
        self.clears = 0

    def prepare_grads(self) -> bool:
        return False

    def get_grad_norm(self) -> float:
        return self.param.grad.norm().item()

    def get_grad_stats_parallel_group(self) -> object:
        return self.group

    def get_parameters(self) -> list[torch.Tensor]:
        return [self.param]

    def step_with_ready_grads(self) -> bool:
        self.optimizer.step()
        return True

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.clears += 1
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return self.optimizer.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state)


def adam_chain(param: torch.Tensor) -> ChainedOptimizer:
    config = OptimizerConfig(lr=0.01, weight_decay=0.1, clip_grad=0.0)
    # Distinct child groups keep the norm local until the installed guard synchronizes it.
    other = torch.nn.Parameter(param.detach().clone())
    return ChainedOptimizer([_AdamChild(config, other), _AdamChild(config, param)])


def run_train_step(
    optimizer: ChainedOptimizer, scheduler: SimpleNamespace | None, chunk: Chunk, grad: torch.Tensor
) -> tuple[dict[str, float], float, bool]:
    args = _make_args()
    args.check_for_nan_in_loss_and_grad = False
    args.calculate_per_token_loss = False
    updates = []

    def forward_backward(**kwargs: object) -> list[dict[str, object]]:
        # train_one_step clears gradients on entry. Supply them at the backward boundary.
        for child in optimizer.chained_optimizers:
            child.param.grad = grad.clone()
        chunk.buffer.fill_(float("nan"))
        return [{"keys": ["loss"], "values": torch.tensor([1.0, 1.0]), "num_tokens": torch.tensor(1)}]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training, "get_args", lambda: args)
        patch.setattr(training, "get_forward_backward_func", lambda: forward_backward)
        patch.setattr(training.mpu, "is_pipeline_last_stage", lambda **kw: True)
        patch.setattr(training.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
        patch.setattr(training.mpu, "get_data_parallel_group", lambda **kw: dist.group.WORLD)
        # Allocate the zero-token signal on CPU, keeping all reductions on the real group.
        patch.setattr(torch.cuda, "current_device", lambda: "cpu")
        patch.setattr(train_hooks, "record_optimizer_result", updates.append)
        metrics, norm = training.train_one_step(
            args=args,
            rollout_id=128,
            step_id=128,
            data_iterator=[[]],
            model=[chunk],
            optimizer=optimizer,
            opt_param_scheduler=scheduler,
            num_microbatches=1,
            step_global_batch_size=1600,
        )
    (updated,) = updates
    return metrics, norm, updated


def exercise_skip(rank: int, bad: float) -> None:
    chunk = Chunk()
    opt = adam_chain(torch.nn.Parameter(torch.tensor([1.0, -2.0])))
    install_nonfinite_guard(opt, [chunk], process_group=dist.group.WORLD)
    scheduler_calls = []
    scheduler = SimpleNamespace(step=lambda increment: scheduler_calls.append(increment))
    metrics, _, updated = run_train_step(opt, scheduler, chunk, torch.tensor([0.3, -0.2]))
    assert updated and metrics["skipped_nonfinite_grad"] == 0
    assert metrics["nonfinite_skips_in_process"] == 0
    children = opt.chained_optimizers
    before_params = [child.param.detach().clone() for child in children]
    before_state = copy.deepcopy(opt.state_dict())

    # Rank 1 has finite local gradients and must still reject rank 0's bad step.
    with mock.patch.object(training.logger, "error") as error:
        metrics, norm, updated = run_train_step(opt, scheduler, chunk, torch.tensor([bad if rank == 0 else 0.4, 0.5]))
    assert metrics["skipped_nonfinite_grad"] == 1 and not updated
    assert math.isnan(norm)
    assert metrics["nonfinite_skips_in_process"] == 1
    error.assert_called_once()
    log_args, log_kwargs = error.call_args
    assert "NONFINITE_GRAD_STEP_SKIPPED" in log_args[0]
    assert "PARAMETERS/ADAM/LR/WD NOT UPDATED" in log_args[0]
    assert "TRAINING CONTINUES" in log_args[0]
    assert log_kwargs["exc_info"] is True
    assert scheduler_calls == [1600]
    torch.testing.assert_close(opt.state_dict(), before_state, rtol=0, atol=0)
    for child, before in zip(children, before_params, strict=True):
        torch.testing.assert_close(child.param, before, rtol=0, atol=0)
        assert child.param.grad is None
        assert child.clears == chunk.clears == 4  # Entry and exit of both steps.
    assert chunk.buffer.count_nonzero() == 0

    # A plain AdamW sees only the healthy gradients, including decoupled weight decay.
    reference = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    adam = torch.optim.AdamW([reference], lr=0.01, weight_decay=0.1)
    for grad in ([0.3, -0.2], [-0.1, 0.4]):
        reference.grad = torch.tensor(grad)
        adam.step()
        adam.zero_grad()
    metrics, _, updated = run_train_step(opt, scheduler, chunk, torch.tensor([-0.1, 0.4]))
    assert updated and metrics["skipped_nonfinite_grad"] == 0
    assert metrics["nonfinite_skips_in_process"] == 1
    assert scheduler_calls == [1600, 1600]
    for child in children:
        torch.testing.assert_close(child.param, reference, rtol=0, atol=0)
        torch.testing.assert_close(child.state_dict(), adam.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_skip_preserves_adam_and_next_update(tmp_path: Path, bad: float) -> None:
    with gloo_group(tmp_path):
        exercise_skip(rank=0, bad=bad)


def test_skip_requires_guard_and_opt_in(tmp_path: Path) -> None:
    with gloo_group(tmp_path):
        opt = adam_chain(torch.nn.Parameter(torch.ones(2)))
        # A local finite check alone provides no synchronized skip guarantee.
        get_norm = opt.get_grad_norm
        opt.get_grad_norm = lambda: finite_norm(get_norm())
        with pytest.raises(NonFiniteGradientNormError):
            run_train_step(opt, None, Chunk(), torch.tensor([float("nan"), 0.0]))


@pytest.mark.parametrize("error", [FloatingPointError("unrelated"), RuntimeError("CUDA or NCCL failure")])
def test_unrelated_errors_propagate(tmp_path: Path, error: Exception) -> None:
    with gloo_group(tmp_path):
        chunk = Chunk()
        opt = adam_chain(torch.nn.Parameter(torch.ones(2)))
        install_nonfinite_guard(opt, [chunk], process_group=dist.group.WORLD)
        opt.chained_optimizers[0].optimizer.step = mock.Mock(side_effect=error)
        with pytest.raises(type(error), match=str(error)):
            run_train_step(opt, None, chunk, torch.ones(2))


def distributed_worker(rank: int, tmp_path: Path) -> None:
    with gloo_group(tmp_path, rank=rank, world_size=2):
        exercise_skip(rank=rank, bad=float("nan"))


def test_one_bad_rank_causes_all_ranks_to_skip_and_continue(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(distributed_worker, args=(tmp_path,), nprocs=2, join=True)


def test_generic_guard_defaults_off_without_changing_bucket_checks(monkeypatch):
    monkeypatch.delenv("RELAX_SKIP_NONFINITE_GRAD", raising=False)
    monkeypatch.delenv("RELAX_QWEN35_SKIP_NONFINITE_GRAD", raising=False)
    args = SimpleNamespace(check_for_nan_in_loss_and_grad=True, only_load_weight=False)
    assert configure_nonfinite_guard(args) is False
    assert args.check_for_nan_in_loss_and_grad is True


@pytest.mark.parametrize("tp,pp,cp,ep", [(1, 1, 4, 8), (4, 1, 1, 8), (2, 4, 1, 8), (2, 4, 4, 8)])
def test_generic_guard_configuration_does_not_restrict_topology(monkeypatch, tp, pp, cp, ep):
    monkeypatch.setenv("RELAX_SKIP_NONFINITE_GRAD", "1")
    args = SimpleNamespace(
        bf16=True,
        only_load_weight=False,
        fp16=False,
        check_for_nan_in_loss_and_grad=True,
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        context_parallel_size=cp,
        expert_model_parallel_size=ep,
    )
    assert configure_nonfinite_guard(args) is True
    assert args.check_for_nan_in_loss_and_grad is False


@pytest.mark.parametrize("option", ["fp8", "use_megatron_fsdp", "chunked_optimizer_state_offload"])
def test_unvalidated_storage_modes_fail_explicitly(monkeypatch, option):
    monkeypatch.setenv("RELAX_SKIP_NONFINITE_GRAD", "1")
    args = SimpleNamespace(bf16=True, fp16=False, check_for_nan_in_loss_and_grad=True, only_load_weight=False)
    setattr(args, option, True)
    with pytest.raises(ValueError, match=option):
        configure_nonfinite_guard(args)


@pytest.mark.parametrize("sample_count", [None, 4], ids=["token-mean", "grpo-sample-mean"])
def test_real_mcore_chain_guard_survives_checkpoint_and_skips_all_children(
    tmp_path: Path, sample_count: int | None
) -> None:
    """Actual MCore step/get_norm/load_state_dict, using CPU Adam children.

    Different child norm groups exercise MCore's composite-norm path. This does
    not emulate CUDA DistributedOptimizer/HDO or claim their runtime
    validation.
    """
    with gloo_group(tmp_path):
        chain = adam_chain(torch.nn.Parameter(torch.tensor([1.0, 2.0])))
        children = chain.chained_optimizers
        model = [Chunk()]
        install_nonfinite_guard(chain, model, process_group=dist.group.WORLD)
        method = chain.get_grad_norm
        for child in children:
            child.param.grad = torch.tensor([0.1, -0.2])
        from relax.hot_tune.megatron.trial_step import StepObservation
        from relax.hot_tune.trial import TrialRejected

        group = dist.group.WORLD
        # Sample-mean GRPO supplies only numerators. Four samples contribute eight loss units.
        totals = [0.0 if sample_count else 4.0, 8.0]
        trial = {"policy": {"loss_bounds": [0.0, 1.0], "grad_norm_bounds": [0.0, 10.0]}}
        with pytest.raises(TrialRejected):
            StepObservation(group, trial).optimizer_step(chain, ["loss"], totals, sample_count=sample_count)
        assert all(not child.optimizer.state for child in children)
        assert chain.get_grad_norm is method
        baseline = StepObservation(group, None)
        assert baseline.optimizer_step(chain, ["loss"], totals, sample_count=sample_count)[0]
        assert baseline.result.optimizer_updated and baseline.result.loss == 2.0
        assert baseline.result.grad_norm == pytest.approx((2 * (0.1**2 + 0.2**2)) ** 0.5)
        state = copy.deepcopy(chain.state_dict())
        chain.load_state_dict(copy.deepcopy(state))
        install_nonfinite_guard(chain, model, process_group=dist.group.WORLD)
        assert chain.get_grad_norm is method
        before = [child.param.detach().clone() for child in children]
        children[1].param.grad[0] = float("nan")
        # A bad second child must prevent the first child from updating too.
        with pytest.raises(NonFiniteGradientNormError):
            chain.step()
        for i, child in enumerate(children):
            torch.testing.assert_close(child.param, before[i], rtol=0, atol=0)
            for key, value in state[i]["state"][0].items():
                torch.testing.assert_close(child.state_dict()["state"][0][key], value, rtol=0, atol=0)
        chain.zero_grad()
        for child in children:
            assert child.param.grad is None
            child.param.grad = torch.tensor([0.3, 0.4])
        assert chain.step()[0]
        for child in children:
            assert child.state_dict()["state"][0]["step"] == 2


def test_chunked_guard_accepts_fp32_precision_aware_adam(monkeypatch):
    monkeypatch.setenv("RELAX_SKIP_NONFINITE_GRAD", "1")
    args = SimpleNamespace(
        bf16=True,
        only_load_weight=False,
        chunked_optimizer_state_offload=True,
        use_precision_aware_optimizer=True,
        store_param_remainders=False,
        optimizer_cpu_offload=False,
        optimizer="adam",
        overlap_param_gather=False,
        main_params_dtype=torch.float32,
        main_grads_dtype=torch.float32,
        exp_avg_dtype=torch.float32,
        exp_avg_sq_dtype=torch.float32,
        check_for_nan_in_loss_and_grad=True,
    )
    assert configure_nonfinite_guard(args)
    assert args.check_for_nan_in_loss_and_grad is False
