# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.utils.distributed_utils import init_gloo_group
from relax.utils.training import moe_permute_warmup as warmup


def test_moe_warmup_checks_values_gradients_and_contiguous_upstream() -> None:
    upstream_layouts = []

    def permute(hidden, probs, mask, output_rows):
        expert_ids, row_ids = mask.t().nonzero(as_tuple=True)
        assert row_ids.numel() == output_rows
        permuted_probs = probs[row_ids, expert_ids]
        output = hidden.index_select(0, row_ids).masked_fill(permuted_probs[:, None] == 0, 0)
        permuted_probs.register_hook(lambda grad: upstream_layouts.append(grad.is_contiguous()))
        return output, permuted_probs, row_ids

    def unpermute(values, row_ids, restore_shape):
        output = values.new_zeros(restore_shape).index_add_(0, row_ids, values)
        output.register_hook(lambda grad: upstream_layouts.append(grad.is_contiguous()))
        return output

    for rows in (256, 512):
        warmup._run_case(torch, torch.device("cpu"), rows, (16, 8, 4), permute, unpermute)
    assert upstream_layouts == [True, True, True, True]

    def invalid_output(values, row_ids, restore_shape):
        return unpermute(values, row_ids, restore_shape) * 0

    with pytest.raises(warmup._WarmupError, match="unpermuted activations"):
        warmup._run_case(torch, torch.device("cpu"), 256, (16, 8, 4), permute, invalid_output)


def test_moe_warmup_target_monitor_restores_hooks_on_exception() -> None:
    class Chain(list):
        add = list.append

        def __call__(self, *args):
            for callback in self:
                callback(*args)

    class Target:
        def _bench(self, candidate):
            return candidate + 1

    target = Target()
    other = Mock()
    start, end = Chain([other]), Chain()
    runtime = SimpleNamespace(kernel_load_start_hook=start, kernel_load_end_hook=end)
    with pytest.raises(RuntimeError, match="interrupt"):
        with warmup._observe_target(target, runtime) as counts:
            start(None, None, "_unpermute_kernel", {}, "test-hash")
            end(None, None, "_unpermute_kernel", {}, "test-hash")
            start(None, None, "different_kernel", {}, "other")
            assert target._bench(2) == 3
            assert counts == {
                "load_start": {"test-hash": 1},
                "load_end": {"test-hash": 1},
                "bench": {"_unpermute_kernel": 1},
            }
            raise RuntimeError("interrupt")
    assert "_bench" not in vars(target)
    assert target._bench(3) == 4
    assert start == [other] and not end


def _check_actor_warmup(rank: int, rendezvous: str, failure: str | None) -> None:
    args = SimpleNamespace(
        hidden_size=2048,
        num_experts=256,
        moe_router_topk=8,
        bf16=True,
        moe_router_dtype="fp32",
        moe_permute_fusion=True,
        moe_token_dispatcher_type="alltoall",
    )
    events = []
    context = Mock(return_value=73)

    def run_native_warmup(device: int, geometry: tuple[int, int, int]) -> list[dict[str, int]]:
        events.append(("warm", device, geometry))
        return []

    def run_step(rollout_id: int, step_id: int = 0) -> None:
        warmup.warmup_before_train_step(args, rollout_id, step_id, None, None, None)

    drained = [("drain", 3)]
    warmed = [("warm", 3, (2048, 256, 8))]
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=5))
    try:
        init_gloo_group(distributed_timeout_minutes=0.1)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(warmup, "_cuda_context_id", context)
            patch.setattr(torch.cuda, "current_device", lambda: 3)
            patch.setattr(torch.cuda, "synchronize", lambda device: events.append(("drain", device)))
            patch.setattr(warmup, "_warm_device", run_native_warmup)

            run_step(19)
            run_step(19, 1)
            assert events == drained + warmed
            events.clear()

            if failure == "context lookup":
                if rank == 1:
                    context.side_effect = ValueError("private CUDA diagnostic")
                with pytest.raises(RuntimeError, match=r"context lookup failed: \[None, 'ValueError'\]"):
                    run_step(20)
                context.side_effect = None
                run_step(20)
                assert events == []
                return

            if rank == 1 or failure == "execution":
                context.return_value = 74
            if failure == "execution":
                with pytest.MonkeyPatch.context() as fail:
                    if rank == 1:
                        fail.setattr(warmup, "_warm_device", Mock(side_effect=RuntimeError("private CUDA diagnostic")))
                    with pytest.raises(RuntimeError, match=r"execution failed: \[None, 'RuntimeError'\]"):
                        run_step(20)
                assert events == drained + (warmed if rank == 0 else [])
                events.clear()

            run_step(20)
            run_step(20, 1)
            assert events == drained + (warmed if rank == 1 or failure == "execution" else [])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the CPU Gloo backend")
@pytest.mark.parametrize("failure", [None, "context lookup", "execution"], ids=["mixed-ready", "context", "execution"])
def test_moe_warmup_coordinates_actor_ranks(tmp_path: Path, failure: str | None) -> None:
    mp.spawn(_check_actor_warmup, args=((tmp_path / "gloo").as_uri(), failure), nprocs=2)
