# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from relax.backends.fsdp_turbo import model_utils as mu


class _LM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lm_head = nn.Linear(3, 7, bias=False)

    def forward(self, inputs_embeds, **kwargs):
        return inputs_embeds


class _ImageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = _LM()
        self.hidden = nn.Parameter(torch.randn(1, 13, 3))
        self.model = SimpleNamespace(
            language_model=self.language_model,
            config=SimpleNamespace(
                media_placeholder_token_id=9, vision_config=SimpleNamespace(merge_kernel_size=(2, 2))
            ),
            _relax_kimi_sft=True,
        )

    def forward(self, input_ids, **kwargs):
        assert input_ids.shape == (1, 12)
        x = self.language_model(inputs_embeds=self.hidden, position_ids=None, attention_mask=None)
        return SimpleNamespace(logits=self.language_model.lm_head(x))


def _worker(rank: int, rendezvous: str) -> None:
    from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import kv_allgather

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=75))
    group = dist.group.WORLD
    try:
        torch.manual_seed(22)
        model = _ImageModel()
        data = dict(
            tokens=[torch.tensor([0, 9, 9, 1, 2, 3, 4, 5, 6, 1, 2, 3, 1])],
            total_lengths=[13],
            loss_masks=[torch.tensor([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1])],
            multimodal_train_inputs=[dict(pixel_values=torch.ones(8, 3), image_grid_thw=torch.tensor([[1, 2, 4]]))],
        )
        # The first prediction crosses the CP rank boundary. Ranks 1 and 3 have no targets.
        ref = F.cross_entropy(model.language_model.lm_head(model.hidden[0, [3, 10, 11]]), torch.tensor([2, 3, 1]))
        expected = torch.autograd.grad(ref, tuple(model.parameters()))
        mu._ulysses_cp_context = lambda: (group, rank, 4)
        actual, _ = mu.sft_microbatch_loss(
            model, data, [0], torch.device("cpu"), 1, per_token_loss=True, step_token_count=3
        )
        torch.testing.assert_close(actual, ref)
        actual.backward()
        for p, g in zip(model.parameters(), expected, strict=True):
            dist.all_reduce(p.grad, group=group)
            torch.testing.assert_close(p.grad / 4, g)
        v = torch.arange(12.0).reshape(4, 3).requires_grad_()
        full = kv_allgather(v, group, gather_dim=0)
        full[: (rank + 1) * 4].sum().backward()
        torch.testing.assert_close(v.grad, torch.full_like(v, 4 - rank))

    finally:
        dist.destroy_process_group()


def test_kimi_ulysses_sft_matches_full_sequence(tmp_path: Path) -> None:
    pytest.importorskip("fsdp_turbo.distributed.context_parallel.kv_allgather.utils")
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=4)


def _collective_worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=75))
    try:
        _check_collectives(rank, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def test_kimi_pairwise_collectives(tmp_path: Path) -> None:
    from torch.distributed.fsdp import FSDPModule

    if not hasattr(FSDPModule, "set_custom_all_gather") or not hasattr(dist, "all_gather_single"):
        pytest.skip("The Kimi pairwise recipe requires PyTorch 2.13 collective APIs")
    torch.multiprocessing.spawn(_collective_worker, args=((tmp_path / "store").as_uri(),), nprocs=4)


def _check_collectives(rank: int, group: dist.ProcessGroup) -> None:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from relax.backends.fsdp_turbo.performance_ops.pairwise_fsdp import (
        _PairwiseGather,
        _PairwiseScatter,
        configure_pairwise_fsdp,
    )

    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("side", "pair"))
    side, pair = mesh.get_group("side"), mesh.get_group("pair")
    gather = _PairwiseGather(side, pair)
    scatter = _PairwiseScatter(side, pair)
    for pg in (group, pair):
        x = torch.arange(3.0) + rank * 3
        actual = torch.empty(3 * pg.size())
        expected = torch.empty_like(actual)
        dist.all_gather_single(expected, x, group=pg)
        gather(actual, x, pg, async_op=True).wait()
        torch.testing.assert_close(actual, expected)
        y = torch.empty_like(x)
        scatter(y, actual + rank, pg, dist.ReduceOp.SUM, async_op=True).wait()
        torch.testing.assert_close(y, x * pg.size() + sum(dist.get_process_group_ranks(pg)))

    # Check that native FSDP uses the callbacks and still averages gradients exactly once.
    torch.manual_seed(42)
    ref = nn.Linear(8, 16)
    model = nn.Linear(8, 16)
    model.load_state_dict(ref.state_dict())
    fully_shard(model, mesh=init_device_mesh("cpu", (4,), mesh_dim_names=("fsdp",)))
    configure_pairwise_fsdp(SimpleNamespace(model=model), 4, "cpu")
    inputs = torch.randn(5, 8) + rank
    expected_y = ref(inputs)
    output = model(inputs)
    torch.testing.assert_close(output, expected_y)
    expected_y.square().sum().backward()
    output.square().sum().backward()
    for param, sharded in zip(ref.parameters(), model.parameters(), strict=True):
        dist.all_reduce(param.grad, group=group)
        torch.testing.assert_close(param.grad / 4, sharded.grad.full_tensor())


def test_kimi_full_recipe() -> None:
    import yaml

    from relax.backends.fsdp_turbo.performance_config import PerformanceConfig

    folder = Path(__file__).resolve().parents[4] / "configs/turbo_config"
    config = yaml.safe_load((folder / "kimi_k31_pro_1024xnpu.yaml").read_text())
    perf = PerformanceConfig.from_dict(config["relax_performance"])
    assert perf.kimi_pairwise_fsdp and perf.kimi_offload_expert_layers == 0
    assert config["optimizer"]["optimizer_type"] == "AdamWSwap"
    assert config["optimizer"]["prefetch_states_at_backward"] is None
    assert not config["model"]["skip_weight_load"]
    d = config["distributed"]
    assert d["fully_shard_parallel_size"] == d["expert_parallel_size"] * d["expert_fully_shard_parallel_size"] == 1024
    assert d["ulysses_parallel_size"] == 4 and d["expert_fsdp_local"]
    assert not d["ep_plan"]["fixed_router"]
    assert not PerformanceConfig.from_dict({}).kimi_pairwise_fsdp
    with pytest.raises(ValueError, match="nonnegative"):
        PerformanceConfig.from_dict({"kimi_offload_expert_layers": -1})
