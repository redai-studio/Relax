# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file

from relax.backends.fsdp_turbo import checkpoint, checkpoint_publication
from relax.backends.fsdp_turbo.deepseek_v41 import PAD_MULTIPLE, forward_nll
from relax.backends.fsdp_turbo.deepseek_v41.adapter import _policy_token_log_probs
from relax.backends.fsdp_turbo.deepseek_v41.weights import Checkpoint
from relax.backends.fsdp_turbo.model_utils import build_turbo_model, sft_microbatch_loss, sft_microbatch_nll_stats
from relax.backends.fsdp_turbo.performance_config import PerformanceConfig
from relax.backends.fsdp_turbo.sft_options import SFTModelOptions, get_sft_model_options, set_sft_model_options
from relax.backends.fsdp_turbo.turbo_config_utils import get_turbo_dp_size, validate_turbo_config
from relax.models.deepseekv41.assets import (
    FROZEN_BASE_RECORD,
    NATIVE_VISION_FILES,
    check_frozen_base,
    engram_digest,
    read_engram_digest,
    snapshot_frozen_base,
)


def test_turbo_kv_partners_share_one_sampler_slot() -> None:
    layout = {"fully_shard_parallel_size": 4, "kv_allgather_parallel_size": 2}
    args = SimpleNamespace(turbo_config=json.dumps({"distributed": layout}), resource={"actor": [1, 8]})
    assert get_turbo_dp_size(args) == 4

    config = SimpleNamespace(
        distributed=SimpleNamespace(**layout),
        memory=SimpleNamespace(chunk_loss=True),
        model=SimpleNamespace(engram_storage_backend="host_offload"),
    )
    validate_turbo_config(config, allow_cp=True, native_kv_cp=True)
    with pytest.raises(ValueError, match="SFT"):
        validate_turbo_config(config, native_kv_cp=True)
    with pytest.raises(ValueError, match="Ulysses"):
        validate_turbo_config(config, allow_cp=True, native_cp=True)
    config.distributed.kv_allgather_parallel_size = 3
    with pytest.raises(ValueError, match="128"):
        validate_turbo_config(config, allow_cp=True, native_kv_cp=True)
    config.distributed.kv_allgather_parallel_size = 2
    config.model.indexer_loss_coeff = 0.01
    with pytest.raises(ValueError, match="indexer_loss_coeff"):
        validate_turbo_config(config, allow_cp=True, native_kv_cp=True)
    config.model.indexer_loss_coeff = 0.0
    config.model.engram_storage_backend = "elastic_buffer"
    with pytest.raises(ValueError, match="host_offload"):
        validate_turbo_config(config, allow_cp=True, native_kv_cp=True)


@pytest.mark.parametrize(
    ("kv_cp", "cli_cp", "size", "data", "flag"),
    [
        (2, 2, 16, None, "--eval-interval"),
        (2, 2, None, ["val", "data.jsonl"], "--eval-interval"),
        (1, 4, None, None, "--context-parallel-size"),
    ],
)
def test_deepseek_v41_rejects_incompatible_kv_cp_before_model_construction(
    kv_cp: int, cli_cp: int, size: int | None, data: list[str] | None, flag: str
) -> None:
    args = SimpleNamespace(
        loss_type="sft", context_parallel_size=cli_cp, eval_interval=1, eval_size=size, eval_prompt_data=data
    )
    config = SimpleNamespace(
        distributed=SimpleNamespace(kv_allgather_parallel_size=kv_cp),
        model=SimpleNamespace(engram_storage_backend="host_offload"),
    )
    with pytest.raises(ValueError, match=flag):
        build_turbo_model(args, config, SimpleNamespace(model_type="deepseek_v41"))


def _write_engram_base(root: Path, tables: torch.nn.ModuleList, offset: int, *, vision: float | None = None) -> None:
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", *NATIVE_VISION_FILES):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("{}")
    weights = {
        f"layers.{i}.engram.embed.weight": torch.cat([table.weight, torch.full_like(table.weight, 7 + i)]) + offset
        for i, table in enumerate(tables)
    }
    if vision is not None:
        weights["vision.patch_embed.proj.weight"] = torch.full((1, 3), vision, dtype=torch.bfloat16)
    # The header, file size and mtime stay constant when only the values change.
    save_file(weights, root / "tables.safetensors")
    os.utime(root / "tables.safetensors", (100, 100))
    index = {"weight_map": dict.fromkeys(weights, "tables.safetensors")}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))


def test_deepseek_v41_dcp_keeps_hf_engram_shards_and_restores_adamw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    from transformers import PretrainedConfig

    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    request.addfinalizer(dist.destroy_process_group)
    monkeypatch.setattr(checkpoint, "get_gloo_group", lambda: dist.group.WORLD)
    monkeypatch.setattr(checkpoint_publication, "_validate_storage_mount", lambda fd, root: None)
    save = str(tmp_path / "steps")
    base, other = tmp_path / "base", tmp_path / "other"
    args = SimpleNamespace(
        save=save,
        load=save,
        hf_checkpoint=str(base),
        no_save_optim=False,
        no_load_optim=False,
        rotate_ckpt=False,
        max_actor_ckpt_to_keep=None,
        _turbo_checkpoint_generation=checkpoint_publication.checkpoint_generation(save),
    )
    model = torch.nn.Module()
    model.tables = torch.nn.ModuleList([torch.nn.Embedding(2, 2), torch.nn.Embedding(2, 2)])
    model.proj = torch.nn.Linear(2, 1)
    # FSDPTurbo marks owner-local CPU weights after sharding the Engram table.
    for table in model.tables:
        table.weight.requires_grad_(False)
        table.weight._engram_host_offload = True
    _write_engram_base(base, model.tables, offset=0, vision=1.0)
    _write_engram_base(other, model.tables, offset=1, vision=1.0)

    param_ids = [id(p) for p in model.parameters()]
    old = torch.optim.AdamW(model.parameters(), lr=0.01)
    model.proj(torch.ones(1, 2)).sum().backward()
    old.step()
    old.zero_grad()
    expected = model.proj.weight.detach().clone()
    checkpoint.save_checkpoint(args, 4, model, old, PretrainedConfig(), None)
    assert [id(p) for p in old.param_groups[0]["params"]] == param_ids
    # A policy loaded from this same directory would retain the changed tower even after weight sync.
    _write_engram_base(base, model.tables, offset=0, vision=2.0)
    new = torch.optim.AdamW(model.parameters(), lr=0.03)
    model.proj.weight.detach().zero_()
    with pytest.raises(ValueError, match="base differs"):
        checkpoint.load_checkpoint(args, model, new, None, None)
    assert not new.state and not model.proj.weight.count_nonzero()
    _write_engram_base(base, model.tables, offset=0, vision=1.0)
    with torch.no_grad():
        # Resume with a different shard owner. Its freshly loaded HF rows must survive the DCP restore.
        for i, table in enumerate(model.tables):
            table.weight.fill_(7 + i)
    args.hf_checkpoint = str(other)
    with pytest.raises(ValueError, match="base differs"):
        checkpoint.load_checkpoint(args, model, new, None, None)
    assert not new.state and not model.proj.weight.count_nonzero()
    args.hf_checkpoint = str(base)
    assert checkpoint.load_checkpoint(args, model, new, None, None) == 5
    for i, table in enumerate(model.tables):
        torch.testing.assert_close(table.weight, torch.full_like(table.weight, 7 + i))
    torch.testing.assert_close(model.proj.weight, expected)
    torch.testing.assert_close(new.state[model.proj.weight], old.state[model.proj.weight])
    assert [id(p) for p in new.param_groups[0]["params"]] == param_ids
    assert new.param_groups[0]["lr"] == 0.01
    # Earlier mounted-base checkpoints recorded shard stats only.
    step = Path(save) / "4"
    (step / FROZEN_BASE_RECORD).unlink()
    check_frozen_base(step, base, record=True)
    assert checkpoint.load_checkpoint(args, model, new, None, None) == 5
    # Full-content records must still reject a payload-only edit, even when the header is unchanged.
    (step / FROZEN_BASE_RECORD).unlink()
    check_frozen_base(step, snapshot_frozen_base(base, content=True), record=True)
    assert checkpoint.load_checkpoint(args, model, new, None, None) == 5
    shard = base / "tables.safetensors"
    data = bytearray(shard.read_bytes())
    data[-1] ^= 1
    shard.write_bytes(data)
    os.utime(shard, (100, 100))
    with pytest.raises(ValueError, match="base differs"):
        checkpoint.load_checkpoint(args, model, new, None, None)
    (step / FROZEN_BASE_RECORD).unlink()
    args.no_load_optim = True
    with pytest.raises(ValueError, match="Missing training base identity"):
        checkpoint.load_checkpoint(args, model, new, None, None)


def test_deepseek_v41_dcp_rejects_depth_change_before_restoring_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    request.addfinalizer(dist.destroy_process_group)
    monkeypatch.setattr(checkpoint, "get_gloo_group", lambda: dist.group.WORLD)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.model = torch.nn.Module()
    layers = model.model.model.layers = torch.nn.ModuleList([torch.nn.Linear(1, 1) for _ in range(2)])
    model.model.model_args = SimpleNamespace(n_layers=2)
    config = SimpleNamespace(model_type="deepseek_v41")
    args = SimpleNamespace(load=str(tmp_path), no_load_optim=True)
    checkpoint._save_dcp(str(tmp_path), model, None, 4)
    expected = layers[0].weight.detach().clone()
    layers[0].weight.detach().add_(1)
    removed = layers.pop(-1)
    model.model.model_args.n_layers = 1
    with pytest.raises(ValueError, match="decoder layers"):
        checkpoint.load_checkpoint(args, model, None, config, None)
    torch.testing.assert_close(layers[0].weight, expected + 1)
    layers.append(removed)
    model.model.model_args.n_layers = 2
    assert checkpoint.load_checkpoint(args, model, None, config, None) == 5
    torch.testing.assert_close(layers[0].weight, expected)


def _resume_cached_engram(rank: int, root: Path) -> None:
    from transformers import PretrainedConfig

    from relax.utils.distributed_utils import init_gloo_group
    from relax.utils.model_source import ModelSource

    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        init_gloo_group()
        base = root / f"cache-{rank}"
        save = str(root / "steps")
        args = SimpleNamespace(
            train_backend="fsdp_turbo",
            resource={"actor": [1, 2]},
            debug_rollout_only=False,
            save=save,
            save_interval=1,
            load=None,
            hf_checkpoint=str(base),
            model_source=ModelSource(uri="s3://bucket/model"),
            no_save_optim=True,
            no_load_optim=True,
            rotate_ckpt=False,
            max_actor_ckpt_to_keep=None,
        )
        model = torch.nn.Linear(2, 1, bias=False)
        torch.nn.init.constant_(model.weight, 0.5)
        model.tables = torch.nn.ModuleList([torch.nn.Embedding.from_pretrained(torch.ones(2, 2))])
        model.tables[0].weight._engram_host_offload = True
        _write_engram_base(base, model.tables, offset=0)

        def load_local_rows() -> None:
            with checkpoint.capture_engram_checkpoint(args, model) as blocks, Checkpoint(base) as reader:
                reader.copy_rows(
                    "layers.0.engram.embed.weight", model.tables[0].weight, 4, rank * 2, engram_digests=blocks
                )

        load_local_rows()
        shard = base / "tables.safetensors"
        payload = shard.read_bytes()
        shard.unlink()
        expected = model.weight.detach().clone()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(checkpoint_publication, "_validate_storage_mount", lambda fd, root: None)
            args._turbo_checkpoint_generation = checkpoint_publication.checkpoint_generation(save)
            checkpoint.save_checkpoint(args, 4, model, None, PretrainedConfig(), None)

        # The same objects have different mtimes after independent downloads.
        shard.write_bytes(payload)
        os.utime(shard, (200, 200 + rank))
        args.load = save
        model.weight.detach().zero_()
        load_local_rows()
        assert checkpoint.load_checkpoint(args, model, None, None, None) == 5
        torch.testing.assert_close(model.weight, expected)

        # Mounted copies also have independent mtimes, including when migrating from an S3 checkpoint.
        del args.model_source
        args.load = None
        load_local_rows()
        args.load = save
        model.weight.detach().zero_()
        assert checkpoint.load_checkpoint(args, model, None, None, None) == 5
        torch.testing.assert_close(model.weight, expected)

        # Only rank 1 sees different table values. All ranks must fail before DCP restores the projection.
        if rank:
            changed = bytearray(payload)
            changed[-1] ^= 1
            shard.write_bytes(changed)
        os.utime(shard, (200, 200))
        model.weight.detach().zero_()
        with pytest.raises(ValueError, match="base differs"):
            load_local_rows()
            checkpoint.load_checkpoint(args, model, None, None, None)
        assert not model.weight.count_nonzero()

        # A local read error must reach peers waiting for their collective.
        if rank:
            shard.unlink()
        with pytest.raises(RuntimeError, match="FileNotFoundError"):
            load_local_rows()
    finally:
        dist.destroy_process_group()


def test_deepseek_v41_dcp_validates_every_engram_cache_before_cleanup(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_resume_cached_engram, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("load", [None, "step"])
def test_deepseek_v41_rejects_trainable_host_engram_even_without_a_checkpoint(load: str | None) -> None:
    model = torch.nn.Embedding(2, 2)
    model.weight._engram_host_offload = True
    args = SimpleNamespace(load=load, save=None)
    with pytest.raises(ValueError, match="freeze-params"), checkpoint.capture_engram_checkpoint(args, model):
        pytest.fail("A trainable host table must be rejected before loading weights")


def test_deepseek_v41_policy_log_probs_shift_targets_and_mask_gradients() -> None:
    # Sequence two ends after the first prediction. A shift after masking the
    # source positions would score a padding token in both rows.
    ids = torch.tensor([[1, 0, 2, 1, 0], [0, 2, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]])
    logits = torch.arange(30, dtype=torch.float32).remainder(5).reshape(2, 5, 3).requires_grad_()
    scores = _policy_token_log_probs(logits, ids, mask, None, temperature=0.5)

    expected = torch.zeros(2, 4)
    grad = torch.zeros_like(logits)
    for row, pos, label in [(0, 0, 0), (0, 1, 2), (0, 2, 1), (1, 0, 2)]:
        probs = (logits.detach()[row, pos] * 2).softmax(-1)
        expected[row, pos] = probs[label].log()
        grad[row, pos] = -2 * probs
        grad[row, pos, label] += 2
    torch.testing.assert_close(scores, expected)
    scores.sum().backward()
    torch.testing.assert_close(logits.grad, grad)


class _NativeHead(torch.nn.Module):
    """Stand in for the external scalar-loss head at the unshifted-label
    boundary."""

    model = SimpleNamespace(model_args=SimpleNamespace(engram_pad_id=2))

    def __init__(self) -> None:
        super().__init__()
        self.mean = torch.nn.Parameter(torch.tensor(3.0))
        set_sft_model_options(self, SFTModelOptions(native_nll=forward_nll, pad_multiple=PAD_MULTIPLE))

    def forward(self, *, input_ids, labels, attention_mask, images, token_types) -> SimpleNamespace:
        assert input_ids[0, :4].tolist() == [7, 8, 9, 10]
        assert labels[0, :4].tolist() == [7, -100, 9, 10]
        assert (labels[0, 4:] == -100).all()
        assert attention_mask.sum() == 4
        assert images == [[]]
        assert (token_types == -1).all()
        return SimpleNamespace(loss=self.mean)


def test_deepseek_v41_token_mean_excludes_first_label_and_preserves_gradient() -> None:
    data = {"tokens": [torch.tensor([7, 8, 9, 10])], "total_lengths": [4], "loss_masks": [torch.tensor([1, 0, 1, 1])]}
    model = _NativeHead()
    device = torch.device("cpu")
    loss, metrics = sft_microbatch_loss(model, data, [0], device, 1, per_token_loss=True, step_token_count=5)
    loss.backward()
    # Two next-token targets in a five-token step, already reduced by the native CP head.
    assert loss.detach().item() == pytest.approx(6 / 5)
    assert model.mean.grad.item() == pytest.approx(2 / 5)
    assert metrics["token_count"] == 2
    assert sft_microbatch_nll_stats(model, data, [0], device) == (6, 2)


def test_deepseek_v41_splits_only_sample_mean_training_before_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    from relax.backends.fsdp_turbo import actor

    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(loss_type="sft", micro_batch_size=3, calculate_per_token_loss=False)
    trainer.turbo = _NativeHead()
    trainer._rl_train_packing = None
    trainer.turbo.config = SimpleNamespace(
        distributed=SimpleNamespace(kv_allgather_parallel_size=2),
        data=SimpleNamespace(max_seq_length=6401),
        relax_performance=PerformanceConfig(),
    )
    trainer._sft_options = get_sft_model_options(trainer.turbo)
    lengths = [4864, 5376, 6400]
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        monkeypatch.setattr(actor, "get_gloo_group", lambda: dist.group.WORLD)
        # A scalar batch mean cannot recover the three independent sample means.
        assert trainer._aligned_microbatches(lengths, 8192) == [[0], [1], [2]]
        trainer.args.calculate_per_token_loss = True
        assert trainer._aligned_microbatches(lengths, 8192) == [[0, 1], [2]]
        # A batch can hold more tokens than a single sequence. Padding is not part of the sample.
        assert trainer._aligned_microbatches([6401], 8192) == [[0]]
        with pytest.raises(ValueError, match="max_seq_length"):
            trainer._aligned_microbatches([6402], 8192)
        trainer.args.calculate_per_token_loss = False
        trainer.turbo.eval()
        trainer.turbo.config.distributed.kv_allgather_parallel_size = 1
        assert trainer._aligned_microbatches(lengths, 16384) == [[0, 1], [2]]
    finally:
        dist.destroy_process_group()


def test_deepseek_v41_microbatch_shifts_each_row_and_ignores_right_padding() -> None:
    data = {
        "tokens": [torch.tensor([3, 4]), torch.tensor([5, 6, 7, 8])],
        "total_lengths": [2, 4],
        "loss_masks": [torch.tensor([1, 1]), torch.tensor([1, 0, 1, 1])],
    }
    mean = torch.tensor(2.0, requires_grad=True)
    head = Mock(return_value=SimpleNamespace(loss=mean))
    head.model.model_args = SimpleNamespace(engram_pad_id=99)
    nll, count = forward_nll(head, data, [1, 0], torch.device("cpu"))
    packed = head.call_args.kwargs
    assert packed["input_ids"][:, :4].tolist() == [[5, 6, 7, 8], [3, 4, 99, 99]]
    assert packed["labels"][:, :4].tolist() == [[5, -100, 7, 8], [3, 4, -100, -100]]
    assert (packed["labels"][:, 4:] == -100).all()
    assert packed["attention_mask"].sum(dim=1).tolist() == [4, 2]
    assert count.item() == 3  # targets 7, 8 and 4
    nll.backward()
    assert mean.grad.item() == 3


@pytest.mark.parametrize("source", ["cpu", "meta"])
def test_deepseek_v41_sft_stages_cpu_or_device_inputs_on_the_target_device(source: str) -> None:
    # A CPU-only run would silently accept a device-to-host copy during padding.
    device = torch.device("meta")
    data = {
        "tokens": [torch.empty(4, dtype=torch.long, device=source)],
        "loss_masks": [torch.empty(4, dtype=torch.int, device=source)],
        "total_lengths": [4],
    }
    head = Mock(return_value=SimpleNamespace(loss=torch.empty((), device=device)))
    head.model.model_args = SimpleNamespace(engram_pad_id=2)
    nll, count = forward_nll(head, data, [0], device)
    assert nll.device == count.device == device
    for name in ("input_ids", "labels", "attention_mask", "token_types"):
        assert head.call_args.kwargs[name].device == device


def test_deepseek_v41_expert_projections_preserve_expert_and_gate_order(tmp_path: Path) -> None:
    weights = {
        f"ffn.experts.{index}.{proj}.weight": torch.full((1, 2), value, dtype=torch.bfloat16)
        for index, gate, up in [(0, 1, 2), (1, 3, 4)]
        for proj, value in [("w1", gate), ("w3", up)]
    }
    save_file(weights, tmp_path / "weights.safetensors")
    index = {"weight_map": dict.fromkeys(weights, "weights.safetensors")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    dest = torch.empty(2, 2, 2)
    with Checkpoint(tmp_path) as checkpoint:
        checkpoint.copy_parameter("ffn.experts.gate_up_proj", dest)
    torch.testing.assert_close(dest, torch.tensor([[[1.0, 1.0], [2.0, 2.0]], [[3.0, 3.0], [4.0, 4.0]]]))


def test_deepseek_v41_unsigned_fp4_experts_and_fp8_engram(tmp_path: Path) -> None:
    # 0xB2 stores +1 and -1.5 in packed E2M1, but a single -0.625 in E4M3.
    # Both the expert and the second Engram row have a scale of 2.
    weights = {
        "ffn.experts.0.w2.weight": torch.full((1, 16), 0xB2, dtype=torch.uint8),
        "ffn.experts.0.w2.scale": torch.tensor([[128]], dtype=torch.uint8),
        "layers.1.engram.embed.weight": torch.full((2, 32), 0xB2, dtype=torch.uint8),
        "layers.1.engram.embed.scale": torch.tensor([[127], [128]], dtype=torch.uint8),
    }
    save_file(weights, tmp_path / "weights.safetensors")
    index = {"weight_map": dict.fromkeys(weights, "weights.safetensors")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    dest = torch.empty(1, 1, 32)
    table = torch.empty(1, 32)
    with Checkpoint(tmp_path) as checkpoint:
        checkpoint.copy_parameter("ffn.experts.down_proj", dest)
        checkpoint.copy_rows("layers.1.engram.embed.weight", table, rows=2, start=1)
    torch.testing.assert_close(dest, torch.tensor([2.0, -3.0] * 16).reshape(1, 1, 32))
    torch.testing.assert_close(table, torch.full((1, 32), -1.25))


def test_engram_digest_survives_repartitioning_and_detects_scale_edits(tmp_path: Path) -> None:
    name = "layers.1.engram.embed.weight"
    scale = "layers.1.engram.embed.scale"
    rows = 16416
    weights = {
        name: torch.full((rows, 32), 0xB2, dtype=torch.uint8),
        scale: torch.full((rows // 32, 1), 127, dtype=torch.uint8),
    }
    shard = tmp_path / "table.safetensors"
    save_file(weights, shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, shard.name)})
    )
    # An unaligned split puts the same scale block on two different owners.
    left, right = {}, {}
    dest = torch.empty(rows, 32)
    with Checkpoint(tmp_path) as reader:
        reader.copy_rows(name, dest[:16383], rows, engram_digests=left)
        reader.copy_rows(name, dest[16383:], rows, 16383, engram_digests=right)
    torch.testing.assert_close(dest, torch.full_like(dest, -0.625))
    original = read_engram_digest(tmp_path)
    assert engram_digest([right, left]) == original
    weights[scale][-1] = 128
    save_file(weights, shard)
    assert read_engram_digest(tmp_path) != original


def test_deepseek_v41_shard_crossing_fp8_scale_boundary(tmp_path: Path) -> None:
    # E8M0 exponents 127 and 128 scale the two 32-row blocks by 1 and 2 respectively.
    weights = {
        "q.weight": torch.ones(64, 32).to(torch.float8_e4m3fn),
        "q.scale": torch.tensor([[127], [128]], dtype=torch.uint8),
    }
    save_file(weights, tmp_path / "weights.safetensors")
    index = {"weight_map": dict.fromkeys(weights, "weights.safetensors")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    dest = torch.empty(2, 32)
    with Checkpoint(tmp_path) as checkpoint:
        checkpoint.copy_rows("q.weight", dest, rows=64, start=31)
    torch.testing.assert_close(dest, torch.tensor([[1.0], [2.0]]).expand(2, 32))
