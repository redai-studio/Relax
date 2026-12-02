# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist


class _Model(torch.nn.Linear):
    def state_dict_for_save_checkpoint(self):
        return self.state_dict()


@contextmanager
def _native_checkpoint_runtime(tmp_path, monkeypatch, *, num_layers, hidden_size, options):
    pytest.importorskip("megatron.training.state")
    from megatron.core import parallel_state, rerun_state_machine
    from megatron.training import checkpointing as native
    from megatron.training import global_vars
    from megatron.training.argument_utils import pretrain_cfg_container_from_args
    from megatron.training.arguments import parse_args, validate_args

    from relax.utils import distributed_utils

    cli = (
        f"--num-layers {num_layers} --hidden-size {hidden_size} --num-attention-heads 1 "
        "--seq-length 8 --max-position-embeddings 8 --micro-batch-size 1 --train-iters 100 --lr 1.0 --min-lr 0.0 "
        "--save-interval 5 --no-save-rng --no-load-rng --tokenizer-type NullTokenizer --vocab-size 8"
    )
    monkeypatch.setattr(
        sys, "argv", ["test_resume", *cli.split(), *options.split(), "--load", str(tmp_path), "--save", str(tmp_path)]
    )
    for name in ("_GLOBAL_ARGS", "_GLOBAL_RUN_CONFIG", "_GLOBAL_TRAIN_STATE"):
        monkeypatch.setattr(global_vars, name, None)
    monkeypatch.setattr(rerun_state_machine, "_GLOBAL_RERUN_STATE_MACHINE", None)
    monkeypatch.setattr(native, "_CHECKPOINT_VERSION", None)
    # CUDA RNG collection is outside this CPU checkpoint resume contract.
    monkeypatch.setattr(native, "get_rng_state", lambda *args, **kwargs: None)
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=20)
    )
    try:
        parallel_state.initialize_model_parallel()
        monkeypatch.setattr(distributed_utils, "GLOO_GROUP", dist.group.WORLD)
        args = parse_args()
        validate_args(args)
        global_vars.set_args(args)
        cfg = pretrain_cfg_container_from_args(args)
        cfg.finalize()
        global_vars.set_run_config(cfg)
        global_vars._set_train_state()
        yield args
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def test_checkpoint_restores_scheduler_samples_independently_of_iteration(tmp_path, monkeypatch):
    state_module = pytest.importorskip("megatron.training.state")
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
    from megatron.training import checkpointing as native
    from megatron.training import global_vars

    from relax.backends.megatron import checkpoint

    def optimizer_and_scheduler(model, *, override):
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0)
        optimizer.is_stub_optimizer = False
        scheduler = OptimizerParamScheduler(
            optimizer,
            init_lr=0.0,
            max_lr=1.0,
            min_lr=0.0,
            lr_warmup_steps=100,
            lr_decay_steps=1000,
            lr_decay_style="linear",
            start_wd=0.0,
            end_wd=0.0,
            wd_incr_steps=1000,
            wd_incr_style="constant",
            use_checkpoint_opt_param_scheduler=not override,
            override_opt_param_scheduler=override,
        )
        return optimizer, scheduler

    options = "--global-batch-size 16 --override-opt-param-scheduler --ckpt-format torch"
    with _native_checkpoint_runtime(tmp_path, monkeypatch, num_layers=1, hidden_size=4, options=options) as args:
        model = _Model(4, 4)
        optimizer, scheduler = optimizer_and_scheduler(model, override=False)
        scheduler.step(128)
        scheduler.step(272)
        checkpoint.save_checkpoint(5, [model], optimizer, scheduler, 0)

        checkpoint_dir = native.get_checkpoint_name(str(tmp_path), 5, return_base_dir=True)
        sidecar = Path(native.get_checkpoint_train_state_filename(checkpoint_dir))
        assert native.read_train_state(sidecar).consumed_train_samples == 400
        # Simulate an existing checkpoint written before synchronization.
        torch.save(state_module.TrainState(iteration=5).state_dict(), sidecar)

        for rewind, expected_steps, expected_lr in ((None, 400, 2 / 3), (2, 32, 0.32)):
            args.override_ckpt_iteration = rewind
            restored = _Model(4, 4)
            optimizer, scheduler = optimizer_and_scheduler(restored, override=True)
            iteration, _ = checkpoint.load_checkpoint([restored], optimizer, scheduler, {}, False)
            assert iteration == (5 if rewind is None else rewind)
            assert scheduler.num_steps == global_vars.get_train_state().consumed_train_samples == expected_steps
            assert optimizer.param_groups[0]["lr"] == pytest.approx(expected_lr)
            torch.testing.assert_close(restored.weight, model.weight)


def test_checkpoint_restores_qwen35_hybrid_decoder_with_or_without_architecture_marker(tmp_path, monkeypatch):
    pytest.importorskip("megatron.training.state")
    from megatron.core import dist_checkpointing
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.ssm.mlp_layer import MLPLayer
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules
    from megatron.training import checkpointing as native

    from relax.backends.megatron import checkpoint

    def make_model():
        config = TransformerConfig(num_layers=4, hidden_size=8, num_attention_heads=1, use_cpu_initialization=True)
        attention = get_gpt_layer_local_spec()
        mlp = ModuleSpec(module=MLPLayer, submodules=TransformerLayerSubmodules(mlp=attention.submodules.mlp))
        stack = ModuleSpec(
            module=HybridStack,
            params={"post_layer_norm": False},
            submodules=HybridStackSubmodules(gdn_layer=attention, attention_layer=attention, mlp_layer=mlp),
        )
        # A CPU attention module stands in for the GDN kernel. The split
        # decoder slots and the checkpoint sharding are Megatron's own.
        return HybridModel(
            config,
            stack,
            vocab_size=8,
            max_sequence_length=8,
            position_embedding_type="none",
            hybrid_layer_pattern="G-*-",
        )

    options = "--ckpt-format torch_dist --no-save-optim --no-load-optim --no-save-tokenizer-assets"
    with _native_checkpoint_runtime(tmp_path, monkeypatch, num_layers=2, hidden_size=8, options=options) as args:
        model = make_model()
        with torch.no_grad():
            model.decoder.layers[-1].mlp.linear_fc1.weight.fill_(3)
        checkpoint.save_checkpoint(5, [model], None, None, 0)

        directory = Path(native.get_checkpoint_name(str(tmp_path), 5, return_base_dir=True))
        common = dist_checkpointing.load_common_state_dict(directory)
        assert common["args"].num_layers == 2
        assert common["args"].hybrid_layer_pattern == "G-*-"

        for with_marker in (True, False):
            if not with_marker:
                del common["args"].hybrid_layer_pattern
                torch.save(common, directory / "common.pt")
            args.hybrid_layer_pattern = None
            restored = make_model()
            iteration, _ = checkpoint.load_checkpoint([restored], None, None, {}, False)
            assert iteration == 5
            weight = restored.decoder.layers[-1].mlp.linear_fc1.weight
            torch.testing.assert_close(weight, torch.full_like(weight, 3))
