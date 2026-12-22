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
def _native_checkpoint_runtime(tmp_path, monkeypatch, *, num_layers, hidden_size, options, pp_size=1, rank=0):
    pytest.importorskip("megatron.training.state")
    from megatron.core import parallel_state, rerun_state_machine
    from megatron.training import checkpointing as native
    from megatron.training import global_vars
    from megatron.training.argument_utils import pretrain_cfg_container_from_args
    from megatron.training.arguments import parse_args, validate_args

    from relax.utils import distributed_utils

    cli = (
        f"--num-layers {num_layers} --hidden-size {hidden_size} --num-attention-heads 1 "
        f"--pipeline-model-parallel-size {pp_size} "
        "--seq-length 8 --max-position-embeddings 8 --micro-batch-size 1 --train-iters 100 --lr 1.0 --min-lr 0.0 "
        "--save-interval 5 --no-save-rng --no-load-rng --tokenizer-type NullTokenizer --vocab-size 8"
    )
    monkeypatch.setattr(
        sys, "argv", ["test_resume", *cli.split(), *options.split(), "--load", str(tmp_path), "--save", str(tmp_path)]
    )
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", str(pp_size))
    for name in ("_GLOBAL_ARGS", "_GLOBAL_RUN_CONFIG", "_GLOBAL_TRAIN_STATE"):
        monkeypatch.setattr(global_vars, name, None)
    monkeypatch.setattr(rerun_state_machine, "_GLOBAL_RERUN_STATE_MACHINE", None)
    monkeypatch.setattr(native, "_CHECKPOINT_VERSION", None)
    # CUDA RNG collection is outside this CPU checkpoint resume contract.
    monkeypatch.setattr(native, "get_rng_state", lambda *args, **kwargs: None)
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=rank,
        world_size=pp_size,
        timeout=timedelta(seconds=20),
    )
    try:
        parallel_state.initialize_model_parallel(pipeline_model_parallel_size=pp_size)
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


@pytest.mark.parametrize("optimizer_kind", ["regular", "stub", "none"])
def test_torch_dist_resume_with_no_save_optim(optimizer_kind: str) -> None:
    """Future saves may omit state that a resume still needs."""
    from types import SimpleNamespace

    pytest.importorskip("megatron.training.state")
    from megatron.training.checkpointing import generate_state_dict

    model = _Model(2, 1)
    adam = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(adam, step_size=2)
    args = SimpleNamespace(ckpt_format="torch_dist", no_save_optim=True, no_save_rng=True)

    # Only the sharding adapters are needed here. Avoid process group discovery.
    shard = SimpleNamespace(sharded_state_dict=lambda **kwargs: model.state_dict())
    optimizer = None
    if optimizer_kind != "none":
        optimizer = SimpleNamespace(
            is_stub_optimizer=optimizer_kind == "stub",
            sharded_state_dict=lambda model_state, **kwargs: adam.state_dict(),
        )

    def state(*, loading: bool) -> dict:
        return generate_state_dict(
            args,
            [shard],
            optimizer,
            scheduler,
            None,
            model_sd_kwargs={"metadata": {}},
            optim_sd_kwargs={"metadata": {}, "is_loading": loading},
        )

    request = state(loading=True)
    if optimizer_kind == "regular":
        assert request["optimizer"] == adam.state_dict()
    else:
        assert "optimizer" not in request
    assert request["opt_param_scheduler"] == scheduler.state_dict()

    saved = state(loading=False)
    assert "optimizer" not in saved
    assert "opt_param_scheduler" not in saved
    assert args.no_save_optim is True


def test_checkpoint_restores_scheduler_samples_independently_of_iteration(tmp_path, monkeypatch):
    state_module = pytest.importorskip("megatron.training.state")
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
    from megatron.training import checkpointing as native
    from megatron.training import global_vars

    from relax.backends.megatron import checkpoint

    def optimizer_and_scheduler(model, *, override):
        max_lr = 1.0 if override else 0.5
        optimizer = torch.optim.AdamW(
            [
                {"params": [model.weight], "max_lr": max_lr, "min_lr": 0.0},
                # Represent the ViT group with a separate CPU parameter.
                {"params": [model.bias], "max_lr": max_lr * 0.25, "min_lr": 0.0, "lr_mult": 0.25},
            ],
            lr=max_lr,
        )
        optimizer.is_stub_optimizer = False
        scheduler = OptimizerParamScheduler(
            optimizer,
            init_lr=0.0,
            max_lr=max_lr,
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

        def load(iteration, *, rewind=None):
            args.override_ckpt_iteration = rewind
            restored = _Model(4, 4)
            optimizer, scheduler = optimizer_and_scheduler(restored, override=True)
            loaded_iteration, _ = checkpoint.load_checkpoint([restored], optimizer, scheduler, {}, False)
            assert loaded_iteration == iteration
            torch.testing.assert_close(restored.weight, model.weight)
            return restored, optimizer, scheduler

        model = _Model(4, 4)
        optimizer, scheduler = optimizer_and_scheduler(model, override=False)
        # One batch was consumed without a successful optimizer update.
        global_vars.get_train_state().consumed_train_samples = 416
        scheduler.step(400)
        checkpoint.save_checkpoint(5, [model], optimizer, scheduler, 0)

        checkpoint_dir = native.get_checkpoint_name(str(tmp_path), 5, return_base_dir=True)
        sidecar = Path(native.get_checkpoint_train_state_filename(checkpoint_dir))
        assert native.read_train_state(sidecar).consumed_train_samples == 416

        restored, optimizer, scheduler = load(5)
        assert global_vars.get_train_state().consumed_train_samples == 416
        assert scheduler.num_steps == 400
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx((2 / 3, 1 / 6))

        checkpoint.save_checkpoint(6, [restored], optimizer, scheduler, 0)
        resaved_dir = native.get_checkpoint_name(str(tmp_path), 6, return_base_dir=True)
        resaved_sidecar = native.get_checkpoint_train_state_filename(resaved_dir)
        assert native.read_train_state(resaved_sidecar).consumed_train_samples == 416
        resaved_path = native.get_checkpoint_name(str(tmp_path), 6)
        assert torch.load(resaved_path, weights_only=False)["opt_param_scheduler"]["num_steps"] == 400

        scheduler.step(16)
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx((146 / 225, 73 / 450))

        args.ckpt_step = 5
        _, optimizer, scheduler = load(2, rewind=2)
        assert global_vars.get_train_state().consumed_train_samples == scheduler.num_steps == 32
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx((0.32, 0.08))

        # A zero-valued sidecar from an older Relax run carries no data progress.
        torch.save(state_module.TrainState(iteration=5).state_dict(), sidecar)
        _, optimizer, scheduler = load(5)
        assert global_vars.get_train_state().consumed_train_samples == 0
        assert scheduler.num_steps == 400
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx((2 / 3, 1 / 6))


@pytest.mark.parametrize("pattern", ["G-*-", "*-*-"])
def test_checkpoint_restores_qwen35_hybrid_decoder_with_or_without_architecture_marker(tmp_path, monkeypatch, pattern):
    pytest.importorskip("megatron.training.state")
    from megatron.core import dist_checkpointing
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.ssm.mlp_layer import MLPLayer
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules
    from megatron.training import checkpointing as native

    from relax.backends.megatron import checkpoint

    def make_model():
        config = TransformerConfig(num_layers=4, hidden_size=8, num_attention_heads=1, use_cpu_initialization=True)
        attention = get_gpt_layer_local_spec()
        mlp = ModuleSpec(module=MLPLayer, submodules=TransformerLayerSubmodules(mlp=attention.submodules.mlp))
        # Leave the genuine pre-MLP norm alias under mlp.linear_fc1 in the
        # mixer slot. The alias does not mean this slot has a feed-forward.
        attention.submodules.mlp = IdentityOp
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
            hybrid_layer_pattern=pattern,
        )

    options = "--ckpt-format torch_dist --no-save-optim --no-load-optim --no-save-tokenizer-assets"
    with _native_checkpoint_runtime(tmp_path, monkeypatch, num_layers=2, hidden_size=8, options=options) as args:
        model = make_model()
        with torch.no_grad():
            for index, value in zip((1, 3), (11, 22), strict=True):
                model.decoder.layers[index].mlp.linear_fc1.weight.fill_(value)
        checkpoint.save_checkpoint(5, [model], None, None, 0)

        directory = Path(native.get_checkpoint_name(str(tmp_path), 5, return_base_dir=True))
        common = dist_checkpointing.load_common_state_dict(directory)
        assert common["args"].num_layers == 2
        assert common["args"].hybrid_layer_pattern == pattern

        for with_marker in (True, False):
            if not with_marker:
                del common["args"].hybrid_layer_pattern
                torch.save(common, directory / "common.pt")
            args.hybrid_layer_pattern = None
            restored = make_model()
            iteration, _ = checkpoint.load_checkpoint([restored], None, None, {}, False)
            assert iteration == 5
            for index, value in zip((1, 3), (11, 22), strict=True):
                weight = restored.decoder.layers[index].mlp.linear_fc1.weight
                torch.testing.assert_close(weight, torch.full_like(weight, value))

        if "G" not in pattern:
            # Old Qwen's all-attention variant saved numbered whole GPT blocks.
            source = GPTModel(
                TransformerConfig(
                    num_layers=2,
                    hidden_size=8,
                    num_attention_heads=1,
                    hetereogenous_dist_checkpoint=True,
                    use_cpu_initialization=True,
                ),
                get_gpt_layer_local_spec(),
                vocab_size=8,
                max_sequence_length=8,
                position_embedding_type="none",
            )
            with torch.no_grad():
                for index, value in enumerate((44, 55)):
                    source.decoder.layers[index].mlp.linear_fc1.weight.fill_(value)
            args.hybrid_layer_pattern = None
            native.save_checkpoint(6, [source], None, None, 0)
            directory = Path(native.get_checkpoint_name(str(tmp_path), 6, return_base_dir=True))
            assert not (directory / "common.pt").exists()  # Exercise packed common metadata.
            restored = make_model()
            with torch.no_grad():
                for parameter in restored.parameters():
                    parameter.fill_(-7)
            with pytest.raises(RuntimeError, match="legacy fused Qwen3.5 decoder layout"):
                checkpoint.load_checkpoint([restored], None, None, {}, False)
            for parameter in restored.parameters():
                torch.testing.assert_close(parameter, torch.full_like(parameter, -7))


@pytest.mark.parametrize(
    "source_layout,split_pattern",
    [
        ("fused", "G-*-"),
        ("fused", "*-*-"),
        ("marked_split", "G-*-"),
        ("unmarked_split", "G-*-"),
        ("unmarked_split", "*-*-"),
        ("marked_split_partial", "G-*-"),
    ],
)
def test_checkpoint_validates_rank_local_qwen_decoder_before_loading(
    tmp_path, monkeypatch, source_layout, split_pattern
):
    pytest.importorskip("megatron.training.state")
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.ssm.mlp_layer import MLPLayer
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules
    from megatron.training import checkpointing as native

    from relax.backends.megatron import checkpoint

    def make_config(num_layers):
        return TransformerConfig(
            num_layers=num_layers, hidden_size=8, num_attention_heads=1, use_cpu_initialization=True
        )

    def make_split_model():
        attention = get_gpt_layer_local_spec()
        ff = ModuleSpec(module=MLPLayer, submodules=TransformerLayerSubmodules(mlp=attention.submodules.mlp))
        attention.submodules.mlp = IdentityOp
        stack = ModuleSpec(
            module=HybridStack,
            params={"post_layer_norm": False},
            submodules=HybridStackSubmodules(gdn_layer=attention, attention_layer=attention, mlp_layer=ff),
        )
        # The test exercises the actual split checkpoint layout with CPU attention in the GDN slot.
        return HybridModel(
            make_config(4),
            stack,
            vocab_size=8,
            max_sequence_length=8,
            position_embedding_type="none",
            hybrid_layer_pattern=split_pattern,
        )

    options = "--ckpt-format torch --no-save-optim --no-load-optim --no-save-tokenizer-assets"
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    with _native_checkpoint_runtime(tmp_path, monkeypatch, num_layers=2, hidden_size=8, options=options):
        if source_layout == "fused":
            saved = GPTModel(
                make_config(2),
                get_gpt_layer_local_spec(),
                vocab_size=8,
                max_sequence_length=8,
                position_embedding_type="none",
            )
            source_indices = (0, 1)
        else:
            saved = make_split_model()
            source_indices = (1, 3)
        with torch.no_grad():
            for value, index in zip((11, 22), source_indices, strict=True):
                saved.decoder.layers[index].mlp.linear_fc1.weight.fill_(value)
        save = checkpoint.save_checkpoint if source_layout.startswith("marked_split") else native.save_checkpoint
        save(5, [saved], None, None, 0)
        if source_layout == "marked_split_partial":
            path = native.get_checkpoint_name(str(tmp_path), 5)
            state_dict = torch.load(path, map_location="cpu", weights_only=False)
            state_dict["model"] = {
                key: value for key, value in state_dict["model"].items() if not key.startswith("decoder.layers.3.")
            }
            torch.save(state_dict, path)

        restored = make_split_model()
        with torch.no_grad():
            for parameter in restored.parameters():
                parameter.fill_(-7)
        if source_layout == "fused":
            with pytest.raises(RuntimeError, match="incompatible Qwen decoder layer roles.*Hugging Face"):
                checkpoint.load_checkpoint([restored], None, None, {}, False)
            for parameter in restored.parameters():
                torch.testing.assert_close(parameter, torch.full_like(parameter, -7))
        else:
            iteration, _ = checkpoint.load_checkpoint([restored], None, None, {}, False)
            assert iteration == 5
            expected_last = -7 if source_layout == "marked_split_partial" else 22
            for value, index in zip((11, expected_last), (1, 3), strict=True):
                weight = restored.decoder.layers[index].mlp.linear_fc1.weight
                torch.testing.assert_close(weight, torch.full_like(weight, value))


def test_checkpoint_gpt_to_hybrid_finetune_reapplies_runtime_lr_before_optimizer_step(tmp_path, monkeypatch):
    pytest.importorskip("megatron.training.state")
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.optimizer.optimizer import FP32Optimizer, MegatronOptimizer
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
    from megatron.core.ssm.mlp_layer import MLPLayer
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules
    from megatron.training import checkpointing as native

    def make_config(num_layers):
        return TransformerConfig(
            num_layers=num_layers, hidden_size=8, num_attention_heads=1, use_cpu_initialization=True
        )

    def make_optimizer_and_scheduler(model, *, override):
        def initialize_adam_state(optimizer, _config):
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if not optimizer.state[param]:
                        optimizer.state[param] = {
                            "step": torch.tensor(0.0),
                            "exp_avg": torch.zeros_like(param),
                            "exp_avg_sq": torch.zeros_like(param),
                        }

        group_scale = 0.25
        max_lr = 1.0
        main_params, mlp_params = [], []
        for name, param in model.named_parameters():
            (mlp_params if ".mlp." in name else main_params).append(param)
        adamw = torch.optim.AdamW(
            [
                {"params": main_params, "lr_mult": 1.0, "max_lr": max_lr, "min_lr": 0.0},
                {"params": mlp_params, "lr_mult": group_scale, "max_lr": max_lr * group_scale, "min_lr": 0.0},
            ],
            lr=max_lr,
            betas=(0.0, 0.0),
            eps=0.0,
            weight_decay=0.0,
        )
        config = OptimizerConfig(lr=max_lr, min_lr=0.0, clip_grad=0.0)
        # FP32Optimizer's only CUDA allocation is its constant loss scale.
        optimizer = FP32Optimizer.__new__(FP32Optimizer)
        MegatronOptimizer.__init__(optimizer, adamw, config, initialize_adam_state)
        optimizer._scale = torch.ones(1)
        optimizer.is_stub_optimizer = False
        scheduler = OptimizerParamScheduler(
            optimizer,
            init_lr=0.0,
            max_lr=max_lr,
            min_lr=0.0,
            lr_warmup_steps=0 if override else 100,
            lr_decay_steps=1000,
            lr_decay_style="linear",
            start_wd=0.0,
            end_wd=0.0,
            wd_incr_steps=1000,
            wd_incr_style="constant",
            use_checkpoint_opt_param_scheduler=not override,
            override_opt_param_scheduler=override,
        )
        initialize_adam_state(adamw, config)
        return optimizer, scheduler

    model_options = dict(vocab_size=8, max_sequence_length=8, position_embedding_type="none", post_process=False)
    options = "--ckpt-format torch_dist --override-opt-param-scheduler --no-save-tokenizer-assets"
    with _native_checkpoint_runtime(tmp_path, monkeypatch, num_layers=1, hidden_size=8, options=options) as args:
        gpt = GPTModel(make_config(1), get_gpt_layer_local_spec(), **model_options)
        optimizer, scheduler = make_optimizer_and_scheduler(gpt, override=False)
        gpt_weight = gpt.decoder.layers[0].mlp.linear_fc1.weight
        for state in optimizer.optimizer.state.values():
            state["step"].fill_(3)
        optimizer.optimizer.state[gpt_weight]["exp_avg"].fill_(7)
        scheduler.step(400)
        native.save_checkpoint(5, [gpt], optimizer, scheduler, 0)

        attention = get_gpt_layer_local_spec()
        mlp = ModuleSpec(
            module=MLPLayer,
            submodules=TransformerLayerSubmodules(
                pre_mlp_layernorm=attention.submodules.pre_mlp_layernorm,
                mlp=attention.submodules.mlp,
            ),
        )
        attention.submodules.pre_mlp_layernorm = IdentityOp
        attention.submodules.mlp = IdentityOp
        stack = ModuleSpec(
            module=HybridStack, submodules=HybridStackSubmodules(attention_layer=attention, mlp_layer=mlp)
        )
        hybrid = HybridModel(make_config(2), stack, hybrid_layer_pattern="*-", **model_options)
        args.finetune = True
        args.hybrid_layer_pattern = "*-"
        optimizer, scheduler = make_optimizer_and_scheduler(hybrid, override=True)
        iteration, _ = native.load_checkpoint([hybrid], optimizer, scheduler, restore_training_state=True)
        assert iteration == scheduler.num_steps == 0

        main_weight = hybrid.embedding.word_embeddings.weight
        mlp_weight = hybrid.decoder.layers[1].mlp.linear_fc1.weight
        moment = optimizer.optimizer.state[mlp_weight]["exp_avg"]
        torch.testing.assert_close(moment, torch.full_like(moment, 7))
        torch.testing.assert_close(mlp_weight, gpt_weight)
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx((1.0, 0.25))

        # With beta1=beta2=0 and a unit gradient, this AdamW update is exactly -lr.
        for weight in (main_weight, mlp_weight):
            weight.grad = torch.ones_like(weight)
        before_main, before_mlp = main_weight.detach().clone(), mlp_weight.detach().clone()
        optimizer.step()
        torch.testing.assert_close(main_weight, before_main - 1.0)
        torch.testing.assert_close(mlp_weight, before_mlp - 0.25)
