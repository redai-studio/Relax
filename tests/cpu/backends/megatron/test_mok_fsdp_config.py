# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check the public MoK configuration gate before allocating model weights."""

import argparse

import pytest
import torch
import torch.nn.functional as F


def _config(**overrides):
    from megatron.core.transformer.transformer_config import TransformerConfig

    options = dict(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_ffn_hidden_size=256,
        moe_router_topk=2,
        moe_grouped_gemm=True,
        gated_linear_unit=True,
        add_bias_linear=False,
        activation_func=F.silu,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=False,
        moe_megakernel_backend="mok",
        moe_megakernel_backend_config={"fsdp_bf16": True, "shared_expert_mode": "native"},
    )
    options.update(overrides)
    return TransformerConfig(**options)


def test_mok_fsdp_accepts_native_bf16_gradient_accumulation():
    _config()


def _parse_fp8_args(*extra: str) -> argparse.Namespace:
    from megatron.training.arguments import add_megatron_arguments

    from relax.utils.arguments import get_slime_extra_args_provider

    parser = get_slime_extra_args_provider()(add_megatron_arguments(argparse.ArgumentParser(allow_abbrev=False)))
    options = "--bf16 --fp8-format hybrid --fp8-recipe tensorwise --megatron-to-hf-mode bridge".split()
    return parser.parse_args([*options, *extra], namespace=argparse.Namespace(train_backend="megatron"))


@pytest.fixture
def fp8_mok_args() -> argparse.Namespace:
    from relax.utils.arguments import _resolve_fp8_targets

    args = _parse_fp8_args(
        "--moe-megakernel-backend", "mok", "--use-megatron-fsdp", "--fp8-target-modules", "routed-experts"
    )
    args.moe_megakernel_backend_config = {"fsdp_bf16": True, "shared_expert_mode": "native"}
    _resolve_fp8_targets(args)
    return args


def test_mok_targeted_fp8_keeps_bf16_storage_and_binds_weight_refresh(fp8_mok_args: argparse.Namespace) -> None:
    from relax.backends.megatron.fp8.mok_hybrid import before_step
    from relax.utils.arguments import _resolve_fp8_targets
    from relax.utils.misc import load_function

    args = fp8_mok_args
    _resolve_fp8_targets(args)  # Revalidation must preserve the selected format and step hook.
    # A global FP8 autocast would make MCore reject the split BF16 MoK parameters.
    config = _config(fp8=args.fp8, fp8_recipe=args.fp8_recipe)
    assert config.fp8 is None and args.fp8_target_format == "hybrid"
    assert load_function(args.custom_megatron_before_train_step_hook_path) is before_step

    args.mtp_only_training = True
    with pytest.raises(ValueError, match="mtp-only-training"):
        _resolve_fp8_targets(args)

    attention = _parse_fp8_args("--fp8-target-modules", "attention")
    _resolve_fp8_targets(attention)
    assert attention.fp8 is None and attention.custom_megatron_before_train_step_hook_path is None

    global_fp8 = _parse_fp8_args()
    _resolve_fp8_targets(global_fp8)
    assert global_fp8.fp8 == "hybrid"


def test_fp8_mok_optimized_rejects_ambiguous_settings() -> None:
    from relax.utils.arguments import _resolve_fp8_targets

    args = _parse_fp8_args("--fp8-target-modules", "attention", "--mok-fp8-optimized")
    with pytest.raises(ValueError, match="routed-experts"):
        _resolve_fp8_targets(args)

    # Even an explicit request for the default BF16 transport conflicts with FP8 transport.
    args = _parse_fp8_args("--mok-fp8-optimized", "--mok-fp8-transport", "bf16")
    with pytest.raises(ValueError, match="cannot be combined"):
        _resolve_fp8_targets(args)


@pytest.mark.parametrize(
    "setting,error",
    [
        ("qwen38_fp8_projections: true", "fp8-target-modules"),
        ("mok_fp8_overlap_dx_dw: 'false'", "boolean"),
    ],
)
def test_fp8_rejects_legacy_and_mistyped_yaml(tmp_path, setting: str, error: str) -> None:
    from megatron.training.arguments import add_megatron_arguments

    from relax.utils.arguments import (
        _resolve_fp8_targets,
        apply_custom_config_overrides,
        get_slime_extra_args_provider,
    )

    config = tmp_path / "recipe.yaml"
    config.write_text(setting)
    parser = get_slime_extra_args_provider()(add_megatron_arguments(argparse.ArgumentParser(allow_abbrev=False)))
    args = parser.parse_args(
        ["--loss-type", "sft", "--custom-config-path", str(config)],
        namespace=argparse.Namespace(train_backend="megatron"),
    )
    apply_custom_config_overrides(args)
    with pytest.raises(ValueError, match=error):
        _resolve_fp8_targets(args)


@pytest.mark.parametrize("last_stage,shared,expected", [(True, True, 1), (True, False, 2), (False, True, 0)])
def test_fp8_counts_physical_mtp_layers_on_each_stage(
    monkeypatch: pytest.MonkeyPatch, last_stage: bool, shared: bool, expected: int
) -> None:
    from argparse import Namespace

    from megatron.core import parallel_state

    from relax.backends.megatron.fp8 import local_mtp_layer_count

    monkeypatch.setattr(parallel_state, "is_pipeline_last_stage", lambda: last_stage)
    args = Namespace(enable_mtp_training=True, mtp_num_layers=2, mtp_use_repeated_layer=shared)
    assert local_mtp_layer_count(args) == expected


def test_fp8_loss_only_stage_skips_projection_and_mok_work() -> None:
    from argparse import Namespace

    from torch import nn

    from relax.backends.megatron.fp8.mok_binding import configure_mok
    from relax.backends.megatron.fp8.mok_hybrid import before_step
    from relax.backends.megatron.fp8.precision import configure_projections

    # In Et*2|t*2m|L the loss stage owns neither decoder nor MTP layers.
    model = nn.Module()
    model.config = _config()
    model.decoder = nn.Module()
    model.decoder.layers = nn.ModuleList()
    model.mtp_process = False
    args = Namespace(
        bf16=True,
        enable_mtp_training=True,
        mtp_num_layers=1,
        use_megatron_fsdp=True,
        moe_megakernel_backend="mok",
        moe_megakernel_backend_config=model.config.moe_megakernel_backend_config,
    )
    assert configure_projections(model, args, post_process=True) == {}
    assert model.config.quant_recipe is None
    configure_mok(model, args, post_process=True)
    wrapped = nn.Module()
    wrapped.module = model
    before_step(args, 0, 0, [wrapped], None, None)

    # Conversely, a standalone MTP stage must still reject a missing MTP layer.
    model.mtp_process = True
    with pytest.raises(ValueError, match="Expected 1 local MTP"):
        configure_mok(model, args, post_process=False)


@pytest.fixture
def mixed_mok_model(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> torch.nn.Module:
    import sys
    from types import ModuleType, SimpleNamespace

    from megatron.core.transformer.moe.megakernel.mok import backend as mok_backend
    from torch import nn

    model = nn.Module()
    fsdp = getattr(request, "param", "fsdp") == "fsdp"
    model.config = config = _config(
        num_layers=2,
        moe_layer_freq=[0, 1],
        gradient_accumulation_fusion=not fsdp,
        moe_megakernel_backend_config={"fsdp_bf16": fsdp, "shared_expert_mode": "native"},
    )
    model.decoder = nn.Module()
    dense, routed = nn.Module(), nn.Module()
    model.decoder.layers = nn.ModuleList([dense, routed])
    dense.is_moe_layer = False
    dense.mlp = nn.Linear(256, 256, device="meta")
    routed.is_moe_layer = True
    routed.mlp = nn.Module()
    experts = routed.mlp.experts = nn.Module()
    experts.linear_fc1, experts.linear_fc2 = nn.Module(), nn.Module()
    for index in range(config.num_moe_experts):
        for fc, shape in ((experts.linear_fc1, (512, 256)), (experts.linear_fc2, (256, 256))):
            weight = torch.empty(shape, device="meta", dtype=config.params_dtype)
            fc.register_parameter(f"weight{index}", nn.Parameter(weight))
    routed.mlp.megakernel_fuses_shared_expert = False
    if hasattr(mok_backend.MoKMegakernel, "fsdp_main_grad_views"):
        functional = ModuleType("mok.functional")
        functional.MoKConfig = SimpleNamespace
        monkeypatch.setitem(sys.modules, "mok.functional", functional)
        backend = mok_backend.MoKMegakernel(config, None, experts, None, config.num_moe_experts)
    else:
        # Hopper CI lacks the Blackwell MoK constructor. Expose only the metadata
        # consumed by the binding code, with the same live split parameters.
        class RoutedExperts(nn.Module):
            fsdp_bf16 = fsdp
            native_single_grouped_weights = False
            ultra_ep = swiglu_limit = situ_beta = _relax_routed_forward = None
            num_local_experts = config.num_moe_experts
            hidden_size = config.hidden_size
            intermediate_size = config.moe_ffn_hidden_size
            autograd_routed_parameters = tuple(experts.parameters())

            def fsdp_main_grad_views(self) -> None:
                raise AssertionError("Binding must not access gradient buffers")

        monkeypatch.setattr(mok_backend, "MoKMegakernel", RoutedExperts)
        backend = RoutedExperts()

    routed.mlp.megakernel_experts = backend
    return model


@pytest.mark.parametrize("experts,freq", [(None, 1), (4, [0, 0])])
def test_fp8_mok_rejects_globally_dense_model(
    fp8_mok_args: argparse.Namespace, experts: int | None, freq: int | list[int]
) -> None:
    from relax.backends.megatron.fp8.mok_binding import configure_mok

    model = torch.nn.Module()
    language = model.language_model = torch.nn.Module()
    language.config = _config(
        num_layers=2, num_moe_experts=experts, moe_ffn_hidden_size=256 if experts else None, moe_layer_freq=freq
    )
    language.decoder = torch.nn.Module()
    language.decoder.layers = torch.nn.ModuleList([torch.nn.Module()])
    language.decoder.layers[0].is_moe_layer = False
    with pytest.raises(ValueError, match="routed-experts.*MoE layer"):
        configure_mok(model, fp8_mok_args)


@pytest.mark.parametrize("graph", ["none", "local"])
def test_mok_fp8_optimized_uses_an_overlap_stream_only_in_eager_mode(
    mixed_mok_model: torch.nn.Module, graph: str
) -> None:
    from unittest.mock import patch

    from relax.backends.megatron.fp8.mok_binding import configure_mok
    from relax.backends.megatron.fp8.mok_hybrid import before_step
    from relax.utils.arguments import _resolve_fp8_targets

    args = _parse_fp8_args(
        "--moe-megakernel-backend",
        "mok",
        "--use-megatron-fsdp",
        "--fp8-target-modules",
        "routed-experts",
        "--mok-fp8-optimized",
        "--cuda-graph-impl",
        graph,
    )
    args.moe_megakernel_backend_config = mixed_mok_model.config.moe_megakernel_backend_config
    _resolve_fp8_targets(args)
    _resolve_fp8_targets(args)
    configure_mok(mixed_mok_model, args)
    with patch.object(torch.cuda, "Stream") as stream:
        release = before_step(args, 0, 0, [mixed_mok_model], None, None)
        assert stream.call_count == (1 if graph == "none" else 0)
        release()


def test_fp8_mok_skips_dense_layers_and_requires_routed_bindings(
    mixed_mok_model: torch.nn.Module, fp8_mok_args: argparse.Namespace
) -> None:
    from relax.backends.megatron.fp8.mok_binding import configure_mok
    from relax.backends.megatron.fp8.mok_hybrid import before_step

    model, args = mixed_mok_model, fp8_mok_args
    # A mixed model may have a pipeline stage with only the first, dense layer.
    routed = model.decoder.layers.pop(1)
    configure_mok(model, args)
    assert before_step(args, 0, 0, [model], None, None) is None

    model.decoder.layers.append(routed)
    backend = routed.mlp.megakernel_experts
    del routed.mlp.megakernel_experts
    with pytest.raises(ValueError, match="at local layer 1"):
        configure_mok(model, args)
    routed.mlp.megakernel_experts = backend
    experts = routed.mlp.experts
    experts.linear_fc2.weight0.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen routed expert weights"):
        configure_mok(model, args)
    experts.linear_fc2.weight0.requires_grad_(True)
    configure_mok(model, args)
    before_step(args, 0, 0, [model], None, None)
    assert callable(backend._relax_routed_forward)


@pytest.mark.parametrize("mixed_mok_model", ["ddp"], indirect=True)
def test_fp8_mok_ddp_provider_binds_only_qwen4_after_freezing(
    mixed_mok_model: torch.nn.Module, fp8_mok_args: argparse.Namespace
) -> None:
    from relax.backends.megatron.model_provider import wrap_model_provider_with_freeze

    model, args = mixed_mok_model, fp8_mok_args
    args.use_megatron_fsdp = False
    args.use_distributed_optimizer = True
    args.gradient_accumulation_fusion = True
    args.moe_megakernel_backend_config = {"shared_expert_mode": "native"}
    provider = wrap_model_provider_with_freeze(lambda: model, args)
    with pytest.raises(ValueError, match="FP8 MoK DDP"):
        provider(vp_stage=0)

    model.config.hf_text_config = argparse.Namespace(model_type="qwen4_moe_text")
    args.freeze_params_name_list = ["linear_fc2"]
    with pytest.raises(ValueError, match="frozen routed expert"):
        provider(vp_stage=0)

    args.freeze_params_name_list = []
    args.only_train_params_name_list = [".*"]
    bound = provider(vp_stage=0)
    assert callable(bound.decoder.layers[1].mlp.megakernel_experts._relax_routed_forward)


@pytest.mark.parametrize("fail", [False, True], ids=["optimizer", "schedule-error"])
def test_fp8_mok_train_one_step_releases_cached_weights(
    monkeypatch: pytest.MonkeyPatch, mixed_mok_model: torch.nn.Module, fp8_mok_args: argparse.Namespace, fail: bool
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from relax.backends.megatron import model as trainer
    from relax.backends.megatron.fp8 import mok_hybrid
    from relax.backends.megatron.fp8.mok_binding import configure_mok

    model, args = mixed_mok_model, fp8_mok_args
    configure_mok(model, args)
    backend = model.decoder.layers[1].mlp.megakernel_experts
    model.zero_grad_buffer = Mock()
    args.seq_length, args.micro_batch_size = 8, 1
    monkeypatch.setattr(trainer, "get_args", lambda: args)
    monkeypatch.setattr(trainer.mpu, "is_pipeline_last_stage", lambda **_: False)
    monkeypatch.setattr(trainer, "_is_global_zero_token_step", lambda _: False)
    # Only the device cast is external. Use the real step hook, weight cache and cleanup.
    monkeypatch.setattr(mok_hybrid, "_weight_group", lambda weights: torch.empty(1))
    casts: list[tuple] = []

    def schedule(**kwargs: object) -> list:
        weights = mok_hybrid._weights(backend, backend.autograd_routed_parameters)
        assert mok_hybrid._weights(backend, backend.autograd_routed_parameters) is weights
        casts.append(weights)
        if fail and len(casts) == 1:
            raise RuntimeError("schedule failed")
        return []

    def step() -> tuple[bool, float, int]:
        assert backend._routed_weight_view_cache is None
        return True, 1.0, 0

    monkeypatch.setattr(trainer, "get_forward_backward_func", lambda: schedule)
    optimizer = SimpleNamespace(zero_grad=Mock(), step=Mock(side_effect=step))
    inputs = (args, 1, 0, [], [model], optimizer, SimpleNamespace(step=Mock()), 1, 1)
    if fail:
        with pytest.raises(RuntimeError, match="schedule failed"):
            trainer.train_one_step(*inputs)
        optimizer.step.assert_not_called()
    else:
        trainer.train_one_step(*inputs)
        optimizer.step.assert_called_once()
    assert backend._routed_weight_view_cache is None
    # Outside the update casts must not be retained. A retry must rebuild them.
    mok_hybrid._weights(backend, backend.autograd_routed_parameters)
    assert backend._routed_weight_view_cache is None
    trainer.train_one_step(*inputs)
    assert casts[1] is not casts[0]
    assert backend._routed_weight_view_cache is None


def test_mok_ordinary_ddp_still_requires_fused_accumulation():
    with pytest.raises(ValueError, match="gradient_accumulation_fusion=True"):
        _config(moe_megakernel_backend_config={"shared_expert_mode": "native"})


@pytest.mark.parametrize(
    "overrides", [{"fp8": "hybrid"}, {"moe_single_grouped_weight": True, "moe_use_grouped_tensor": True}]
)
def test_mok_fsdp_rejects_incompatible_weight_storage(monkeypatch, overrides):
    from megatron.core.transformer import transformer_config

    # The storage policy must reject the option even on systems with TE grouped tensors.
    monkeypatch.setattr(transformer_config, "is_te_min_version", lambda *args, **kwargs: True)
    with pytest.raises(ValueError, match="split BF16 parameters"):
        _config(**overrides)


@pytest.mark.parametrize("setting", ["false", 1])
def test_mok_backend_requires_explicit_boolean_fsdp_switch(monkeypatch, setting):
    import sys
    from types import ModuleType

    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel

    # Isolate the optional kernel package; execute the actual backend's gate.
    functional = ModuleType("mok.functional")
    functional.MoKConfig = object
    monkeypatch.setitem(sys.modules, "mok.functional", functional)
    config = _config()
    config.moe_megakernel_backend_config["fsdp_bf16"] = setting
    with pytest.raises(ValueError, match="gradient_accumulation_fusion=True"):
        MoKMegakernel(config, None, None, None, 4)


@pytest.mark.parametrize(
    "main_dtype,comm_dtype,rejected",
    [("fp16", "bf16", True), ("fp32", "fp16", True), ("auto", "auto", False), ("fp32", "bf16", False)],
)
def test_mok_fsdp_cli_validates_gradient_dtypes(monkeypatch, main_dtype, comm_dtype, rejected):
    import sys

    from megatron.training import arguments

    class ReachedHardwareValidation(Exception):
        pass

    def hardware_boundary(*args, **kwargs):
        raise ReachedHardwareValidation

    monkeypatch.setattr(torch.cuda, "get_device_capability", hardware_boundary)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    monkeypatch.setattr(arguments, "get_device_arch_version", lambda: 10)
    import shlex

    argv = shlex.split(
        """test --num-layers 2 --hidden-size 256 --num-attention-heads 4
        --max-position-embeddings 512 --seq-length 512 --micro-batch-size 1 --global-batch-size 4
        --num-experts 4 --moe-ffn-hidden-size 256 --moe-router-topk 2 --moe-grouped-gemm --bf16
        --use-megatron-fsdp --data-parallel-sharding-strategy optim_grads_params
        --no-gradient-accumulation-fusion --moe-megakernel-backend mok
        --moe-megakernel-backend-config '{"fsdp_bf16":true,"shared_expert_mode":"native"}'
        --ckpt-format fsdp_dtensor --untie-embeddings-and-output-weights"""
    )
    argv += ["--megatron-fsdp-main-grads-dtype", main_dtype, "--megatron-fsdp-grad-comm-dtype", comm_dtype]
    monkeypatch.setattr(sys, "argv", argv)
    args = arguments.parse_args()
    args.world_size = 4
    if rejected:
        with pytest.raises(ValueError, match="FP32 or BF16 main and communication gradients"):
            arguments.validate_args(args)
    else:
        with pytest.raises(ReachedHardwareValidation):
            arguments.validate_args(args)


@pytest.mark.parametrize("freeze_expert,allreduce", [(True, True), (True, False), (False, True)])
def test_mok_fsdp_checks_frozen_experts_before_distributed_setup(monkeypatch, freeze_expert, allreduce):
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.distributed.fsdp import mcore_fsdp_adapter

    class ReachedDistributedSetup(Exception):
        pass

    def distributed_boundary(*args, **kwargs):
        raise ReachedDistributedSetup

    module = torch.nn.Module()
    module.layer = torch.nn.Module()
    module.layer.experts = torch.nn.Linear(2, 2, bias=False)
    module.layer.experts.weight.allreduce = allreduce
    module.layer.router = torch.nn.Linear(2, 2, bias=False)
    module.layer.router.requires_grad_(False)
    if freeze_expert:
        module.layer.experts.requires_grad_(False)
    constructor = mcore_fsdp_adapter.FullyShardedDataParallel
    implementation = getattr(mcore_fsdp_adapter, "FullyShardedDataParallelV1", constructor)
    monkeypatch.setattr(implementation, "_init_dist_index", distributed_boundary)
    if freeze_expert:
        with pytest.raises(ValueError, match="frozen routed expert weights"):
            constructor(_config(), DistributedDataParallelConfig(), module)
    else:
        # Frozen non-expert weights must reach the external distributed boundary.
        with pytest.raises(ReachedDistributedSetup):
            constructor(_config(), DistributedDataParallelConfig(), module)
