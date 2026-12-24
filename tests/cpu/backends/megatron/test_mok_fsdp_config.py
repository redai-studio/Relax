# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check the public MoK configuration gate before allocating model weights."""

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


def test_mok_targeted_fp8_keeps_bf16_storage_and_binds_weight_refresh() -> None:
    import argparse

    from megatron.training.arguments import add_megatron_arguments

    from relax.backends.megatron.fp8.mok_hybrid import before_step
    from relax.utils.arguments import _resolve_fp8_targets, get_slime_extra_args_provider
    from relax.utils.misc import load_function

    parser = get_slime_extra_args_provider()(add_megatron_arguments(argparse.ArgumentParser(allow_abbrev=False)))
    options = "--bf16 --fp8-format hybrid --fp8-recipe tensorwise --megatron-to-hf-mode bridge".split()
    mok = "--moe-megakernel-backend mok --use-megatron-fsdp".split()
    args = parser.parse_args(
        options + mok + ["--fp8-target-modules", "routed-experts"],
        namespace=argparse.Namespace(train_backend="megatron"),
    )
    _resolve_fp8_targets(args)
    _resolve_fp8_targets(args)  # Revalidation must preserve the selected format and step hook.
    # A global FP8 autocast would make MCore reject the split BF16 MoK parameters.
    config = _config(fp8=args.fp8, fp8_recipe=args.fp8_recipe)
    assert config.fp8 is None and args.fp8_target_format == "hybrid"
    assert load_function(args.custom_megatron_before_train_step_hook_path) is before_step

    args.mtp_only_training = True
    with pytest.raises(ValueError, match="mtp-only-training"):
        _resolve_fp8_targets(args)

    attention = parser.parse_args(
        options + ["--fp8-target-modules", "attention"], namespace=argparse.Namespace(train_backend="megatron")
    )
    _resolve_fp8_targets(attention)
    assert attention.fp8 is None and attention.custom_megatron_before_train_step_hook_path is None

    global_fp8 = parser.parse_args(options)
    _resolve_fp8_targets(global_fp8)
    assert global_fp8.fp8 == "hybrid"


@pytest.mark.parametrize(
    "setting,error",
    [
        ("qwen38_fp8_projections: true", "fp8-target-modules"),
        ("mok_fp8_overlap_dx_dw: 'false'", "boolean"),
    ],
)
def test_fp8_rejects_legacy_and_mistyped_yaml(tmp_path, setting: str, error: str) -> None:
    import argparse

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


def test_fp8_mok_skips_dense_layers_and_requires_routed_bindings(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from argparse import Namespace
    from types import ModuleType, SimpleNamespace

    from megatron.core.transformer.moe.megakernel.mok import backend as mok_backend
    from torch import nn

    from relax.backends.megatron.fp8.mok_binding import configure_mok
    from relax.backends.megatron.fp8.mok_hybrid import before_step

    config = _config(num_layers=2, moe_layer_freq=[0, 1])
    args = Namespace(
        bf16=True,
        use_megatron_fsdp=True,
        moe_megakernel_backend="mok",
        moe_megakernel_backend_config=config.moe_megakernel_backend_config,
    )
    model = nn.Module()
    model.decoder = nn.Module()
    dense, routed = nn.Module(), nn.Module()
    model.decoder.layers = nn.ModuleList([dense, routed])
    dense.is_moe_layer = False
    dense.mlp = nn.Linear(256, 256, device="meta")
    routed.is_moe_layer = True
    routed.mlp = nn.Module()
    with pytest.raises(ValueError, match="at local layer 1"):
        configure_mok(model, args)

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
            fsdp_bf16 = True
            ultra_ep = swiglu_limit = situ_beta = _relax_routed_forward = None
            hidden_size = config.hidden_size
            intermediate_size = config.moe_ffn_hidden_size
            autograd_routed_parameters = tuple(experts.parameters())

            def fsdp_main_grad_views(self) -> None:
                raise AssertionError("Binding must not access gradient buffers")

        monkeypatch.setattr(mok_backend, "MoKMegakernel", RoutedExperts)
        backend = RoutedExperts()

    routed.mlp.megakernel_experts = backend
    experts.linear_fc2.weight0.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen routed expert weights"):
        configure_mok(model, args)
    experts.linear_fc2.weight0.requires_grad_(True)
    configure_mok(model, args)
    before_step(args, 0, 0, [model], None, None)
    assert callable(backend._relax_routed_forward)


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
