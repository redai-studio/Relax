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
