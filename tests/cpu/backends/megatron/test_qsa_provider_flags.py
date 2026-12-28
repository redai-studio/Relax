# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from tests.cpu.backends.megatron.test_model_provider_vpp import _bridge_args, _load_model_provider


@pytest.mark.parametrize(
    "overrides", [{"custom_model_provider_path": "custom.provider"}, {"megatron_to_hf_mode": "raw"}]
)
def test_quad_zigzag_rejects_non_bridge_providers(monkeypatch, overrides):
    module, _ = _load_model_provider(monkeypatch)
    monkeypatch.setenv("RELAX_QWEN38_CP_QUAD_ZIGZAG", "1")
    with pytest.raises(ValueError, match="Quad zigzag requires.*Bridge"):
        module.get_model_provider_func(_bridge_args(context_parallel_size=2, **overrides))


@pytest.mark.parametrize("distributed", [False, True], ids=["ddp", "mfsdp"])
def test_quad_zigzag_rejects_sharded_ple(monkeypatch, distributed):
    module, provider = _load_model_provider(monkeypatch)
    provider.qsa_indexer_n_heads = 4
    provider.mhc_variant = "gated_residual"
    provider.ple_layer_ids = [1]
    monkeypatch.setenv("RELAX_QWEN38_CP_QUAD_ZIGZAG", "1")
    monkeypatch.setenv("RELAX_QWEN38_PLE_SHARDED", "1")
    build = module.get_bridge_distributed_model if distributed else module.get_model_provider_func
    with pytest.raises(ValueError, match="RELAX_QWEN38_CP_QUAD_ZIGZAG.*RELAX_QWEN38_PLE_SHARDED"):
        build(_bridge_args(context_parallel_size=2, tensor_model_parallel_size=4, sequence_parallel=True))


@pytest.mark.parametrize("force_sparse", [False, True])
def test_bridge_forwards_qsa_force_sparse(monkeypatch, force_sparse):
    module, provider = _load_model_provider(monkeypatch)
    provider.qsa_force_sparse = not force_sparse

    module.get_model_provider_func(_bridge_args(qsa_force_sparse=force_sparse))

    assert provider.qsa_force_sparse is force_sparse


def test_disable_qwen_ple_preserves_qwen_provider(monkeypatch):
    module, provider = _load_model_provider(monkeypatch)
    provider.qsa_indexer_n_heads = 4
    provider.mhc_variant = "gated_residual"
    provider.ple_layer_ids = [2]

    module.get_model_provider_func(_bridge_args(disable_qwen_ple=True))

    assert provider.ple_layer_ids == []
    assert module._is_qwen38_provider(provider)


@pytest.mark.parametrize(
    "overrides",
    [
        {"train_backend": "fsdp"},
        {"train_backend": "fsdp_turbo"},
        {"train_backend": "megatron", "use_megatron_fsdp": True},
        {"train_backend": "megatron", "use_torch_fsdp2": True},
    ],
)
def test_disable_qwen_ple_rejects_fsdp(overrides):
    from relax.utils.arguments import relax_validate_args

    with pytest.raises(ValueError, match="--disable-qwen-ple requires --train-backend megatron without FSDP"):
        relax_validate_args(_bridge_args(disable_qwen_ple=True, **overrides))
