import importlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from relax.utils.misc import resolve_is_vl_model
from relax.utils.training import ppo_utils


class _FakePEFT:
    def __init__(self) -> None:
        self.target_modules = ["linear_qkv"]

    def __call__(self, model: torch.nn.Module, training: bool) -> torch.nn.Module:
        return model


class _FakeProvider:
    def __init__(self, model=None):
        self.calls = []
        self.finalized = False
        self.model = model or torch.nn.Module()
        self.attention_backend = None
        self.tensor_model_parallel_size = 1
        self.sequence_parallel = False
        self.pipeline_model_parallel_size = 1
        self.virtual_pipeline_model_parallel_size = None
        self.context_parallel_size = 1
        self.expert_model_parallel_size = 1
        self.expert_tensor_parallel_size = 1
        self.variable_seq_lengths = False
        self.num_layers = 8
        self.moe_layer_freq = None
        self.fp16 = False
        self.bf16 = False
        self.params_dtype = None
        self.vision_dp_when_cp = False
        self.activation_func = torch.nn.functional.gelu
        self.gated_linear_unit = False
        self.glu_linear_offset = 0.0
        self.use_te_activation_func = False
        self.bias_activation_fusion = False

    def finalize(self):
        self.finalized = True

    def provide(self, pre_process=True, post_process=True, vp_stage=None):
        self.calls.append(
            {
                "pre_process": pre_process,
                "post_process": post_process,
                "vp_stage": vp_stage,
            }
        )
        return self.model


def _install_fake_megatron(monkeypatch, provider=None):
    provider = provider or _FakeProvider()

    megatron = types.ModuleType("megatron")
    core = types.ModuleType("megatron.core")
    optimizer = types.ModuleType("megatron.core.optimizer")
    mpu = types.ModuleType("megatron.core.mpu")
    tensor_parallel = types.ModuleType("megatron.core.tensor_parallel")
    models = types.ModuleType("megatron.core.models")
    gpt = types.ModuleType("megatron.core.models.gpt")
    gpt_layer_specs = types.ModuleType("megatron.core.models.gpt.gpt_layer_specs")
    transformer = types.ModuleType("megatron.core.transformer")
    multi_token_prediction = types.ModuleType("megatron.core.transformer.multi_token_prediction")
    spec_utils = types.ModuleType("megatron.core.transformer.spec_utils")
    transformer_config = types.ModuleType("megatron.core.transformer.transformer_config")
    training = types.ModuleType("megatron.training")
    arguments = types.ModuleType("megatron.training.arguments")
    tokenizer_package = types.ModuleType("megatron.training.tokenizer")
    tokenizer = types.ModuleType("megatron.training.tokenizer.tokenizer")
    bridge = types.ModuleType("megatron.bridge")
    misc = types.ModuleType("relax.utils.misc")

    class _FakeGPTModel:
        pass

    class _FakeTransformerConfig:
        pass

    class _FakeMultiTokenPredictionBlock(torch.nn.Module):
        pass

    class _FakeAutoBridge:
        @classmethod
        def from_hf_pretrained(cls, *args, **kwargs):
            return cls()

        def to_megatron_provider(self, load_weights=False):
            return provider

    mpu.get_virtual_pipeline_model_parallel_world_size = lambda: 2
    mpu.get_virtual_pipeline_model_parallel_rank = lambda: 1
    mpu.get_context_parallel_world_size = lambda: 1
    mpu.get_context_parallel_rank = lambda: 0
    mpu.get_tensor_model_parallel_rank = lambda: 0
    core.mpu = mpu
    core.tensor_parallel = tensor_parallel
    optimizer.OptimizerConfig = SimpleNamespace
    gpt.GPTModel = _FakeGPTModel
    gpt_layer_specs.get_gpt_decoder_block_spec = lambda *args, **kwargs: object()
    gpt_layer_specs.get_gpt_layer_local_spec = lambda *args, **kwargs: object()
    gpt_layer_specs.get_gpt_layer_with_transformer_engine_spec = lambda *args, **kwargs: object()
    spec_utils.import_module = lambda path: object()
    transformer_config.TransformerConfig = _FakeTransformerConfig
    multi_token_prediction.MultiTokenPredictionBlock = _FakeMultiTokenPredictionBlock
    arguments.core_transformer_config_from_args = lambda args: _FakeTransformerConfig()
    arguments.parse_args = lambda *args, **kwargs: None
    arguments.validate_args = lambda *args, **kwargs: None
    tokenizer._vocab_size_with_padding = lambda *args, **kwargs: None
    bridge.AutoBridge = _FakeAutoBridge
    misc.load_function = lambda path: None
    misc.resolve_is_vl_model = resolve_is_vl_model

    modules = {
        "megatron": megatron,
        "megatron.core": core,
        "megatron.core.optimizer": optimizer,
        "megatron.core.mpu": mpu,
        "megatron.core.tensor_parallel": tensor_parallel,
        "megatron.core.models": models,
        "megatron.core.models.gpt": gpt,
        "megatron.core.models.gpt.gpt_layer_specs": gpt_layer_specs,
        "megatron.core.transformer": transformer,
        "megatron.core.transformer.multi_token_prediction": multi_token_prediction,
        "megatron.core.transformer.spec_utils": spec_utils,
        "megatron.core.transformer.transformer_config": transformer_config,
        "megatron.training": training,
        "megatron.training.arguments": arguments,
        "megatron.training.tokenizer": tokenizer_package,
        "megatron.training.tokenizer.tokenizer": tokenizer,
        "megatron.bridge": bridge,
        "relax.utils.misc": misc,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    return provider


def _load_model_provider(monkeypatch, provider=None):
    provider = _install_fake_megatron(monkeypatch, provider=provider)
    sys.modules.pop("relax.backends.megatron.model_provider", None)
    module = importlib.import_module("relax.backends.megatron.model_provider")
    monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(module.dist, "get_rank", lambda: 1)
    return module, provider


def _bridge_args(**overrides):
    values = {
        "megatron_to_hf_mode": "bridge",
        "task_type": "causal_lm",
        "hf_checkpoint": "fake-hf",
        "attention_backend": "flash",
        "tensor_model_parallel_size": 2,
        "sequence_parallel": True,
        "pipeline_model_parallel_size": 4,
        "virtual_pipeline_model_parallel_size": 2,
        "context_parallel_size": 1,
        "expert_model_parallel_size": 1,
        "expert_tensor_parallel_size": 1,
        "variable_seq_lengths": True,
        "dsa_indexer_loss_coeff": None,
        "dsa_indexer_use_sparse_loss": None,
        "attention_softmax_in_fp32": True,
        "bias_dropout_fusion": True,
        "bias_swiglu_fusion": True,
        "apply_rope_fusion": False,
        "recompute_granularity": None,
        "recompute_method": None,
        "recompute_num_layers": None,
        "distribute_saved_activations": False,
        "moe_router_load_balancing_type": "none",
        "moe_router_dtype": None,
        "moe_aux_loss_coeff": None,
        "moe_token_dispatcher_type": "alltoall",
        "moe_shared_expert_overlap": False,
        "moe_enable_deepep": False,
        "moe_flex_dispatcher_backend": None,
        "use_audio_in_video": False,
        "freeze_language_model": False,
        "freeze_vision_model": False,
        "freeze_vision_projection": False,
        "vision_dp_when_tp": False,
        "vision_dp_when_cp": False,
        "calculate_per_token_loss": False,
        "num_layers": 8,
        "moe_layer_freq": None,
        "decoder_first_pipeline_num_layers": None,
        "decoder_last_pipeline_num_layers": None,
        "fp16": False,
        "bf16": True,
        "save": None,
        "custom_model_provider_path": None,
        "lora_scope": "all",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_bridge_provider_receives_virtual_pipeline_size(monkeypatch):
    module, provider = _load_model_provider(monkeypatch)

    model_provider = module.get_model_provider_func(_bridge_args(), role="actor")
    model_provider(pre_process=True, post_process=False, vp_stage=1)

    assert provider.virtual_pipeline_model_parallel_size == 2
    assert provider.finalized
    assert provider.calls == [{"pre_process": True, "post_process": False, "vp_stage": 1}]


@pytest.mark.parametrize(
    "provider_overrides,fusion_flag,expected",
    [
        pytest.param({}, True, True, id="enable-swiglu"),
        pytest.param({}, False, False, id="disable-swiglu"),
        pytest.param({"use_te_activation_func": True}, True, False, id="te-activation"),
        pytest.param({"gated_linear_unit": False}, True, False, id="ungated-silu"),
        pytest.param({"activation_func": torch.nn.functional.gelu}, False, True, id="geglu"),
        pytest.param({"glu_linear_offset": 1.0}, True, False, id="offset-glu"),
    ],
)
def test_bridge_swiglu_fusion(monkeypatch, provider_overrides, fusion_flag, expected):
    provider = _FakeProvider()
    provider.activation_func = torch.nn.functional.silu
    provider.gated_linear_unit = True
    provider.bias_activation_fusion = not fusion_flag
    vars(provider).update(provider_overrides)
    module, provider = _load_model_provider(monkeypatch, provider)
    module.get_model_provider_func(_bridge_args(bias_swiglu_fusion=fusion_flag))
    assert provider.bias_activation_fusion is expected


@pytest.mark.parametrize("inherited_backend", ["none", "cudnn"])
@pytest.mark.parametrize(
    "backend,legacy_fusion,expected_backend",
    [(None, None, "cudnn"), (None, False, "none"), ("none", None, "none"), ("cudnn", None, "cudnn")],
)
def test_dsv4_bridge_resolves_dsa_backend_before_finalize(
    monkeypatch, inherited_backend, backend, legacy_fusion, expected_backend
):
    provider = _FakeProvider()
    provider.experimental_attention_variant = "dsv4_hybrid"
    provider.dsa_kernel_backend = inherited_backend
    provider.apply_dsa_kernel_fusion = inherited_backend == "cudnn"
    module, provider = _load_model_provider(monkeypatch, provider)

    def finalize():
        assert provider.dsa_kernel_backend == expected_backend
        assert provider.apply_dsa_kernel_fusion is legacy_fusion

    provider.finalize = finalize
    module.get_model_provider_func(
        _bridge_args(pipeline_model_parallel_size=1, dsa_kernel_backend=backend, apply_dsa_kernel_fusion=legacy_fusion)
    )


@pytest.mark.parametrize("path", ["bridge", "custom", "raw"])
@pytest.mark.parametrize("processor", [False, True])
@pytest.mark.parametrize("declared", [None, False, True])
def test_model_routing_is_resolved_before_model_construction(monkeypatch, tmp_path, path, processor, declared):
    if processor:
        (tmp_path / "processor_config.json").write_text("{}")
    provider = _FakeProvider()
    provider.relax_is_multimodal = declared
    module, provider = _load_model_provider(monkeypatch, provider)
    args = _bridge_args(
        hf_checkpoint=str(tmp_path),
        megatron_to_hf_mode="raw" if path == "raw" else "bridge",
        custom_model_provider_path="custom.provider" if path == "custom" else None,
        is_vl_model=not processor,
        uses_unsplit_forward=True,
    )
    module.get_model_provider_func(args)
    expected = declared if path == "bridge" and declared is not None else processor
    assert args.is_vl_model is expected
    assert args.uses_unsplit_forward is True
    assert provider.calls == []


def test_bridge_provider_receives_vision_dp_when_cp(monkeypatch):
    module, provider = _load_model_provider(monkeypatch)

    model_provider = module.get_model_provider_func(_bridge_args(vision_dp_when_cp=True), role="actor")
    model_provider(pre_process=True, post_process=True)

    assert provider.vision_dp_when_cp is True


def test_bridge_provider_maps_legacy_vision_dp_when_tp_to_cp(monkeypatch):
    module, provider = _load_model_provider(monkeypatch)

    model_provider = module.get_model_provider_func(_bridge_args(vision_dp_when_tp=True), role="actor")
    model_provider(pre_process=True, post_process=True)

    assert provider.vision_dp_when_cp is True


def test_bridge_vision_cp_all_gather_compat_forwards_cp_group_positionally(monkeypatch):
    class _OriginalAllGatherVisionEmbeddings:
        calls = []

        @staticmethod
        def apply(*args):
            _OriginalAllGatherVisionEmbeddings.calls.append(args)
            return "gathered"

    bridge_model_module = SimpleNamespace(AllGatherVisionEmbeddings=_OriginalAllGatherVisionEmbeddings)
    module, _ = _load_model_provider(monkeypatch)

    assert module._patch_bridge_vision_cp_all_gather(bridge_model_module, _OriginalAllGatherVisionEmbeddings)
    assert bridge_model_module.AllGatherVisionEmbeddings.apply("input", "seqlens", cp_group="cp") == "gathered"
    assert _OriginalAllGatherVisionEmbeddings.calls == [("input", "seqlens", "cp")]
    assert not module._patch_bridge_vision_cp_all_gather(bridge_model_module, _OriginalAllGatherVisionEmbeddings)


def test_bridge_critic_provider_registers_value_head_before_ddp(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    bridge_model = _FakeBridgeModel()
    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(bridge_model))

    model_provider = module.get_model_provider_func(_bridge_args(), role="critic")
    model = model_provider(pre_process=True, post_process=True)

    assert isinstance(model.output_layer, ppo_utils.LinearForLastLayer)
    assert model.output_layer.out_features == 1
    assert ppo_utils._RELAX_HF_OUTPUT_LAYER_ATTR not in model._modules
    assert all("relax_hf_output_layer" not in name for name, _ in model.named_parameters())


def test_bridge_reward_model_provider_registers_biasless_scalar_head_and_restores_on_error(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(_FakeBridgeModel()))
    args = _bridge_args(loss_type="rm")
    model = module.get_model_provider_func(args, role="actor")(post_process=True)
    reward_head = model.output_layer
    parameter_ids = tuple(id(parameter) for parameter in reward_head.parameters())

    assert isinstance(reward_head, ppo_utils.LinearForLastLayer)
    assert tuple(reward_head.weight.shape) == (1, 4)
    assert reward_head.bias is None
    assert list(model.state_dict()) == ["output_layer.weight"]

    with pytest.raises(RuntimeError, match="bridge failed"):
        with ppo_utils.use_critic_lm_head_for_hf_load([model]):
            assert model.output_layer.out_features == 8
            raise RuntimeError("bridge failed")

    assert model.output_layer is reward_head
    assert tuple(id(parameter) for parameter in reward_head.parameters()) == parameter_ids
    assert not hasattr(model, ppo_utils._RELAX_HF_OUTPUT_LAYER_ATTR)

    reward_head.weight.main_grad = torch.zeros_like(reward_head.weight)
    assert ppo_utils.validate_reward_model_head_registration([model], object()) == parameter_ids


def test_hf_load_context_restores_same_value_head(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(_FakeBridgeModel()))
    model = module.get_model_provider_func(_bridge_args(), role="critic")(post_process=True)
    value_head = model.output_layer
    value_param_ids = tuple(id(param) for param in value_head.parameters())
    lm_head = getattr(model, ppo_utils._RELAX_HF_OUTPUT_LAYER_ATTR)

    with ppo_utils.use_critic_lm_head_for_hf_load([model]):
        assert model.output_layer is lm_head

    assert model.output_layer is value_head
    assert tuple(id(param) for param in model.output_layer.parameters()) == value_param_ids
    assert not hasattr(model, ppo_utils._RELAX_HF_OUTPUT_LAYER_ATTR)


def test_hf_load_context_restores_value_head_on_error(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(_FakeBridgeModel()))
    model = module.get_model_provider_func(_bridge_args(), role="critic")(post_process=True)
    value_head = model.output_layer

    with pytest.raises(RuntimeError, match="bridge failed"):
        with ppo_utils.use_critic_lm_head_for_hf_load([model]):
            raise RuntimeError("bridge failed")

    assert model.output_layer is value_head
    assert not hasattr(model, ppo_utils._RELAX_HF_OUTPUT_LAYER_ATTR)


def test_bridge_actor_provider_registers_sequence_classification_head(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(_FakeBridgeModel()))
    model = module.get_model_provider_func(
        _bridge_args(task_type="seq_cls", num_labels=3),
        role="actor",
    )(post_process=True)

    assert isinstance(model.output_layer, ppo_utils.LinearForLastLayer)
    assert model.output_layer.weight.shape == (3, 4)
    assert model.output_layer.bias is None
    assert ppo_utils._RELAX_SEQ_CLS_HF_OUTPUT_LAYER_ATTR not in model._modules
    assert all("relax_seq_cls_hf_output_layer" not in name for name, _ in model.named_parameters())


def test_hf_load_context_restores_same_sequence_classification_head(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(_FakeBridgeModel()))
    model = module.get_model_provider_func(
        _bridge_args(task_type="seq_cls", num_labels=3),
        role="actor",
    )(post_process=True)
    classification_head = model.output_layer
    classification_param_ids = tuple(id(param) for param in classification_head.parameters())
    lm_head = getattr(model, ppo_utils._RELAX_SEQ_CLS_HF_OUTPUT_LAYER_ATTR)

    with ppo_utils.use_sequence_classification_lm_head_for_hf_load([model]):
        assert model.output_layer is lm_head

    assert model.output_layer is classification_head
    assert tuple(id(param) for param in model.output_layer.parameters()) == classification_param_ids
    assert not hasattr(model, ppo_utils._RELAX_SEQ_CLS_HF_OUTPUT_LAYER_ATTR)


def test_critic_value_head_validation_accepts_ddp_and_optimizer_ownership(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    class _FakeDDP(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.module = inner

    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(_FakeBridgeModel()))
    model = module.get_model_provider_func(_bridge_args(), role="critic")(post_process=True)
    ddp = _FakeDDP(model)
    head_params = list(model.output_layer.parameters())
    for param in head_params:
        param.main_grad = torch.zeros_like(param)

    plain_optimizer = SimpleNamespace(param_groups=[{"params": head_params}])
    float_optimizer = SimpleNamespace(float16_groups=[head_params], fp32_from_fp32_groups=[])
    mixed_optimizer = SimpleNamespace(model_float16_groups=[head_params], model_fp32_groups=[])
    chained_optimizer = SimpleNamespace(chained_optimizers=[mixed_optimizer])

    expected_ids = tuple(id(param) for param in head_params)
    assert ppo_utils.validate_critic_value_head_registration([ddp], plain_optimizer) == expected_ids
    assert ppo_utils.validate_critic_value_head_registration([ddp], float_optimizer) == expected_ids
    assert ppo_utils.validate_critic_value_head_registration([ddp], chained_optimizer) == expected_ids


def test_critic_value_head_validation_accepts_distributed_optimizer_remote_shard(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(_FakeBridgeModel()))
    model = module.get_model_provider_func(_bridge_args(), role="critic")(post_process=True)
    head_params = list(model.output_layer.parameters())
    for param in head_params:
        param.main_grad = torch.zeros_like(param)

    optimizer = SimpleNamespace(
        model_param_gbuf_map={param: (0, param.dtype, 0) for param in head_params},
        model_float16_groups=[],
        model_fp32_groups=[],
    )

    expected_ids = tuple(id(param) for param in head_params)
    assert ppo_utils.validate_critic_value_head_registration([model], optimizer) == expected_ids


def test_critic_value_head_validation_accepts_optimizer_main_params(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(_FakeBridgeModel()))
    model = module.get_model_provider_func(_bridge_args(), role="critic")(post_process=True)
    head_params = list(model.output_layer.parameters())
    for param in head_params:
        param.main_grad = torch.zeros_like(param)
        param.main_param = torch.nn.Parameter(param.detach().float())

    optimizer = SimpleNamespace(
        model_float16_groups=[],
        model_fp32_groups=[],
        param_groups=[{"params": [param.main_param for param in head_params]}],
    )

    expected_ids = tuple(id(param) for param in head_params)
    assert ppo_utils.validate_critic_value_head_registration([model], optimizer) == expected_ids


def test_critic_value_head_validation_rejects_missing_ddp_ownership(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(_FakeBridgeModel()))
    model = module.get_model_provider_func(_bridge_args(), role="critic")(post_process=True)
    optimizer = SimpleNamespace(param_groups=[{"params": list(model.output_layer.parameters())}])

    with pytest.raises(AssertionError, match="DDP"):
        ppo_utils.validate_critic_value_head_registration([model], optimizer)


def test_critic_value_head_movement_detection(monkeypatch):
    class _FakeBridgeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, sequence_parallel=False)
            self.output_layer = torch.nn.Linear(4, 8)

    module, _ = _load_model_provider(monkeypatch, provider=_FakeProvider(_FakeBridgeModel()))
    model = module.get_model_provider_func(_bridge_args(), role="critic")(post_process=True)

    init_stats = ppo_utils.snapshot_critic_value_head_state([model])
    assert init_stats, "snapshot must be non-empty for a post-process critic chunk"

    # Unchanged params → False (not moved).
    assert ppo_utils.has_critic_value_head_moved([model], init_stats) is False

    # Perturb weight → True (moved).
    with torch.no_grad():
        model.output_layer.weight.add_(0.1)
    assert ppo_utils.has_critic_value_head_moved([model], init_stats) is True

    # Empty stats (e.g., non-post-process rank) → None so caller can skip.
    assert ppo_utils.has_critic_value_head_moved([model], {}) is None


def test_wrapper_derives_vp_stage_from_parallel_state(monkeypatch):
    module, _ = _load_model_provider(monkeypatch)
    calls = []

    def original_provider(pre_process=True, post_process=True, vp_stage=None):
        calls.append(
            {
                "pre_process": pre_process,
                "post_process": post_process,
                "vp_stage": vp_stage,
            }
        )
        return SimpleNamespace(named_parameters=lambda: [])

    wrapped_provider = module.wrap_model_provider_with_freeze(
        original_provider,
        _bridge_args(only_train_params_name_list=None, freeze_params_name_list=None),
    )
    wrapped_provider(pre_process=True, post_process=False)

    assert calls == [{"pre_process": True, "post_process": False, "vp_stage": 1}]


def test_freeze_wrapper_forwards_post_process_to_classification_head(monkeypatch):
    module, _ = _load_model_provider(monkeypatch)
    post_process_values = []
    monkeypatch.setattr(
        module,
        "ensure_sequence_classification_head_trainable",
        lambda model, args, role, post_process: post_process_values.append(post_process),
    )

    wrapped_provider = module.wrap_model_provider_with_freeze(
        lambda **kwargs: SimpleNamespace(named_parameters=lambda: []),
        _bridge_args(only_train_params_name_list=None, freeze_params_name_list=None),
    )
    wrapped_provider(post_process=False)

    assert post_process_values == [False]


@pytest.mark.parametrize("tie_weights", [False, True])
def test_embedding_provider_keeps_only_used_weights_trainable_after_allowlist(monkeypatch, tie_weights):
    model = torch.nn.Module()
    language_model = torch.nn.Module()
    model.language_model = language_model
    language_model.embedding = torch.nn.Embedding(8, 4)
    language_model.output_layer = torch.nn.Linear(4, 8, bias=False)
    if tie_weights:
        language_model.output_layer.weight = language_model.embedding.weight
    module, _ = _load_model_provider(monkeypatch, _FakeProvider(model))
    args = _bridge_args(
        task_type="embedding", only_train_params_name_list=["language_model"], freeze_params_name_list=None
    )

    build_model = module.wrap_model_provider_with_freeze(module.get_model_provider_func(args), args)
    build_model()

    assert language_model.embedding.weight.requires_grad
    assert language_model.output_layer.weight.requires_grad == tie_weights


def test_wrapper_passes_vp_stage_through_bridge_provider(monkeypatch):
    module, provider = _load_model_provider(monkeypatch)

    bridge_provider = module.get_model_provider_func(_bridge_args(), role="actor")
    wrapped_provider = module.wrap_model_provider_with_freeze(
        bridge_provider,
        _bridge_args(only_train_params_name_list=None, freeze_params_name_list=None),
    )
    wrapped_provider(pre_process=True, post_process=False)

    assert provider.calls == [{"pre_process": True, "post_process": False, "vp_stage": 1}]


@pytest.mark.parametrize("cp_comm_type", ["p2p", "a2a", ["p2p"], ["a2a"], ["p2p", "a2a"] * 30])
def test_bridge_provider_preserves_requested_cp_communication_after_finalize(monkeypatch, cp_comm_type):
    provider = _FakeProvider()
    provider.cp_comm_type = "p2p"
    provider.num_layers = 60
    original_finalize = provider.finalize

    def validate_and_finalize():
        if isinstance(provider.cp_comm_type, list):
            assert len(provider.cp_comm_type) == provider.num_layers
        original_finalize()

    provider.finalize = validate_and_finalize
    module, provider = _load_model_provider(monkeypatch, provider)
    build_model = module.get_model_provider_func(
        _bridge_args(cp_comm_type=cp_comm_type, context_parallel_size=4, num_layers=60), role="actor"
    )
    build_model(pre_process=True, post_process=True)
    assert provider.finalized
    expected = cp_comm_type[0] if isinstance(cp_comm_type, list) and len(cp_comm_type) == 1 else cp_comm_type
    assert provider.cp_comm_type == expected


def test_bridge_provider_keeps_cp_communication_default_when_argument_absent(monkeypatch):
    provider = _FakeProvider()
    provider.cp_comm_type = "p2p"
    module, provider = _load_model_provider(monkeypatch, provider)
    module.get_model_provider_func(_bridge_args(), role="actor")
    assert provider.finalized
    assert provider.cp_comm_type == "p2p"


@pytest.mark.parametrize("wrapper", ["freeze", "lora", "freeze_lora"])
@pytest.mark.parametrize("signature", ["modern", "kwargs", "legacy"])
def test_provider_wrappers_forward_supported_mcore_arguments(monkeypatch, wrapper, signature):
    module, _ = _load_model_provider(monkeypatch)
    model = torch.nn.Linear(2, 2)
    calls = []
    config = object()
    pg_collection = object()

    def modern_provider(pre_process=True, post_process=True, vp_stage=None, config=None, pg_collection=None):
        calls.append((pre_process, post_process, vp_stage, config, pg_collection))
        return model

    def kwargs_provider(pre_process=True, post_process=True, **kwargs):
        calls.append((pre_process, post_process, kwargs["vp_stage"], kwargs["config"], kwargs["pg_collection"]))
        return model

    def legacy_provider(pre_process=True, post_process=True):
        calls.append((pre_process, post_process))
        return model

    monkeypatch.setattr(module, "is_lora_enabled", lambda args: True)
    monkeypatch.setattr(module, "build_lora_peft", lambda args: _FakePEFT())
    args = _bridge_args(only_train_params_name_list=None, freeze_params_name_list=None)
    provider = {"modern": modern_provider, "kwargs": kwargs_provider, "legacy": legacy_provider}[signature]
    if "lora" in wrapper:
        provider = module.wrap_model_provider_with_lora(provider, args)
    if "freeze" in wrapper:
        provider = module.wrap_model_provider_with_freeze(provider, args)

    assert provider(pre_process=False, vp_stage=3, config=config, pg_collection=pg_collection) is model
    expected = (False, True) if signature == "legacy" else (False, True, 3, config, pg_collection)
    assert calls == [expected]


@pytest.mark.parametrize("accepts_mcore_arguments", [True, False])
def test_custom_provider_forwards_supported_mcore_arguments(monkeypatch, accepts_mcore_arguments):
    module, _ = _load_model_provider(monkeypatch)
    model = torch.nn.Module()
    calls = []
    config = object()
    pg_collection = object()

    def modern_provider(pre_process=True, post_process=True, vp_stage=None, config=None, pg_collection=None):
        calls.append((pre_process, post_process, vp_stage, config, pg_collection))
        return model

    def legacy_provider(pre_process=True, post_process=True):
        calls.append((pre_process, post_process))
        return model

    original_provider = modern_provider if accepts_mcore_arguments else legacy_provider
    monkeypatch.setattr(module, "load_function", lambda path: original_provider)
    provider = module.get_model_provider_func(_bridge_args(custom_model_provider_path="custom.provider"))

    assert provider(post_process=False, vp_stage=3, config=config, pg_collection=pg_collection) is model
    expected = (True, False, 3, config, pg_collection) if accepts_mcore_arguments else (True, False)
    assert calls == [expected]


def test_bridge_provider_receives_mcore_process_groups_through_wrappers(monkeypatch):
    module, provider = _load_model_provider(monkeypatch)
    monkeypatch.setattr(module, "is_lora_enabled", lambda args: True)
    monkeypatch.setattr(module, "build_lora_peft", lambda args: _FakePEFT())
    args = _bridge_args(only_train_params_name_list=None, freeze_params_name_list=None)
    wrapped = module.wrap_model_provider_with_freeze(module.get_model_provider_func(args), args)
    config = object()
    pg_collection = object()

    wrapped(post_process=False, config=config, pg_collection=pg_collection)

    assert provider._pg_collection is pg_collection
    assert provider.calls == [{"pre_process": True, "post_process": False, "vp_stage": 1}]


@pytest.mark.parametrize("explicit_config", [True, False])
@pytest.mark.parametrize("staged", [True, False])
def test_raw_provider_uses_supplied_config_and_process_groups(monkeypatch, explicit_config, staged):
    module, _ = _load_model_provider(monkeypatch)
    config = SimpleNamespace(moe_shared_expert_staged_overlap=True) if staged else object()
    pg_collection = object()
    constructed = []
    config_calls = []

    def make_config(args):
        config_calls.append(args)
        return config

    def make_model(**kwargs):
        constructed.append(kwargs)
        return torch.nn.Module()

    monkeypatch.setattr(module, "core_transformer_config_from_args", make_config)
    monkeypatch.setattr(module, "GPTModel", make_model)
    args = _bridge_args(
        megatron_to_hf_mode="raw",
        moe_shared_expert_staged_overlap=staged,
        transformer_impl="transformer_engine",
        spec=None,
        num_experts=None,
        moe_grouped_gemm=False,
        qk_layernorm=False,
        multi_latent_attention=False,
        moe_use_legacy_grouped_gemm=False,
        fp8_param_gather=False,
        padded_vocab_size=128,
        max_position_embeddings=256,
        fp16_lm_cross_entropy=False,
        untie_embeddings_and_output_weights=True,
        position_embedding_type="rope",
        rotary_percent=1.0,
        rotary_base=10000,
        use_rope_scaling=False,
        mtp_num_layers=None,
    )
    provider = module.get_model_provider_func(args)

    provider(vp_stage=2, config=config if explicit_config else None, pg_collection=pg_collection)

    assert config_calls == ([] if explicit_config else [args])
    assert constructed[0]["config"] is config
    assert constructed[0]["pg_collection"] is pg_collection
    assert constructed[0]["vp_stage"] == 2


@pytest.mark.parametrize("explicit_config", [True, False])
@pytest.mark.parametrize("config_fields", [{}, {"moe_shared_expert_staged_overlap": False}])
def test_raw_provider_rejects_unaccepted_staged_overlap(monkeypatch, explicit_config, config_fields):
    module, _ = _load_model_provider(monkeypatch)
    config = SimpleNamespace(**config_fields)
    monkeypatch.setattr(module, "core_transformer_config_from_args", lambda args: config)

    def unexpected_model(**kwargs):
        raise AssertionError("Unsupported staged overlap must fail before model construction")

    monkeypatch.setattr(module, "GPTModel", unexpected_model)
    args = _bridge_args(
        megatron_to_hf_mode="raw",
        transformer_impl="transformer_engine",
        moe_shared_expert_staged_overlap=True,
    )
    provider = module.get_model_provider_func(args)
    with pytest.raises(RuntimeError, match="requires the current Relax Megatron image patch"):
        provider(config=config if explicit_config else None)


@pytest.mark.parametrize(
    "name,value",
    [
        ("moe_hybridep_pad_variable_tokens", True),
        ("moe_megakernel_backend", "mok"),
        ("moe_megakernel_backend_config", {"shared_expert_mode": "native", "fwd_num_comm_sms": 40}),
        ("gdn_pre_gated_delta_rule_fusion", True),
        ("gdn_conv_pad_alignment", 8192),
    ],
)
def test_bridge_forwards_blackwell_runtime_configuration(monkeypatch, name, value):
    provider = _FakeProvider()
    setattr(provider, name, None)
    module, provider = _load_model_provider(monkeypatch, provider)
    module.get_model_provider_func(_bridge_args(**{name: value}))(pre_process=True, post_process=True)
    assert getattr(provider, name) == value


@pytest.mark.parametrize("max_tokens,alignment", [(65536, 8), (4096, 16)])
def test_bridge_provider_receives_packed_sequence_limits(monkeypatch, max_tokens, alignment):
    provider = _FakeProvider()
    provider.max_seqlen_per_dp_cp_rank = 2048
    provider.pad_packed_seq_alignment = 1
    module, provider = _load_model_provider(monkeypatch, provider=provider)
    module.get_model_provider_func(
        _bridge_args(max_seqlen_per_dp_cp_rank=max_tokens, pad_packed_seq_alignment=alignment)
    )
    assert provider.max_seqlen_per_dp_cp_rank == max_tokens
    assert provider.pad_packed_seq_alignment == alignment


@pytest.mark.parametrize("te_config", [None, "per-module.yaml"])
def test_bridge_sets_layerwise_muon_fp8_param_before_construction(monkeypatch, te_config):
    provider = _FakeProvider()
    provider.qsa_indexer_n_heads = 4
    provider.ple_layer_ids = [1]
    provider.fp8_param = False
    module, provider = _load_model_provider(monkeypatch, provider=provider)
    args = _bridge_args(
        moe_megakernel_backend="mok",
        tensor_model_parallel_size=1,
        bf16=True,
        fp8="e4m3",
        fp8_recipe="mxfp8",
        fp8_param_gather=True,
        overlap_param_gather=True,
        optimizer="muon",
        use_distributed_optimizer=False,
        use_layer_wise_distributed_optimizer=True,
        reuse_grad_buf_for_mxfp8_param_ag=True,
        te_precision_config_file=te_config,
    )
    build = module.get_model_provider_func(args)
    assert provider.finalized and provider.fp8_param
    if te_config:
        with pytest.raises(ValueError, match="separate TE precision config"):
            build(pre_process=True, post_process=True)
    else:
        assert build(pre_process=True, post_process=True) is provider.model


def test_bridge_provider_preserves_native_offload_policy(monkeypatch):
    policy = {
        "fine_grained_activation_offloading": True,
        "offload_modules": ["moe_act", "core_attn"],
        "min_offloaded_tensor_size": 4096,
        "activation_offload_fraction": 0.5,
        "delta_offload_bytes_across_pp_ranks": 1024,
        "delay_offload_until_cuda_graph": True,
        "fine_grained_offloading_max_inflight_offloads": 2,
    }
    provider = _FakeProvider()
    for name in policy:
        setattr(provider, name, None)
    module, provider = _load_model_provider(monkeypatch, provider)
    module.get_model_provider_func(_bridge_args(**policy), role="actor")
    assert provider.finalized
    assert {name: getattr(provider, name) for name in policy} == policy


@pytest.mark.parametrize("overlap", [True, False, None])
def test_bridge_provider_preserves_p2p_cli_choice(monkeypatch, overlap):
    provider = _FakeProvider()
    provider.overlap_p2p_comm = False
    provider.batch_p2p_comm = True
    module, provider = _load_model_provider(monkeypatch, provider)
    module.get_model_provider_func(_bridge_args(overlap_p2p_comm=overlap), role="actor")
    assert provider.overlap_p2p_comm is (False if overlap is None else overlap)
    assert provider.batch_p2p_comm is (True if overlap is None else not overlap)
