# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Numeric Qwen3.8 performance oracles retained from the baseline branch."""

from argparse import Namespace
from types import SimpleNamespace

import pytest

from relax.utils.training.flops_counter import FlopsCounter
from relax.utils.training.qwen38_flops import _qwen38_indexer_pairs, _qwen38_selected_pairs


class Config:
    def __init__(self, config_dict):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                value = Config(value)
            setattr(self, key, value)


@pytest.fixture
def qwen38_config():
    # Published 48-layer text dimensions; vision uses the existing Qwen3.5 fixture.
    return Config(
        {
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text",
                "hidden_size": 2560,
                "vocab_size": 248320,
                "num_hidden_layers": 48,
                "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 12,
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640,
                "linear_num_key_heads": 16,
                "linear_key_head_dim": 128,
                "linear_num_value_heads": 48,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "hc_count": 4,
                "hc_lowrank": 320,
                "ple_layer_ids": [2],
                "ple_embed_dim": 2560,
                "ple_conv_kernel_size": 4,
                "mtp": {"layer_types": ["full_attention"]},
            },
            "vision_config": {
                **{
                    "num_heads": 16,
                    "depth": 27,
                    "hidden_size": 1152,
                    "intermediate_size": 4304,
                    "out_hidden_size": 4096,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "in_channels": 3,
                    "patch_size": 16,
                },
                "out_hidden_size": 2560,
            },
        }
    )


_QWEN38_POLICY = {
    "train_backend": "megatron",
    "freeze_params_name_list": [r"(^|\.)per_layer_embedding\.|self_attention\.indexer\."],
    "freeze_vision_model": True,
    "freeze_vision_projection": True,
}
_QWEN38_MTP = {"enable_mtp_training": True, "mtp_num_layers": 1, "mtp_detach_paths": ()}


@pytest.mark.parametrize("budget,ratio", [(4, 1), (4, 2), (8, 4)])
def test_qwen38_flops_sparse_pairs_match_causal_block_enumeration(budget, ratio):
    for length in range(4 * budget + 1):
        selected = indexer = 0
        for position in range(1, length + 1):
            full_blocks, tail = divmod(position, ratio)
            selected += min(full_blocks, budget // ratio) * ratio + tail
            if full_blocks > budget // ratio:
                indexer += full_blocks
        assert _qwen38_selected_pairs(length, budget, ratio) == selected
        assert _qwen38_indexer_pairs(length, budget, ratio) == indexer


@pytest.mark.parametrize("mtp_on,expected", [(False, 233.897266774016), (True, 261.24036079616)])
@pytest.mark.parametrize(
    "text_only,sparse_label",
    [
        (False, "full_attention"),
        (True, "qwen_sparse_attention"),
        (False, "indexed_attention"),
        (True, "indexed_attention"),
    ],
)
def test_flops_counter_qwen38_reference_and_mtp_golden(qwen38_config, mtp_on, expected, text_only, sparse_label):
    text = qwen38_config.text_config
    text.layer_types = [sparse_label if t == "full_attention" else t for t in text.layer_types]
    if sparse_label == "indexed_attention":
        qwen38_config.model_type = "qwen4_moe"
        text.model_type = "qwen4_moe_text"
        text.mtp_layer_types = [sparse_label]
        del text.mtp
    elif sparse_label == "qwen_sparse_attention":
        text.mtp = {"layer_types": [sparse_label]}
    counter = FlopsCounter(text if text_only else qwen38_config)
    # Baseline from a15d94a3; independently audited MTP1 adds 27.343094022144 TFLOPs:
    # one QSA/MoE block, three HC mixers, two HC injections, e/h projections,
    # and a full-token LM head. No vocabulary-sized embedding lookup GEMM.
    policy = {**_QWEN38_POLICY, **(_QWEN38_MTP if mtp_on else {})}
    result, _ = counter.estimate([512, 1024, 4096], delta_time=2.0, **policy)
    assert result == pytest.approx(expected / 2)
    doubled, _ = counter.estimate([512, 1024, 4096] * 2, delta_time=2.0, **policy)
    assert doubled == pytest.approx(2 * result)  # No attention across packed document boundaries.


@pytest.mark.parametrize(
    "freeze_vision,freeze_merger,patch_passes,block_passes,merger_passes",
    [
        (True, True, 1, 1, 1),  # Forward only.
        (True, False, 1, 1, 3),  # Both merger FCs backpropagate to the trainable input norm.
        (False, True, 2, 3, 2),  # The frozen merger still propagates gradients to the ViT.
        (False, False, 2, 3, 3),  # Only the pixel input needs no gradient.
    ],
)
def test_flops_counter_qwen38_vision_cost(
    qwen38_config: Config,
    freeze_vision: bool,
    freeze_merger: bool,
    patch_passes: int,
    block_passes: int,
    merger_passes: int,
) -> None:
    counter = FlopsCounter(qwen38_config)
    policy = {**_QWEN38_POLICY, "freeze_vision_model": freeze_vision, "freeze_vision_projection": freeze_merger}
    baseline, _ = counter.estimate([1024], 1.0, **policy)
    with_image, _ = counter.estimate([1024], 1.0, images_seqlens=[256], **policy)
    # One forward pass over 256 patches, 27 full-attention blocks and 64 merged tokens.
    patch = 2 * 256 * 1152 * 3 * 2 * 16**2
    blocks = 27 * (2 * 256 * (4 * 1152**2 + 2 * 1152 * 4304) + 4 * 256**2 * 1152)
    merger = 2 * 64 * ((4 * 1152) ** 2 + 4 * 1152 * 2560)
    expected = (patch_passes * patch + block_passes * blocks + merger_passes * merger) / 1e12
    assert with_image - baseline == pytest.approx(expected)


@pytest.mark.parametrize("text_only", [False, True])
def test_flops_counter_native_qwen4_uses_sparse_hybrid_formula(qwen38_config, text_only):
    qwen38_config.model_type = "qwen4_moe"
    qwen38_config.text_config.model_type = "qwen4_moe_text"
    config = qwen38_config.text_config if text_only else qwen38_config
    result, _ = FlopsCounter(config).estimate([512, 1024, 4096], 2.0, **_QWEN38_POLICY)
    # Same audited dimensions as the existing oracle; only the published model
    # names differ. A dense fallback drops the GDN/QSA/PLE/HC accounting.
    assert result == pytest.approx(233.897266774016 / 2)


@pytest.mark.parametrize("indexer_loss", [0.0, 0.1])
def test_qwen4_mtp_mfu_without_indexer_freeze(qwen38_config, monkeypatch, indexer_loss):
    from relax.utils.training import train_metric_utils

    qwen38_config.model_type = "qwen4_moe"
    text = qwen38_config.text_config
    text.mtp_layer_types = ["indexed_attention"]
    args = Namespace(
        **_QWEN38_MTP,
        train_backend="megatron",
        freeze_params_name_list=[r"per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$"],
        freeze_language_model=False,
        freeze_vision_model=False,
        freeze_vision_projection=False,
        lora_rank=0,
        only_train_params_name_list=None,
        qsa_indexer_loss_coeff=indexer_loss,
        wandb_always_use_train_step=False,
    )
    timer = SimpleNamespace(seq_lens=[512, 1024, 4096], log_dict=lambda: {"actor_train": 2.0}, reset=lambda: None)
    metrics = {}
    monkeypatch.setattr(train_metric_utils, "Timer", lambda: timer)
    monkeypatch.setattr(train_metric_utils.tracking_utils, "log", lambda _, values, **kw: metrics.update(values))
    monkeypatch.setattr("relax.utils.training.flops_counter.get_device_peak_flops", lambda unit: 148.0)
    train_metric_utils.log_perf_data_raw(0, args, True, FlopsCounter(qwen38_config), world_size=32)

    assert metrics["perf/actor_train_tokens"] == 5632
    if indexer_loss == 0:
        # MTP golden above plus the two PLE projections' and convolution's weight gradients.
        ple_backward = 2 * (2560 * 2560 * 5 + 4 * 2560 * 4) * 5632 / 1e12
        per_gpu = (261.24036079616 + ple_backward) / 2 / 32
        assert metrics["perf/actor_train_tflops"] == pytest.approx(per_gpu)
        assert metrics["perf/mfu/actor_train"] == pytest.approx(per_gpu / 148)
    else:
        assert "perf/actor_train_tflops" not in metrics
        assert "perf/mfu/actor_train" not in metrics


@pytest.mark.parametrize("policy", [{"lora_rank": 8}, {"only_train_params_name_list": ["output_layer"]}])
def test_qwen38_flops_rejects_unvalidated_trainable_subset(qwen38_config, policy):
    result, _ = FlopsCounter(qwen38_config).estimate([1024], 1.0, **{**_QWEN38_POLICY, **policy})
    assert result == 0.0


def test_qwen38_selective_heads_change_only_projection_flops(qwen38_config):
    counter = FlopsCounter(qwen38_config)
    policy = {**_QWEN38_POLICY, **_QWEN38_MTP}
    full, _ = counter.estimate([512, 1024], delta_time=1.0, **policy)
    selected, _ = counter.estimate([512, 1024], delta_time=1.0, lm_head_tokens=500, mtp_head_tokens=400, **policy)
    # Three GEMMs (forward, input gradient, weight gradient), two FLOPs per MAC.
    expected_saved = 6 * 2560 * 248320 * ((1536 - 500) + (1536 - 400)) / 1e12
    assert full - selected == pytest.approx(expected_saved)
    zero, _ = counter.estimate([512, 1024], delta_time=1.0, lm_head_tokens=0, mtp_head_tokens=0, **policy)
    assert full - zero == pytest.approx(6 * 2560 * 248320 * 1536 * 2 / 1e12)


_HF_QWEN38_POLICY = {
    "train_backend": "fsdp_turbo",
    "freeze_params_name_list": [r"model\.language_model\.layers\.\d+\.ple\."],
    "freeze_vision_model": True,
    "freeze_vision_projection": True,
}


@pytest.mark.parametrize("mtp_on,expected", [(False, 233.897266774016), (True, 261.24036079616)])
def test_qwen38_flops_hf_turbo_freeze_spellings_match_megatron_golden(qwen38_config, mtp_on, expected):
    # fsdp_turbo freezes PLE by HF names (model.language_model.layers.*.ple.*);
    # both spellings must certify the same audited policy.
    policy = {**_HF_QWEN38_POLICY, **(_QWEN38_MTP if mtp_on else {})}
    result, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    assert result == pytest.approx(expected / 2)


def test_qwen38_flops_hf_visual_tree_pattern_freezes_vision(qwen38_config):
    # HF/turbo freezes ``visual.*`` as one subtree; the actor resolves that
    # whole-tree state from the actual parameters, and the estimator
    # certifies from it instead of reconstructing the regex semantics.
    tree_policy = {
        "train_backend": "fsdp_turbo",
        "freeze_params_name_list": [
            *_HF_QWEN38_POLICY["freeze_params_name_list"],
            r"^model\.visual\.",
        ],
        "resolved_vision_freeze": (True, True),
    }
    with_image, _ = FlopsCounter(qwen38_config).estimate([1024], 1.0, images_seqlens=[256], **tree_policy)
    with_flags, _ = FlopsCounter(qwen38_config).estimate([1024], 1.0, images_seqlens=[256], **_HF_QWEN38_POLICY)
    assert with_image == pytest.approx(with_flags)


def test_qwen38_flops_mtp_full_attention_fallback_without_nested_config(qwen38_config):
    # fsdp_turbo builds its single MTP depth as full attention even when the HF
    # config omits the nested mtp dict; the estimator scores that recipe.
    policy = {**_HF_QWEN38_POLICY, **_QWEN38_MTP}
    baseline, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    del qwen38_config.text_config.mtp
    fallback, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    assert fallback == pytest.approx(baseline)


def test_qwen38_flops_mtp_fallback_refuses_without_fsdp_turbo_backend(qwen38_config):
    # The full-attention fallback only describes fsdp_turbo's
    # modeling_qwen4_exp build; Megatron derives the MTP layer type from its
    # own config, so missing layer_types must refuse instead of silently
    # pricing the wrong MTP block.
    del qwen38_config.text_config.mtp
    policy = {**_QWEN38_POLICY, **_QWEN38_MTP}
    result, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    assert result == 0.0


def test_qwen38_flops_missing_backend_refuses_regex_freeze_audit(qwen38_config):
    # Without the backend's parameter spellings the regex audit matches
    # nothing and would silently score frozen weights as trainable,
    # inflating MFU; the estimate must refuse instead.
    policy = {key: value for key, value in _QWEN38_POLICY.items() if key != "train_backend"}
    result, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    assert result == 0.0


def test_qwen38_flops_missing_backend_scores_the_all_trainable_run(qwen38_config):
    # With nothing frozen the backend spellings do not matter: the estimate
    # runs and matches the backend-tagged all-trainable policy.
    policy = {
        key: value for key, value in _QWEN38_POLICY.items() if key not in ("train_backend", "freeze_params_name_list")
    }
    no_backend, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    megatron, _ = FlopsCounter(qwen38_config).estimate(
        [512, 1024, 4096], delta_time=2.0, train_backend="megatron", **policy
    )
    assert no_backend == pytest.approx(megatron)


def test_qwen38_flops_missing_backend_runs_with_resolved_freeze_states(qwen38_config):
    # Resolved freeze states certify their scopes directly; the regex-audit
    # guard must not refuse when both scopes are certified without a backend.
    policy = {
        "freeze_params_name_list": _HF_QWEN38_POLICY["freeze_params_name_list"],
        "resolved_ple_freeze": (True, False),
        "resolved_vision_freeze": (True, True),
    }
    no_backend, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    turbo, _ = FlopsCounter(qwen38_config).estimate(
        [512, 1024, 4096], delta_time=2.0, train_backend="fsdp_turbo", **policy
    )
    assert no_backend == pytest.approx(turbo)


def test_qwen38_flops_hf_ple_regex_does_not_freeze_ple_under_megatron(qwen38_config):
    # Megatron applies freeze regexes to its own parameter names; an HF-side
    # regex matches nothing there, so PLE must stay trainable in the estimate
    # instead of being certified frozen by the foreign spelling.
    policy = {
        "train_backend": "megatron",
        "freeze_params_name_list": _HF_QWEN38_POLICY["freeze_params_name_list"],
        "freeze_vision_model": True,
        "freeze_vision_projection": True,
    }
    result, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    trainable, _ = FlopsCounter(qwen38_config).estimate(
        [512, 1024, 4096], delta_time=2.0, freeze_vision_model=True, freeze_vision_projection=True
    )
    assert result == pytest.approx(trainable)


def test_qwen38_flops_frozen_tower_trainable_merger_scores_merger_only(qwen38_config):
    # Freezing the whole tower while keeping the merger trainable (#1059's
    # independent accounting): the frozen tower keeps its forward-only
    # factors while the trainable merger pays both gradients — priced
    # exactly the merger dInput+dWeight rows above the fully frozen
    # estimate. With the merger-boundary scope split this policy resolves
    # to (True, False) instead of being refused as a partial scope.
    base = {
        "train_backend": "fsdp_turbo",
        "freeze_params_name_list": [r"^model\.visual\.(?!(?:merger|deepstack_merger_list)\.)"],
    }
    mixed, _ = FlopsCounter(qwen38_config).estimate(
        [1024], 1.0, images_seqlens=[256], resolved_vision_freeze=(True, False), **base
    )
    frozen, _ = FlopsCounter(qwen38_config).estimate(
        [1024], 1.0, images_seqlens=[256], resolved_vision_freeze=(True, True), **base
    )
    trainable, _ = FlopsCounter(qwen38_config).estimate(
        [1024], 1.0, images_seqlens=[256], resolved_vision_freeze=(False, False), **base
    )
    vision = qwen38_config.vision_config
    merge_sq = vision.spatial_merge_size**2
    merge_width = merge_sq * vision.hidden_size
    merger_base = merge_width**2 + merge_width * vision.out_hidden_size
    # Frozen merger: forward only (2). Trainable merger input norm forces
    # dInput while the trainable weights add dWeight: 2*(1+1+1) = 6.
    expected_delta = 4 * merger_base * sum([256]) / merge_sq / 1e12
    assert frozen < mixed < trainable
    assert mixed - frozen == pytest.approx(expected_delta)


def test_qwen38_flops_layer_partial_vision_freeze_refuses_estimate(qwen38_config):
    # Every block keeps a trainable dense weight (fc2) under a lookahead
    # exclusion; the tower scope is partially frozen (None) and the estimator
    # refuses instead of scoring it as a whole trainable scope and missing
    # that backward work.
    policy = {
        "train_backend": "fsdp_turbo",
        "freeze_params_name_list": [r"^model\.visual\.(?!blocks\.\d+\.mlp\.linear_fc2\.)"],
        "resolved_vision_freeze": (None, True),
    }
    result, _ = FlopsCounter(qwen38_config).estimate([1024], 1.0, images_seqlens=[256], **policy)
    assert result == 0.0


def test_qwen38_flops_partially_frozen_tower_scope_skips_estimate(qwen38_config):
    # A single frozen block already splits the tower scope into frozen and
    # trainable weights; whole-scope scoring cannot price that mix, so the
    # estimator refuses instead of over- or under-counting either side.
    policy = {
        "train_backend": "fsdp_turbo",
        "freeze_params_name_list": [r"^model\.visual\.blocks\.0\."],
        "resolved_vision_freeze": (None, False),
    }
    result, _ = FlopsCounter(qwen38_config).estimate([1024], 1.0, images_seqlens=[256], **policy)
    assert result == 0.0


def test_qwen38_flops_resolved_ple_freeze_state_prices_force_frozen_lookup(qwen38_config):
    # Without VP the Turbo build force-freezes the n-gram lookup table even
    # when the freeze regexes leave the whole PLE branch trainable; the
    # resolved state must price that actual policy identically to the
    # equivalent lookup-only regex instead of counting the frozen table's
    # input gradient.
    base = {
        "train_backend": "fsdp_turbo",
        "freeze_vision_model": True,
        "freeze_vision_projection": True,
    }
    resolved, _ = FlopsCounter(qwen38_config).estimate(
        [512, 1024, 4096], delta_time=2.0, resolved_ple_freeze=(True, False), **base
    )
    via_regex, _ = FlopsCounter(qwen38_config).estimate(
        [512, 1024, 4096],
        delta_time=2.0,
        freeze_params_name_list=[r"ple_embedding\.ngram_embedding\.weight$"],
        **base,
    )
    trainable, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **base)
    assert resolved == pytest.approx(via_regex)
    assert resolved < trainable


def test_qwen38_flops_partially_frozen_ple_bucket_refuses_estimate(qwen38_config):
    # The force-frozen lookup plus a regex that freezes only key_proj leaves
    # the projections bucket partially frozen; the resolved state must refuse
    # the estimate instead of collapsing the bucket to the trainable side and
    # over-counting the frozen key weights' backward work.
    policy = {
        "train_backend": "fsdp_turbo",
        "freeze_params_name_list": [r"\.ple\.key_proj\.weight$"],
        "resolved_ple_freeze": (True, None),
    }
    result, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    assert result == 0.0


def test_qwen38_flops_detached_mtp_head_counts_input_gradient_only(qwen38_config):
    # A detached output head still needs its input gradient but no weight
    # gradient: exactly the dWeight GEMM of the MTP head rows is saved
    # relative to joint training.
    base = {**_HF_QWEN38_POLICY, **_QWEN38_MTP}
    joint, _ = FlopsCounter(qwen38_config).estimate([512, 1024], delta_time=1.0, **base)
    detached, _ = FlopsCounter(qwen38_config).estimate(
        [512, 1024], delta_time=1.0, **{**base, "mtp_detach_paths": ("lm-head",)}
    )
    expected_saved = 2 * 2560 * 248320 * (512 + 1024) / 1e12
    assert joint - detached == pytest.approx(expected_saved)


def test_qwen38_flops_disabled_mtp_recipe_scores_no_mtp_layers(qwen38_config):
    # RL actors reuse MTP-enabled YAMLs without passing MTP labels, so the
    # MTP head never runs; the disabled recipe must score identically to a
    # no-MTP baseline instead of charging the MTP layer's forward and
    # backward work.
    policy = {**_HF_QWEN38_POLICY, "enable_mtp_training": False, "mtp_num_layers": 1, "mtp_detach_paths": ()}
    disabled, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    baseline, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **_HF_QWEN38_POLICY)
    assert disabled == pytest.approx(baseline)


def test_qwen38_flops_uncertified_vision_regex_skips_estimate(qwen38_config):
    # Without the resolved post-freeze state, a regex that touches the
    # vision tree cannot be certified as a whole-scope freeze; the estimator
    # skips the estimate instead of guessing which parts stay trainable.
    policy = {
        "train_backend": "fsdp_turbo",
        "freeze_params_name_list": [r"^model\.visual\.blocks\.0\.attn\.qkv\.weight$"],
    }
    result, _ = FlopsCounter(qwen38_config).estimate([1024], 1.0, images_seqlens=[256], **policy)
    assert result == 0.0


def test_qwen38_flops_block_excluding_vision_freeze_refuses_estimate(qwen38_config):
    # A regex that keeps one block trainable while freezing every other
    # visual parameter cannot be certified without the resolved state; the
    # estimator skips instead of missing that block's backward work.
    policy = {
        "train_backend": "fsdp_turbo",
        "freeze_params_name_list": [r"^model\.visual\.(?!blocks\.1\.)"],
    }
    result, _ = FlopsCounter(qwen38_config).estimate([1024], 1.0, images_seqlens=[256], **policy)
    assert result == 0.0


def test_qwen38_flops_hf_visual_regex_does_not_freeze_vision_under_megatron(qwen38_config):
    # Megatron applies freeze regexes to its own vision_model.* names; an
    # HF-side visual pattern matches nothing there, so the vision branch
    # keeps its backward accounting instead of being certified frozen.
    policy = {
        "train_backend": "megatron",
        "freeze_params_name_list": [r"^model\.visual\."],
    }
    with_pattern, _ = FlopsCounter(qwen38_config).estimate([1024], 1.0, images_seqlens=[256], **policy)
    trainable, _ = FlopsCounter(qwen38_config).estimate([1024], 1.0, images_seqlens=[256])
    assert with_pattern == pytest.approx(trainable)


@pytest.mark.parametrize("text_only", [False, True])
def test_qwen38_flops_mindspeed_bridge_freeze_patterns(qwen38_config, monkeypatch, text_only):
    monkeypatch.setattr("relax.utils.device.is_npu_available", True)
    counter = FlopsCounter(qwen38_config.text_config if text_only else qwen38_config)
    batch = dict(images_seqlens=None if text_only else [256], **_QWEN38_MTP)
    actual, _ = counter.estimate(
        [1024],
        1.0,
        train_backend="megatron",
        megatron_to_hf_mode="bridge",
        freeze_params_name_list=["visual", "vision_model", "indexer", r"ple[.]ple_embedding[.]weight$"],
        **batch,
    )
    # These selectors freeze the tower and merger, but only the lookup table within PLE.
    expected, _ = counter.estimate(
        [1024], 1.0, resolved_vision_freeze=(True, True), resolved_ple_freeze=(True, False), **batch
    )
    assert expected > 0
    assert actual == pytest.approx(expected)


def test_qwen38_flops_megatron_visual_regex_skips_without_resolved_state(qwen38_config):
    # Megatron matches freeze regexes against its own vision_model.* names,
    # but a whole-scope freeze still cannot be certified from the regex
    # alone: without the resolved post-freeze state the estimator skips the
    # batch, and only the split freeze flags certify a frozen scope.
    policy = {
        "train_backend": "megatron",
        "freeze_params_name_list": [r"^vision_model\."],
    }
    result, _ = FlopsCounter(qwen38_config).estimate([1024], 1.0, images_seqlens=[256], **policy)
    assert result == 0.0
    with_flags, _ = FlopsCounter(qwen38_config).estimate(
        [1024], 1.0, images_seqlens=[256], freeze_vision_model=True, freeze_vision_projection=True
    )
    assert with_flags > 0.0


def test_qwen38_forward_only_skips_mtp(qwen38_config):
    # The log-prob recompute runs packed_response_log_probs with with_mtp=False,
    # so a forward-only estimate must not bill the MTP block, its
    # hyper-connections or its observed head rows even with MTP training on.
    policy = {**_QWEN38_POLICY, **_QWEN38_MTP}
    forward, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, forward_only=True, **policy)
    forward_no_mtp, _ = FlopsCounter(qwen38_config).estimate(
        [512, 1024, 4096], delta_time=2.0, forward_only=True, **_QWEN38_POLICY
    )
    training, _ = FlopsCounter(qwen38_config).estimate([512, 1024, 4096], delta_time=2.0, **policy)
    assert forward == pytest.approx(forward_no_mtp)
    # Dropping MTP's forward and every gradient pass must land below the
    # naive train/3 fallback: the single-forward indexer constants only
    # offset part of the skipped MTP forward, and the recurrence's 7-FLOP
    # forward share under-bills train/3's 22/3 approximation.
    assert forward < training / 3


def test_qwen38_forward_only_differential_pins_indexer_and_gdn_billing(qwen38_config):
    # All-trainable text-only run with PLE disabled: every matmul and head row
    # bills 6 in training and 2 forward-only, so they cancel out of the
    # 3*forward - training differential. What remains are the QSA indexer
    # single-forward constants, billed identically in both modes and
    # contributing +2 of themselves, and the GDN recurrence, whose
    # forward-only 7 FLOPs per state element contribute (3*7 - 22) = -1
    # against training's conventional 22. The differential must match exactly.
    text = qwen38_config.text_config
    qsa_layers = sum(
        layer in {"full_attention", "qwen_sparse_attention", "indexed_attention"} for layer in text.layer_types
    )
    linear_layers = text.layer_types.count("linear_attention")
    indexer_proj = (
        2 * qsa_layers * text.hidden_size * (text.indexer_n_heads + text.indexer_kv_heads) * text.indexer_head_dim
    )
    recurrence_elements = (
        linear_layers * text.linear_num_value_heads * text.linear_key_head_dim * text.linear_value_head_dim
    )
    seqlens = [512, 1024, 4096]
    indexer_pairs = (
        2
        * qsa_layers
        * text.indexer_n_heads
        * text.indexer_head_dim
        * sum(_qwen38_indexer_pairs(length, text.indexer_budget, text.indexer_compress_ratio) for length in seqlens)
    )
    differential = 2 * (indexer_proj * sum(seqlens) + indexer_pairs) - recurrence_elements * sum(seqlens)
    policy = {"train_backend": "megatron", "disable_qwen_ple": True}
    training, _ = FlopsCounter(qwen38_config.text_config).estimate(seqlens, delta_time=1.0, **policy)
    forward, _ = FlopsCounter(qwen38_config.text_config).estimate(seqlens, delta_time=1.0, forward_only=True, **policy)
    assert 3 * forward - training == pytest.approx(differential / 1e12)


@pytest.mark.parametrize("freeze_vision,freeze_merger", [(True, True), (True, False), (False, True), (False, False)])
def test_qwen38_forward_only_prices_vision_as_one_pass(qwen38_config, freeze_vision, freeze_merger):
    # Forward-only collapses every vision scope, frozen or trainable, to its
    # single forward, independent of the training freeze policy.
    policy = {**_QWEN38_POLICY, "freeze_vision_model": freeze_vision, "freeze_vision_projection": freeze_merger}
    counter = FlopsCounter(qwen38_config)
    baseline, _ = counter.estimate([1024], 1.0, forward_only=True, **policy)
    with_image, _ = counter.estimate([1024], 1.0, forward_only=True, images_seqlens=[256], **policy)
    patch = 2 * 256 * 1152 * 3 * 2 * 16**2
    blocks = 27 * (2 * 256 * (4 * 1152**2 + 2 * 1152 * 4304) + 4 * 256**2 * 1152)
    merger = 2 * 64 * ((4 * 1152) ** 2 + 4 * 1152 * 2560)
    assert with_image - baseline == pytest.approx((patch + blocks + merger) / 1e12)


def test_qwen38_log_probs_tflops_price_forward_only_recompute(qwen38_config, monkeypatch):
    # The log_probs timer activates the perf logger's infer branch: the
    # reported tflops must come from a true forward-only estimate (no MTP,
    # one pass per matmul) instead of the training estimate divided by three,
    # while the training-side metrics keep the full fwd+bwd+MTP estimate.
    from relax.utils.training import train_metric_utils

    args = Namespace(
        **_QWEN38_MTP,
        train_backend="megatron",
        freeze_params_name_list=_QWEN38_POLICY["freeze_params_name_list"],
        freeze_language_model=False,
        freeze_vision_model=True,
        freeze_vision_projection=True,
        lora_rank=0,
        only_train_params_name_list=None,
        qsa_indexer_loss_coeff=0.0,
        wandb_always_use_train_step=False,
    )
    timer = SimpleNamespace(
        seq_lens=[512, 1024, 4096],
        log_dict=lambda: {"actor_train": 2.0, "log_probs": 2.0},
        reset=lambda: None,
    )
    metrics = {}
    monkeypatch.setattr(train_metric_utils, "Timer", lambda: timer)
    monkeypatch.setattr(train_metric_utils.tracking_utils, "log", lambda _, values, **kw: metrics.update(values))
    monkeypatch.setattr("relax.utils.training.flops_counter.get_device_peak_flops", lambda unit: 148.0)
    counter = FlopsCounter(qwen38_config)
    train_metric_utils.log_perf_data_raw(0, args, True, counter, world_size=32)

    estimate_kwargs = dict(
        train_backend="megatron",
        freeze_params_name_list=_QWEN38_POLICY["freeze_params_name_list"],
        freeze_language_model=False,
        freeze_vision_model=True,
        freeze_vision_projection=True,
        lora_rank=0,
        only_train_params_name_list=None,
        qsa_indexer_loss_coeff=0.0,
        **_QWEN38_MTP,
    )
    training, _ = counter.estimate([512, 1024, 4096], 1.0, **estimate_kwargs)
    forward, _ = counter.estimate([512, 1024, 4096], 1.0, forward_only=True, **estimate_kwargs)
    assert metrics["perf/log_probs_tflops"] == pytest.approx(forward / 32 / 2.0)
    assert metrics["perf/mfu/actor_infer"] == pytest.approx(forward / 32 / 2.0 / 148)
    assert metrics["perf/log_probs_tflops"] != pytest.approx(training / 3 / 32 / 2.0)
    assert metrics["perf/actor_train_tflops"] == pytest.approx(training / 32 / 2.0)


def test_qwen38_forward_only_skips_training_state_audits(qwen38_config):
    # A forward-only recompute charges every weight the same single forward,
    # so the training-state audits must not refuse the estimate: the indexer
    # auxiliary-loss coefficient, a selective trainable-parameter list (only
    # flips requires_grad; the perf logger passes it into the infer branch,
    # where a refusal would pin perf/log_probs_tflops at zero), freeze regexes
    # without the backend spellings, and partially frozen PLE/vision scopes
    # only change training-pass billing (their training-side refusals are
    # pinned by the dedicated cases above). Any of those refusals leaking
    # into the forward-only branch (0.0 or nan instead of the number) fails
    # here.
    training_state = {
        "qsa_indexer_loss_coeff": 0.1,
        "only_train_params_name_list": ["experts"],
        "train_backend": None,
        "freeze_params_name_list": [r"ple\."],
        "resolved_ple_freeze": (False, None),
        "resolved_vision_freeze": (None, None),
    }
    counter = FlopsCounter(qwen38_config)
    audited, _ = counter.estimate([512], 1.0, forward_only=True, images_seqlens=[256], **training_state)
    clean, _ = counter.estimate([512], 1.0, forward_only=True, images_seqlens=[256])
    assert audited == pytest.approx(clean)
    assert audited > 0.0


def test_qwen38_forward_only_still_refuses_lora(qwen38_config):
    # LoRA adapters add matmuls to the forward itself, so the refusal holds
    # in every mode; only the requires_grad-only policies are training-pass
    # billing concerns. Gating the LoRA refusal on forward_only (the
    # over-broad reading of the fix) fails here.
    result, _ = FlopsCounter(qwen38_config).estimate([512], 1.0, forward_only=True, lora_rank=8)
    assert result == 0.0


def test_qwen38_forward_only_reads_every_head_row(qwen38_config):
    # The recompute reads logits at every position, so an explicit
    # lm_head_tokens must not shrink the forward-only head bill (the
    # train_metric_utils caller strips the key, but a direct
    # FlopsCounter.estimate call must not smuggle it back in), while the
    # training estimate keeps selecting the loss head rows.
    counter = FlopsCounter(qwen38_config)
    full, _ = counter.estimate([512, 512], 1.0, forward_only=True)
    selected, _ = counter.estimate([512, 512], 1.0, forward_only=True, lm_head_tokens=500)
    assert selected == pytest.approx(full)
    training_full, _ = counter.estimate([512, 512], 1.0)
    training_selected, _ = counter.estimate([512, 512], 1.0, lm_head_tokens=500)
    assert training_full - training_selected > 0.0
