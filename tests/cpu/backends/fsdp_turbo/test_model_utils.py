# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import torch

from relax.backends.fsdp_turbo.model_utils import (
    _apply_param_freeze,
    _resolved_mtp_estimation_state,
    _resolved_ple_freeze_state,
    _resolved_vision_freeze_state,
    training_options,
    uses_native_cp,
)


class _Ple(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ple_embedding = torch.nn.Module()
        self.ple_embedding.ngram_embedding = torch.nn.Module()
        self.ple_embedding.ngram_embedding.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.key_proj = torch.nn.Module()
        self.key_proj.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.value_proj = torch.nn.Module()
        self.value_proj.weight = torch.nn.Parameter(torch.zeros(2, 2))


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ple = _Ple()


class _Model(torch.nn.Module):
    def __init__(self, num_layers=2):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList([_Layer() for _ in range(num_layers)])


def _freeze_args(*patterns):
    return Namespace(only_train_params_name_list=None, freeze_params_name_list=list(patterns))


def _force_freeze_lookups(model):
    # The non-VP build calls materialize_ngram_embedding_on_cpu(freeze=True),
    # which force-freezes the table weights regardless of the regexes.
    for name, param in model.named_parameters():
        if name.endswith("ple_embedding.ngram_embedding.weight"):
            param.requires_grad_(False)


def test_resolved_ple_freeze_state_reports_fully_trainable():
    model = _Model()
    assert _resolved_ple_freeze_state(model) == (False, False)


def test_resolved_ple_freeze_state_reports_lookup_only_freeze():
    model = _Model()
    _force_freeze_lookups(model)
    assert _resolved_ple_freeze_state(model) == (True, False)


def test_resolved_ple_freeze_state_reports_fully_frozen():
    model = _Model()
    _apply_param_freeze(model, _freeze_args(r"\.ple\."))
    assert _resolved_ple_freeze_state(model) == (True, True)


def test_resolved_ple_freeze_state_preserves_partial_projection_freeze():
    # The non-VP build freezes the lookup, and a regex freezing only key_proj
    # leaves the projections bucket mixed: collapsing that mix to the
    # trainable side would let the estimator over-count the frozen key
    # weights' backward work, so the state must stay partial (None).
    model = _Model()
    _force_freeze_lookups(model)
    _apply_param_freeze(model, _freeze_args(r"\.ple\.key_proj\.weight$"))
    assert _resolved_ple_freeze_state(model) == (True, None)


def test_resolved_ple_freeze_state_preserves_partial_lookup_freeze():
    # Per-layer mixes must not collapse either: one frozen lookup and one
    # trainable lookup price differently in every layer's forward.
    model = _Model(num_layers=2)
    lookup = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight
    lookup.requires_grad_(False)
    assert _resolved_ple_freeze_state(model) == (None, False)


def test_resolved_ple_freeze_state_returns_none_without_ple():
    assert _resolved_ple_freeze_state(torch.nn.Module()) is None


class _MtpModel(torch.nn.Module):
    def __init__(self, text_cfg):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(**text_cfg))


def test_resolved_mtp_estimation_state_reads_built_detach_config():
    # fsdp_turbo forwards turbo_config.model.mtp_detach_* onto the built text
    # config; the estimator recipe must report the detach the model applies.
    model = _MtpModel({"mtp_num_layers": 1, "mtp_detach_embedding": True, "mtp_detach_lm_head": True})
    assert _resolved_mtp_estimation_state(model, sft_mode=True, mtp_loss_scaling=0.2) == {
        "enable_mtp_training": True,
        "mtp_num_layers": 1,
        "mtp_detach_paths": ("embedding", "lm-head"),
    }


def test_resolved_mtp_estimation_state_defaults_without_detach_flags():
    model = _MtpModel({"mtp_num_layers": 1})
    assert _resolved_mtp_estimation_state(model, sft_mode=True, mtp_loss_scaling=0.2) == {
        "enable_mtp_training": True,
        "mtp_num_layers": 1,
        "mtp_detach_paths": (),
    }


def test_resolved_mtp_estimation_state_skips_mtp_without_sft_labels():
    # RL forwards never pass MTP labels, so the MTP head does not run at all;
    # an RL actor reusing an MTP-enabled YAML must not count the MTP layer.
    model = _MtpModel({"mtp_num_layers": 1, "mtp_detach_lm_head": True})
    assert _resolved_mtp_estimation_state(model, sft_mode=False, mtp_loss_scaling=0.2) == {
        "enable_mtp_training": False,
        "mtp_num_layers": 0,
        "mtp_detach_paths": ("lm-head",),
    }


class _VisualTree(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = torch.nn.Module()
        self.patch_embed.proj = torch.nn.Module()
        self.patch_embed.proj.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.pos_embed = torch.nn.Module()
        self.pos_embed.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.blocks = torch.nn.ModuleList()
        for _ in range(2):
            block = torch.nn.Module()
            block.attn = torch.nn.Module()
            block.attn.qkv = torch.nn.Module()
            block.attn.qkv.weight = torch.nn.Parameter(torch.zeros(2, 2))
            self.blocks.append(block)
        self.merger = torch.nn.Module()
        self.merger.linear_fc1 = torch.nn.Module()
        self.merger.linear_fc1.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.deepstack_merger_list = torch.nn.ModuleList()
        deepstack = torch.nn.Module()
        deepstack.linear_fc1 = torch.nn.Module()
        deepstack.linear_fc1.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.deepstack_merger_list.append(deepstack)


class _VisionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.visual = _VisualTree()


def test_resolved_vision_freeze_state_blocks_only_freeze_is_partial_tower():
    # Freezing only the blocks leaves the upstream patch/position embeddings
    # trainable: backward must still flow through the frozen blocks, so the
    # tower scope is partial and the estimator must refuse rather than score
    # the whole tower as forward-only.
    model = _VisionModel()
    _apply_param_freeze(model, _freeze_args(r"^model\.visual\.blocks\."))
    assert _resolved_vision_freeze_state(model) == (None, False)


def test_resolved_vision_freeze_state_whole_tower_frozen_merger_trainable():
    # Freezing the tower while keeping the merger (and its deepstack copies)
    # trainable resolves to the whole-scope pair #1059's independent
    # accounting scores.
    model = _VisionModel()
    _apply_param_freeze(model, _freeze_args(r"^model\.visual\.(?!(?:merger|deepstack_merger_list)\.)"))
    assert _resolved_vision_freeze_state(model) == (True, False)


def test_resolved_vision_freeze_state_merger_only_freeze():
    # Freezing the merger (and its deepstack copies) while training the tower
    # resolves to the opposite whole-scope pair.
    model = _VisionModel()
    _apply_param_freeze(model, _freeze_args(r"^model\.visual\.(?:merger|deepstack_merger_list)\."))
    assert _resolved_vision_freeze_state(model) == (False, True)


def test_model_training_options() -> None:
    assert uses_native_cp(SimpleNamespace(model_type="kimi_k31_pro"))
    assert uses_native_cp(SimpleNamespace(text_config=SimpleNamespace(model_type="qwen4_exp")))
    assert not uses_native_cp(SimpleNamespace(model_type="deepseek_v4"))
    turbo = torch.nn.Module()
    turbo.model = torch.nn.Module()
    turbo.model.visual = torch.nn.Linear(2, 2)
    assert training_options(turbo).requires_visual_alignment
    turbo.model.visual.requires_grad_(False)
    legacy = training_options(turbo)
    assert not legacy.requires_visual_alignment and legacy.post_process and legacy.hf_checkpointing
    turbo.model._relax_kimi_sft = True
    turbo.config = SimpleNamespace(optimizer=SimpleNamespace(optimizer_type="AdamW"))
    kimi = training_options(turbo)
    assert kimi.requires_visual_alignment and not kimi.post_process and not kimi.hf_checkpointing
    assert not kimi.configured_swap
