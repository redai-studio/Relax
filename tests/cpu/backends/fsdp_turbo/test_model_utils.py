# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import torch

from relax.backends.fsdp_turbo.model_utils import (
    _apply_param_freeze,
    _resolved_mtp_estimation_state,
    _resolved_ple_freeze_state,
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
