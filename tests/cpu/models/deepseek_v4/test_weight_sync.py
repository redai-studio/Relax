# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU regressions for DeepSeek-V4 fusion pairs across DCS bucket
boundaries."""

from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.weight_update.fusion import _fused_pair_key
from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend
from relax.models.deepseek_v4.weight_sync import get_dcs_bucket_splitter, split_fused_weight_pairs


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (".wq_a.", ".wkv."),
        (".q_a_proj.", ".kv_a_proj_with_mqa."),
        (".compressor.wkv.", ".compressor.wgate."),
    ],
)
def test_fused_pairs_keep_weight_and_scale_counterparts_distinct(left, right):
    prefix = "model.layers.41.self_attn"
    weights = [(prefix + left + tail, object()) for tail in ("weight", "weight_scale_inv")]
    ready, pending = split_fused_weight_pairs(weights, _fused_pair_key)
    assert ready == [] and pending == weights
    weights += [(prefix + right + tail, object()) for tail in ("weight", "weight_scale_inv")]
    ready, pending = split_fused_weight_pairs(weights, _fused_pair_key, require_complete=True)
    assert ready == weights and pending == []


def test_compressor_halves_cannot_pair_with_attention_halves():
    weights = [
        ("layers.0.attn.wq_a.weight", object()),
        ("layers.0.attn.compressor.wkv.weight", object()),
    ]
    assert split_fused_weight_pairs(weights, _fused_pair_key) == ([], weights)
    with pytest.raises(ValueError, match="unpaired fused weights"):
        split_fused_weight_pairs(weights, _fused_pair_key, require_complete=True)
    with pytest.raises(ValueError, match="Duplicate fused weight"):
        split_fused_weight_pairs([weights[0], weights[0]], _fused_pair_key)


def _size_only_tensor(size):
    return SimpleNamespace(numel=lambda: size, element_size=lambda: 1)


def _sender_buckets(entries, limit, pairing):
    sent = []
    converted = []
    original = []
    backend = DeviceDirectBackend.__new__(DeviceDirectBackend)
    backend._is_pp_src_rank = True
    backend._rollout_bucket_splitter = (
        get_dcs_bucket_splitter("deepseekv4config", use_bridge=True, has_model=True) if pairing else None
    )
    backend._lora_skip_rollout_base = False
    backend._lora_enabled = False
    backend._lora_merge_mode = False
    backend._use_bridge = True
    backend.args = SimpleNamespace(update_weight_buffer_size=limit)
    backend._megatron = SimpleNamespace(all_gather_param=lambda args, name, param: param)
    entry_map = dict(entries)
    backend._bridge_converter = SimpleNamespace(convert=lambda name, param: entry_map[name][1])
    backend._sync_pp_src_action = lambda fn, **_kw: fn()
    backend._update_bucket_weights_from_distributed = lambda tensors, **kwargs: sent.append(list(tensors))

    buffer_size = 0
    for name, (size, _) in entries:
        buffer_size = backend._update_weight_from_distributed(
            name, _size_only_tensor(size), converted, original, buffer_size, rollout_only=True
        )
    if converted:
        if backend._rollout_bucket_splitter is not None:
            backend._rollout_bucket_splitter(converted, require_complete=True)
        sent.append(list(converted))
    return sent


def _qkv_weights():
    prefix = "model.layers.41.self_attn."
    q = [(prefix + "wq_a.weight", torch.ones(2, 2)), (prefix + "wq_a.weight_scale_inv", torch.ones(2, 1))]
    kv = [(prefix + "wkv.weight", torch.ones(1, 2)), (prefix + "wkv.weight_scale_inv", torch.ones(1, 1))]
    return q, kv


def test_sender_carries_only_unpaired_tensors_across_oversized_and_interleaved_weights():
    q, kv = _qkv_weights()
    huge = _size_only_tensor(2 << 30)
    entries = [
        ("huge_before", (2 << 30, [("before", huge)])),
        ("query", (700 << 20, q)),
        ("huge_between", (2 << 30, [("between", huge)])),
        ("key_value", (700 << 20, kv)),
        ("last", (700 << 20, [("last", _size_only_tensor(700 << 20))])),
    ]
    buckets = _sender_buckets(entries, 1 << 30, pairing=True)
    names = [[name for name, _ in bucket] for bucket in buckets]
    assert names == [["before"], ["between"], [name for name, _ in q + kv], ["last"]]
    # Unrelated multi-GB tensors remain separate; no whole-layer buffering.
    assert len(buckets[0]) == len(buckets[1]) == 1


def test_other_models_keep_existing_bucket_order_and_limit():
    entries = [
        (name, (size, [(name, _size_only_tensor(size))])) for name, size in [("a", 4), ("b", 4), ("c", 16), ("d", 2)]
    ]
    buckets = _sender_buckets(entries, 8, pairing=False)
    assert [[name for name, _ in bucket] for bucket in buckets] == [
        ["a", "b"],
        ["c"],
        ["d"],
    ]


@pytest.mark.parametrize(
    ("name", "enabled"),
    [("deepseekv4config", True), ("deepseek_v4", True), ("DeepSeek-V4-Flash", True), ("qwen3config", False)],
)
def test_pairing_gate_covers_config_class_and_explicit_model_names(name, enabled):
    assert (get_dcs_bucket_splitter(name, use_bridge=True, has_model=True) is not None) is enabled
    assert get_dcs_bucket_splitter(name, use_bridge=False, has_model=True) is None


@pytest.mark.parametrize(
    ("has_model", "model_name", "expected"),
    [(False, None, False), (False, "deepseekv4config", False), (True, "deepseekv4config", True), (True, None, False)],
)
def test_pairing_factory_requires_a_model_and_name(has_model, model_name, expected):
    splitter = get_dcs_bucket_splitter(model_name, use_bridge=True, has_model=has_model)
    assert (splitter is not None) is expected
