# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Small, independently counted V4.1 GEMM/causal-pair regressions; no GPU."""

import argparse
import json
import math
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from relax.utils.training.flops_counter import FlopsCounter


@pytest.fixture(autouse=True)
def cpu_peak(monkeypatch):
    monkeypatch.setattr("relax.utils.training.flops_counter.get_device_peak_flops", lambda **_: 989.0)


def config():
    # Deliberately lacks intermediate_size: V4.1 has MoE layers throughout.
    return SimpleNamespace(
        model_type="deepseek_v41",
        hidden_size=4,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        q_lora_rank=2,
        o_lora_rank=2,
        o_groups=1,
        moe_intermediate_size=3,
        n_routed_experts=3,
        num_experts_per_tok=1,
        n_shared_experts=1,
        vocab_size=7,
        sliding_window=2,
        compress_ratios=[0],
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        index_n_heads=2,
        index_head_dim=2,
        index_topk=2,
        hc_mult=2,
        engram_layer_ids=[],
        candidate_source_layer_id=-1,
    )


def flops(cfg, lengths=(3, 5), **kwargs):
    return FlopsCounter(cfg).estimate(list(lengths), 1.0, **kwargs)[0] * 1e12


@pytest.mark.parametrize("forward_only, expected, frozen", [(True, 5216, 5216), (False, 15648, 15456)])
def test_v41_counts_concrete_gemm_shapes_and_router_gradients(forward_only, expected, frozen):
    # Eight tokens: attention/expert/HC/head weights = 40+72+128+28=268.
    # SWA has 5+9=14 valid pairs -> 224 FLOPs; HC mixing -> 512 FLOPs.
    # Router [8, 4] @ [4, 3] adds 192 FLOPs each for forward, dX and (unless frozen) dW.
    cfg = config()
    assert flops(cfg, forward_only=forward_only) == pytest.approx(expected)
    assert flops(cfg, forward_only=forward_only, freeze_params_name_list=[r"\.mlp\.router\.weight$"]) == pytest.approx(
        frozen
    )


def test_v41_turbo_recipe_counts_router_input_gradient(tmp_path):
    from relax.backends.fsdp_turbo.model_utils import resolve_flops_config

    # Exercise the recipe's real masks against the independent eight-token GEMM counts above.
    script = (
        Path(__file__).resolve().parents[3] / "scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh"
    )
    command = subprocess.check_output(
        ["bash", script],
        env={"PATH": os.environ["PATH"], "DRY_RUN": "1", "MODEL_DIR": str(tmp_path), "DATA_DIR": str(tmp_path)},
        text=True,
        timeout=15,
    )
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--train-backend")
    parser.add_argument("--freeze-params-name-list", nargs="+")
    args, _ = parser.parse_known_args(json.loads(command)["argv"])
    # The first layer uses sliding attention only. The second layer's compressed KV
    # and index projections must disappear when the native model stops at layer 1.
    text = config()
    text.num_hidden_layers = 2
    text.compress_ratios = [0, 2]
    text.kv_source_layer_ids = [1]
    text.index_source_layer_ids = [1]
    checkpoint = SimpleNamespace(model_type="deepseek_v41", text_config=text)
    active = SimpleNamespace(
        n_layers=1,
        compress_ratios=(0,),
        kv_source_layers=(),
        index_source_layers=(),
        candidate_source_layer=-1,
        engram_layer_ids=(),
    )
    effective = resolve_flops_config(SimpleNamespace(model_args=active), checkpoint)
    assert flops(effective, **vars(args)) == pytest.approx(15_456)
    assert flops(checkpoint, **vars(args)) > 15_456
    assert flops(config(), **vars(args)) == pytest.approx(15_456)
    assert math.isnan(flops(config(), freeze_params_name_list=args.freeze_params_name_list, train_backend="megatron"))
    args.freeze_params_name_list.append(r"\.layers\.0\.attn\.wq_a\.weight$")
    assert math.isnan(flops(config(), **vars(args)))


def test_v41_does_not_estimate_partial_router_freeze():
    assert math.isnan(flops(config(), freeze_params_name_list=[r"\.layers\.0\.mlp\.router\.weight$"]))


def test_v41_selective_logits_only_discount_head_gemms():
    cfg = config()
    # Of eight backbone tokens only three run [4, 7] forward, dX and dW GEMMs.
    assert flops(cfg, lm_head_tokens=3.0) == pytest.approx(15648 - 5 * 6 * 4 * 7)


@pytest.mark.parametrize("forward_only, expected_extra", [(True, 1748), (False, 3348)])
def test_v41_reuses_compression_and_indexing_across_layers(forward_only, expected_extra):
    baseline = config()
    baseline.num_hidden_layers = 3
    baseline.compress_ratios = [0, 0, 0]
    compressed = deepcopy(baseline)
    compressed.compress_ratios = [2, 2, 1]
    compressed.kv_source_layer_ids = [0, 2]
    compressed.index_source_layer_ids = [0, 2]
    # Lengths 3/5: ratio2 has 8 pairs, ratio1 has 21 (14 after topk2).
    # Three attention layers add 480 FLOPs. The two compressors add 320,
    # including discarding each odd tail. Two no_grad indexers add 948.
    # The middle layer reuses KV and indices; it only adds attention work.
    assert flops(compressed, forward_only=forward_only) - flops(baseline, forward_only=forward_only) == pytest.approx(
        expected_extra
    )


@pytest.fixture
def vision_config():
    vision = dict(
        hidden_size=8,
        num_attention_heads=1,
        intermediate_size=12,
        num_hidden_layers=2,
        patch_size=2,
        downsample_ratio=3,
    )
    return SimpleNamespace(model_type="deepseek_v41", text_config=config(), vision_config=vision)


@pytest.mark.parametrize("freeze_router", [False, True])
def test_v41_image_batch_logs_frozen_vision_flops_and_mfu(monkeypatch, vision_config, freeze_router):
    from relax.utils import utils
    from relax.utils.training import train_metric_utils

    timer = SimpleNamespace(
        log_dict=lambda: {"actor_train": 2.0, "log_probs": 1.0, "ref_log_probs": 4.0},
        reset=lambda: None,
    )
    # Feed the collector one image shard and one text shard, as in a mixed DP batch.
    image_shard = []

    def all_gather_object(out, local, *, group):
        if not image_shard:
            image_shard.append(local)
        out[:] = [image_shard[0], local]

    monkeypatch.setattr(utils, "Timer", lambda: timer)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    group = object()
    utils.record_batch_perf_metadata(
        {"total_lengths": [11], "multimodal_train_inputs": [{"image_grid_hws": torch.tensor([[4, 5], [2, 5]])}]},
        group,
        include_response_lens=False,
    )
    utils.record_batch_perf_metadata({"total_lengths": [9]}, group, include_response_lens=False)
    assert timer.seq_lens == [11, 9]
    logs = {}
    monkeypatch.setattr(train_metric_utils, "Timer", lambda: timer)
    monkeypatch.setattr(train_metric_utils.tracking_utils, "log", lambda _, metrics, **kw: logs.update(metrics))
    train_metric_utils.log_perf_data_raw(
        0,
        SimpleNamespace(
            wandb_always_use_train_step=False,
            freeze_language_model=False,
            freeze_vision_model=False,
            freeze_vision_projection=False,
            lora_rank=0,
            freeze_params_name_list=[r"\.mlp\.router\.weight$"] if freeze_router else None,
            only_train_params_name_list=None,
        ),
        True,
        FlopsCounter(vision_config),
        world_size=2,
    )

    # Separate VisionInput forwards use 20² and 10² attention pairs. Padding the
    # aligner to 3x3 blocks gives 4 and 2 rows respectively, excluding delimiters.
    vision_forward = 75_392 + 31_296
    # Lengths 11 and 9 give 20 tokens and 21 + 17 sliding-window attention pairs.
    text_trainable = 20 * (2 * 268 + 64) + 38 * 16  # projections, mHC mixing, attention
    text_router = 20 * 2 * 4 * 3
    train = 3 * text_trainable + (2 if freeze_router else 3) * text_router + vision_forward
    forward = text_trainable + text_router + vision_forward
    for rate_key, mfu_key, expected in (
        ("actor_train_tflops", "actor_train", train / 2 / 2),
        ("log_probs_tflops", "actor_infer", forward / 2),
        ("ref_log_probs_tflops", "ref_infer", forward / 2 / 4),
    ):
        assert logs[f"perf/{rate_key}"] * 1e12 == pytest.approx(expected)
        assert logs[f"perf/mfu/{mfu_key}"] * 989 * 1e12 == pytest.approx(expected)


def test_v41_patch_count_without_grid_cannot_determine_aligner_flops(vision_config):
    # A 1x12 grid produces four projector rows, while a 3x4 grid produces two.
    assert math.isnan(flops(vision_config, has_image_inputs=True, images_seqlens=[12]))
