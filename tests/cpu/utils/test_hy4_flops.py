# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import math
from types import SimpleNamespace

import pytest

from relax.utils.training import flops_counter, train_metric_utils
from relax.utils.utils import _extract_image_grids


@pytest.fixture
def counter(monkeypatch):
    monkeypatch.setattr(flops_counter, "get_device_peak_flops", lambda unit: 100.0)
    text = SimpleNamespace(
        hidden_size=4,
        vocab_size=7,
        hc_mult=2,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "indexed_attention"],
        mlp_layer_types=["dense", "sparse"],
        q_lora_rank=2,
        kv_lora_rank=2,
        num_attention_heads=1,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=2,
        swa_num_attention_heads=2,
        swa_qk_nope_head_dim=2,
        swa_qk_rope_head_dim=2,
        swa_v_head_dim=2,
        sliding_window=2,
        compressed_indexer_compress_ratio=2,
        compressed_indexer_group_topk=2,
        index_n_heads=1,
        index_head_dim=2,
        engram_layer_ids=[2],
        engram_max_ngram_size=2,
        engram_n_embed_per_ngram=2,
        intermediate_size=3,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        routed_expert_hidden_size=2,
        moe_intermediate_size=2,
    )
    vision = SimpleNamespace(
        hidden_size=2, num_hidden_layers=1, intermediate_size=4, patch_size=2, spatial_merge_size=2, out_hidden_size=4
    )
    return flops_counter.FlopsCounter(
        SimpleNamespace(model_type="hy_v4_flash", text_config=text, vision_config=vision)
    )


@pytest.mark.parametrize("kind", ["deepseek_sparse_attention", "indexed_attention"])
def test_hy4_document_boundaries_and_frozen_indexer(counter, kind):
    counter.config.text_config.layer_types[1] = kind
    # HC 144, Engram 24, dense 36, MoE 16 router + 16 latent + 24 shared + 24 active,
    # MLA 88 sliding + 56 indexed. Five projected rows in a seven-word vocabulary.
    # Sliding causal widths [1,2] and [1,2,2,2,2,2,2]. Indexed widths [1,2] and [1,2,3,4,3,4,3].
    trained = 9 * 428 + 5 * 28 + 16 * 12 + 23 * 6
    # Only the long document uses indexer projections. Rows 4, 5, 6 score 2, 2, 3 groups.
    frozen = 6 * 16 + 7 * 8 + (2 + 2 + 3) * 3
    for forward, factor in [(False, 6), (True, 2)]:
        got, _ = counter.estimate([2, 7], 2, lm_head_tokens=5, forward_only=forward)
        assert got * 2e12 == pytest.approx(factor * trained + 2 * frozen)


def test_hy4_frozen_vision_in_step_mfu(counter, monkeypatch):
    grids = _extract_image_grids([{"image_grid_hws": [[2, 2]], "image_spans": [[0, 2]]}])
    timer = SimpleNamespace(
        seq_lens=[2],
        image_grid_thw=grids,
        images_seqlens=[4],
        has_image_inputs=True,
        log_dict=lambda: {"actor_train": 2.0, "train": 2.0, "train_wait": 1.0},
        reset=lambda: None,
    )
    assert grids == [(1, 2, 2)]
    metrics = {}
    monkeypatch.setattr(train_metric_utils, "Timer", lambda: timer)
    monkeypatch.setattr(train_metric_utils.tracking_utils, "log", lambda args, data, step_key: metrics.update(data))
    args = SimpleNamespace(
        wandb_always_use_train_step=False,
        freeze_vision_model=False,
        freeze_vision_projection=False,
        freeze_language_model=False,
        lora_rank=0,
        freeze_params_name_list=None,
        only_train_params_name_list=None,
    )
    train_metric_utils.log_perf_data_raw(0, args, True, counter, world_size=4)
    # 4 patches. Conv 96, projections 128, bidirectional attention 64, merger 96.
    work = 6 * (2 * 428 + 2 * 28 + 3 * 18) + 2 * (96 + 128 + 64 + 96)
    assert metrics["perf/mfu/actor_train"] * 1e12 == pytest.approx(work / (4 * 2 * 100))
    assert metrics["perf/mfu/step"] * 1e12 == pytest.approx(work / (4 * 3 * 100))


def test_hy4_omits_unverifiable_work(counter):
    assert math.isnan(counter.estimate([7], 1, has_image_inputs=True)[0])
    assert math.isnan(counter.estimate([7], 1, image_grid_thw=[(2, 2, 4)])[0])
    assert math.isnan(counter.estimate([7], 1, lora_rank=8)[0])
    assert math.isnan(counter.estimate([7], 1, freeze_params_name_list=["mlp"])[0])
