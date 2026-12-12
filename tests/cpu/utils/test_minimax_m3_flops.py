# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from math import isnan
from types import SimpleNamespace

import pytest

from relax.utils.training import train_metric_utils
from relax.utils.training.flops_counter import FlopsCounter
from relax.utils.utils import _extract_image_grids


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        model_type="minimax_m3_vl",
        text_config=SimpleNamespace(
            hidden_size=8,
            vocab_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=6,
            moe_layer_freq=[0, 1],
            intermediate_size=4,
            dense_intermediate_size=12,
            shared_intermediate_size=3,
            n_shared_experts=1,
            num_experts_per_tok=2,
            num_local_experts=5,
            sparse_attention_config={
                "sparse_attention_freq": [1, 1],
                "sparse_block_size": 4,
                "sparse_topk_blocks": 2,
                "sparse_num_index_heads": 1,
                "sparse_index_dim": 2,
            },
        ),
        vision_config=SimpleNamespace(
            hidden_size=4,
            intermediate_size=6,
            num_hidden_layers=1,
            num_channels=3,
            patch_size=2,
        ),
        img_token_compression_config={"spatial_merge_size": 2, "temporal_patch_size": 2},
        projector_hidden_size=6,
    )


def test_minimax_m3_flops_counts_sparse_text_and_a_frozen_indexer():
    counter = FlopsCounter(_config())
    # Sequence 9 keeps the full first 8-token triangle (36 pairs), then a
    # 4-token old block and itself (5 pairs). Sequence 2 adds 3 pairs.
    # Active linear weights: 128 head + 576 QKVO + 288 dense FFN + 304 MoE.
    # For 11 tokens: 28,512 linear + 4,224 attention + 1,792 frozen indexer FLOPs.
    forward, _ = counter.estimate([9, 2], delta_time=1, forward_only=True)
    train, _ = counter.estimate([9, 2], delta_time=1)
    lora, _ = counter.estimate([9, 2], delta_time=1, lora_rank=4, lora_scope="language")
    assert forward * 1e12 == pytest.approx(34_528)
    assert train * 1e12 == pytest.approx(100_000)
    assert lora * 1e12 == pytest.approx(71_488)


def test_minimax_m3_flops_reports_frozen_vision_in_training_and_reference_mfu(monkeypatch):
    grids = _extract_image_grids(
        [
            {"image_grid_thw": [(1, 2, 2), (1, 2, 2)]},
            {"image_grid_thw": [(1, 2, 2)]},
        ]
    )
    timer = train_metric_utils.Timer()
    monkeypatch.setattr(timer, "timers", {"actor_train": 2.0, "ref_log_probs": 1.0})
    monkeypatch.setattr(timer, "seq_lens", [9, 2], raising=False)
    monkeypatch.setattr(timer, "image_grid_thw", grids, raising=False)
    monkeypatch.setattr(timer, "head_projection_tokens", {"lm_head_tokens": 5}, raising=False)
    monkeypatch.setattr("relax.utils.training.flops_counter.get_device_peak_flops", lambda **_: 100.0)
    logged = {}
    monkeypatch.setattr(
        train_metric_utils.tracking_utils, "log", lambda _args, metrics, step_key: logged.update(metrics)
    )

    train_metric_utils.log_perf_data_raw(
        rollout_id=0,
        args=Namespace(
            wandb_always_use_train_step=False,
            freeze_vision_model=True,
            freeze_vision_projection=True,
            freeze_language_model=False,
            lora_rank=0,
            freeze_params_name_list=None,
            only_train_params_name_list=None,
        ),
        is_primary_rank=True,
        flops_counter=FlopsCounter(_config()),
        world_size=2,
    )

    # Frozen vision adds 2,304 patch + 2,688 encoder linear + 768 attention
    # (3 × 4² pairs) + 3,168 projector FLOPs to both passes.
    # Training omits six LM-head rows (6 × 8 × 16 × 6 FLOPs). Reference uses all rows.
    assert logged["perf/actor_train_tflops"] * 1e12 == pytest.approx(104_320 / 4)
    assert logged["perf/mfu/actor_train"] * 1e14 == pytest.approx(104_320 / 4)
    assert logged["perf/ref_log_probs_tflops"] * 1e12 == pytest.approx(43_456 / 2)


def test_minimax_lora_counts_only_vision_forward_for_language_targets():
    counter = FlopsCounter(_config())
    options = dict(lora_rank=8, lora_scope="all", image_grid_thw=[(1, 2, 2)])
    train, _ = counter.estimate([9, 2], 1, **options, lora_target_modules=["linear_qkv", "linear_proj"])
    # One image adds 768 patch + 896 linear + 256 attention + 1056 projector, forward only.
    assert train * 1e12 == pytest.approx(71_488 + 2_976)
    frozen_base, _ = counter.estimate(
        [9, 2], 1, **options, lora_target_modules=["linear_qkv", "linear_proj"], freeze_language_model=True
    )
    assert frozen_base == train
    unknown, _ = counter.estimate([9, 2], 1, **options, lora_target_modules=["q_proj"])
    assert isnan(unknown)
