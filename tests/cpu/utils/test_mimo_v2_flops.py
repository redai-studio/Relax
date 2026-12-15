# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import math
from types import SimpleNamespace

import pytest

from relax.utils.training import train_metric_utils
from relax.utils.training.flops_counter import FlopsCounter


@pytest.fixture
def counter(monkeypatch):
    monkeypatch.setattr("relax.utils.training.flops_counter.get_device_peak_flops", lambda **_: 100.0)
    return FlopsCounter(
        SimpleNamespace(
            model_type="mimo_v2",
            hidden_size=4,
            num_hidden_layers=2,
            num_attention_heads=2,
            head_dim=2,
            v_head_dim=1,
            num_key_value_heads=1,
            swa_num_key_value_heads=2,
            sliding_window_size=1,
            hybrid_layer_pattern=[0, 1],
            intermediate_size=5,
            moe_layer_freq=[0, 1],
            n_routed_experts=3,
            num_experts_per_tok=1,
            moe_intermediate_size=2,
            vocab_size=7,
            vision_config=dict(
                depth=2,
                hidden_size=4,
                intermediate_size=5,
                num_heads=2,
                num_key_value_heads=1,
                qk_channels=3,
                patch_size=2,
                temporal_patch_size=2,
                spatial_merge_size=2,
                out_hidden_size=4,
                fullatt_block_indexes=[0],
                visual_token_window_size=1,
            ),
        )
    )


def test_mimo_v2_counts_causal_windows_per_document_and_only_projected_rows(counter):
    # Q/K/V/O weights: (16+8+4+8) full, (16+16+8+8) sliding.
    # Dense SwiGLU 60, router 12, one routed expert 24, vocabulary head 28.
    # Per-document edges: 3+15 full, 3+9 sliding (current + one previous).
    # The two heads each do a length-2 dot product and a length-1 value mix.
    forward = 2 * (7 * 180 + 7 * 28 + 30 * 6)
    assert counter.estimate([2, 5], 1, forward_only=True)[0] * 1e12 == pytest.approx(forward)
    training = counter.estimate([2, 5], 1, lm_head_tokens=3.0)[0]
    assert training * 1e12 == pytest.approx(3 * (forward - 4 * 28 * 2))


def test_mimo_v2_frozen_vision_in_actor_mfu(counter, monkeypatch):
    # Each frame has 8 patches. Two bidirectional layers have 64 and 22 edges.
    # Patch projection 1536, QKVO + SwiGLU 4224, QK/AV 2064, merger 1024 + 256.
    timer = SimpleNamespace(
        seq_lens=[2, 5],
        image_grid_thw=[(2, 2, 4)],
        images_seqlens=[8, 8],
        has_image_inputs=True,
        log_dict=lambda: {"actor_train": 2.0, "log_probs": 1.0},
        reset=lambda: None,
    )
    metrics = {}
    monkeypatch.setattr(train_metric_utils, "Timer", lambda: timer)
    monkeypatch.setattr(train_metric_utils.tracking_utils, "log", lambda args, data, step_key: metrics.update(data))
    args = SimpleNamespace(
        wandb_always_use_train_step=False,
        freeze_vision_model=True,
        freeze_vision_projection=True,
        freeze_language_model=False,
        lora_rank=0,
        freeze_params_name_list=None,
        only_train_params_name_list=None,
    )
    train_metric_utils.log_perf_data_raw(0, args, True, counter, world_size=4)
    assert metrics["perf/actor_train_tflops"] * 1e12 == pytest.approx((3 * 3272 + 2 * 9104) / 8)
    assert metrics["perf/mfu/actor_train"] * 1e12 == pytest.approx((3 * 3272 + 2 * 9104) / 800)
    assert metrics["perf/log_probs_tflops"] * 1e12 == pytest.approx((3272 + 2 * 9104) / 4)


def test_mimo_v2_trainable_merger_propagates_to_its_input_layernorm(counter):
    image = dict(image_grid_thw=[(1, 2, 4)], freeze_vision_model=True)
    frozen = counter.estimate([7], 1, **image, freeze_vision_projection=True)[0]
    trained = counter.estimate([7], 1, **image, freeze_vision_projection=False)[0]
    # Both linear layers now require dX and dW, even though the encoder is frozen.
    assert (trained - frozen) * 1e12 == pytest.approx(2 * (1024 + 256))


def test_mimo_v2_omits_incomplete_estimates(counter):
    assert math.isnan(counter.estimate([7], 1, has_image_inputs=True)[0])
    assert math.isnan(counter.estimate([7], 1, lora_rank=8)[0])
