# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import torch

from relax.utils import utils
from relax.utils.multimodal.stats import get_multimodal_token_counts, get_sample_multimodal_stats
from relax.utils.training.train_dump_utils import _sample_to_summary_record
from relax.utils.types import Sample


def test_multimodal_stats_counts_images_and_tokens():
    sample = Sample(
        tokens=list(range(100)),
        response_length=20,
        multimodal_inputs={"images": ["a.png", "b.png"]},
        multimodal_train_inputs={
            "image_grid_thw": torch.tensor([[1, 14, 14], [2, 10, 10]]),
            "video_grid_thw": torch.tensor([[3, 8, 8]]),
        },
        metadata={"rollout_turns": 3},
    )

    token_counts = get_multimodal_token_counts(sample.multimodal_train_inputs)
    assert token_counts == {
        "image": 99,
        "video": 48,
        "audio": 0,
        "total": 147,
    }
    assert get_sample_multimodal_stats(sample) == {
        "image_count": 2,
        "image_token_count": 99,
        "video_token_count": 48,
        "audio_token_count": 0,
        "multimodal_token_count": 147,
    }


def test_rollout_summary_record_includes_token_and_agent_stats():
    sample = Sample(
        prompt="hello",
        response="world",
        tokens=list(range(12)),
        response_length=5,
        reward=1.0,
        multimodal_inputs={"images": ["image.png"]},
        multimodal_train_inputs={"image_grid_thw": [[1, 8, 8]]},
        metadata={"rollout_turns": 2},
    )

    record = _sample_to_summary_record(sample, rollout_id=7, idx=0)

    assert record["prompt_token_count"] == 7
    assert record["response_token_count"] == 5
    assert record["total_token_count"] == 12
    assert record["prompt_length"] == 7
    assert record["image_count"] == 1
    assert record["image_token_count"] == 16
    assert record["multimodal_token_count"] == 16
    assert record["agent_turns"] == 2


def test_train_perf_metadata_combines_image_and_text_shards(monkeypatch):
    # Capture the image rank's payload, then replay it when the text rank enters the collective.
    peer = []
    group = object()
    timer = SimpleNamespace()

    def all_gather_object(out, local, *, group):
        if not peer:
            peer.append(local)
        out[:] = [peer[0], local]

    monkeypatch.setattr(utils, "Timer", lambda: timer)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    utils.record_batch_perf_metadata(
        {
            "total_lengths": [25, 8],
            "learn_lengths": [2, 1],
            "multimodal_train_inputs": [
                {"image_grid_hws": torch.tensor([[5, 4], [2, 3]])},
                {"feature_attention_mask": [[1, 1, 0]]},
            ],
        },
        group,
        include_response_lens=True,
    )
    utils.record_batch_perf_metadata(
        {"total_lengths": [12], "loss_masks": [[0, 1, 1, 1]]}, group, include_response_lens=True
    )

    assert timer.seq_lens == [25, 8, 12]
    assert timer.response_lens == [2, 1, 3]
    assert timer.has_image_inputs
    assert timer.image_grid_thw == [(1, 5, 4), (1, 2, 3)]
    assert timer.images_seqlens == [20, 6]
    assert timer.audio_seqlens == [2]
