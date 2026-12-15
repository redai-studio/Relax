# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Protect response coordinates and sparse KV routes under packed zigzag CP."""

from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.loss import get_responses
from relax.models.qwen3_8.ops.qsa_mixed_ops.routes import token_routes
from relax.models.qwen4.policy_scores import response_layout


@pytest.mark.parametrize(
    ("rank", "expected_spans", "expected_targets"),
    [
        (0, ((5, 7),), ([14, 15], [])),
        (1, ((9, 11), (11, 14)), ([], [105, 106, 107, 108, 109])),
    ],
)
def test_response_layout_and_native_compact_scorer(rank, expected_spans, expected_targets):
    # Physical docs have lengths16/12; the latter contains10 real tokens.
    # Rank0 owns quarters0,3; rank1 owns quarters1,2 in each document.
    spans, rows, _ = response_layout([16, 10], [2, 5], [16, 12], 2, rank)
    assert spans == expected_spans
    assert rows == 14
    count = sum(len(x) for x in expected_targets)
    logits = torch.arange(count * 3, dtype=torch.float32).reshape(1, count, 3)
    args = SimpleNamespace(
        qkv_format="thd",
        advantage_estimator="grpo",
        _qwen4_shared_policy_scores=True,
        allgather_cp=False,
        rollout_temperature=1.0,
    )
    chunks = list(
        get_responses(
            logits,
            args=args,
            unconcat_tokens=[torch.arange(16), torch.arange(10) + 100],
            total_lengths=[16, 10],
            response_lengths=[2, 5],
            padded_total_lengths=[16, 12],
            dynamic_cp_size=2,
            dynamic_cp_rank=rank,
            response_only_logits=True,
            cp_output_is_zigzag=True,
        )
    )
    assert [targets.tolist() for _, targets in chunks] == list(expected_targets)
    torch.testing.assert_close(torch.cat([scores for scores, _ in chunks]), logits[0], rtol=0, atol=0)


def test_response_layout_all_targets_can_belong_to_one_rank():
    spans0, rows0, ranges0 = response_layout([16], [2], [16], 2, 0)
    spans1, rows1, ranges1 = response_layout([16], [2], [16], 2, 1)
    assert spans0 == ((5, 7),) and spans1 == ()
    assert rows0 == rows1 == 8
    assert ranges0 == (((0, 0), (14, 16)),)
    assert ranges1 == (((0, 0), (0, 0)),)


def test_cp1_compact_scores_accept_noop_allgather():
    args = SimpleNamespace(
        qkv_format="thd",
        advantage_estimator="grpo",
        _qwen4_shared_policy_scores=True,
        allgather_cp=True,
        rollout_temperature=1.0,
    )
    logits = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    chunks = list(
        get_responses(
            logits,
            args=args,
            unconcat_tokens=[torch.arange(16)],
            total_lengths=[16],
            response_lengths=[2],
            padded_total_lengths=[16],
            dynamic_cp_size=1,
            dynamic_cp_rank=0,
            response_only_logits=True,
            cp_output_is_zigzag=False,
        )
    )
    assert chunks[0][1].tolist() == [14, 15]
    torch.testing.assert_close(chunks[0][0], logits[0], rtol=0, atol=0)


def test_local_qsa_routes_keep_global_document_offsets():
    positions = torch.cat((torch.arange(16), torch.arange(12))).to(torch.int32)[None]
    ids = torch.where(positions.flatten()[:, None] >= 3, 0, -1).to(torch.int32)
    selection = SimpleNamespace(selected_ids=ids, positions=positions, compress_ratio=4)
    queries = torch.tensor([2, 14, 16, 25])
    routes = token_routes(selection, 1, 28, query_ids=queries)[0]
    assert routes.tolist() == [
        [-1, -1, -1, -1, 0, 1, 2],
        [0, 1, 2, 3, 12, 13, 14],
        [-1, -1, -1, -1, 16, -1, -1],
        [16, 17, 18, 19, 24, 25, -1],
    ]
