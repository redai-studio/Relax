# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Non-strict agentic full-delivery replay survives capture mismatches."""

from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest

from relax.agentic.session.service import (
    _accept_inline_routed_experts,
    _decode_routed_experts,
    _NonFinalizableExportError,
    _validate_inline_r3_export_shape,
)
from relax.agentic.session.state import ReplaySkip, SessionForest, merge_routed_experts


def _args(*, allow: bool) -> Namespace:
    return Namespace(
        num_layers=1,
        moe_router_topk=2,
        train_backend="fsdp_turbo",
        routing_replay_allow_mismatch=allow,
    )


def _payload(values) -> dict:
    import base64

    return {"routed_experts": base64.b64encode(np.asarray(values, dtype=np.int32).tobytes()).decode()}


def _ir(*, history, pending) -> SimpleNamespace:
    return SimpleNamespace(
        history_train_token_prefix=list(history),
        pending_token_delta=list(pending),
        pending_logprob_delta=[0.0] * len(pending),
        pending_topk_token_ids_delta=[],
        pending_topk_logprob_delta=[],
        pending_topk_support_complete_delta=[],
        pending_generation_elapsed_s=0.0,
        latest_backend_meta={},
        pending_weight_version_delta=[],
        pending_spec_delta={
            "spec_accept_token_num": 0,
            "spec_draft_token_num": 0,
            "spec_verify_ct": 0,
            "completion_token_num": 0,
        },
        pending_prefix_cache_delta={"cached_tokens": 0, "total_prompt_tokens": 0},
        pending_routed_experts=None,
    )


def _result(tokens, routes) -> SimpleNamespace:
    return SimpleNamespace(
        new_tokens=list(tokens),
        new_log_probs=[0.0] * len(tokens),
        new_topk_token_ids=None,
        elapsed=0.0,
        meta_info=_payload(routes),
    )


def test_decode_mismatched_capture_marks_skip_in_non_strict_mode():
    decoded = _decode_routed_experts(args=_args(allow=True), meta_info=_payload([2, 3]), token_count=4)

    assert isinstance(decoded, ReplaySkip)
    assert decoded.shape == (0, 1, 2)


def test_decode_mismatched_capture_still_raises_in_strict_mode():
    with pytest.raises(ValueError, match="Routed-expert alignment mismatch"):
        _decode_routed_experts(args=_args(allow=False), meta_info=_payload([2, 3]), token_count=4)


def test_apply_generate_result_accepts_single_row_capture_in_non_strict_mode():
    args = _args(allow=True)
    args.use_rollout_routing_replay = True
    ir = _ir(history=[10, 11, 12], pending=[13])

    _accept_inline_routed_experts(args, ir, _result([13], [2, 3]))

    # 3 prompt + 1 generated token expect 3 rows; the one-row capture becomes
    # the sticky skip marker instead of failing inside the decoder.
    assert isinstance(ir.pending_routed_experts, ReplaySkip)
    assert ir.pending_routed_experts.shape == (0, 1, 2)
    merged = merge_routed_experts(ir.pending_routed_experts, None, expected_rows=3)
    assert isinstance(merged, ReplaySkip)


def test_legitimate_empty_capture_can_be_extended_by_a_full_retry():
    args = _args(allow=True)
    args.use_rollout_routing_replay = True
    ir = _ir(history=[10], pending=[])

    _accept_inline_routed_experts(args, ir, _result([], []))

    # One-history-token request with no generated token is a legal zero-row
    # capture, not a skip marker.
    assert isinstance(ir.pending_routed_experts, np.ndarray)
    assert ir.pending_routed_experts.shape == (0, 1, 2)

    ir.pending_token_delta = [11]
    ir.pending_logprob_delta = [0.0]
    _accept_inline_routed_experts(args, ir, _result([11], [[[2, 3]]]))

    assert ir.pending_routed_experts.shape == (1, 1, 2)
    np.testing.assert_array_equal(ir.pending_routed_experts.reshape(-1), [2, 3])


def test_merge_propagates_skip_and_keeps_strict_shape_validation():
    valid = np.arange(6, dtype=np.int32).reshape(3, 1, 2) % 4
    skip = ReplaySkip(layers=1, topk=2)

    for previous, incoming in ((None, skip), (skip, valid), (valid, skip), (skip, None)):
        merged = merge_routed_experts(previous, incoming, expected_rows=3)
        assert isinstance(merged, ReplaySkip)
        assert merged.shape == (0, 1, 2)
    with pytest.raises(ValueError, match="does not cover"):
        merge_routed_experts(None, valid[:1], expected_rows=3)


def test_forest_append_resp_keeps_skip_marker_for_export():
    forest = SessionForest.create_empty(session_id="session")
    skip = ReplaySkip(layers=1, topk=2)
    first = forest.append_resp(
        parent_state_hash=forest.root_state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[{"role": "assistant", "content": "ok"}],
        token_delta=[10, 11, 12, 13],
        logprob_delta=[0.0, 0.0, 0.0, 0.0],
        rollout_routed_experts=skip,
    )
    assert isinstance(first.rollout_routed_experts, ReplaySkip)

    second = forest.append_resp(
        parent_state_hash=first.state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[{"role": "assistant", "content": "more"}],
        token_delta=[14],
        logprob_delta=[0.0],
        rollout_routed_experts=np.arange(8, dtype=np.int32).reshape(4, 1, 2) % 4,
    )
    assert isinstance(second.rollout_routed_experts, ReplaySkip)


def test_inline_export_allows_only_zero_row_skip_in_non_strict_mode():
    args = _args(allow=True)

    _validate_inline_r3_export_shape(args, expected_shape=(3, 1, 2), actual_shape=(0, 1, 2))
    with pytest.raises(_NonFinalizableExportError):
        _validate_inline_r3_export_shape(args, expected_shape=(3, 1, 2), actual_shape=(1, 1, 2))
    with pytest.raises(_NonFinalizableExportError):
        _validate_inline_r3_export_shape(_args(allow=False), expected_shape=(3, 1, 2), actual_shape=(0, 1, 2))
