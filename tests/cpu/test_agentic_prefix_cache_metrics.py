# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest

from relax.agentic.session.state import RequestKind
from relax.utils.metrics.rollout_metrics import compute_metrics_from_samples
from relax.utils.types import Sample
from tests.cpu.test_agentic_speculative_metrics import commit, export, request, setup_session
from tests.cpu.utils.test_rollout_metrics import _args, _capture_prefix_cache_warnings


def _apply(shard, ir, text, meta, finish="stop"):
    shard._apply_generate_result(
        ir,
        SimpleNamespace(
            new_tokens=list(map(ord, text)),
            new_log_probs=[-0.1] * len(text),
            meta_info=meta,
            finish_type=finish,
            elapsed=0.01,
        ),
    )


@pytest.mark.parametrize("prompt", [None, "bad", -5, True])
async def test_prefix_cache_terminal_null_prompt_commits_consistent_usage(prompt):
    shard, session, root = setup_session()
    ir = request(root, "null")
    _apply(shard, ir, "a", {"prompt_tokens": prompt, "cached_tokens": None})
    ir.pending_status = "completed"
    payload = shard._terminal_response_locked(session=session, ir=ir, finish_type="stop")
    assert payload["usage"] == {"prompt_tokens": 0, "completion_tokens": 1, "total_tokens": 1}
    node = session.forest.nodes_by_hash[session.resp_state_hash_by_request_id[ir.request_id]]
    (sample,) = export(shard, session, [node])
    assert sample.prefix_cache_info == Sample.PrefixCacheInfo()
    assert node.prefix_cache_delta == sample.prefix_cache_info.to_dict()


async def test_prefix_cache_resumed_attempts_accumulate_with_legacy_delta(monkeypatch, caplog):
    from relax.utils import types

    shard, session, root = setup_session()
    ir = request(root, "resumed")
    ir.pending_prefix_cache_delta = {"cached_tokens": 0, "total_prompt_tokens": 0}
    _capture_prefix_cache_warnings(monkeypatch, caplog)
    for meta in ({}, {"cached_tokens": None, "prompt_tokens": None}):
        _apply(shard, ir, "", meta, "abort")
        assert not any(ir.pending_prefix_cache_delta.values())
    assert not any(r.name == types.__name__ for r in caplog.records)
    _apply(
        shard, ir, "a", {"prompt_tokens": 100, "cached_tokens": 50, "cached_tokens_details": {"device": 50}}, "abort"
    )
    ir.kind = RequestKind.RESUMED
    ir.abort_count += 1
    _apply(
        shard,
        ir,
        "b",
        {"prompt_tokens": 120, "cached_tokens": 110, "cached_tokens_details": {"device": 60, "host": 50}},
    )
    (sample,) = export(shard, session, [commit(shard, session, ir)])
    assert sample.prefix_cache_info == Sample.PrefixCacheInfo(160, 220, 110, 50, 0)


async def test_prefix_cache_counts_shared_ancestors_per_exported_sample():
    shard, session, root = setup_session()
    first = request(root, "A")
    _apply(
        shard,
        first,
        "a",
        {"prompt_tokens": 100, "cached_tokens": 40, "cached_tokens_details": {"device": 10, "host": 30}},
    )
    parent = commit(shard, session, first)
    leaves = []
    for name, tiers in [("B", {"device": 60, "host": 40}), ("C", {"host": 90, "storage": 10})]:
        ir = request(parent, name)
        _apply(shard, ir, name, {"prompt_tokens": 120, "cached_tokens": 100, "cached_tokens_details": tiers})
        leaves.append(commit(shard, session, ir))

    samples = export(shard, session, leaves)
    assert samples[0].prefix_cache_info == Sample.PrefixCacheInfo(140, 220, 70, 70, 0)
    assert samples[1].prefix_cache_info == Sample.PrefixCacheInfo(140, 220, 10, 120, 10)
    metrics = compute_metrics_from_samples(_args(), samples)
    assert metrics["prefix_cache_hit_rate"] == 280 / 440
    assert metrics["prefix_cache_device_hit_rate"] == 80 / 440
    assert metrics["prefix_cache_host_hit_rate"] == 190 / 440
    assert metrics["prefix_cache_storage_hit_rate"] == 10 / 440
    assert metrics["prefix_cache_attribution_coverage"] == 1.0
