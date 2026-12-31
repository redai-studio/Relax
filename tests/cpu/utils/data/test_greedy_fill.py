# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Public greedy_fill packing contracts, including the example from RFC #1482."""

import json
import random

import pytest

from relax.utils.data.greedy_packing import PackingBudget, PackingPlan, greedy_fill, iter_packs
from relax.utils.data.packing_consumer import PackingStream


def test_rfc_first_step() -> None:
    lengths = [8246, 13907, 10189, 24858, 1181, 17749, 15679, 2309, 997, 9677, 11246, 2538]
    stream = PackingStream(PackingPlan(), PackingBudget(32768), domain="sft", dp_size=2, update_rounds=2)
    plan = stream.peek(iter(lengths))
    assert plan.lengths == dict(enumerate(lengths))
    assert [[tuple(i + 1 for i in p.ids) for p in rank] for rank in plan.ranks] == [
        [(7, 2), (4, 12, 8)],
        [(3, 10, 1, 5), (6, 11, 9)],
    ]
    assert [[p.valid_tokens for p in rank] for rank in plan.ranks] == [[29586, 29705], [29293, 29992]]
    assert sum(plan.loads) == 118576


def test_disjoint_windows_cross_step_and_resume() -> None:
    def stream():
        return PackingStream(PackingPlan(3), PackingBudget(10), domain="sft", dp_size=2, update_rounds=2)

    source = iter([8, 7, 5, 2, 8, 5, 7, 6, 6])
    s = stream()
    first = s.peek(source)
    assert first is s.peek(source)
    # Second window balances [8+2, 5] into [8, 5+2]. The 7-token pack stays queued.
    assert set(first.lengths) == {0, 1, 2, 4}
    assert len(s.pending) == 5
    snapshot = json.loads(json.dumps(s.state_dict()))
    recovered = stream()
    recovered.load_state_dict(snapshot)
    recovered.commit(first.digest)
    assert len(recovered.pending) == 1
    second = recovered.peek(source)
    assert set(first.lengths).isdisjoint(second.lengths)
    assert set(first.lengths) | set(second.lengths) == set(range(9))
    for step in (first, second):
        for rank in step.ranks:
            assert all(len({i // 3 for i in p.ids}) == 1 for p in rank)
    recovered.commit(second.digest)
    assert recovered.committed_docs == 9 and not recovered.pending


@pytest.mark.parametrize("alignment", [1, 8, 24])
def test_no_loss_or_physical_overflow(alignment: int) -> None:
    rng = random.Random(1482)
    for width in (1, 7, 33, 1000):
        rows = [(i, rng.randint(1, 96)) for i in range(1131)]
        packs = list(iter_packs(rows, PackingPlan(width), PackingBudget(101, alignment)))
        assert sorted(i for p in packs for i in p.ids) == list(range(len(rows)))
        for pack in packs:
            assert len({i // width for i in pack.ids}) == 1
            assert pack.physical_tokens <= 101
            assert pack.physical_tokens == sum(rows[i][1] + (-rows[i][1]) % alignment for i in pack.ids)
            assert [b - a for a, b in zip(pack.offsets, pack.offsets[1:])] == [rows[i][1] for i in pack.ids]


def test_reject_bad_window_before_output() -> None:
    with pytest.raises(ValueError):
        PackingPlan(0)
    with pytest.raises(ValueError):
        next(greedy_fill([(0, 4), (0, 8)], PackingBudget(10)))
    with pytest.raises(ValueError):
        next(greedy_fill([(1, 8), (2, 9)], PackingBudget(10, 4)))
