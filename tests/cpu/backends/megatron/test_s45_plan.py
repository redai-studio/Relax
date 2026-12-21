# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from relax.backends.megatron.s45_plan import choose


def test_whole_can_displace_high_density_core_and_share_moe():
    c = {
        (4, "whole"): (80, 42.0),
        (4, "core"): (13, 33.0),
        (4, "qin"): (14, 2.0),
        (4, "qout"): (4, 1.0),
        (4, "router"): (1, 0.3),
        (5, "gin"): (20, 3.0),
    }
    selected, gain, _ = choose(c, [0, 81], 100)
    assert selected == {(4, "whole"), (4, "router")}
    assert gain == 42.3


def test_fine_can_beat_whole_across_shared_host_budget():
    c = {(4, "whole"): (80, 41.0), (4, "core"): (13, 33.0), (8, "whole"): (80, 50.0), (8, "core"): (13, 31.0)}
    selected, gain, _ = choose(c, [0, 85, 85], 93)
    assert selected == {(4, "core"), (8, "whole")}
    assert gain == 83.0


def test_window_blocked_and_no_useful_choices():
    c = {(4, "whole"): (80, 41.0), (4, "core"): (13, 33.0), (5, "gin"): (60, 3.0), (8, "core"): (13, 31.0)}
    assert choose(c, [0, 73, 12], 1000)[0] == {(4, "core"), (5, "gin")}
    assert choose(c, [0, 0, 0], 1000)[0] == set()


def test_shadow_validates_selected_fine_and_mixed_allocates_only_used_bytes():
    from types import SimpleNamespace

    from relax.backends.megatron.s45_runtime import MIB, Fine

    for gain in (12, 41):
        f = Fine.__new__(Fine)
        f.manager = SimpleNamespace(device="meta", arena=SimpleNamespace(pool=SimpleNamespace(nbytes=12 << 30)))
        f.step = 3
        f.cap = 10 << 30
        f.slot = 896 * MIB
        f.window_limit = int(f.slot / 1.1)
        f.windows, f.speeds = [(40, 100)] * 10, [0.03, 0.03]
        f.pool = SimpleNamespace(capacity=1792 * MIB)
        r = SimpleNamespace(kind="QSA", score=1, size=801 * MIB, gain=gain)
        policy = SimpleNamespace(rows=[SimpleNamespace(kind="skip")] * 6 + [r], fits=lambda _: True, blocked=set())
        f.full = SimpleNamespace(pool=f.pool, policy=policy)
        f.host, f.host_lease = f.manager.arena.pool, True
        f.measure = {(4, "core"): 33, (4, "router"): 0.3, (1, "gin"): 1, (1, "gout"): 1}
        f.checked, f.blocked = set(), {(1, "gout")}
        preview = f.joint(preview=True)
        assert (1, "gout") not in preview
        assert ((4, "core") in preview) == (gain == 12)
        assert f.pool is f.full.pool
        f.checked = set(preview)
        f.joint()
        assert f.plan == preview
        assert (f.pool is f.full.pool) == (gain == 12)
        assert f.pool.capacity == (1792 if gain == 12 else 386) * MIB


def test_final_layer_without_next_copy_window_recomputes():
    costs = {(39, "gin"): (3, 2), (40, "core"): (3, 5), (40, "whole"): (3, 8), (40, "combine"): (3, 1)}
    assert choose(costs, [10] * 10, 50)[0] == {(39, "gin")}
