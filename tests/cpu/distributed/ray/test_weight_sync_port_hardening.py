# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the scale-out weight-sync port-collision hardening.

Covers the two fixes for the observed 35B elastic regression
(``init_weights_send_group_for_remote_instance`` -> EADDRINUSE 50938):

1. Bounded seed-side port allocation window (never returns a port in / above the
   OS ephemeral range; raises on window exhaustion instead of scanning upward).
2. Self-healing retry of the whole NCCL group init with a fresh, rotated port
   window on bind/init failure.
3. Fail-closed result validation (only ``success is True`` passes).

These tests deliberately drive the REAL code paths (``get_free_port`` bounding,
``RolloutManager._allocate_weight_sync_ports`` rotation, and
``RolloutManager._sync_single_engine_weights`` retry loop) rather than mocks that
trivially pass.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from conftest import (
    AwaitableValue,
    create_test_manager,
    make_engine_group,
    make_mock_engine,
    make_rollout_server,
)

from relax.distributed.ray import ray_actor
from relax.distributed.ray.genrm import _allocate_genrm_engine_addr_and_ports
from relax.distributed.ray.rollout import _allocate_rollout_engine_addr_and_ports_normal
from relax.utils import misc
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


EPHEMERAL_FLOOR = 32768  # Linux default ephemeral range starts here.


def test_dist_ports_follow_the_group_and_judge_attention_dp_widths(patch_ray_get):
    args = SimpleNamespace(
        num_gpus_per_node=8,
        rollout_num_gpus_per_engine=8,
        sglang_dp_size=1,
        sglang_attn_dp_size=8,
        genrm_instances=None,
        genrm_model_path=None,
        genrm_num_gpus=8,
        genrm_num_gpus_per_engine=4,
        genrm_engine_config={"attn_dp_size": 2},
    )
    engine = make_mock_engine()
    engine._get_current_node_ip_and_free_port.remote.side_effect = lambda start_port=10000, **kwargs: AwaitableValue(
        ("192.0.2.1", start_port)
    )
    _, cursors = _allocate_rollout_engine_addr_and_ports_normal(
        args=args, rollout_engines=[(0, engine)], sglang_overrides={"attn_dp_size": 4}
    )
    assert cursors == {"192.0.2.1": 15000 + 2 + 30 + 4}
    ports = _allocate_genrm_engine_addr_and_ports(args=args, new_engines=[(0, engine), (1, engine)])
    first, second = (int(ports[i]["dist_init_addr"].split(":")[-1]) for i in (0, 1))
    assert second - first == 30 + 2


def test_genrm_split_uses_actual_hosts_and_nonoverlapping_ports(patch_ray_get):
    from relax.distributed.ray.genrm import _allocate_genrm_engine_addr_and_ports

    def engine(host):
        actor = make_mock_engine()
        actor._get_current_node_ip_and_free_port.remote.side_effect = lambda start_port=10000, **kw: AwaitableValue(
            (host, start_port)
        )
        return actor

    args = SimpleNamespace(num_gpus_per_node=8, genrm_num_gpus=12, genrm_num_gpus_per_engine=4)
    hosts = ["192.0.2.1", "192.0.2.2", "192.0.2.2"]
    ports = _allocate_genrm_engine_addr_and_ports(args=args, new_engines=list(enumerate(map(engine, hosts))))
    assert [ports[rank]["host"] for rank in range(3)] == hosts
    assert ports[1]["port"] != ports[2]["port"]
    assert ports[1]["dist_init_addr"].startswith(hosts[1] + ":")
    assert ports[1]["dist_init_addr"] != ports[2]["dist_init_addr"]


def test_diffusion_ports_keep_the_offline_broker_free_on_each_replica(patch_ray_get):
    def allocate(start_port=10000, consecutive=1):
        # The first HTTP port is available, but its adjacent broker port is occupied.
        if start_port <= 18001 < start_port + consecutive:
            start_port = 18002
        return AwaitableValue(("192.0.2.1", start_port))

    engine = make_mock_engine()
    engine._get_current_node_ip_and_free_port.remote.side_effect = allocate
    args = SimpleNamespace(
        num_gpus_per_node=8,
        rollout_num_gpus_per_engine=1,
        rollout_engine_class_path="relax.backends.sglang.diffusion_engine.SGLangNativeGenerationEngine",
        sglang_dp_size=1,
        genrm_instances=None,
        genrm_model_path=None,
    )
    ports, _ = _allocate_rollout_engine_addr_and_ports_normal(
        args=args, rollout_engines=[(0, engine), (1, engine)], base_port=18000
    )
    occupied = {18001}
    for replica in ports.values():
        http = replica["port"]
        master = replica["nccl_port"]
        scheduler = int(replica["dist_init_addr"].rsplit(":", 1)[1])
        endpoints = {http, http + 1, master, scheduler}
        assert len(endpoints) == 4
        assert endpoints.isdisjoint(occupied)
        occupied.update(endpoints)


@pytest.mark.parametrize("gpus_per_engine", [4, 16], ids=["independent-tp4", "two-node-tp16"])
def test_adjacent_engine_ranks_allocate_ports_on_their_own_nodes(patch_ray_get, gpus_per_engine):
    def engine_on(host, first_free_port):
        engine = make_mock_engine()
        engine._get_current_node_ip_and_free_port.remote.side_effect = lambda start_port=10000, consecutive=1: (
            AwaitableValue((host, max(first_free_port, start_port)))
        )
        return engine

    host_a, host_b = "192.0.2.1", "192.0.2.2"
    first_a, first_b = (18000, 19000) if gpus_per_engine == 4 else (21000, 22000)
    args = SimpleNamespace(
        num_gpus_per_node=8,
        rollout_num_gpus_per_engine=gpus_per_engine,
        sglang_dp_size=1,
        genrm_instances=None,
        genrm_model_path=None,
    )
    ports, _ = _allocate_rollout_engine_addr_and_ports_normal(
        args=args,
        rollout_engines=[
            (3, engine_on(host_a, first_a)),
            (4, engine_on(host_b, first_b)),
            (5, engine_on(host_a, first_a)),
            (6, engine_on(host_b, first_b)),
        ],
        rank_offset=3,
        worker_type="prefill",
    )

    assert [ports[rank]["host"] for rank in (3, 4)] == [host_a, host_b]
    for rank, first_port in [(3, first_a), (4, first_b)]:
        assert ports[rank]["port"] == first_port
        assert ports[rank]["nccl_port"] == first_port + 1
        assert ports[rank]["disaggregation_bootstrap_port"] == first_port + 2
    if gpus_per_engine == 4:
        assert ports[3]["dist_init_addr"] == f"{host_a}:18003"
        assert ports[4]["dist_init_addr"] == f"{host_b}:19003"
        # The next engine on each host must skip the first engine's reserved ports.
        assert ports[5]["port"] == 18003 + 31
        assert ports[6]["port"] == 19003 + 31
    else:
        # Multi-node engines derive local ports from dist_init_addr on every rank,
        # so the shared block starts only where both hosts are free (22003 here).
        assert ports[3]["dist_init_addr"] == f"{host_a}:22003"
        assert ports[4]["dist_init_addr"] == ports[3]["dist_init_addr"]
        assert ports[5]["port"] == 22003 + 31
        assert ports[6]["port"] == 22003 + 31


def test_multinode_rollout_defaults_base_port_to_20000_below_ephemeral(patch_ray_get):
    """Multi-node rollout engines default to port 20000 (above Ray worker/GenRM
    ports and below Linux's ephemeral range), while single-node stays at
    15000."""

    def engine_on(host: str):
        engine = make_mock_engine()
        engine._get_current_node_ip_and_free_port.remote.side_effect = lambda start_port=10000, consecutive=1: (
            AwaitableValue((host, start_port))
        )
        return engine

    single_args = SimpleNamespace(
        num_gpus_per_node=8,
        rollout_num_gpus_per_engine=8,
        sglang_dp_size=1,
        genrm_instances=None,
        genrm_model_path=None,
    )
    single_ports, _ = _allocate_rollout_engine_addr_and_ports_normal(
        args=single_args, rollout_engines=[(0, engine_on("192.0.2.1"))]
    )
    assert single_ports[0]["port"] == 15000
    assert single_ports[0]["dist_init_addr"] == "192.0.2.1:15002"

    multi_args = SimpleNamespace(
        num_gpus_per_node=8,
        rollout_num_gpus_per_engine=16,
        sglang_dp_size=2,
        genrm_instances=None,
        genrm_model_path=None,
    )
    multi_ports, multi_cursors = _allocate_rollout_engine_addr_and_ports_normal(
        args=multi_args,
        rollout_engines=[(0, engine_on("192.0.2.1")), (1, engine_on("192.0.2.2"))],
    )
    assert multi_ports[0]["port"] == 20000
    assert multi_ports[1]["port"] == 20000
    assert multi_ports[0]["dist_init_addr"] == "192.0.2.1:20002"
    assert multi_ports[1]["dist_init_addr"] == "192.0.2.1:20002"
    assert max(multi_cursors.values()) < EPHEMERAL_FLOOR


def test_multinode_dist_ports_require_common_free_block_across_ranks(patch_ray_get):
    """A busy port on a non-head rank must push the shared dist_init_addr block
    forward until every rank in the engine has the full window free, skipping
    reserved GenRM ports and failing cleanly if no valid port block remains."""

    def engine_with_busy(host: str, busy: set[int], first_free: int = 15000):
        def probe(start_port=10000, consecutive=1):
            port = max(first_free, start_port)
            while any((port + offset) in busy for offset in range(consecutive)):
                port += 1
            return AwaitableValue((host, port))

        engine = make_mock_engine()
        engine._get_current_node_ip_and_free_port.remote.side_effect = probe
        return engine

    host_a, host_b = "192.0.2.1", "192.0.2.2"
    args = SimpleNamespace(
        num_gpus_per_node=8,
        rollout_num_gpus_per_engine=16,
        sglang_dp_size=1,
        genrm_instances=None,
        genrm_model_path="judge",
    )
    # Per-rank port/nccl take 15950-15951 on both hosts. Round 1 (15952) fits on
    # host_a but hits 15960 on host_b (advancing to 15961); round 2 (15961) hits
    # 15985 on host_a (advancing to 15986), where 15986..16016 overlaps the GenRM
    # [16000, 17000) window and must jump to 17000.
    ports, cursors = _allocate_rollout_engine_addr_and_ports_normal(
        args=args,
        rollout_engines=[
            (0, engine_with_busy(host_a, {15985})),
            (1, engine_with_busy(host_b, {15960})),
        ],
        base_port=15950,
    )
    assert ports[0]["dist_init_addr"] == f"{host_a}:17000"
    assert ports[1]["dist_init_addr"] == f"{host_a}:17000"
    assert cursors == {host_a: 17031, host_b: 17031}

    with pytest.raises(RuntimeError, match="No common free block"):
        _allocate_rollout_engine_addr_and_ports_normal(
            args=args,
            rollout_engines=[
                (0, engine_with_busy(host_a, set(), first_free=15000)),
                (1, engine_with_busy(host_b, set(), first_free=65520)),
            ],
            base_port=15000,
        )


@pytest.mark.parametrize("peer_busy", [False, True])
def test_multinode_dist_ports_last_legal_block(patch_ray_get, peer_busy):
    def engine_on(host, busy):
        def available(port):
            assert port <= 65535  # Fail fast if the real scanner ever runs past the TCP limit.
            return not (busy and port == 65535)

        def probe(**kwargs):
            with (
                patch.object(ray_actor, "get_current_node_ip", return_value=host),
                patch.object(misc, "is_port_available", side_effect=available),
            ):
                return AwaitableValue(ray_actor.RayActor._get_current_node_ip_and_free_port(**kwargs))

        engine = make_mock_engine()
        engine._get_current_node_ip_and_free_port.remote.side_effect = probe
        return engine

    args = SimpleNamespace(
        num_gpus_per_node=8,
        rollout_num_gpus_per_engine=16,
        sglang_dp_size=1,
        genrm_instances=None,
        genrm_model_path=None,
    )
    host_a, host_b = "192.0.2.1", "192.0.2.2"
    engines = [(0, engine_on(host_a, False)), (1, engine_on(host_b, peer_busy))]
    # HTTP and NCCL take 65503 and 65504. Only 65505..65535 fits all 31 ports.
    if peer_busy:
        with pytest.raises(RuntimeError, match="No common free block") as error:
            _allocate_rollout_engine_addr_and_ports_normal(args=args, rollout_engines=engines, base_port=65503)
        assert isinstance(error.value.__cause__, misc.PortRangeExhausted)
    else:
        ports, cursors = _allocate_rollout_engine_addr_and_ports_normal(
            args=args, rollout_engines=engines, base_port=65503
        )
        assert ports[0]["dist_init_addr"] == ports[1]["dist_init_addr"] == f"{host_a}:65505"
        assert cursors == {host_a: 65536, host_b: 65536}


@pytest.mark.parametrize(
    ("genrm_config", "base_port", "busy_below", "expected_port", "expected_dist_port"),
    [
        ({}, 16000, 0, 16000, 16002),
        ({"genrm_model_path": "judge"}, 15000, 16000, 17000, 17002),
        ({"genrm_model_path": "judge"}, 15995, 0, 15995, 17000),
        ({"_genrm_instances_resolved": {"judge": {}}}, 16000, 0, 17000, 17002),
        ({"_genrm_instances_resolved": {"a": {}, "b": {}}}, 17000, 0, 18000, 18002),
        ({"genrm_instances": {"a": {}, "b": {}}}, 16995, 0, 18000, 18002),
        ({"genrm_model_path": "judge"}, 17000, 0, 17000, 17002),
    ],
    ids=[
        "no-judge",
        "scan-into-judge",
        "block-crosses-boundary",
        "normalized-legacy",
        "multi",
        "raw-multi",
        "after-window",
    ],
)
def test_rollout_ports_exclude_configured_genrm_windows(
    monkeypatch, patch_ray_get, genrm_config, base_port, busy_below, expected_port, expected_dist_port
):
    """A free-but-not-yet-bound judge port must not become a rollout
    TCPStore."""
    genrm_kwargs = {"genrm_instances": None, "genrm_model_path": None, **genrm_config}
    args = SimpleNamespace(num_gpus_per_node=1, rollout_num_gpus_per_engine=1, sglang_dp_size=1, **genrm_kwargs)
    engine = make_mock_engine()
    monkeypatch.setattr(misc, "is_port_available", lambda port: port >= busy_below)

    def alloc(start_port=10000, consecutive=1):
        return AwaitableValue(("10.0.0.1", misc.get_free_port(start_port=start_port, consecutive=consecutive)))

    engine._get_current_node_ip_and_free_port.remote.side_effect = alloc
    ports, cursors = _allocate_rollout_engine_addr_and_ports_normal(
        args=args, rollout_engines=[(0, engine)], base_port=base_port
    )

    assert ports[0]["port"] == expected_port
    assert ports[0]["nccl_port"] == expected_port + 1
    assert ports[0]["dist_init_addr"] == f"10.0.0.1:{expected_dist_port}"
    assert cursors == {"10.0.0.1": expected_dist_port + 31}


# ---------------------------------------------------------------------------
# Fake seed node: models a single node's port table for allocation + bind, so
# concurrency/retry tests exercise real overlap semantics rather than a mock
# that ignores start_port.
# ---------------------------------------------------------------------------
class FakeSeedNode:
    """Models allocation + NCCL rank-0 bind on the seed node."""

    def __init__(self, fail_first_inits: int = 0, honor_free_scan: bool = True):
        self.busy: set[int] = set()
        self.bound_blocks: list[list[int]] = []  # successfully bound blocks
        self.requested_blocks: list[list[int]] = []  # every block handed to init
        self.fail_first_inits = fail_first_inits
        self.init_calls = 0
        self.honor_free_scan = honor_free_scan

    def free_scan(self, start_port, consecutive, max_port):
        """Mirror ``misc.get_free_port`` semantics against ``self.busy``."""
        port = start_port
        if max_port is not None and port + consecutive - 1 > max_port:
            raise RuntimeError("start exceeds window")
        if self.honor_free_scan:
            while any((port + i) in self.busy for i in range(consecutive)):
                port += 1
                if max_port is not None and port + consecutive - 1 > max_port:
                    raise RuntimeError("window exhausted")
        return port

    def alloc(self, start_port=10000, consecutive=1, max_port=None):
        base = self.free_scan(start_port, consecutive, max_port)
        return AwaitableValue(("10.0.0.1", base))

    def init(self, master_address, ports, group_rank=0, world_size=2, group_name="g", backend="nccl"):
        self.init_calls += 1
        block = [int(p) for p in ports.split(",")]
        self.requested_blocks.append(block)
        if self.init_calls <= self.fail_first_inits:
            return AwaitableValue({"success": False, "message": "address already in use"})
        # Real bind: fail if any port already bound (overlap), else reserve.
        if any(p in self.busy for p in block):
            return AwaitableValue({"success": False, "message": "address already in use"})
        self.busy.update(block)
        self.bound_blocks.append(block)
        return AwaitableValue({"success": True})


def make_seed_engine(node: FakeSeedNode):
    e = make_mock_engine(url="http://seed:1", weight_version="v1")
    e._get_current_node_ip_and_free_port.remote.side_effect = node.alloc
    e.init_weights_send_group_for_remote_instance.remote.side_effect = node.init
    e.send_weights_to_remote_instance.remote.side_effect = lambda **kw: AwaitableValue({"success": True})
    return e


def make_new_engine():
    """A remote (rank-1) engine that always accepts init/send."""
    e = make_mock_engine()
    e.init_weights_send_group_for_remote_instance.remote.side_effect = lambda **kw: AwaitableValue({"success": True})
    e.send_weights_to_remote_instance.remote.side_effect = lambda **kw: AwaitableValue({"success": True})
    return e


# ===========================================================================
# Category 1: bounded range -- the allocator never returns a port in/above the
# ephemeral range and RAISES on window exhaustion.
# ===========================================================================
class TestBoundedPortWindow:
    def test_get_free_port_raises_when_all_busy(self):
        """All ports busy -> RuntimeError, never scans past max into
        ephemeral."""
        with patch.object(misc, "is_port_available", return_value=False), pytest.raises(RuntimeError):
            misc.get_free_port(start_port=20000, consecutive=2, max_port=31999)

    def test_get_free_port_returns_below_max_when_low_ports_busy(self):
        """Low ports busy -> scan upward, return first free block still <
        max."""
        busy_below = set(range(20000, 21000))

        def avail(p):
            return p not in busy_below

        with patch.object(misc, "is_port_available", side_effect=avail):
            port = misc.get_free_port(start_port=20000, consecutive=1, max_port=31999)
        assert port == 21000
        assert port < 32000
        assert port < EPHEMERAL_FLOOR

    def test_get_free_port_refuses_to_return_ephemeral(self):
        """Free ports exist only in the ephemeral range -> RAISE, never return
        them."""

        def avail(p):
            return p >= 40000  # only ephemeral ports free

        with patch.object(misc, "is_port_available", side_effect=avail), pytest.raises(RuntimeError):
            misc.get_free_port(start_port=20000, consecutive=2, max_port=31999)

    def test_get_free_port_start_beyond_max_raises(self):
        with patch.object(misc, "is_port_available", return_value=True), pytest.raises(RuntimeError):
            misc.get_free_port(start_port=31999, consecutive=4, max_port=31999)

    @pytest.mark.parametrize("limit", [None, 70000])
    def test_get_free_port_rejects_overflow_before_probing(self, limit):
        with (
            patch.object(misc, "is_port_available", side_effect=AssertionError),
            pytest.raises(RuntimeError, match="65535"),
        ):
            misc.get_free_port(start_port=65520, consecutive=31, max_port=limit)

    def test_get_free_port_default_skips_busy_ports(self):
        busy = set(range(10000, 10005))

        def avail(p):
            return p not in busy

        with patch.object(misc, "is_port_available", side_effect=avail):
            port = misc.get_free_port(start_port=10000, consecutive=1)
        assert port == 10005

    @pytest.mark.asyncio
    async def test_allocate_weight_sync_ports_within_window(self):
        """`_allocate_weight_sync_ports` passes the bound through and returns
        ports strictly inside the bounded window (real get_free_port)."""
        manager = create_test_manager()
        seed = make_mock_engine()

        def alloc(start_port=10000, consecutive=1, max_port=None):
            # Force low ports busy so the real allocator must scan upward, and
            # honour the max_port bound the manager passes.
            def avail(p):
                return p >= 25000

            with patch.object(misc, "is_port_available", side_effect=avail):
                port = misc.get_free_port(start_port=start_port, consecutive=consecutive, max_port=max_port)
            return AwaitableValue(("10.0.0.1", port))

        seed._get_current_node_ip_and_free_port.remote.side_effect = alloc

        ports = await manager._allocate_weight_sync_ports(seed, tp_size=2)
        assert len(ports) == 2
        for p in ports:
            assert manager._WEIGHT_SYNC_PORT_BASE <= int(p) < manager._WEIGHT_SYNC_PORT_MAX
            assert int(p) < EPHEMERAL_FLOOR
        # First free port at/above 25000 given low ports forced busy.
        assert int(ports[0]) == 25000


# ===========================================================================
# Category 2: real concurrency -- concurrent syncs get DISJOINT port blocks via
# the rotating cursor, with no retry needed.
# ===========================================================================
class TestConcurrentAllocationDisjoint:
    @pytest.mark.asyncio
    async def test_concurrent_syncs_get_disjoint_blocks(self):
        node = FakeSeedNode()
        seed = make_seed_engine(node)
        manager = create_test_manager()

        new_engines = [make_new_engine() for _ in range(4)]
        tp_size = 2

        async def _one(idx, engine):
            return await manager._sync_single_engine_weights(
                seed_engine=seed,
                new_engine=engine,
                engine_index=idx,
                total_engines=len(new_engines),
                master_address="10.0.0.1",
                tp_size=tp_size,
                timeout=60,
            )

        results = await asyncio.gather(*[_one(i, e) for i, e in enumerate(new_engines)])

        # All succeeded, all on the first attempt (no retry): one init per engine.
        assert all(r is True for r in results)
        assert node.init_calls == len(new_engines)
        # The blocks actually BOUND by NCCL init are pairwise disjoint and inside
        # the bounded window (assert on used blocks, not requested offsets).
        assert len(node.bound_blocks) == len(new_engines)
        seen: set[int] = set()
        for block in node.bound_blocks:
            assert not (set(block) & seen), f"overlapping block {block}"
            seen.update(block)
            for p in block:
                assert manager._WEIGHT_SYNC_PORT_BASE <= p < manager._WEIGHT_SYNC_PORT_MAX

    @pytest.mark.asyncio
    async def test_cursor_wraps_within_window(self):
        """The rotating cursor wraps back to base and never leaves the
        window."""
        manager = create_test_manager()
        tp = 2
        span = manager._WEIGHT_SYNC_PORT_MAX - manager._WEIGHT_SYNC_PORT_BASE
        starts = [manager._next_weight_sync_start_port(tp) for _ in range(span // tp + 5)]
        assert all(manager._WEIGHT_SYNC_PORT_BASE <= s <= manager._WEIGHT_SYNC_PORT_MAX - tp for s in starts)
        assert manager._WEIGHT_SYNC_PORT_BASE in starts  # wrapped at least once


# ===========================================================================
# Category 3: self-healing retry on bind/init failure.
# ===========================================================================
class TestRetryOnBindFailure:
    @pytest.mark.asyncio
    async def test_retry_succeeds_with_fresh_window(self):
        # First init attempt fails ("address already in use"), second succeeds.
        node = FakeSeedNode(fail_first_inits=1)
        seed = make_seed_engine(node)
        new = make_new_engine()
        manager = create_test_manager()

        ok = await manager._sync_single_engine_weights(
            seed_engine=seed,
            new_engine=new,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=2,
            timeout=60,
        )
        assert ok is True
        # Two init attempts were made, on DIFFERENT (rotated) port windows.
        assert node.init_calls == 2
        assert node.requested_blocks[0] != node.requested_blocks[1]

    @pytest.mark.asyncio
    async def test_gives_up_after_bounded_retries(self):
        # Init always fails -> bounded attempts then False.
        node = FakeSeedNode(fail_first_inits=999)
        seed = make_seed_engine(node)
        new = make_new_engine()
        manager = create_test_manager()

        ok = await manager._sync_single_engine_weights(
            seed_engine=seed,
            new_engine=new,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=2,
            timeout=60,
        )
        assert ok is False
        assert node.init_calls == manager._WEIGHT_SYNC_MAX_INIT_ATTEMPTS
        # Every attempt used a distinct (rotated) window.
        blocks = [tuple(b) for b in node.requested_blocks]
        assert len(set(blocks)) == manager._WEIGHT_SYNC_MAX_INIT_ATTEMPTS

    @pytest.mark.asyncio
    async def test_retry_advances_past_resolved_block_when_scans_converge(self):
        """Different cursor starts may scan to the same free block.

        A retry must start after the block actually returned by the seed node,
        not merely after the prior scan start.
        """
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        new = make_new_engine()
        manager = create_test_manager()
        requested_starts = []

        def alloc(start_port=10000, consecutive=1, max_port=None):
            requested_starts.append(start_port)
            # Model a large busy interval: every scan at/below 20041 resolves
            # to 20041, exactly as observed in the 35B elastic e2e.
            resolved = 20041 if start_port <= 20041 else start_port
            return AwaitableValue(("10.0.0.1", resolved))

        seed._get_current_node_ip_and_free_port.remote.side_effect = alloc
        seed.init_weights_send_group_for_remote_instance.remote.side_effect = lambda **kw: AwaitableValue(
            {"success": False, "message": "init failed"}
        )

        ok = await manager._sync_single_engine_weights(
            seed_engine=seed,
            new_engine=new,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=8,
            timeout=60,
        )

        assert ok is False
        blocks = [
            tuple(int(port) for port in call.kwargs["ports"].split(","))
            for call in seed.init_weights_send_group_for_remote_instance.remote.call_args_list
        ]
        assert len(set(blocks)) == manager._WEIGHT_SYNC_MAX_INIT_ATTEMPTS
        assert requested_starts[1] == blocks[0][-1] + 1

    @pytest.mark.asyncio
    async def test_concurrent_retries_advance_global_resolved_cursor(self):
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        manager = create_test_manager()
        requested_blocks = []

        def alloc(start_port=10000, consecutive=1, max_port=None):
            resolved = 20041 if start_port <= 20041 else start_port
            return AwaitableValue(("10.0.0.1", resolved))

        def fail_init(**kwargs):
            requested_blocks.append(tuple(int(port) for port in kwargs["ports"].split(",")))
            return AwaitableValue({"success": False, "message": "init failed"})

        seed._get_current_node_ip_and_free_port.remote.side_effect = alloc
        seed.init_weights_send_group_for_remote_instance.remote.side_effect = fail_init

        results = await asyncio.gather(
            *[
                manager._sync_single_engine_weights(
                    seed_engine=seed,
                    new_engine=make_new_engine(),
                    engine_index=index,
                    total_engines=2,
                    master_address="10.0.0.1",
                    tp_size=8,
                    timeout=60,
                )
                for index in range(2)
            ]
        )

        assert results == [False, False]
        assert len(requested_blocks) == 2 * manager._WEIGHT_SYNC_MAX_INIT_ATTEMPTS
        assert len(set(requested_blocks)) == len(requested_blocks)

    @pytest.mark.asyncio
    async def test_sync_failure_retries_to_limit_and_releases_lock(self, patch_async_helpers):
        """A seed whose init always fails retries to the bounded limit, then
        gives up -- and the global training weight-sync lock is ALWAYS
        released.

        A failed attempt rotates to a fresh port window and retries (bounded),
        rather than aborting on the first failure. Correct behaviour:
        1. The retry loop runs the FULL bounded number of attempts (port
           hardening retry is restored -- a single failure no longer aborts it).
        2. The distributed ``_weight_sync_lock`` -- the SAME lock every training
           weight update acquires -- is ALWAYS released. It must never be held
           as an isolation mechanism, or the next training update spins forever.
        3. Regression guard: a later sync with another always-failing seed also
           retries the full bounded number of attempts (no residual global state
           poisons subsequent syncs).
        """
        node = FakeSeedNode(fail_first_inits=999)
        seed = make_seed_engine(node)
        new = make_new_engine()
        group = make_engine_group(engines=[seed])
        manager = create_test_manager(servers={"default": make_rollout_server(engine_groups=[group])})

        # Drive the FULL sync path so the lock acquire/release is exercised.
        ok = await manager._sync_weights_from_seed_engine([new], timeout=60)

        assert ok is False
        # (1) Port-hardening retry restored: full bounded attempts, not a
        # single-shot abort.
        assert node.init_calls == manager._WEIGHT_SYNC_MAX_INIT_ATTEMPTS
        # (2) The global training lock is ALWAYS released -- never retained.
        manager._weight_sync_lock.release.remote.assert_called_once()
        assert manager._is_weight_updating is False

        # (3) A DIFFERENT seed on a later call must NOT be prematurely broken by
        # any residual global state: it retries the full bounded number of
        # attempts.
        node2 = FakeSeedNode(fail_first_inits=999)
        seed2 = make_seed_engine(node2)
        new2 = make_new_engine()
        ok2 = await manager._sync_single_engine_weights(
            seed_engine=seed2,
            new_engine=new2,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=2,
            timeout=60,
        )
        assert ok2 is False
        assert node2.init_calls == manager._WEIGHT_SYNC_MAX_INIT_ATTEMPTS


# ===========================================================================
# Category 4: fail-closed result validation.
# ===========================================================================
class TestFailClosedValidation:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_result", [None, {}, {"foo": 1}, {"success": False}, {"success": None}])
    async def test_bad_init_result_treated_as_failure(self, bad_result):
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        new = make_new_engine()
        # Seed init always returns a non-True / malformed result.
        seed.init_weights_send_group_for_remote_instance.remote.side_effect = lambda **kw: AwaitableValue(bad_result)
        manager = create_test_manager()

        ok = await manager._sync_single_engine_weights(
            seed_engine=seed,
            new_engine=new,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=1,
            timeout=60,
        )
        assert ok is False
        # Fail-closed => retried the bounded number of times.
        assert (
            seed.init_weights_send_group_for_remote_instance.remote.call_count
            == manager._WEIGHT_SYNC_MAX_INIT_ATTEMPTS
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_result", [None, {}, {"foo": 1}, {"success": False}])
    async def test_bad_send_result_treated_as_failure(self, bad_result):
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        new = make_new_engine()
        # Init passes (True) but send returns malformed/non-True on the seed.
        seed.init_weights_send_group_for_remote_instance.remote.side_effect = lambda **kw: AwaitableValue(
            {"success": True}
        )
        seed.send_weights_to_remote_instance.remote.side_effect = lambda **kw: AwaitableValue(bad_result)
        manager = create_test_manager()

        ok = await manager._sync_single_engine_weights(
            seed_engine=seed,
            new_engine=new,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=1,
            timeout=60,
        )
        assert ok is False

    @pytest.mark.asyncio
    async def test_success_true_passes(self):
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        new = make_new_engine()
        seed.init_weights_send_group_for_remote_instance.remote.side_effect = lambda **kw: AwaitableValue(
            {"success": True}
        )
        seed.send_weights_to_remote_instance.remote.side_effect = lambda **kw: AwaitableValue({"success": True})
        manager = create_test_manager()

        ok = await manager._sync_single_engine_weights(
            seed_engine=seed,
            new_engine=new,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=1,
            timeout=60,
        )
        assert ok is True
        # Success on first attempt: exactly one init call.
        assert seed.init_weights_send_group_for_remote_instance.remote.call_count == 1
