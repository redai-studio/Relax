# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Synchronous Rollout and GenRM pools.

An engine slot occupies the GPU width configured for its role.
"""

import asyncio
import copy
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

from relax.engine.rollout.dispatch import RolloutDispatchGate
from relax.hot_tune.rollout import update_directory, uses_colocate_pool
from relax.utils.async_utils import run
from relax.utils.http_utils import router_routing_policies
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
POOL_TARGET = "sglang.colocate_pool"


@dataclass(frozen=True)
class Layout:
    router_policy: str
    rollout_replicas: int
    genrm_replicas: int
    rollout_dp: int
    genrm_dp: int
    genrm_defer: bool = False

    @classmethod
    def from_args(cls, args):
        return cls(
            router_routing_policies(args)[0],
            args.rollout_num_gpus // args.rollout_num_gpus_per_engine,
            args.genrm_num_gpus // args.genrm_num_gpus_per_engine,
            args.sglang_attn_dp_size,
            args.genrm_engine_config.get("attn_dp_size", 1),
        )

    def updated(self, changes, rollout_width: int, genrm_width: int):
        if not isinstance(changes, dict) or not changes or changes.keys() - asdict(self).keys():
            raise ValueError("Expected one or more colocated pool settings")
        new = replace(self, **changes)
        if new.router_policy not in ("round_robin", "manual", "cache_aware"):
            raise ValueError("Unsupported routing policy")
        if any(type(n) is not int or n <= 0 for n in (new.rollout_replicas, new.genrm_replicas)):
            raise ValueError("Both roles need a positive integer replica count")
        total = self.rollout_replicas * rollout_width
        if not self.genrm_defer:
            total += self.genrm_replicas * genrm_width
        rollout = new.rollout_replicas * rollout_width
        genrm = new.genrm_replicas * genrm_width
        if type(new.genrm_defer) is not bool:
            raise ValueError("genrm_defer must be boolean")
        if new.genrm_defer:
            if rollout != total or genrm != total:
                raise ValueError("Deferred Rollout and GenRM each need the full pool")
        elif rollout + genrm != total:
            raise ValueError("Change both replica counts together, preserving the total number of GPUs")
        for dp, width in ((new.rollout_dp, rollout_width), (new.genrm_dp, genrm_width)):
            if type(dp) is not int or dp <= 0 or width % dp:
                raise ValueError("Attention DP must divide the engine width")
        return new


def validate_pool(args, pg):
    if (
        not uses_colocate_pool(args)
        or not args.offload_train
        or not args.offload_rollout
        or args.train_backend != "megatron"
        or getattr(args, "use_direct_gpu_weight_sync", False)
        or args.weight_sync_mode != "full"
        or args.colocate_expert_weight_routing
        or args.rollout_external
        or args.sglang_config
        or args.prefill_num_servers is not None
        or args.sglang_router_ip
        or args.sglang_pp_size != 1
        or args.use_agentic_rollout
        or args.defer_reward_to_post_process
        or getattr(args, "_genrm_colocate_with_rollout", False)
        or len(args._genrm_instances_resolved or {}) != 1
        or args.genrm_engine_config.get("inherit_rollout_config", True)
        or args.genrm_engine_config.get("pp_size", 1) != 1
        or args.rollout_num_gpus_per_engine <= 0
        or args.genrm_num_gpus_per_engine <= 0
        or args.rollout_num_gpus % args.rollout_num_gpus_per_engine
        or args.genrm_num_gpus % args.genrm_num_gpus_per_engine
        or args.rollout_num_gpus + args.genrm_num_gpus != len(pg[2])
    ):
        raise ValueError("Pool updates require synchronous split-bundle Megatron, full sync and one GenRM")
    layout = Layout.from_args(args)
    layout.updated(asdict(layout), args.rollout_num_gpus_per_engine, args.genrm_num_gpus_per_engine)
    _validate_placement(layout, args, pg)


def _validate_placement(layout: Layout, args: Any, pg: tuple) -> None:
    from .parallelism import fits_engines, placement_slots

    slots = placement_slots(pg, len(pg[2]))
    width = args.rollout_num_gpus_per_engine
    split = layout.rollout_replicas * width
    judges = slots if layout.genrm_defer else slots[split:]
    if not fits_engines(slots[:split], width) or not fits_engines(judges, args.genrm_num_gpus_per_engine):
        raise ValueError("Colocated handoff needs node-local engine slots for both roles")


class UnconfirmedShutdown(RuntimeError):
    """Do not hand a GPU to another role when its previous owner may still be
    running."""


def retire_slots(engines, slots):
    import ray

    live = {i: engines[i] for i in slots if engines[i] is not None}
    if not live:
        return
    try:
        ray.get([e.shutdown_for_rollout_update.remote() for e in live.values()], timeout=90)
        for i, engine in live.items():
            ray.kill(engine, no_restart=True)
            engines[i] = None
    except Exception as exc:
        raise UnconfirmedShutdown(f"Could not confirm SGLang exit on slots {list(live)}") from exc


@dataclass
class Handoff:
    target: Layout
    genrm: object
    growing_policy: bool
    ready: bool = False
    error: Exception | None = None
    transition_id: int | None = None


class ColocatePool:
    """The two managers, training ranks, data source and shared placement group
    stay alive."""

    def __init__(self, manager):
        self.manager = manager
        (server,) = manager.servers.values()
        (self.group,) = server.engine_groups
        self.current = Layout.from_args(manager.args)
        self.dispatch = RolloutDispatchGate(manager.args.sglang_server_concurrency * self.current.rollout_replicas)
        self.timings = {}
        self.reconnect = False
        self.handoff = None
        self._standby_group = None
        self._router_dirty = False

    def layout(self):
        return asdict(self.current)

    def propose(self, changes):
        args = self.manager.args
        proposed = self.current.updated(changes, args.rollout_num_gpus_per_engine, args.genrm_num_gpus_per_engine)
        _validate_placement(proposed, args, self.manager.pg)
        if proposed.genrm_defer and (
            not args.group_rm
            or args.eval_interval
            or args.dynamic_sampling_filter_path
            or args.partial_rollout
            or args.over_sampling_batch_size != args.rollout_batch_size
            or not args.custom_rm_path
            or args.custom_reward_post_process_path
        ):
            raise ValueError("Deferred scoring requires synchronous unfiltered group rewards without evaluation")
        return proposed

    def start_handoff(self, target, genrm):
        """Release only donor slots.

        Keep the receivers out of both live registries.
        """
        previous = self.current
        if (
            previous.genrm_defer
            or target.genrm_defer
            or previous.rollout_replicas == target.rollout_replicas
            or previous.router_policy != target.router_policy
            or previous.rollout_dp != target.rollout_dp
            or previous.genrm_dp != target.genrm_dp
        ):
            return False
        if self.manager.rollout_id + 2 >= self.manager.args.num_rollout:
            raise ValueError("Resize needs a transition rollout and a subsequent rollout for publication")
        started = time.monotonic()
        growing_policy = target.rollout_replicas > previous.rollout_replicas
        if growing_policy:
            self._resize_genrm(target, genrm)
        else:
            self._resize_rollout(target)
        self.timings = {"release_seconds": time.monotonic() - started}
        self.handoff = Handoff(target, genrm, growing_policy)
        return True

    def _warm_idle_nodes(self):
        import ray

        h = self.handoff
        if not h.growing_policy:
            ray.get(h.genrm.prewarm_judges.remote(self.manager.pg[0].id, self.manager.pg[1], h.target))
            return
        # Do not mutate the active engine list, args or init records used by health probes.
        shadow = copy.copy(self.group)
        shadow.args = copy.copy(self.manager.args)
        shadow.args.rollout_num_gpus = h.target.rollout_replicas * shadow.args.rollout_num_gpus_per_engine
        shadow.args.genrm_num_gpus = h.target.genrm_replicas * shadow.args.genrm_num_gpus_per_engine
        shadow.skip_router_registration = True
        shadow.engine_init_records = {}
        shadow.all_engines = [None] * h.target.rollout_replicas
        slots = list(range(len(self.group.all_engines), h.target.rollout_replicas))
        try:
            refs, _ = shadow.start_engines(slots=slots)
            ray.get(refs, timeout=shadow.args.rollout_engine_init_timeout)
            ray.get([shadow.all_engines[i].release_memory_occupation.remote() for i in slots], timeout=300)
            self._standby_group = shadow
        except Exception:
            retire_slots(shadow.all_engines, slots)
            raise

    async def generate_during_handoff(self, generate, rollout_id):
        """Join the parked engines before the existing peer barrier permits
        Actor wake."""
        h = self.handoff
        h.transition_id = rollout_id
        started = time.monotonic()

        def warm():
            try:
                self._warm_idle_nodes()
            except UnconfirmedShutdown:
                raise
            except Exception as error:
                logger.exception("Prewarm failed, restoring split at next weight sync")
                h.error = error
            self.timings["prewarm_seconds"] = time.monotonic() - started

        task = asyncio.create_task(asyncio.to_thread(warm))
        try:
            result = await asyncio.to_thread(generate, rollout_id)
        finally:
            sampled = time.monotonic()
            await asyncio.shield(task)
        self.timings["sampling_seconds"] = sampled - started
        self.timings["wait_after_sampling_seconds"] = time.monotonic() - sampled
        h.ready = True
        logger.info("Pool transition rollout %s parked: %s", rollout_id, self.timings)
        return result

    def discard_standby(self) -> None:
        if self._standby_group is not None:
            engines = self._standby_group.all_engines
            retire_slots(engines, range(len(engines)))
            self._standby_group = None

    def switch(self, target, genrm):
        if self.handoff and self.handoff.target != target:
            self.discard_standby()
        # Use live sizes also during recovery from a partially completed handoff.
        started = time.monotonic()
        logger.info("Colocate pool switching to %s after rollout %s", target, self.manager.rollout_id)
        if target.rollout_replicas >= len(self.group.all_engines):
            self._resize_genrm(target, genrm)
            self._resize_rollout(target)
        else:
            self._resize_rollout(target)
            self._resize_genrm(target, genrm)
        self.manager.args._pool_defer_genrm = target.genrm_defer
        self.manager._pool_genrm = genrm if target.genrm_defer else None
        self.current = target
        if self.handoff is None:
            self.timings = {}
        else:
            self.timings["transition_rollout_id"] = self.handoff.transition_id
            self.handoff = None
        self.timings["switch_seconds"] = time.monotonic() - started
        logger.info("Colocate pool ready for full weight sync: %s, %s", target, self.timings)

    def _resize_genrm(self, target, genrm):
        import ray
        from ray import serve

        changed = ray.get(genrm.resize_offloaded_pool.remote(self.manager.pg[0].id, self.manager.pg[1], target))
        if changed:
            serve.get_app_handle("genrm").invalidate_engine_cache.remote().result(timeout_s=60)

    def _resize_rollout(self, target):
        import ray

        group = self.group
        args = self.manager.args
        count = target.rollout_replicas
        engines = group.all_engines
        dp_changed = args.sglang_attn_dp_size != target.rollout_dp
        if dp_changed or count != len(engines) or None in engines:
            self.reconnect = True
            cut = 0 if dp_changed else count
            retired = set(range(cut, len(engines)))
            retire_slots(engines, retired)
            for slot in retired:
                group.engine_init_records.pop(slot, None)
            del engines[cut:]
            engines.extend([None] * (count - len(engines)))
            args.rollout_num_gpus = count * args.rollout_num_gpus_per_engine
            args.genrm_num_gpus = target.genrm_replicas * args.genrm_num_gpus_per_engine
            args.sglang_attn_dp_size = target.rollout_dp
            args.sglang_enable_dp_attention = target.rollout_dp > 1
            args.router_dp_aware = args.sglang_enable_dp_attention
            if self._standby_group is not None:
                parked = self._standby_group
                for slot, engine in enumerate(parked.all_engines):
                    if engine is not None:
                        engines[slot] = engine
                        group.engine_init_records[slot] = parked.engine_init_records[slot]
                self._standby_group = None
            missing = [i for i, engine in enumerate(engines) if engine is None]
            if missing:
                try:
                    # The replacement router registers all endpoints atomically.
                    group.skip_router_registration = True
                    try:
                        refs, _ = group.start_engines(slots=missing)
                    finally:
                        group.skip_router_registration = False
                    ray.get(refs, timeout=args.rollout_engine_init_timeout)
                    ray.get([engines[i].release_memory_occupation.remote() for i in missing], timeout=300)
                except Exception:
                    retire_slots(engines, missing)
                    raise
            self.manager._next_engine_rank = count
        if router_routing_policies(args)[0] != target.router_policy or self.reconnect or self._router_dirty:
            self._replace_router(target.router_policy)
        # Shrink before the transition batch. Parked replicas only count once routed.
        run(self.dispatch.resize(args.sglang_server_concurrency * len(engines)))

    def _replace_router(self, policy):
        import ray

        from relax.distributed.ray import rollout

        args = self.manager.args
        urls = ray.get([e.get_url.remote() for e in self.group.engines], timeout=30)
        # Keep the endpoint pinned for engine registration, replay and proxy clients.
        candidate = copy.copy(args)
        candidate.sglang_router_policy = policy
        candidate.sglang_router_ip = None
        self._router_dirty = True
        owned = self.manager._recovery_router_processes
        others = tuple(p for p in rollout._get_launched_router_processes() if p not in owned)
        rollout._rollback_rollout_startup([], others)
        try:
            endpoint = rollout._start_router(candidate, initial_worker_urls=urls)
            if endpoint != (args.sglang_router_ip, args.sglang_router_port):
                raise RuntimeError("Router endpoint changed")
            self._check_workers(endpoint, urls, args.sglang_attn_dp_size)
        finally:
            owned[:] = [p for p in rollout._get_launched_router_processes() if p not in others]
        args.sglang_router_policy = policy
        self._router_dirty = False

    @staticmethod
    def _check_workers(endpoint, urls, dp):
        import httpx

        expected = {url.rstrip("/") for url in urls}
        if dp > 1:
            expected = {f"{url}@{rank}" for url in expected for rank in range(dp)}
        deadline = time.monotonic() + 90
        with httpx.Client(trust_env=False, timeout=5) as client:
            while time.monotonic() < deadline:
                try:
                    response = client.get(f"http://{endpoint[0]}:{endpoint[1]}/workers")
                    response.raise_for_status()
                    workers = response.json()["workers"]
                    if len(workers) == len(expected) and {w["url"].rstrip("/") for w in workers} == expected:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(1)
        raise RuntimeError("Router did not register the requested rollout workers")


def prewarm_judges(manager: Any, pg_id: Any, bundles: list, target: Layout) -> None:
    import ray

    rollout = target.rollout_replicas * manager.args.rollout_num_gpus_per_engine
    genrm = target.genrm_replicas * manager.args.genrm_num_gpus_per_engine
    count = target.genrm_replicas - len(manager.all_engines)
    if (
        update_directory(manager.args) is None
        or count <= 0
        or not manager._onloaded
        or target.genrm_defer
        or getattr(manager, "_standby", None) is not None
        or manager.pg[0].id != pg_id
        or list(manager.pg[1]) != list(bundles)
        or rollout + genrm != len(bundles)
        or manager.args.rollout_num_gpus != rollout + count * manager.num_gpu_per_engine
    ):
        raise RuntimeError("GenRM prewarm does not match the released prefix")
    shadow = copy.copy(manager)
    shadow.args = copy.copy(manager.args)
    shadow.args.rollout_num_gpus = rollout
    shadow.args.genrm_num_gpus = genrm
    shadow._engine_placements = {}
    shadow._engine_addr_and_ports = {}
    shadow.all_engines = [None] * count
    slots = list(range(count))
    try:
        shadow._init_engines(slots, cleanup_on_failure=False)
        ray.get([engine.release_memory_occupation.remote() for engine in shadow.all_engines], timeout=300)
    except Exception:
        retire_slots(shadow.all_engines, slots)
        raise
    manager._standby = (target, shadow)


def discard_standby_judges(manager: Any) -> None:
    if getattr(manager, "_standby", None) is not None:
        _, shadow = manager._standby
        retire_slots(shadow.all_engines, range(len(shadow.all_engines)))
        manager._standby = None


def resize_offloaded_pool(manager: Any, pg_id: Any, bundles: list, target: Layout) -> bool:
    import ray

    rollout = target.rollout_replicas * manager.args.rollout_num_gpus_per_engine
    genrm = target.genrm_replicas * manager.args.genrm_num_gpus_per_engine
    if (
        update_directory(manager.args) is None
        or manager._onloaded
        or manager.bundle_offset
        or manager.nodes_per_engine != 1
        or manager.num_gpu_per_engine != manager.args.genrm_num_gpus_per_engine
        or manager.pg[0].id != pg_id
        or list(manager.pg[1]) != list(bundles)
        or genrm + (0 if target.genrm_defer else rollout) != len(bundles)
        or (target.genrm_defer and rollout != genrm)
    ):
        raise RuntimeError("Expected an idle, offloaded GenRM on the same GPU pool")
    if getattr(manager, "_standby", None) is not None and manager._standby[0] != target:
        discard_standby_judges(manager)
    count = target.genrm_replicas
    size = len(manager.all_engines)
    config = manager.args.genrm_engine_config
    rebuild = config.get("attn_dp_size", 1) != target.genrm_dp
    if not rebuild and count == size and all(e is not None for e in manager.all_engines):
        return False
    keep = 0 if rebuild else min(size, count)
    retire_slots(manager.all_engines, range(size - keep))
    manager.all_engines = [None] * (count - keep) + manager.all_engines[size - keep :]
    for attr in ("_engine_placements", "_engine_addr_and_ports"):
        old = getattr(manager, attr)
        setattr(manager, attr, {k + count - size: v for k, v in old.items() if k >= size - keep})
    manager.args.rollout_num_gpus = rollout
    manager.args.genrm_num_gpus = genrm
    manager.args._pool_defer_genrm = manager.args._genrm_colocate_with_rollout = target.genrm_defer
    manager.args.genrm_engine_config = dict(config, attn_dp_size=target.genrm_dp)
    if getattr(manager, "_standby", None) is not None:
        expected, shadow = manager._standby
        if expected != target or count - keep != len(shadow.all_engines):
            raise RuntimeError("Unexpected GenRM standby layout")
        manager.all_engines[: count - keep] = shadow.all_engines
        manager._engine_placements.update(shadow._engine_placements)
        manager._engine_addr_and_ports.update(shadow._engine_addr_and_ports)
        manager._standby = None
    missing = [i for i, e in enumerate(manager.all_engines) if e is None]
    try:
        manager.num_new_engines = manager._init_engines(missing, cleanup_on_failure=False)
        ray.get([manager.all_engines[i].release_memory_occupation.remote() for i in missing], timeout=300)
    except Exception:
        retire_slots(manager.all_engines, missing)
        raise
    return True
