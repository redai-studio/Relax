# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Change the width of a fixed SGLang rollout pool at weight-update
boundaries."""

import asyncio
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx
import ray
import sglang_router
from packaging.version import parse
from ray.util.placement_group import placement_group_table

from relax.backends.sglang.admin_auth import get_engine_admin_headers
from relax.core.node_group_affinity import elastic_rollout_enabled
from relax.distributed.settlement import UnsafeInferenceError, wait_all
from relax.engine.rollout.dispatch import RolloutDispatchGate
from relax.hot_tune import operators
from relax.utils.async_utils import get_async_loop
from relax.utils.http_utils import _wrap_ipv6
from relax.utils.logging_utils import get_logger

from . import engine_group_size, shares_rollout_gpus, uses_weight_sync
from .sync import SyncAction
from .targets import ENGINE_FIELDS, GDN_TARGET, SCHEDULER_FIELDS, effective_engine_value


if TYPE_CHECKING:
    from relax.distributed.ray.rollout import EngineGroup, RolloutManager

logger = get_logger(__name__)
_MAX_PROBE_PROBABILITY_DELTA = 0.03
_MAX_PROBE_LOGPROB_DELTA = 0.25
_PROBE_NEAR_TIE = 0.05


def validate_parallelism(args: Any, pg: tuple) -> str | None:
    """Validate native dispatch and report why engine updates are unavailable."""
    settings = args._hot_tune
    if (
        args.rollout_function_path != "relax.engine.rollout.sglang_rollout.generate_rollout"
        or not args.rollout_global_dataset
    ):
        raise ValueError("Rollout updates require native SGLang generate_rollout with rollout_global_dataset")
    for field in ("debug_train_only", "use_agentic_rollout", "use_distributed_post", "custom_generate_function_path"):
        if getattr(args, field, None):
            raise ValueError(
                f"Rollout dispatch cannot control native HTTP concurrency with {field}={getattr(args, field)!r}"
            )
    if elastic_rollout_enabled(args):
        raise ValueError("Rollout dispatch requires a fixed replica count")
    incompatible = (
        "sglang_config",
        "prefill_num_servers",
        "rollout_external",
        "rollout_engine_class_path",
        "sglang_router_ip",
        "use_fault_tolerance",
    )
    if not settings.maintenance_id:
        incompatible += ("inference_recovery",)
    for field in incompatible:
        if getattr(args, field, None):
            raise ValueError(
                f"Rollout dispatch needs one managed, fixed engine pool to abort requests ({field} enabled)"
            )

    reason = _engine_update_blocker(args)
    if reason and settings.scheduler_updates:
        raise ValueError(f"Requested Rollout engine updates are unavailable: {reason}")
    return reason


def _engine_update_blocker(args: Any) -> str | None:
    settings = args._hot_tune
    if settings.mode == "runtime" and not settings.running_capacity:
        return "Runtime engine updates require a preallocated request pool"
    fixed_methods = operators.enabled(args, "rollout")
    colocated = shares_rollout_gpus(args)
    if colocated:
        if getattr(args, "debug_rollout_only", False) or args.train_backend != "megatron":
            return "colocated method updates require a Megatron training actor"
        if not (fixed_methods or settings.running_capacity):
            return "colocated engines require fixed methods or a reserved scheduler pool before generation"
    elif not uses_weight_sync(args) or (getattr(args, "colocate", False) and not args.hybrid):
        return "engine replacement requires a dedicated Megatron rollout weight-sync boundary"
    if (
        args.rollout_num_gpus_per_engine <= 0
        or args.rollout_num_gpus <= 0
        or args.rollout_num_gpus % args.rollout_num_gpus_per_engine
    ):
        return "engine updates require a whole number of GPU replicas"
    algorithm = getattr(args, "sglang_speculative_algorithm", None)
    # One scheduler controls admission upstream of both EAGLE workers. Keep their pools and graphs fixed.
    if algorithm and not (algorithm == "EAGLE" and settings.running_capacity):
        return f"sglang_speculative_algorithm={algorithm} requires coordinated draft and target engine updates"
    incompatible = ("use_opd", "use_critic", "router_dp_aware", "sglang_api_key")
    incompatible += ("_genrm_instances_resolved",) if colocated else ("offload_rollout", "offload_train")
    for field in incompatible:
        if getattr(args, field, None):
            return f"engine updates do not coordinate {field}"
    if args.lora_rank > 0:
        return "engine updates do not coordinate LoRA publication"
    if args.eval_interval is not None:
        return "engine updates cannot drain evaluation requests"
    if parse(sglang_router.__version__) < parse("0.3.0"):
        return "Rollout engine updates need the SGLang router worker API"
    if getattr(args, "sglang_enable_dp_attention", False) or any(
        getattr(args, f"sglang_{axis}_size", 1) != 1 for axis in ("pp", "dp", "ep")
    ):
        return "Rollout engine updates currently coordinate one scheduler TP group per replica"
    if fixed_methods:
        if args.sglang_cuda_graph_backend_prefill != "disabled":
            raise ValueError("Rollout method updates require fixed engines with eager prefill")
        return None
    if settings.running_capacity:
        limit = args.sglang_max_running_requests or 0
        # A committed engine rebuild may have grown the pool beyond the original reservation.
        replay_rebuild = not (colocated or algorithm) and getattr(args, "_resume_rollout_updates", False)
        if limit <= 0 or (limit > settings.running_capacity and not replay_rebuild):
            raise ValueError(
                f"Expected a positive initial limit within running_capacity={settings.running_capacity}, got {limit}"
            )
    if settings.rollout_target == GDN_TARGET:
        if args.sglang_cuda_graph_backend_prefill != "disabled" or args.sglang_disable_decode_cuda_graph:
            raise ValueError("Rollout GDN updates require eager prefill and decode CUDA Graphs")
    return None


def placement_slots(pg: tuple, total: int) -> list[tuple[str, int]]:
    placement, bundles, physical = pg
    nodes = placement_group_table(placement)["bundles_to_node_id"]
    slots = [(nodes[bundle], int(gpu)) for bundle, gpu in zip(bundles[:total], physical[:total], strict=True)]
    if len(slots) != total or len(set(slots)) != total:
        raise ValueError("Incomplete or overlapping Rollout GPU placement")
    return slots


def fits_engines(slots: list[tuple[str, int]], width: int) -> bool:
    """Each replacement engine needs a contiguous block on one node."""
    return len(slots) % width == 0 and all(
        slots[i] == (slots[i - 1][0], slots[i - 1][1] + 1) for i in range(len(slots)) if i % width
    )


def placement_widths(pg: tuple, total: int, per_node: int) -> list[int]:
    slots = placement_slots(pg, total)
    return [width for width in range(1, min(per_node, total) + 1) if fits_engines(slots, width)]


async def _settled(refs: list, timeout: float) -> list:
    results = await asyncio.wait_for(asyncio.gather(*refs, return_exceptions=True), timeout)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


def _probe_scores_match(before: float, after: float) -> bool:
    return (
        abs(before - after) <= _MAX_PROBE_LOGPROB_DELTA
        and abs(math.exp(before) - math.exp(after)) <= _MAX_PROBE_PROBABILITY_DELTA
    )


def compare_probes(reference: dict, candidate: dict) -> float:
    """Check the same fixed tokens, including when greedy tokens are tied."""
    fixed_deltas = [abs(before - after) for before, after in zip(reference["input"], candidate["input"], strict=True)]
    if any(
        not _probe_scores_match(before, after)
        for before, after in zip(reference["input"], candidate["input"], strict=True)
    ):
        raise ValueError(f"Fixed-token logprobs diverged (max delta={max(fixed_deltas):.4f})")

    for position, ((before, old_id), (after, new_id)) in enumerate(
        zip(reference["output"], candidate["output"], strict=True)
    ):
        if old_id == new_id and _probe_scores_match(before, after):
            continue
        if old_id != new_id:
            old_top, new_top = reference["top"][position], candidate["top"][position]
            if (
                new_id in old_top
                and old_id in new_top
                and 0 <= before - old_top[new_id] <= _PROBE_NEAR_TIE
                and 0 <= after - new_top[old_id] <= _PROBE_NEAR_TIE
            ):
                # Subsequent tokens now have different contexts.
                break
        raise ValueError(
            f"Decode probe diverged at position {position} ({old_id}/{new_id}, logp {before:.4f}/{after:.4f})"
        )
    return max(fixed_deltas)


@contextmanager
def _recheck_canary(rank: int) -> Iterator[None]:
    """An unreadable active replica cannot be treated as a recovered promotion."""
    try:
        yield
    except UnsafeInferenceError:
        raise
    except Exception as error:
        raise UnsafeInferenceError(f"Cannot verify DP {rank} canary. Keep rollout paused") from error


@dataclass(frozen=True)
class CanaryBatch:
    ranks: list[int]
    previous: dict | str
    promote: bool

    def selects(self, rank: int) -> bool:
        return (rank in self.ranks) != self.promote


class RolloutParallelism:
    """Own the requested layout and the set of workers awaiting publication."""

    def __init__(self, manager: "RolloutManager", shadow: list[int]) -> None:
        self.manager = manager
        server = manager.server
        if server is None or not server.engines:
            raise RuntimeError("Rollout dispatch requires at least one active replica")
        self.server = server
        self.overrides = {}
        if not getattr(manager.args, "_rollout_engine_blocker", None):
            if not server.router_ip or not server.router_port:
                raise RuntimeError("TP switching requires a managed SGLang router")
            self.router_url = f"http://{_wrap_ipv6(server.router_ip)}:{server.router_port}"
            self.overrides = dict(self.server.engine_groups[0].sglang_overrides)
            self.next_overrides = self.overrides
        self.shadow = shadow
        self.concurrency = manager.args.sglang_server_concurrency
        self.dispatch = RolloutDispatchGate(self.concurrency * len(self.server.engines))
        self.generation_loop = get_async_loop().loop
        self.revision = 0
        self.status = "idle"
        self.source = manager.args.rollout_num_gpus_per_engine
        self.target = self.source
        self.error: str | None = None
        self.receipts: list[dict] = []
        self.timings: list[dict] = []
        self.dispatch_closed_at: float | None = None
        self.sync_started_at: float | None = None
        self.staged: list[EngineGroup] = []
        self.port_cursors: dict[str, int] = {}

        self.drain_timeout = 300.0
        settings = manager.args._hot_tune
        self.running_capacity = settings.running_capacity
        self.scheduler_overrides = dict(getattr(manager.args, "_rollout_scheduler_overrides", {}))
        self.directory = settings.rollout
        self.operator_digest: str | None = "native" if operators.enabled(manager.args, "rollout") else None
        if settings.rollout_target == GDN_TARGET:
            from .sglang_gdn import BASELINE_DIGEST

            self.operator_digest = BASELINE_DIGEST

    def layout(self) -> list[dict]:
        return [
            {"gpu_offset": group.gpu_offset, "tp": group.num_gpus_per_engine, "replicas": len(group.engines)}
            for group in self.server.engine_groups
            if group not in self.staged
        ]

    @property
    def chunk_capacity(self) -> int | None:
        return self.overrides.get(
            "chunked_prefill_size", getattr(self.manager.args, "sglang_chunked_prefill_size", None)
        )

    def engine_settings(self, fields: dict) -> dict:
        values = {
            field: self.overrides.get(field, getattr(self.manager.args, f"sglang_{field}", None)) for field in fields
        }
        # A replay ceiling is independent of the launch-time capture configuration.
        if "cuda_graph_max_bs_decode" in fields and self.can_update_scheduler(fields):
            values["cuda_graph_max_bs_decode"] = None
        values.update({k: v for k, v in self.scheduler_overrides.items() if k in fields})
        return values

    async def resize_dispatch(self, concurrency: int) -> None:
        await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(
                self.dispatch.resize(concurrency * len(self.server.engines)), self.generation_loop
            )
        )
        self.concurrency = concurrency

    def schedule(
        self, target: int, *, revision: int, engine_settings: dict | None = None, restore: dict | None = None
    ) -> None:
        if self.status in ("pending", "switching", "restoring", "unsafe"):
            raise ValueError("TP layout change is already in progress or unsafe")
        if target != self.source or engine_settings is not None:
            self.original = [
                (group.gpu_offset, len(group.engines), group.num_gpus_per_engine, dict(group.sglang_overrides))
                for group in self.server.engine_groups
            ]
            self.target = target
            changes = engine_settings or {}
            self.next_scheduler_overrides = {k: v for k, v in self.scheduler_overrides.items() if k not in changes}
            if restore is not None:
                # Undo both the launch allocation and any in-place changes over it.
                self.next_scheduler_overrides = restore.get("_rollout_scheduler_overrides", {})
                launch = restore.get("_rollout_engine_overrides", {})
                changes = {
                    key: launch.get(key) if key in self.next_scheduler_overrides else value
                    for key, value in changes.items()
                }
            self.next_overrides = self.overrides | changes
            self.next_overrides = {name: value for name, value in self.next_overrides.items() if value is not None}
            self.revision = revision
            self.status = "pending"
            self.error = None
            self.receipts = []
            self.timings = []

    def _record_timing(self, phase: str, started: float, *, completed: bool = True) -> None:
        record = {
            "phase": phase,
            "seconds": time.monotonic() - started,
            "completed": completed,
            "restoring": self.status == "restoring",
        }
        self.timings.append(record)
        logger.info("Rollout TP timing revision=%d %s", self.revision, record)

    @contextmanager
    def _timed(self, phase: str) -> Iterator[None]:
        started = time.monotonic()
        completed = False
        try:
            yield
            completed = True
        finally:
            self._record_timing(phase, started, completed=completed)

    async def _pause(self) -> None:
        if self.dispatch_closed_at is None:
            self.dispatch_closed_at = time.monotonic()
        with self._timed("drain"):
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(self.dispatch.pause(self.drain_timeout), self.generation_loop)
            )

    async def _resume(self) -> None:
        await self.resize_dispatch(self.concurrency)
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self.dispatch.resume(), self.generation_loop))
        if self.dispatch_closed_at is not None:
            self._record_timing("dispatch_closed", self.dispatch_closed_at)
            self.dispatch_closed_at = None

    async def _router_workers(self, client: httpx.AsyncClient) -> dict:
        response = await client.get(f"{self.router_url}/workers")
        response.raise_for_status()
        return {worker["url"].rstrip("/"): worker for worker in response.json()["workers"]}

    def scheduler_fields(self) -> list[str]:
        if not self.running_capacity:
            return []
        if self.manager.args._hot_tune.mode == "runtime":
            return ["max_running_requests"]
        fields = list(SCHEDULER_FIELDS)
        if not self.chunk_capacity or self.chunk_capacity < 0:
            fields.remove("chunked_prefill_size")
        if getattr(self.manager.args, "sglang_enable_priority_scheduling", False) or getattr(
            self.manager.args, "sglang_schedule_policy", None
        ) not in (None, "fcfs", "lpm"):
            fields.remove("schedule_policy")
        if getattr(self.manager.args, "sglang_disable_decode_cuda_graph", False):
            fields.remove("cuda_graph_max_bs_decode")
        return fields

    def can_update_scheduler(self, settings: dict) -> bool:
        if not settings.keys() <= set(self.scheduler_fields()):
            return False
        if (
            "max_running_requests" in settings
            and not 0 < (settings["max_running_requests"] or 0) <= self.running_capacity
        ):
            return False
        if (
            "chunked_prefill_size" in settings
            and not 0 < (settings["chunked_prefill_size"] or 0) <= self.chunk_capacity
        ):
            return False
        return True

    async def update_scheduler(
        self, settings: dict, batch: CanaryBatch | None = None
    ) -> tuple[list[dict], str | None]:
        from .sglang_limits import set_scheduler

        self.timings.clear()
        try:
            await self._pause()
        except TimeoutError as error:
            await self._resume()
            return [], f"Could not drain rollout for scheduler update: {error}"

        evidence = []
        touched = []
        async with httpx.AsyncClient(timeout=10, trust_env=False) as client:

            async def read(endpoint: str) -> dict:
                response = await client.get(f"{endpoint}/server_info")
                response.raise_for_status()
                (scheduler,) = response.json()["internal_states"]
                limit = scheduler["effective_max_running_requests_per_dp"]
                actual = scheduler.get("relax_autotune_settings", {"max_running_requests": limit})
                return {
                    "capacity": scheduler["relax_autotune_running_capacity"],
                    "capture_batches": scheduler["relax_autotune_capture_bs"],
                    "limit": limit,
                    "settings": {key: actual[key] for key in settings},
                    "initial": scheduler.get("relax_autotune_initial", {}),
                }

            def matches(report: dict, expected: dict) -> bool:
                if "max_running_requests" in expected and report["limit"] != expected["max_running_requests"]:
                    return False
                return all(
                    report["settings"][k] == (v if v is not None else report["initial"][k])
                    for k, v in expected.items()
                )

            async def change(endpoint, values):
                await set_scheduler(
                    client,
                    endpoint,
                    values,
                    directory=self.directory,
                    headers=get_engine_admin_headers(self.manager.args),
                )

            try:
                engines = self.server.engines
                if batch and batch.promote:
                    for rank in batch.ranks:
                        with _recheck_canary(rank):
                            endpoint = await asyncio.wait_for(engines[rank].get_url.remote(), 5)
                            if not matches(await read(endpoint), settings):
                                raise UnsafeInferenceError(f"DP {rank} no longer has the canary settings")
                for rank, engine in enumerate(engines):
                    if batch and not batch.selects(rank):
                        continue
                    endpoint = await asyncio.wait_for(engine.get_url.remote(), 5)
                    prior = await read(endpoint)
                    if batch and not matches(prior, batch.previous):
                        raise UnsafeInferenceError(f"DP {rank} scheduler settings drifted from the active revision")
                    if settings.get("max_running_requests", 0) > prior["capacity"]:
                        raise ValueError("The effective scheduler request pool is smaller than the candidate limit")
                    limit = settings.get("cuda_graph_max_bs_decode")
                    if limit is not None and limit not in prior["capture_batches"]:
                        raise ValueError(f"DP {rank} cannot replay batch {limit}, captured {prior['capture_batches']}")
                    touched.append((endpoint, prior))
                    await change(endpoint, settings)
                    current = await read(endpoint)
                    if (
                        not matches(current, settings)
                        or current["capacity"] != prior["capacity"]
                        or current["limit"] != settings.get("max_running_requests", prior["limit"])
                        or current["capture_batches"] != prior["capture_batches"]
                    ):
                        raise ValueError("Scheduler reported different settings, request pool or graph coverage")
                    evidence.append({"dp_rank": rank, **current})
            except UnsafeInferenceError:
                raise
            except Exception as error:
                for endpoint, prior in reversed(touched):
                    try:
                        await change(endpoint, prior["settings"])
                        if await read(endpoint) != prior:
                            raise ValueError("Scheduler settings changed")
                    except Exception as recovery:
                        raise UnsafeInferenceError("Unable to verify restored scheduler settings") from recovery
                await self._resume()
                return evidence, f"{type(error).__name__}: {error}"

        if not batch or batch.promote:
            for key, value in settings.items():
                if key == "max_running_requests":
                    self.overrides[key] = value
                    for group in self.server.engine_groups:
                        group.sglang_overrides[key] = value
                elif value is None:
                    self.scheduler_overrides.pop(key, None)
                else:
                    self.scheduler_overrides[key] = value
            self.manager.args._rollout_scheduler_overrides = self.scheduler_overrides
        await self._resume()
        return evidence, None

    async def update_operator(self, digest: str, batch: CanaryBatch | None = None) -> tuple[list[dict], str | None]:
        methods = operators.enabled(self.manager.args, "rollout")
        if methods:
            from .sglang_methods import read_operator, set_operator
        else:
            from .sglang_gdn import read_operator, set_operator

        try:
            await self._pause()
        except TimeoutError as error:
            await self._resume()
            return [], f"Could not drain rollout for operator update: {error}"

        evidence = []
        touched = []
        async with httpx.AsyncClient(timeout=90, trust_env=False) as client:

            async def read(endpoint: str) -> dict:
                response = await client.get(f"{endpoint}/server_info")
                response.raise_for_status()
                return read_operator(response.json())

            try:
                replicas = [(group, engine) for group in self.server.engine_groups for engine in group.engines]
                if batch and batch.promote:
                    for rank in batch.ranks:
                        with _recheck_canary(rank):
                            _, engine = replicas[rank]
                            endpoint = await asyncio.wait_for(engine.get_url.remote(), 5)
                            current = await read(endpoint)
                            if current["digest"] != digest:
                                raise UnsafeInferenceError(f"DP {rank} no longer has the canary operator")
                            if methods and (current["output_check_failed"] or not current["executed"]):
                                raise UnsafeInferenceError(
                                    f"DP {rank} failed canary execution checks. Keep rollout paused"
                                )
                for rank, (group, engine) in enumerate(replicas):
                    if batch and not batch.selects(rank):
                        continue
                    weight = str(await asyncio.wait_for(engine.get_weight_version.remote(), 5))
                    started = time.monotonic()
                    endpoint, baseline = await self._probe(client, engine, group, weight)
                    baseline_seconds = time.monotonic() - started
                    prior = await read(endpoint)
                    if prior["digest"] != (batch.previous if batch else self.operator_digest):
                        raise UnsafeInferenceError("Scheduler drifted from the active rollout revision")
                    batches = prior.get("decode_graph_batches", []) if methods else []
                    reference = {
                        size: await self._generate_probe(client, endpoint, weight, size)
                        for size in batches
                        if size > 1
                    }
                    touched.append((endpoint, prior))
                    await set_operator(
                        client,
                        endpoint,
                        digest,
                        directory=self.directory,
                        headers=get_engine_admin_headers(self.manager.args),
                    )
                    current = await read(endpoint)
                    if (
                        current["digest"] != digest
                        or current["pid"] != prior["pid"]
                        or current.get("tp_pids") != prior.get("tp_pids")
                        or current["epoch"] != prior["epoch"] + 1
                        or current["decode_graph_batches"] != prior["decode_graph_batches"]
                    ):
                        raise ValueError("Scheduler operator or captured graph coverage changed unexpectedly")
                    started = time.monotonic()
                    _, candidate = await self._probe(client, engine, group, weight)
                    delta = compare_probes(baseline, candidate)
                    for size, before in reference.items():
                        after = await self._generate_probe(client, endpoint, weight, size)
                        for left, right in zip(before, after, strict=True):
                            delta = max(delta, compare_probes(left, right))
                    candidate_seconds = time.monotonic() - started
                    if methods:
                        current = await read(endpoint)
                        if any(rank["replayed_batches"] != sorted(batches) for rank in current["tp_ranks"]):
                            raise ValueError("Not every captured decode batch was replayed on all TP ranks")
                    if methods and digest != "native":
                        if current["output_check_failed"]:
                            raise ValueError("Operator outputs diverged or candidate execution failed")
                        if not current.get("executed") or current["digest"] != digest:
                            raise ValueError("The probe did not exercise all updated methods")
                    evidence.append(
                        {
                            "dp_rank": rank,
                            "weight": weight,
                            "before": prior,
                            "after": current,
                            "delta": delta,
                            "baseline_seconds": baseline_seconds,
                            "candidate_seconds": candidate_seconds,
                        }
                    )
            except UnsafeInferenceError:
                raise
            except Exception as error:
                for endpoint, prior in reversed(touched):
                    try:
                        await set_operator(
                            client,
                            endpoint,
                            prior["digest"],
                            directory=self.directory,
                            headers=get_engine_admin_headers(self.manager.args),
                        )
                        restored = await read(endpoint)
                    except Exception as recovery:
                        raise UnsafeInferenceError(
                            "Scheduler rollback is unconfirmed. Keep rollout paused"
                        ) from recovery
                    if any(
                        restored.get(field) != prior.get(field)
                        for field in ("digest", "pid", "tp_pids", "decode_graph_batches")
                    ):
                        raise UnsafeInferenceError(
                            "Rollback could not verify the original scheduler binding"
                        ) from error
                await self._resume()
                return evidence, f"{type(error).__name__}: {error}"

        if not batch or batch.promote:
            self.operator_digest = digest
        await self._resume()
        return evidence, None

    async def _retire(self, groups: list["EngineGroup"]) -> None:
        workers = [(group, slot, engine) for group in groups for slot, engine in enumerate(group.engines) if engine]
        async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
            routes = await self._router_workers(client)
        ready = []
        for group, slot, engine in workers:
            record = group.engine_init_records.get(slot)
            if record is not None and record.router_url in routes:
                ready.append(engine)
        removed = await asyncio.to_thread(
            wait_all, [engine.unregister_from_router.remote(wait_for_removal=True, timeout=15) for engine in ready], 35
        )
        if not all(removed):
            raise RuntimeError("Router removal was not confirmed")
        await asyncio.to_thread(wait_all, [engine.flush_cache.remote(timeout_s=20) for engine in ready], 35)
        for group, slot, _engine in workers:
            record = group.engine_init_records.get(slot)
            if record is not None and not record.dcs_unregistered:
                if not await asyncio.to_thread(group.unregister_elastic_dcs, slot, record):
                    raise RuntimeError("DCS removal was not confirmed")
        await asyncio.to_thread(
            wait_all, [engine.shutdown_for_rollout_update.remote() for _, _, engine in workers], 35
        )
        for _, _, engine in workers:
            ray.kill(engine)
        self.server.engine_groups = [group for group in self.server.engine_groups if group not in groups]
        self.staged = []

    async def _start(self, layout: list[tuple[int, int, int, dict]]) -> None:
        from relax.distributed.ray.rollout import EngineGroup

        try:
            for offset, count, width, overrides in layout:
                group = EngineGroup(
                    args=self.manager.args,
                    pg=self.manager.pg,
                    all_engines=[None] * count,
                    num_gpus_per_engine=width,
                    num_new_engines=0,
                    gpu_offset=offset,
                    rank_offset=self.manager._reserve_engine_ranks(count),
                    router_ip=self.server.router_ip,
                    router_port=self.server.router_port,
                    sglang_overrides=overrides,
                    skip_router_registration=True,
                )
                self.staged.append(group)
                self.server.engine_groups = sorted(
                    [*self.server.engine_groups, group], key=lambda value: value.gpu_offset
                )
                _, self.port_cursors = await asyncio.to_thread(group.start_engines, self.port_cursors)
        finally:
            # A partially submitted start can still register in DCS. Settle all
            # started actors before the caller can reclaim their slots.
            refs = [
                record.value
                for group in self.staged
                for record in group.engine_init_records.values()
                if isinstance(record.value, ray.ObjectRef)
            ]
            timeout = self.manager.args.rollout_engine_init_timeout
            await asyncio.to_thread(wait_all, refs, timeout + 30)

    async def _restore(self, error: Exception) -> None:
        self.error = f"{type(error).__name__}: {error}"
        self.status = "restoring"

        logger.warning("Restoring rollout TP%d after switch failure: %s", self.source, self.error)
        await self._pause()
        with self._timed("retire"):
            await self._retire(list(self.server.engine_groups))
        with self._timed("engine_start"):
            self.manager.args._rollout_scheduler_overrides = self.scheduler_overrides
            await self._start(self.original)
        self.sync_started_at = time.monotonic()

    async def prepare(self) -> SyncAction:
        if self.status not in ("pending", "switching") or not self.manager.training_weight_updating:
            return SyncAction.COMPLETE
        groups = list(self.server.engine_groups)
        span = engine_group_size(self.manager.args, self.target)
        if self.source != self.target and all(len(g.engines) * g.num_gpus_per_engine == span for g in groups):
            retiring = [next(group for group in groups if group.num_gpus_per_engine != self.target)]
            offsets = [retiring[0].gpu_offset]
        else:
            retiring = groups
            start = min(group.gpu_offset for group in groups)
            offsets = range(start, start + self.manager.args.rollout_num_gpus, span)
        replacement = [(offset, span // self.target, self.target, self.next_overrides.copy()) for offset in offsets]
        try:
            await self._pause()
        except TimeoutError as error:
            if self.receipts:
                await self._restore(error)
                return SyncAction.PUBLISH
            self.error, self.status = "Timeout waiting for inference requests to finish", "failed"
            await self._resume()
            return SyncAction.COMPLETE

        self.status = "switching"
        try:
            with self._timed("retire"):
                await self._retire(retiring)
            if self.server.engine_groups:
                await self._resume()
            with self._timed("engine_start"):
                self.manager.args._rollout_scheduler_overrides = self.next_scheduler_overrides
                await self._start(replacement)
            await self._pause()
        except UnsafeInferenceError:
            raise
        except Exception as error:
            await self._restore(error)
        self.sync_started_at = time.monotonic()
        return SyncAction.PUBLISH

    def validate_engine_info(self, info: dict, width: int) -> None:
        if info["tp_size"] != width:
            raise RuntimeError(f"Rollout engine did not start with TP{width}")

    async def _probe(self, client: httpx.AsyncClient, engine: Any, group: "EngineGroup", weight: str) -> tuple:
        endpoint = await asyncio.wait_for(engine.get_url.remote(), 5)
        info = await client.get(f"{endpoint}/get_server_info")
        info.raise_for_status()
        server_info = info.json()
        self.validate_engine_info(server_info, group.num_gpus_per_engine)
        requested = {
            field: group.sglang_overrides[field] for field in ENGINE_FIELDS if field in group.sglang_overrides
        }
        effective = {field: effective_engine_value(server_info, field) for field in requested}
        if effective != requested:
            raise ValueError(f"Engine settings {effective} differ from requested {requested}")
        if self.running_capacity:
            (state,) = server_info["internal_states"]
            live = state["relax_autotune_settings"]
            expected = {
                k: v for k, v in requested.items() if k in SCHEDULER_FIELDS and k != "cuda_graph_max_bs_decode"
            }
            expected.update(self.manager.args._rollout_scheduler_overrides)
            # SGLang keeps the launch sentinel but reports disabled chunking as None.
            if "chunked_prefill_size" in expected and expected["chunked_prefill_size"] <= 0:
                expected["chunked_prefill_size"] = None
            actual = {k: live[k] for k in expected}
            if actual != expected:
                raise ValueError(f"Scheduler settings {actual} differ from requested {expected}")
            effective.update(actual)
        (probe,) = await self._generate_probe(client, endpoint, weight, 1)
        return endpoint, {**probe, "engine_settings": effective}

    async def _generate_probe(self, client: httpx.AsyncClient, endpoint: str, weight: str, size: int) -> list[dict]:
        response = await client.post(
            f"{endpoint}/generate",
            json={
                "input_ids": self.shadow if size == 1 else [self.shadow] * size,
                "sampling_params": {"temperature": 0, "min_new_tokens": 2, "max_new_tokens": 2},
                "return_logprob": True,
                "logprob_start_len": 0,
                "top_logprobs_num": 5,
            },
        )
        response.raise_for_status()
        data = response.json()
        rows = [data] if size == 1 else data
        if len(rows) != size:
            raise ValueError("Unexpected number of responses to the decode batch probe")
        return [self._probe_result(endpoint, weight, row["meta_info"]) for row in rows]

    def _probe_result(self, endpoint: str, weight: str, meta: dict) -> dict:
        if str(meta["weight_version"]) != weight:
            raise RuntimeError(f"{endpoint} generated with weight {meta['weight_version']!r}, expected {weight!r}")
        rows = meta["output_token_logprobs"]
        fixed = meta["input_token_logprobs"][1:]
        top = meta["output_top_logprobs"]
        if (
            len(rows) != 2
            or len(top) != len(rows)
            or [row[1] for row in fixed] != self.shadow[1:]
            or not all(math.isfinite(row[0]) and row[0] <= 0 for row in [*rows, *fixed])
        ):
            raise RuntimeError(
                f"{endpoint} returned invalid probe logprobs, finish_reason={meta.get('finish_reason')}"
            )
        return {
            "input": [row[0] for row in fixed],
            "output": [(value, token) for value, token, *_ in rows],
            "top": [{token: value for value, token, *_ in options} for options in top],
        }

    async def publish(self, weight: str, recipients: list[str]) -> SyncAction:
        if self.sync_started_at is not None:
            self._record_timing("weight_sync", self.sync_started_at)
            self.sync_started_at = None
        groups = [(group, engine) for group in self.server.engine_groups for engine in group.engines]
        ids = {engine._actor_id.hex() for _, engine in groups}
        try:
            if set(recipients) != ids:
                raise RuntimeError("Not every rollout actor received all stages of the new weights")
            async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
                with self._timed("probe"):
                    results = await _settled(
                        [self._probe(client, engine, group, weight) for group, engine in groups],
                        35,
                    )
                    reference = results[0][1]
                    probe_delta = max(compare_probes(reference, probe) for _, probe in results)
                pending = [
                    (engine, endpoint)
                    for (group, engine), (endpoint, _) in zip(groups, results, strict=True)
                    if group in self.staged
                ]
                with self._timed("router_publish"):
                    registered = await asyncio.to_thread(
                        wait_all, [engine.register_to_router.remote() for engine, _ in pending], 35
                    )
                    if not all(registered):
                        raise RuntimeError("Router rejected a new TP replica")
                    deadline = time.monotonic() + 30
                    while True:
                        routes = await self._router_workers(client)
                        if all(routes.get(endpoint, {}).get("is_healthy") is True for _, endpoint in pending):
                            break
                        if time.monotonic() >= deadline:
                            raise RuntimeError("New TP replicas did not become healthy in the Router")
                        await asyncio.sleep(0.25)
        except UnsafeInferenceError:
            raise
        except Exception as error:
            if self.status == "restoring":
                raise RuntimeError("Restored TP pool failed verification") from error
            await self._restore(error)
            return SyncAction.RESYNC_RESTORED

        self.receipts = [
            *self.receipts,
            {
                "weight": weight,
                "max_fixed_logprob_delta": probe_delta,
                "replicas": [
                    {
                        "actor_id": engine._actor_id.hex(),
                        "gpu_offset": group.gpu_offset,
                        "tp": group.num_gpus_per_engine,
                        "url": endpoint,
                        "engine_settings": probe["engine_settings"],
                    }
                    for (group, engine), (endpoint, probe) in zip(groups, results, strict=True)
                ],
            },
        ]
        logger.info(
            "Published rollout TP layout revision=%d weight=%s widths=%s",
            self.revision,
            weight,
            [group.num_gpus_per_engine for group, _ in groups],
        )
        self.staged = []
        await self._resume()
        if self.status == "restoring":
            self.status = "failed"
        elif all(group.num_gpus_per_engine == self.target for group, _ in groups):
            self.source = self.target
            self.overrides = self.next_overrides
            self.scheduler_overrides = self.next_scheduler_overrides
            self.status = "succeeded"
        return SyncAction.COMPLETE

    async def sync_failed(self) -> None:
        if self.status in ("switching", "restoring"):
            if self.sync_started_at is not None:
                self._record_timing("weight_sync", self.sync_started_at, completed=False)
                self.sync_started_at = None
            self.status = "unsafe"
            self.error = "Weight synchronization did not complete"
