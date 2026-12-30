# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Low-frequency replica snapshots during the active rollout window."""

import asyncio
from collections import Counter, defaultdict
from math import isfinite
from typing import Any

import httpx
import ray

from relax.core.node_group_affinity import genrm_elastic_enabled
from relax.utils.genrm_client import genrm_manager_names
from relax.utils.http_utils import router_worker_base_urls
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_GAUGES = ("num_queue_reqs", "num_running_reqs", "token_usage", "gen_throughput")
_SCRAPE_TIMEOUT = 5.0


def _parse_gauges(text: str) -> dict[str, float]:
    # Keep the import and Prometheus parsing off the request event loop.
    from relax.utils.autoscaler.metrics_collector import parse_prometheus_metrics

    return parse_prometheus_metrics(text)


class ReplicaMetrics:
    """Keep short-lived ranks out of metric names by numbering slots per
    step."""

    def __init__(self, args: Any, manager: Any = None) -> None:
        self.args = args
        self.managers = [manager] if manager is not None else []
        self.counts: dict[str, list[int]] = defaultdict(list)
        self.targets: list[int] = []
        self.slots: dict[str, dict[tuple[str, int | None], int]] = defaultdict(dict)
        self.details: dict[str, float] = {}
        self.gauges: dict[str, list[float]] = defaultdict(list)
        self.reported: Counter[str] = Counter()
        self.polls = 0
        self.stopped = False
        self._idle = asyncio.Event()
        self._idle.set()

    async def _discover(self, client: httpx.AsyncClient, role: str) -> list[dict]:
        if role == "rollout":
            router = f"http://{self.args.sglang_router_ip}:{self.args.sglang_router_port}"
            response = await client.get(f"{router}/workers")
            response.raise_for_status()
            urls = router_worker_base_urls(w["url"] for w in response.json()["workers"] if w.get("is_healthy", True))
            return [{"url": url} for url in sorted(urls)]
        if not self.managers:
            names = genrm_manager_names(self.args).values()
            self.managers = await asyncio.gather(*(asyncio.to_thread(ray.get_actor, name) for name in names))
        snapshots = await asyncio.gather(*(m.describe_genrm.remote() for m in self.managers))
        self.targets.append(sum(s.get("target_replicas", s["current_replicas"]) for s in snapshots))
        return [engine for s in snapshots for engine in sorted(s["engines"], key=lambda e: e["rank"])]

    async def _scrape(self, client: httpx.AsyncClient, role: str, engine: dict) -> None:
        url = engine["url"]
        slots = self.slots[role]
        # A replacement can bind its predecessor's address during this step.
        rank = engine.get("rank") if role == "genrm" and genrm_elastic_enabled(self.args) else None
        slot = slots.setdefault((url, rank), len(slots))
        prefix = f"perf_detail/{role}/engine_{slot}"
        if "rank" in engine:
            self.details[f"{prefix}/rank"] = engine["rank"]
            self.details[f"{prefix}/elastic"] = int(engine.get("elastic", False))
        if "inflight" in engine:
            self.gauges[f"{prefix}/inflight"].append(engine["inflight"])
        try:
            # Cap the full first GET at 3s, reserving 2s for a retry within the 5s scrape.
            response = await asyncio.wait_for(client.get(f"{url}/metrics"), timeout=0.6 * _SCRAPE_TIMEOUT)
        except (httpx.TransportError, asyncio.TimeoutError):
            # GET is idempotent. Never repeat the inventory/inflight sample.
            response = await client.get(f"{url}/metrics")
        response.raise_for_status()
        values = await asyncio.to_thread(_parse_gauges, response.text)
        reported = False
        for name in _GAUGES:
            value = values.get(f"sglang:{name}")
            if value is not None and isfinite(value) and value >= 0:
                self.gauges[f"{prefix}/{name}"].append(value)
                reported = True
        self.reported[role] += int(reported)

    async def _sample(self, client: httpx.AsyncClient, role: str) -> None:
        engines = await asyncio.wait_for(self._discover(client, role), timeout=2)
        self.counts[role].append(len(engines))
        results = await asyncio.gather(
            *(asyncio.wait_for(self._scrape(client, role, e), timeout=_SCRAPE_TIMEOUT) for e in engines),
            return_exceptions=True,
        )
        for engine, result in zip(engines, results, strict=True):
            if isinstance(result, Exception):
                logger.warning(
                    "Replica scrape failed role=%s rank=%s error=%s", role, engine.get("rank"), type(result).__name__
                )

    async def poll(self, client: httpx.AsyncClient) -> None:
        self.polls += 1
        roles = ("rollout", "genrm")
        self._idle.clear()
        try:
            results = await asyncio.gather(*(self._sample(client, role) for role in roles), return_exceptions=True)
        finally:
            self._idle.set()
        for role, result in zip(roles, results, strict=True):
            if isinstance(result, BaseException) and self.polls == 1:
                logger.warning("Replica discovery unavailable for %s: %s", role, result)

    async def finish(self) -> None:
        """Let the last in-flight scrape settle without waiting for the next poll."""
        self.stopped = True
        if not self._idle.is_set():
            try:
                await asyncio.wait_for(self._idle.wait(), timeout=1)
            except asyncio.TimeoutError:
                logger.warning("Replica sampling still in flight at the end of rollout")

    async def run(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=_SCRAPE_TIMEOUT, trust_env=False) as client:
                while not self.stopped:
                    await self.poll(client)
                    await asyncio.sleep(5)
        except Exception as error:
            logger.warning("Replica sampling stopped: %s", error)

    def metrics(self, requests: Counter[tuple[str, int | None]] | None = None) -> dict[str, float]:
        result = self.details.copy()
        for role in ("rollout", "genrm"):
            counts = self.counts[role]
            prefix = f"perf/{role}_replicas"
            result[f"{prefix}/observations"] = len(counts)
            if counts:
                result[f"{prefix}/min"] = min(counts)
                result[f"{prefix}/mean"] = sum(counts) / len(counts)
                result[f"{prefix}/max"] = max(counts)
                result[f"{prefix}/last"] = counts[-1]
                if sum(counts):
                    result[f"{prefix}/coverage"] = self.reported[role] / sum(counts)
        if self.targets:
            result["perf/genrm_replicas/target"] = self.targets[-1]
            result["perf/genrm_replicas/target_max"] = max(self.targets)
        for key, values in self.gauges.items():
            result[f"{key}/mean"] = sum(values) / len(values)
            if key.endswith(("/num_queue_reqs", "/num_running_reqs")):
                result[f"{key}/max"] = max(values)
        # A fixed pool reports only the router URL. Only elastic leases let
        # the caller attribute a dispatch to a specific physical replica.
        if requests is not None and not genrm_elastic_enabled(self.args):
            result["perf_detail/genrm/router/requests"] = sum(requests.values())
        elif requests is not None:
            slots = self.slots["genrm"]
            for key in requests:
                slots.setdefault(key, len(slots))
            for (url, rank), slot in slots.items():
                prefix = f"perf_detail/genrm/engine_{slot}"
                result[f"{prefix}/requests"] = requests[url, rank]
                if rank is not None:
                    result[f"{prefix}/rank"] = rank
        return result
