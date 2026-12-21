# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import time
from contextvars import ContextVar
from hashlib import blake2b

import httpx


class RouterCanary:
    """Choose one router for a prompt group on a fixed pool of SGLang
    workers."""

    def __init__(self, candidate_url: str, worker_urls: list[str]) -> None:
        self.candidate_url = candidate_url
        self.worker_urls = set(worker_urls)
        self.percent = 0

    def select(self, group_index: int) -> str | None:
        bucket = int.from_bytes(blake2b(str(group_index).encode(), digest_size=8).digest(), "big")
        return self.candidate_url if bucket * 100 < self.percent * (1 << 64) else None

    async def validate(self, primary_url: str, timeout: float = 30) -> None:
        deadline = time.monotonic() + timeout
        async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
            while True:
                try:
                    for url in (primary_url, self.candidate_url):
                        response = await client.get(f"{url}/workers")
                        response.raise_for_status()
                        workers = response.json()["workers"]
                        if {
                            worker["url"].rstrip("/") for worker in workers if worker.get("is_healthy")
                        } != self.worker_urls:
                            break
                    else:
                        return
                except httpx.HTTPError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Both routers must report the same healthy rollout workers")
                await asyncio.sleep(0.25)


rollout_router_canary: ContextVar[RouterCanary | None] = ContextVar("rollout_router_canary", default=None)
rollout_group_router: ContextVar[str | None] = ContextVar("rollout_group_router", default=None)
