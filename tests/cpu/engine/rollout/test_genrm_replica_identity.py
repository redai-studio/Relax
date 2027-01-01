# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from relax.distributed.ray.genrm_elastic import ElasticReplica, GenRMElasticPool
from relax.engine.rollout.replica_metrics import ReplicaMetrics
from relax.utils import genrm_metrics
from relax.utils.genrm_client import genrm_request_lease
from relax.utils.types import Sample


@pytest.mark.asyncio
async def test_genrm_replica_metrics_keep_ipv6_requests_and_inflight_together() -> None:
    pool = GenRMElasticPool(1, {0: ("2001:db8::1", 30000)})
    manager = Mock()
    manager.admit_genrm_request.remote = AsyncMock(side_effect=pool.admit)
    manager.finish_genrm_request.remote = AsyncMock(
        side_effect=lambda request_id, uncertain: pool.finish(request_id, uncertain=uncertain)
    )
    manager.describe_genrm.remote = AsyncMock(side_effect=pool.describe)
    sampler = ReplicaMetrics(Namespace(genrm_elastic=True), manager)

    def engine(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text="sglang:num_running_reqs 1\n")
        return httpx.Response(200, json={"meta_info": {"finish_reason": {"type": "stop"}}})

    with genrm_metrics.collect_step() as step, genrm_metrics.observe_reward(Sample(index=0), resumed=False):
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(engine), trust_env=False) as client,
            genrm_request_lease(manager, with_rank=True) as lease,
        ):
            request = genrm_metrics.begin_request(lease.url, lease.rank)
            assert request is not None
            await sampler._sample(client, "genrm")
            lease.dispatched = True
            response = await client.post(f"{lease.url}/generate", json={})
            response.raise_for_status()
            output = response.json()
            lease.observe_response(output)
            request.finish(output)
        data = sampler.metrics(step.request_counts())

    prefix = "perf_detail/genrm/engine_0"
    assert [key for key in data if key.startswith("perf_detail/genrm/") and key.endswith("/requests")] == [
        f"{prefix}/requests"
    ]
    assert data[f"{prefix}/requests"] == 1
    assert data[f"{prefix}/inflight/mean"] == 1
    assert data[f"{prefix}/num_running_reqs/mean"] == 1
    assert pool.describe()["active_requests"] == 0


@pytest.mark.parametrize(
    "engine_urls",
    [
        ("http://[2001:db8::1]:30000",),
        ("2001:db8::1:30000",),
        ("http://[2001:db8::1]:30000", "2001:db8::1:30000"),
    ],
)
def test_genrm_scale_in_matches_ipv6_snapshot_and_legacy_addresses(engine_urls: tuple[str, ...]) -> None:
    pool = GenRMElasticPool(1, {0: ("192.0.2.1", 30000)})
    pool._extra[1] = ElasticReplica(1, endpoint=("2001:db8::1", 30000))

    receipt, operation = pool.reserve("in", 0, 10, engine_urls=engine_urls, dry_run=True)

    assert receipt["status"] == "COMPLETED"
    assert receipt["selected_engines"] == ["engine_1"]
    assert receipt["target_replicas"] == 1
    assert operation is None
    assert pool.describe()["current_replicas"] == 2
