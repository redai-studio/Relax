# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real native HTTP merge plus real replay body
publication/ownership/readback."""

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest

from relax.distributed.replay_manager.backend import sglang
from relax.distributed.replay_manager.ref_data import moe_route_spans, validate_sample
from tests.cpu.backends.sglang import test_pd_routing_replay_router as native
from tests.cpu.distributed.replay_manager import test_sglang_pd as replay


router, pd_replay = native.router, replay.pd_replay
generate, response = native.generate, native.response


@pytest.mark.parametrize("router", ["pd-retry"], indirect=True)
@pytest.mark.parametrize(
    "completion,start,stream",
    [(4, 0, False), (4, 1, False), (4, 3, False), (1, 0, False), (0, 0, False), (4, 0, True)],
)
async def test_native_pd_manifest_handoff_reads_p_and_d_bodies(router, pd_replay, completion, start, stream):
    state = pd_replay
    producer = state.manager.register_producer({"moe"})
    payload = producer.request_options()
    rid = payload["rid"]
    p_worker, d_worker = router[1]

    async def send(*args, **kwargs):
        _, p = state.request("prefill", rid, start=start)
        _, d = state.request("decode", rid, output=list(range(13, 13 + completion)), start=start)
        p_worker.result = response(3, 1, None)
        p_worker.result["meta_info"]["routed_experts"] = sglang._wire_ref(p)
        terminal = response(3, completion, None)
        terminal["meta_info"]["routed_experts"] = sglang._wire_ref(d)
        d_worker.result = [f"data: {json.dumps(terminal)}\n\n".encode(), b"data: [DONE]\n\n"] if stream else terminal

        def call():
            with generate(router, start=start, rid=rid, stream=stream) as result:
                wire = result.read()
                assert len(wire) < 5000
                if stream:
                    return json.loads(wire.decode().split("data: ")[1].split("\n\n")[0])
                return json.loads(wire)

        return await asyncio.to_thread(call)

    result = await sglang.post_generation_request(
        state.manager, send, "/generate", payload, headers=None, fail_fast_no_workers=False
    )
    meta = result["meta_info"]
    assert meta["routed_experts"]["replay_pd"]["phase"] == "merged"
    refs = producer.response_refs(meta)
    assert {ref.record for ref in refs} == set(state.inventory.snapshot()["objects"])
    await producer.adopt_response(refs, "receiver")
    tokens = list(range(10, 13 + completion))[start:]
    routes = producer.accept_route_refs(meta, SimpleNamespace(), tokens)
    validate_sample(routes, tokens)
    spans = moe_route_spans(routes["moe"])
    actual = np.empty((len(tokens) - 1, 2), dtype=np.int64)
    with state.store.reader([span.ref for span in spans]) as reader:
        for index, span in enumerate(spans):
            reader.read_into(index, 0, np.arange(span.ref.rows), actual, np.arange(span.start, span.stop))
    expected = np.arange(start, 2 + completion)
    np.testing.assert_array_equal(actual, np.stack((expected, expected + 10), axis=1))
    assert all(worker.received[0]["rid"] == rid for worker in router[1])
    assert all(worker.received[0]["routed_dp_rank"] in (0, 1) for worker in router[1])
    state.store.discard(refs)
    assert not state.body.blocks


@pytest.mark.parametrize(
    "fault", ["rid", "owner", "gap", "overlap", "shape", "inline", "missing-d", "extra-record", "body-in-manifest"]
)
async def test_native_pd_rejects_bad_manifest_and_reclaims_attempt(router, pd_replay, fault):
    state = pd_replay
    producer = state.manager.register_producer({"moe"})
    payload = producer.request_options()
    rid = payload["rid"]

    async def send(*args, **kwargs):
        _, p = state.request("prefill", rid)
        _, d = state.request("decode", rid)
        data = d["replay_pd"]
        if fault == "rid":
            data["rid"] += "-foreign"
        elif fault == "owner":
            data["segments"][0]["ref"]["owner"] = "b"
        elif fault in {"gap", "overlap"}:
            data["segments"][0]["start"] += 1 if fault == "gap" else -1
        elif fault == "shape":
            data["segments"][0]["ref"]["topk"] += 1
        elif fault == "extra-record":
            data["segments"].append(deepcopy(data["segments"][0]))
        elif fault == "body-in-manifest":
            data["segments"][0]["ref"]["routes"] = [1, 2, 3]
        p_worker, d_worker = router[1]
        p_worker.result = response(3, 1, None)
        p_worker.result["meta_info"]["routed_experts"] = p
        d_worker.result = response(3, 4, [1] * 24 if fault == "inline" else None)
        if fault not in {"inline", "missing-d"}:
            d_worker.result["meta_info"]["routed_experts"] = d

        def call():
            with generate(router, rid=rid) as result:
                return json.load(result)

        return await asyncio.to_thread(call)

    with pytest.raises(HTTPError) as error:
        await sglang.post_generation_request(
            state.manager, send, "/generate", payload, headers=None, fail_fast_no_workers=False
        )
    assert error.value.code == 502
    assert (
        not state.inventory._response_attempts and not state.inventory.snapshot()["objects"] and not state.body.blocks
    )


@pytest.mark.parametrize("pd_replay", [1024], indirect=True)
async def test_native_pd_http_manifest_size_is_independent_of_route_body(router, pd_replay):
    from urllib.request import Request, urlopen

    state = pd_replay
    producer = state.manager.register_producer({"moe"})
    sizes = []
    for prompt, completion in ((3, 4), (32768, 32768)):
        payload = producer.request_options()
        payload.update(input_ids=list(range(prompt)), sampling_params={"max_new_tokens": completion})
        rid = payload["rid"]

        async def send(*args, **kwargs):
            _, p = state.request("prefill", rid, prompt=payload["input_ids"], output=[prompt])
            _, d = state.request(
                "decode", rid, prompt=payload["input_ids"], output=list(range(prompt, prompt + completion))
            )
            for worker, count, manifest in zip(router[1], (1, completion), (p, d), strict=True):
                worker.result = response(prompt, count, None)
                worker.result["meta_info"]["routed_experts"] = manifest

            def call():
                with urlopen(
                    Request(
                        router[0] + "/generate",
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                    ),
                    timeout=12,
                ) as output:
                    wire = output.read()
                    result = json.loads(wire)
                    sizes.append(len(json.dumps(result["meta_info"]["routed_experts"], separators=(",", ":"))))
                    return result

            return await asyncio.to_thread(call)

        result = await sglang.post_generation_request(
            state.manager, send, "/generate", payload, headers=None, fail_fast_no_workers=False
        )
        refs = producer.response_refs(result["meta_info"])
        routes = producer.accept_route_refs(result["meta_info"], SimpleNamespace(), list(range(prompt + completion)))
        validate_sample(routes, list(range(prompt + completion)))
        assert len(refs) == 3 and state.body.reads == 0
        producer.discard_response(result["meta_info"])
        assert not state.body.blocks
    assert max(sizes) < 5000 and sizes[1] - sizes[0] < 200
    print(
        f"P/D HTTP routing metadata: small={sizes[0]} bytes, 65535x2x2 routes={sizes[1]} bytes; raw int32 body=1048560 bytes"
    )


@pytest.mark.parametrize("completion", [0, 1])
def test_native_pd_first_token_stop_can_omit_decode_manifest(router, pd_replay, completion):
    state = pd_replay
    rid = sglang.ROUTE_ATTEMPT_PREFIX + "first-token"
    state.inventory.open_response_attempt(rid)
    _, p = state.request("prefill", rid)
    router[1][0].result = response(3, 1, None)
    router[1][0].result["meta_info"]["routed_experts"] = p
    router[1][1].result = response(3, completion, None)
    with generate(router, rid=rid) as output:
        result = json.load(output)
    refs = state.manager.register_producer({"moe"}).accept_route_refs(
        result["meta_info"], SimpleNamespace(), list(range(10, 13 + completion))
    )
    validate_sample(refs, list(range(10, 13 + completion)))
    state.inventory.finish_response_attempt(rid)
    assert not state.body.blocks


def test_native_pd_batch_manifests_keep_independent_request_ownership(router, pd_replay):
    state = pd_replay
    batch_rid = sglang.ROUTE_ATTEMPT_PREFIX + "batch"
    rids = [f"{batch_rid}_{index}" for index in range(2)]
    prefixes, decodes = [], []
    for index, (rid, prompt) in enumerate(zip(rids, (3, 5), strict=True)):
        state.inventory.open_response_attempt(rid)
        _, p = state.request("prefill", rid, prompt=list(range(prompt)), output=[prompt])
        _, d = state.request("decode", rid, prompt=list(range(prompt)), output=list(range(prompt, prompt + 4)))
        prefix, decode = response(prompt, 1, None, index=index), response(prompt, 4, None, index=index)
        prefix["meta_info"]["routed_experts"] = p
        decode["meta_info"]["routed_experts"] = d
        prefixes.append(prefix)
        decodes.append(decode)
    router[1][0].result, router[1][1].result = prefixes, decodes
    with generate(router, batch=True, rid=batch_rid) as output:
        results = json.load(output)
    producer = state.manager.register_producer({"moe"})
    for rid, result, prompt in zip(rids, results, (3, 5), strict=True):
        meta = result["meta_info"]
        assert meta["routed_experts"]["replay_pd"]["rid"] == rid
        state.inventory.validate_response_attempt(rid, producer.response_refs(meta))
        validate_sample(
            producer.accept_route_refs(meta, SimpleNamespace(), list(range(prompt + 4))), list(range(prompt + 4))
        )
        state.inventory.finish_response_attempt(rid)
    assert not state.body.blocks
