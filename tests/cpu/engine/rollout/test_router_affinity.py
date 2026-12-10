# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import yaml

from relax.utils.types import Sample


sglang_rollout = pytest.importorskip("relax.engine.rollout.sglang_rollout", exc_type=ModuleNotFoundError)


@pytest.mark.parametrize("managed", [False, True])
async def test_generate_resumes_preencoded_prompt_after_tokens_decode_to_empty_text(
    monkeypatch: pytest.MonkeyPatch, managed
):
    args = SimpleNamespace(
        use_opd=False,
        ci_test=False,
        fully_async=False,
        sglang_router_ip="localhost",
        sglang_router_port=1,
        sglang_router_policy="round_robin",
        prefill_num_servers=None,
        sglang_speculative_algorithm=None,
        advantage_estimator="grpo",
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        lora_rank=0,
        lora_adapter_mode=False,
        partial_rollout=True,
        mask_offpolicy_in_partial_rollout=True,
        custom_generate_function_path=None,
        group_rm=True,
    )
    state = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda *_args, **_kwargs: [10]),
        processor=None,
        aborted=False,
        dp_rank_context=nullcontext,
        semaphore=asyncio.Semaphore(1),
    )
    requests: list[tuple[list[int], int]] = []

    async def post(url: str, payload: dict, **kwargs: object) -> dict:
        requests.append((list(payload["input_ids"]), payload["sampling_params"]["max_new_tokens"]))
        if len(requests) == 1:
            # The engine can report a token and logprob even if detokenization skips its text.
            return {
                "text": "",
                "meta_info": {"output_token_logprobs": [[-0.1, 11]], "finish_reason": {"type": "abort"}},
            }
        return {
            "text": "answer",
            "meta_info": {"output_token_logprobs": [[-0.2, 12]], "finish_reason": {"type": "stop"}},
        }

    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    monkeypatch.setattr(sglang_rollout, "post", post)
    if managed:
        import json
        from unittest.mock import AsyncMock

        import httpx

        from relax.utils import http_utils

        state.abort_event = asyncio.Event()
        admitted = AsyncMock(return_value=("http://engine", "default", False, "permit"))
        complete = AsyncMock()

        async def dispatch(role, model, method, *args):
            return await {"admit_request": admitted, "complete_request": complete}[method](*args)

        args._inference_manager_handle = SimpleNamespace(dispatch=SimpleNamespace(remote=dispatch))

        async def transport(request):
            if not requests:
                state.abort_event.set()
                await asyncio.sleep(0)
            return httpx.Response(200, json=await post(str(request.url), json.loads(request.content)))

        client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        monkeypatch.setattr(http_utils, "_http_client", client)
    sample = Sample(prompt="readable prompt", metadata={"prompt_token_ids": [20, 21]}, tokens=[10])
    params = {"max_new_tokens": 2, "skip_special_tokens": True}

    partial = await sglang_rollout.generate_and_rm(args, sample, params.copy())
    assert partial.status is Sample.Status.ABORTED
    assert partial.response == ""
    assert partial.response_length == 1
    assert partial.tokens == partial.rollout_tokens == [20, 21, 11]

    if managed:
        state.abort_event.clear()
    result = await sglang_rollout.generate_and_rm(args, partial, params.copy())
    if managed:
        await client.aclose()

    assert requests == [([20, 21], 2), ([20, 21, 11], 1)]
    assert result.status is Sample.Status.COMPLETED
    assert result.tokens == result.rollout_tokens == [20, 21, 11, 12]
    assert result.response_length == 2
    assert result.rollout_log_probs == [-0.1, -0.2]
    assert result.loss_mask == [0, 1]
    assert result.metadata["prompt_token_ids"] == [20, 21]


@pytest.mark.parametrize(
    "router_args,expected_keys",
    [
        ({"sglang_router_policy": "manual"}, ["0", "0", "1", "ungrouped"]),
        ({"sglang_router_policy": "consistent_hashing"}, ["first", "second", "third", "ungrouped"]),
        ({"sglang_router_policy": "round_robin"}, [None, None, None, None]),
        ({"router_policy": "manual"}, ["0", "0", "1", "ungrouped"]),
        (
            {"sglang_router_policy": "consistent_hashing", "router_policy": "manual"},
            ["first", "second", "third", "ungrouped"],
        ),
        (
            {"prefill_num_servers": 1, "router_prefill_policy": "manual", "router_decode_policy": "power_of_two"},
            ["0", "0", "1", "ungrouped"],
        ),
        (
            {
                "prefill_num_servers": 1,
                "sglang_router_policy": "consistent_hashing",
                "router_prefill_policy": "manual",
            },
            ["0", "0", "1", "ungrouped"],
        ),
        (
            {"prefill_num_servers": 1, "router_decode_policy": "consistent_hashing"},
            ["first", "second", "third", "ungrouped"],
        ),
        (
            {"prefill_num_servers": 1, "sglang_router_policy": "manual", "router_prefill_policy": "cache_aware"},
            ["0", "0", "1", "ungrouped"],
        ),
        (
            {
                "prefill_num_servers": 1,
                "sglang_router_policy": "manual",
                "router_prefill_policy": "cache_aware",
                "router_decode_policy": "power_of_two",
            },
            [None, None, None, None],
        ),
    ],
)
async def test_generate_routes_prompt_groups_and_sessions(monkeypatch, router_args, expected_keys):
    """Exercise request construction; only tokenizer loading and HTTP transport
    are isolated."""
    args = SimpleNamespace(
        use_opd=False,
        ci_test=False,
        fully_async=False,
        sglang_router_ip="localhost",
        sglang_router_port=1,
        sglang_router_policy=None,
        router_policy="cache_aware",
        sglang_speculative_algorithm=None,
        advantage_estimator="grpo",
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        lora_rank=0,
        lora_adapter_mode=False,
        prefill_num_servers=None,
    )
    vars(args).update(router_args)
    await _assert_generation_routing(monkeypatch, args, expected_keys)


@pytest.mark.parametrize("first_model_pd", [False, True])
async def test_generate_uses_primary_yaml_model_topology(monkeypatch, tmp_path, first_model_pd):
    from relax.distributed.ray.rollout import _resolve_sglang_config

    pd_groups = [{"worker_type": "prefill", "num_gpus": 1}, {"worker_type": "decode", "num_gpus": 2}]
    regular_groups = [{"worker_type": "regular", "num_gpus": 3}]
    groups = [pd_groups, regular_groups] if first_model_pd else [regular_groups, pd_groups]
    config = tmp_path / "engines.yaml"
    config.write_text(yaml.safe_dump({"sglang": [{"name": str(i), "engine_groups": g} for i, g in enumerate(groups)]}))
    args = SimpleNamespace(
        use_opd=False,
        ci_test=False,
        fully_async=False,
        sglang_config=str(config),
        rollout_num_gpus=6,
        sglang_router_ip="localhost",
        sglang_router_port=1,
        sglang_router_policy="manual",
        router_prefill_policy="cache_aware",
        router_decode_policy="consistent_hashing",
        sglang_speculative_algorithm=None,
        advantage_estimator="grpo",
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        lora_rank=0,
        lora_adapter_mode=False,
        prefill_num_servers=None,
    )
    _resolve_sglang_config(args)
    expected_keys = ["first", "second", "third", "ungrouped"] if first_model_pd else ["0", "0", "1", "ungrouped"]
    await _assert_generation_routing(monkeypatch, args, expected_keys)


async def _assert_generation_routing(monkeypatch, args, expected_keys):
    state = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda *_args, **_kwargs: [10]),
        processor=None,
    )
    headers_sent = []

    async def post(url, payload, headers=None, **kwargs):
        headers_sent.append(headers)
        return {
            "text": "answer",
            "meta_info": {"output_token_logprobs": [[-0.1, 11]], "finish_reason": {"type": "stop"}},
        }

    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    monkeypatch.setattr(sglang_rollout, "post", post)
    for group_index, session_id in [(0, "first"), (0, "second"), (1, "third"), (None, "ungrouped")]:
        sample = Sample(prompt="prompt", group_index=group_index, session_id=session_id)
        result = await sglang_rollout.generate(args, sample, {"max_new_tokens": 1})
        assert result.tokens == [10, 11]
        assert result.status == Sample.Status.COMPLETED

    assert headers_sent == [{"X-SMG-Routing-Key": key} if key is not None else None for key in expected_keys]
