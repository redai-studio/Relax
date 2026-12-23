# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from argparse import Namespace
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from relax.engine.rollout import sglang_rollout as rollout
from relax.utils.types import Sample


@pytest.mark.parametrize(("evaluation", "prefix", "calls"), [(False, False, 1), (False, True, 1), (True, True, 2)])
async def test_group_image_preprocessing_keeps_training_tensors_independent(monkeypatch, evaluation, prefix, calls):
    args = Namespace(
        use_opd=False,
        group_rm=True,
        partial_rollout=False,
        custom_generate_function_path=None,
        sglang_enable_deterministic_inference=False,
        ci_test=False,
        advantage_estimator="grpo",
        sglang_router_ip="localhost",
        sglang_router_port=0,
    )
    state = SimpleNamespace(
        aborted=False,
        semaphore=asyncio.Semaphore(2),
        dp_rank_context=nullcontext,
        tokenizer=SimpleNamespace(encode=Mock(return_value=[1])),
        processor=SimpleNamespace(image_processor=SimpleNamespace()),
        encode_executor=None,
    )
    process = AsyncMock(side_effect=lambda *_: ([1], {"pixel_values": torch.ones(2)}, 0.0))
    monkeypatch.setenv("RELAX_ROLLOUT_MM_PREFIX", str(int(prefix)))
    monkeypatch.setattr(rollout, "GenerateState", lambda _: state)
    monkeypatch.setattr(rollout, "_run_image_processor", process)
    monkeypatch.setattr(rollout, "_encode_multimodal_inputs", AsyncMock(return_value=({}, 0.0)))
    monkeypatch.setattr(rollout, "batched_async_rm", AsyncMock(return_value=[1.0, 1.0]))
    monkeypatch.setattr(rollout, "_REWARD_TIMING", [])

    media = {"images": [object(), object()]}
    group = [Sample(prompt="question", multimodal_inputs=media) for _ in range(2)]
    # A zero generation budget runs the real preprocessing path without an HTTP request.
    first, second = await asyncio.wait_for(
        rollout.generate_and_rm_group(args, group, {"max_new_tokens": 0}, evaluation=evaluation), timeout=5
    )
    assert process.await_count == calls
    first.multimodal_train_inputs["pixel_values"].zero_()
    assert torch.equal(second.multimodal_train_inputs["pixel_values"], torch.ones(2))
