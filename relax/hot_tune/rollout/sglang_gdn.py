# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""In-process updates of the Qwen3.5 GDN projection/Conv1D dispatch."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from functools import wraps
from pathlib import Path
from typing import Any

import httpx

from relax.hot_tune.rollout import read_update_token
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
OPERATOR = "qwen35.gdn.decode_projection_conv"
BASELINE = {"operator": OPERATOR, "implementation": "decomposed_unpack_and_indexed_conv"}
FUSED = {"operator": OPERATOR, "implementation": "fused_unpack_and_indexed_conv"}
BASELINE_DIGEST = hashlib.sha256(json.dumps(BASELINE, sort_keys=True).encode()).hexdigest()
FUSED_DIGEST = hashlib.sha256(json.dumps(FUSED, sort_keys=True).encode()).hexdigest()
IMPLEMENTATIONS = {BASELINE_DIGEST: False, FUSED_DIGEST: True}


def _signature(token: str, digest: str) -> str:
    return hmac.digest(token.encode(), f"relax-gdn-operator:{digest}".encode(), "sha256").hex()


def read_operator(info: dict) -> dict:
    states = info.get("internal_states") or []
    if len(states) != 1:
        raise ValueError("Expected one SGLang GDN scheduler")
    receipt = states[0]["relax_gdn_operator"]
    if receipt["digest"] not in IMPLEMENTATIONS or not receipt["decode_graph_batches"]:
        raise ValueError("Missing capture or unknown GDN operator")
    return receipt


async def set_operator(
    client: httpx.AsyncClient, endpoint: str, digest: str, *, directory: Path, headers: dict[str, str] | None
) -> None:
    response = await client.post(
        f"{endpoint}/set_internal_state",
        headers=headers,
        json={
            "rid": f"{digest}:{_signature(read_update_token(directory), digest)}",
            "server_args": {"relax_gdn_operator": 1},
        },
    )
    if not response.is_success:
        raise RuntimeError(f"SGLang GDN update failed: {response.status_code} {response.text[:300]}")
    if response.json() != [True]:
        raise RuntimeError("SGLang rejected the GDN update")


def install_operator_update(directory: Path) -> None:
    import torch
    from sglang.srt.managers.io_struct import SetInternalStateReqOutput
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
        drop_elastic_cuda_graph_state,
        validate_elastic_cuda_graph_recapture,
    )
    from sglang.srt.models import qwen3_5

    token = read_update_token(directory)
    qwen3_5._gdn_decode_fused_proj_conv = False
    previous_forward = qwen3_5.Qwen3_5GatedDeltaNet.forward
    previous_read = Scheduler.get_internal_state
    previous_update = Scheduler.set_internal_state

    @wraps(previous_forward)
    def forward(self: Any, hidden_states: Any, forward_batch: Any) -> Any:
        if qwen3_5._gdn_decode_fused_proj_conv or not forward_batch.forward_mode.is_decode():
            return previous_forward(self, hidden_states, forward_batch)
        # Use SGLang's decomposed implementation as the experimental reference.
        # Keep the existing prefill and verify dispatch for either implementation.
        ratios = qwen3_5._GDN_FUSED_QKVZBA_RATIOS
        qwen3_5._GDN_FUSED_QKVZBA_RATIOS = ()
        try:
            return previous_forward(self, hidden_states, forward_batch)
        finally:
            qwen3_5._GDN_FUSED_QKVZBA_RATIOS = ratios

    def read(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = previous_read(self, *args, **kwargs)
        runner = self.tp_worker.model_runner
        graph = runner.decode_cuda_graph_runner
        result.internal_state["relax_gdn_operator"] = {
            "digest": FUSED_DIGEST if qwen3_5._gdn_decode_fused_proj_conv else BASELINE_DIGEST,
            "pid": os.getpid(),
            "epoch": getattr(self, "_relax_gdn_graph_epoch", 0),
            "decode_graph_batches": list(graph.capture_bs) if graph is not None else [],
        }
        return result

    def update(self: Any, request: Any) -> Any:
        fields = request.server_args
        if "relax_gdn_operator" not in fields:
            return previous_update(self, request)
        rid = request.rid if isinstance(request.rid, str) else ""
        digest, _, supplied = rid.partition(":")
        accepted = (
            len(fields) == 1
            and fields["relax_gdn_operator"] == 1
            and digest in IMPLEMENTATIONS
            and hmac.compare_digest(supplied.encode(), _signature(token, digest).encode())
        )
        if not accepted:
            return SetInternalStateReqOutput(updated=False)
        enabled = IMPLEMENTATIONS[digest]
        prior = qwen3_5._gdn_decode_fused_proj_conv
        if enabled == prior:
            return SetInternalStateReqOutput(updated=True)
        if not self.is_fully_idle():
            return SetInternalStateReqOutput(updated=False)

        try:
            validate_elastic_cuda_graph_recapture()
        except ValueError as error:
            logger.warning("Cannot update the GDN decode Graph: %s", error)
            return SetInternalStateReqOutput(updated=False)

        runner = self.tp_worker.model_runner
        graph = runner.decode_cuda_graph_runner
        if graph is None:
            return SetInternalStateReqOutput(updated=False)
        batches = list(graph.capture_bs)
        del graph
        torch.cuda.synchronize()
        if not self.flush_cache(empty_cache=False):
            return SetInternalStateReqOutput(updated=False)

        def capture(choice: bool) -> None:
            qwen3_5._gdn_decode_fused_proj_conv = choice
            drop_elastic_cuda_graph_state(
                decode_runner=runner.decode_cuda_graph_runner, eager_runner=runner.eager_runner
            )
            runner.decode_cuda_graph_runner = None
            linear = runner.attn_backend.linear_attn_backend
            # SGLang's initial capture appends these buffers. Recreate the lists
            # so capture and replay bind the same freshly initialized indices.
            linear.state_indices_list = []
            linear.query_start_loc_list = []
            linear.retrieve_next_token_list = []
            linear.retrieve_next_sibling_list = []
            linear.retrieve_parent_token_list = []
            runner.init_decode_cuda_graph()
            active_graph = runner.decode_cuda_graph_runner
            if active_graph is None or list(active_graph.capture_bs) != batches:
                raise RuntimeError("GDN update changed the decode Graph coverage")
            torch.cuda.synchronize()

        try:
            capture(enabled)
        except Exception:
            logger.exception("GDN operator capture failed. Recreating the previous decode Graph.")
            capture(prior)
            return SetInternalStateReqOutput(updated=False)
        self._relax_gdn_graph_epoch = getattr(self, "_relax_gdn_graph_epoch", 0) + 1
        logger.info("GDN operator %s published in scheduler %s", digest, os.getpid())
        return SetInternalStateReqOutput(updated=True)

    qwen3_5.Qwen3_5GatedDeltaNet.forward = forward
    Scheduler.get_internal_state = read
    Scheduler.set_internal_state = update


def run_scheduler_with_operator_update(
    *args: Any, directory: Path, methods: bool, scheduler_entrypoint: Any = None, **kwargs: Any
) -> Any:
    from sglang.srt.managers.scheduler import run_scheduler_process

    if methods:
        from .sglang_methods import install_method_updates

        install_method_updates(directory)
    else:
        install_operator_update(directory)
    return (scheduler_entrypoint or run_scheduler_process)(*args, **kwargs)
