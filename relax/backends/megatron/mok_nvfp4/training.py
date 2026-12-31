# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""MoK shared-expert overlap and MFSDP update checks."""

import inspect
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .fsdp.window import end_update, snapshot_after_native_step, snapshot_before_native_step


class _ForwardOverlap:
    """Start native shared TP after MoK publishes its FP4 input, before the EP
    gather."""

    def __init__(self, layer: Any, stream: Any) -> None:
        self.module = layer.megakernel_experts
        self.stream = stream
        self.shared = layer.shared_experts_compute
        self.postprocess = layer.postprocess
        self.pending = None
        self.result = None
        self.calls = 0
        layer.shared_experts_compute = self.reserve
        layer.postprocess = self.join

    def reserve(self, hidden_states: Any) -> Any:
        import torch

        if self.pending is not None or self.result is not None:
            raise RuntimeError("Unconsumed shared expert output")
        # Keep the original graph and the order of input-gradient accumulation
        # for checkpoint replay. Only ordinary no-grad forward is deferred.
        if torch.is_grad_enabled() or not self.module.training or self.module._nvfp4_tape() is None:
            return self.shared(hidden_states)
        self.pending = hidden_states
        return None

    def launch(self) -> None:
        import torch

        if self.pending is None:
            return
        # Both the router's TE workspace and EP MAX must be finished before TP.
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.result = self.shared(self.pending)

    def join(self, output: Any, shared_expert_output: Any) -> Any:
        import torch

        if self.pending is None:
            return self.postprocess(output, shared_expert_output)
        if shared_expert_output is not None or self.result is None:
            raise RuntimeError("Missing shared expert computation during MoK dispatch")
        main = torch.cuda.current_stream()
        main.wait_stream(self.stream)
        self.result.record_stream(main)
        result = self.result
        self.pending = self.result = None
        self.calls += 1
        return self.postprocess(output, result)


def bind_overlap(layers: Iterable[Any], active_tape: Callable) -> None:
    """Share one side stream across all MoK layers on this stage."""
    import torch
    from transformer_engine.pytorch.cpp_extensions.gemm import general_grouped_gemm_for_grouped_tensor

    if "sm_margin" not in inspect.signature(general_grouped_gemm_for_grouped_tensor).parameters:
        raise RuntimeError("MoK concurrent dX/dW requires the Relax TE 2.18.0 patch on every worker")
    stream = torch.cuda.Stream()
    for mlp in layers:
        module = mlp.megakernel_experts
        module._nvfp4_tape = active_tape
        module._nvfp4_forward_overlap = _ForwardOverlap(mlp, stream)
        module._nvfp4_dx_stream = stream


def install_update_audit(
    policy: Any,
    folder: Path,
    *,
    stage: dict,
    finish_replay: Callable[[int, int, int], dict],
    finish_projections: Callable[[int], dict],
    discard_window: Callable[[], None],
) -> None:
    """Attach per-window checks to the native owner policy's single optimizer hook."""
    from .x_replay import finish as finish_x

    modules = policy.modules
    optimizer = policy.arm.optimizer
    topology = policy.bootstrap_receipt["topology"]
    dist = policy.dist
    rank = dist.get_rank(group=dist.group.WORLD)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"rank-{rank}-bootstrap.json").write_text(json.dumps(policy.bootstrap_receipt, indent=2))

    checks = policy.arm.runtime.GemmChecks()
    modules[0]._nvfp4_checks = checks
    update = 0
    previous_fc1 = [{} for _ in modules]

    def before_step() -> Callable[[tuple], None]:
        counts = checks.calls
        fc1_receipts = []
        for index, module in enumerate(modules):
            current = dict(getattr(module, "_nvfp4_cudnn_fc1_counts", {}))
            delta = {key: value - previous_fc1[index].get(key, 0) for key, value in current.items()}
            # These counters are CPU integers incremented at the real fused
            # launch/fallback branch. No tensor inspection or GPU sync occurs.
            required = {"fused_recompute_fc1", "fused_ordinary_fc1_without_gu"}
            if (
                any(delta.get(key, 0) <= 0 for key in required)
                or any(value for key, value in delta.items() if key not in required)
                or delta["fused_recompute_fc1"] != delta["fused_ordinary_fc1_without_gu"]
            ):
                raise RuntimeError(f"Layer{index} did not fully exercise the requested FC1 fusion: {delta}")
            fc1_receipts.append(dict(local_layer_index=index, calls_this_update=delta, cumulative=current))
            previous_fc1[index] = current
        builds = [m._fsdp_nvfp4_cache_builds for m in modules]
        hits = [m._fsdp_nvfp4_cache_hits for m in modules]
        microbatches = fc1_receipts[0]["calls_this_update"]["fused_recompute_fc1"]
        for module in modules:
            overlap = module._nvfp4_forward_overlap
            if overlap.calls != microbatches:
                raise RuntimeError("Incomplete native shared overlap during MoK forward")
            overlap.calls = 0
        replay = finish_replay(rank, update + 1, microbatches)
        if update < 2 and counts["fc2_fwd"] != 2 * microbatches:
            raise RuntimeError("Qualification must execute both FC2 projections")
        counts_dy = [getattr(m, "_direct_dy_count", 0) for m in modules]
        if counts_dy != [microbatches] * len(modules):
            raise RuntimeError("Incomplete direct dual dY projections")
        for m in modules:
            m._direct_dy_count = 0

        x_replay = finish_x(modules, update + 1, microbatches)
        owner_before = snapshot_before_native_step(optimizer)

        def after_step(result: tuple) -> None:
            nonlocal update
            for field in ("fc2_extreme", "dx_extreme"):
                done, host = x_replay[field]
                if not done.query():
                    raise RuntimeError("Late row scale counters")
                x_replay[field] = list(map(int, host.numpy()))
                if any(x_replay[field]):
                    raise RuntimeError("Derived NVFP4 row bound exceeded on a valid peer write")
            owner_after = snapshot_after_native_step(optimizer, owner_before, bool(result[0]))
            update += 1
            if update <= 2 and set(counts) != {"fc2_fwd", "fc1_dgrad", "fc2_dgrad", "fc1_wgrad", "fc2_wgrad"}:
                raise RuntimeError(f"Missing real MoK directions: {counts}")
            projections = finish_projections(microbatches)
            report = dict(
                rank=rank,
                update=update,
                topology=topology,
                layers=len(modules),
                **stage,
                microbatches=microbatches,
                x_replay=x_replay,
                dy_direct=counts_dy,
                **replay,
                optimizer_update_successful=bool(result[0]),
                grad_norm=float(result[1]),
                observed_gemm_calls=dict(counts),
                shared_overlap_per_layer=microbatches,
                concurrent_nvfp4_dx=modules[0]._nvfp4_dx_stream is not None,
                **projections,
                builds_per_layer=builds,
                hits_per_layer=hits,
                routed_shapes=[
                    dict(cap=cap, local_tokens=tokens, workspace_ep=ep, schedule_capacity=schedule)
                    for cap, tokens, ep, schedule in sorted(checks.shapes)
                ],
                weight_storage="BF16 sharded",
                gradient_wire="BF16",
                main_gradient="FP32",
                cudnn_fc1_per_layer=fc1_receipts,
                owner_transport_completed_window_and_native_prefetch=owner_after,
                cudnn_fc1_scope="ordinary F: FE no-GU + BF16 SwiGLU/row amax + row pack; "
                "R: FE write-GU + row and signed-H16 column packing",
            )
            (folder / f"rank-{rank}-update-{update}.json").write_text(json.dumps(report, indent=2) + "\n")
            counts.clear()
            if update == 2:
                modules[0]._nvfp4_checks = None

        return after_step

    def on_zero_tokens() -> None:
        # Backward ran, but there is no optimizer step or post-copy prefetch.
        # Retry the same qualification number with fresh schedules and counters.
        end_update(modules)
        for index, module in enumerate(modules):
            module._x_replay_stats = None
            module._nvfp4_update = update
            module._nvfp4_forward_overlap.calls = 0
            module._direct_dy_count = 0
            module._nvfp4_cudnn_fc1_counts = previous_fc1[index].copy()
        checks.calls.clear()
        discard_window()
        policy.native_events.clear()

    policy.update_audit = before_step
    optimizer._relax_on_zero_tokens = on_zero_tokens
