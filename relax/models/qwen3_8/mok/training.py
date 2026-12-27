# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bind per-layer replay state and verify the training window at the optimizer
boundary."""

import json
import os
from argparse import Namespace
from pathlib import Path
from typing import Any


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


def _bind_layers(chunks: tuple, modules: tuple) -> Any:
    import inspect

    import torch
    from transformer_engine.pytorch.cpp_extensions.gemm import general_grouped_gemm_for_grouped_tensor

    from .checkpoint import active_tape

    if "sm_margin" not in inspect.signature(general_grouped_gemm_for_grouped_tensor).parameters:
        raise RuntimeError("Qwen3.8 concurrent dX/dW requires the Relax TE 2.18.0 patch on every worker")
    stream = torch.cuda.Stream()
    # The hybrid MTP stack starts its own layer numbering at zero.
    # Bind by expert identity so it cannot collide with decoder layer 0.
    targets = {}
    for chunk in chunks:
        for name, module in chunk.named_modules():
            mlp = getattr(module, "mlp", None)
            expert = getattr(mlp, "megakernel_experts", None)
            if expert is not None and hasattr(module, "self_attention"):
                targets[expert] = (module.self_attention, mlp, ".mtp." in name)
    projections = targets[modules[0]][0]._q38_projection_stats
    for i, module in enumerate(modules):
        attention, mlp, is_mtp = targets[module]
        if attention._q38_projection_stats is not projections:
            raise RuntimeError("Each pipeline stage must own one set of projection counters")
        linear = type(attention).__name__ == "GatedDeltaNet"
        if is_mtp != (i == len(projections.decoder_numbers)) or linear != (i in projections.gdn_indices):
            raise RuntimeError("Unexpected GDN/attention ordering for MoK replay")
        module._nvfp4_tape = active_tape
        module._nvfp4_forward_overlap = _ForwardOverlap(mlp, stream)
        module._nvfp4_dx_stream = stream
    return projections


def _install_update_checks(args: Namespace, policy: Any, optimizer: Any, alignment: Any, projections: Any) -> None:
    import torch.distributed as dist
    from megatron.core import parallel_state as ps

    from relax.backends.megatron.mok_nvfp4 import runtime
    from relax.backends.megatron.mok_nvfp4.fsdp.window import snapshot_after_native_step, snapshot_before_native_step
    from relax.backends.megatron.mok_nvfp4.x_replay import finish as finish_x

    modules = policy.modules
    pp_rank = ps.get_pipeline_model_parallel_rank()
    local_mtp = int(bool(args.mtp_num_layers) and ps.is_pipeline_last_stage())
    topology = policy.bootstrap_receipt["topology"]
    rank = dist.get_rank(group=dist.group.WORLD)
    folder = Path(os.environ["QWEN38_RUN_DIR"]) / "mok-fsdp-audit"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"rank-{rank}-bootstrap.json").write_text(json.dumps(policy.bootstrap_receipt, indent=2))

    checks = runtime.GemmChecks()
    modules[0]._nvfp4_checks = checks
    update = 0
    native_step = optimizer.step
    previous_fc1 = [{} for _ in modules]

    def step(*pos: Any, **kw: Any) -> tuple:
        counts = checks.calls
        nonlocal update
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
        aligned = alignment.finish(rank, update + 1, microbatches)
        if update < 2 and counts["fc2_fwd"] != 2 * microbatches:
            raise RuntimeError("Qualification must execute both FC2 projections")
        counts_dy = [getattr(m, "_direct_dy_count", 0) for m in modules]
        if counts_dy != [microbatches] * len(modules):
            raise RuntimeError("Incomplete direct dual dY projections")
        for m in modules:
            m._direct_dy_count = 0

        x_replay = finish_x(modules, update + 1, microbatches)
        owner_before = snapshot_before_native_step(optimizer)
        result = native_step(*pos, **kw)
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
        projection_counts = projections.take_counts()
        gdn = len(projections.gdn_indices)
        if projection_counts["completed"] != {"GDN": gdn * microbatches, "QSA": (len(modules) - gdn) * microbatches}:
            raise RuntimeError(f"Unexpected FP8 projection gradient coverage: {projection_counts}")
        report = dict(
            rank=rank,
            update=update,
            topology=topology,
            layers=len(modules),
            pp_rank=pp_rank,
            decoder_layer_numbers=projections.decoder_numbers,
            mtp_layers=local_mtp,
            microbatches=microbatches,
            x_replay=x_replay,
            dy_direct=counts_dy,
            gdn_training_path=aligned,
            optimizer_update_successful=bool(result[0]),
            grad_norm=float(result[1]),
            observed_gemm_calls=dict(counts),
            shared_overlap_per_layer=microbatches,
            concurrent_nvfp4_dx=modules[0]._nvfp4_dx_stream is not None,
            precision="MoK NVFP4, GDN/QSA projections FP8, shared expert and QSA BF16",
            requested_mixed_policy=dict(
                attention_linear="fp8", shared_expert_linear="bf16", attention_qkv="bf16", indexer_qk="bf16"
            ),
            projection_join=projection_counts,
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
        return result

    optimizer.step = step
    optimizer._mok_fsdp_observed = True


def before_step(
    args: Namespace, rollout_id: int, step_id: int, model: Any, optimizer: Any, opt_param_scheduler: Any
) -> None:
    from relax.backends.megatron.mok_nvfp4.fsdp.bootstrap import ensure_owner_policy
    from relax.backends.megatron.mok_nvfp4.fsdp.window import begin_update

    from .gdn_replay import GDNTrainingPath

    policy = ensure_owner_policy(model, optimizer)
    if not getattr(optimizer, "_mok_fsdp_observed", False):
        policy.validate_before_step(policy.modules)
        chunks = (policy.outer,)
        projections = _bind_layers(chunks, policy.modules)
        alignment = GDNTrainingPath(chunks, projections.gdn_indices)
        _install_update_checks(args, policy, optimizer, alignment, projections)
    begin_update(policy)
