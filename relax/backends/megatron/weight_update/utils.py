# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check Actor/SGLang sync support and coordinate errors across Actor ranks."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from relax.backends.sglang.weight_loader import NATIVE_SYNC_FENCE_LOADER
from relax.engine.sft.runtime import is_offline_mode
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from ray import ObjectRef


logger = get_logger(__name__)


def validate_actor_weight_retention(args, *, role: str, with_ref: bool, with_teacher: bool) -> str | None:
    """Check whether Actor GPU weights can be kept until weight sync finishes.

    After training, keep these weights unchanged until both the CPU backup
    and SGLang's reads have completed, then release their GPU storage. The
    backup and transfer may run serially or overlap.

    Return None if supported, otherwise a reason to use the normal offload
    and sync path. This check does not enable retention or change offloading.
    """
    # Required lifecycle: one Actor snapshot, consumed by synchronous rollout.
    if is_offline_mode(args) or args.fully_async or args.hybrid:
        return "requires the synchronous Actor-to-rollout lifecycle"
    if role != "actor" or with_ref or with_teacher or args.keep_old_actor:
        return "requires a single actor snapshot"
    if getattr(args, "optimizer", "adam") != "adam":
        return "requires optimizer=adam (including its AdamW mode)"
    if getattr(args, "moe_megakernel_backend", None) == "mok":
        return "MoK workspaces require cleanup before training groups are destroyed"
    for name in ("colocate", "offload_train", "offload_rollout", "enable_weights_backuper"):
        if not getattr(args, name, False):
            return f"requires {name}"

    resource = args.resource
    actor_gpus = resource.get("actor", (0, 0))[1]
    rollout_gpus = resource.get("rollout", (0, 0))[1]
    engine_size = args.rollout_num_gpus_per_engine
    if not actor_gpus or actor_gpus != rollout_gpus:
        return "requires equal Actor and rollout GPU counts"
    if type(engine_size) is not int or engine_size <= 0 or actor_gpus % engine_size:
        return "requires whole rollout engines covering the Actor world"

    # Current integration gaps; keep the original path until these are connected.
    from relax.utils.megatron_peft_utils import is_lora_adapter_mode, is_lora_enabled
    from relax.utils.opd.opd_utils import is_managed_opd_teacher_enabled

    if getattr(args, "use_megatron_fsdp", False):
        return "selective offload releases Megatron-FSDP shard storage before GPU weight sync"
    if args.megatron_to_hf_mode != "bridge":
        return "raw export uses different snapshot keys from the retained-weight getter"
    if (is_lora_enabled(args) and is_lora_adapter_mode(args)) or args.colocate_expert_weight_routing:
        return "adapter and expert-routing protocols resume generation before Actor weight release"
    if is_managed_opd_teacher_enabled(args):
        return "managed teacher onload is not connected to the retained-weight lifecycle"
    if args.rollout_external:
        return "external rollout is outside the managed offload and completion protocol"
    if (
        getattr(args, "nccl_ub", False)
        or getattr(args, "external_cuda_graph", False)
        or getattr(args, "cuda_graph_impl", "none") != "none"
    ):
        return "graph and userbuffer storage lifetimes are not connected to deferred release"

    # TODO: GPU-validate other dtypes, PP/CP/ETP/VPP, MTP, dynamic CP, LoRA merge,
    # Critic/remote OPD, custom hooks, update intervals and partial/chunked optimizer
    # offload. These are validation gaps, not extra requirements on native behavior.
    return None


def agree_actor_weight_retention(requested: bool, statuses: Sequence[tuple[str | None, bool]], group) -> bool:
    """Apply all ranks' eligibility decisions; reject loss of an enabled
    capability."""
    import torch.distributed as dist

    reasons = sorted({reason for reason, _ in statuses if reason is not None})
    enabled = requested and not reasons
    if not enabled and any(was_enabled for _, was_enabled in statuses):
        raise RuntimeError("A receiver lost its capability after Actor GPU weight retention was enabled")
    if requested and reasons and dist.get_rank(group) == 0:
        logger.info("Actor GPU weight retention disabled: %s", "; ".join(reasons))
    return enabled


def validate_colocate_ipc_completion(
    actor_nodes: Sequence[str],
    engine_nodes: Sequence[str],
    counts: Sequence[int],
    offsets: Sequence[int],
    receivers: Sequence[dict],
    engine_size: int,
) -> str | None:
    """Validate completion fences for the actual IPC senders, allowing idle
    Actor ranks and speculative receivers."""
    if (
        not counts
        or type(engine_size) is not int
        or engine_size <= 0
        or not (len(engine_nodes) == len(counts) == len(offsets) == len(receivers))
    ):
        return "incomplete IPC receiver placement or capabilities"
    covered = set()
    for node, count, offset, receiver in zip(engine_nodes, counts, offsets, receivers, strict=True):
        if (
            type(count) is not int
            or count != engine_size
            or type(offset) is not int
            or offset < 0
            or offset + count > len(actor_nodes)
        ):
            return "completion fences require valid engine-sized Actor rank ranges"
        ranks = set(range(offset, offset + count))
        if covered & ranks or not node or any(actor_nodes[rank] != node for rank in ranks):
            return "IPC receiver ranges must be disjoint and on their senders' node"
        covered.update(ranks)
        if (
            receiver.get("is_cuda") is not True
            or receiver.get("device") != "cuda"
            or receiver.get("tp_size") != count
            or NATIVE_SYNC_FENCE_LOADER not in (receiver.get("custom_weight_loader") or [])
        ):
            return "receiver lacks the CUDA IPC completion-fence contract"
    return None


def ipc_engines_are_local(
    actor_nodes: Sequence[str], engine_nodes: Sequence[str], counts: Sequence[int], offsets: Sequence[int]
) -> bool:
    """Check that each IPC group shares the engine's node."""
    return all(
        node
        and 0 <= offset < offset + count <= len(actor_nodes)
        and all(actor == node for actor in actor_nodes[offset : offset + count])
        for node, count, offset in zip(engine_nodes, counts, offsets, strict=True)
    )


def validate_sglang_weight_sync_support(
    actor_nodes, engine_nodes, counts, offsets, receivers, engine_size: int, *, quantization_config: dict | None = None
) -> str | None:
    """Check local IPC placement and completion support for Actor retention.

    Require colocated engines covering every Actor GPU and a completion hook
    that waits for CUDA reads. Return None if supported, else a fallback
    reason.
    """
    world = len(actor_nodes)
    # Required: every Actor participates in the same packing/ACK collectives,
    # and each IPC receiver reads only parameters from its own node.
    if (
        not world
        or type(engine_size) is not int
        or engine_size <= 0
        or len(engine_nodes) != len(counts)
        or len(offsets) != len(counts)
        or any(type(count) is not int or count <= 0 for count in counts)
        or sum(counts) != world
    ):
        return "requires IPC engines covering the Actor world"
    # Current gap: the completion RPC still sends engine_size entries per engine.
    if any(count != engine_size for count in counts) or list(offsets) != list(range(0, world, engine_size)):
        return "completion fences require contiguous engines with the configured GPU count"
    if not ipc_engines_are_local(actor_nodes, engine_nodes, counts, offsets):
        return "CUDA IPC requires each engine and its Actor ranks on the same node"
    if len(receivers) != len(counts):
        return "receiver capability inventory is incomplete"
    quant_method = (quantization_config or {}).get("quant_method")
    if quantization_config and quant_method not in ("fp8", "compressed-tensors"):
        return "export quantization is not connected to the native completion protocol"
    for receiver, count in zip(receivers, counts, strict=True):
        if (
            receiver.get("device") != "cuda"
            or receiver.get("tp_size") != count
            or NATIVE_SYNC_FENCE_LOADER not in (receiver.get("custom_weight_loader") or [])
        ):
            return "receiver lacks the CUDA IPC completion-fence contract"
        # SGLang can infer quantization from the checkpoint when its server option is unset.
        receiver_quant_method = (receiver.get("quantization_config") or {}).get("quant_method")
        if receiver_quant_method != quant_method or receiver.get("quantization") not in (None, quant_method):
            return "receiver quantization does not match the native weight export"
        # These receiver protocols have separate load/post-process paths.
        if (
            receiver.get("pp_size", 1) != 1
            or receiver.get("enable_lora", False)
            or receiver.get("speculative_algorithm") is not None
        ):
            return "receiver-specific loading is not connected to the completion protocol"
    # TODO: GPU-validate non-BF16 weights and multiple nodes with node-local engines.
    return None


def raise_if_any_rank_failed(error: str | None, group, message: str) -> None:
    """Share error details only if a rank reports a failure."""
    import torch
    import torch.distributed as dist

    failed = torch.tensor([int(error is not None)], dtype=torch.int32, device="cpu")
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
    if failed.item():
        errors = [None] * dist.get_world_size(group)
        dist.all_gather_object(errors, error, group=group)
        raise RuntimeError(f"{message}: {errors}")


def run_with_distributed_error_check(action, group):
    """Run action locally, then share any error with every rank in group.

    Every rank must call this. If any action fails, all ranks raise; otherwise
    each returns its local result. This helper does not undo action's effects.
    """
    result, error = None, None
    try:
        result = action()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    raise_if_any_rank_failed(error, group, "Weight sync failed")
    return result


def run_rank0_rpc_calls(calls, group) -> None:
    """Submit and wait for Ray RPCs on group rank 0; all ranks check errors.

    Every rank must call this. Each callable submits one RPC and returns its
    ObjectRef. On failure, rank 0 waits for all already submitted RPCs before
    propagating the error to peers. The caller owns buffer retention and CUDA
    completion checks.
    """
    import ray
    import torch.distributed as dist

    def invoke():
        if dist.get_rank(group) != 0:
            return
        refs = []
        try:
            for call in calls:
                refs.append(call())
            ray.get(refs)
        except Exception:
            # A failed RPC does not imply the other receivers finished reading.
            drain_ipc_refs(refs)
            raise

    run_with_distributed_error_check(invoke, group)


def drain_ipc_refs(refs: Sequence["ObjectRef"]) -> None:
    """Wait for IPC readers while preserving the caller's original error."""
    import ray

    for ref in refs:
        try:
            ray.get(ref)
        except Exception:
            pass
