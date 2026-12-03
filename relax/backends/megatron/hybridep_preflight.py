# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Validate installed HybridEP and the actual intranode expert group."""

from contextlib import AbstractContextManager, nullcontext


def hybrid_ep_allocation_context() -> AbstractContextManager:
    """Keep fabric/IPC communication allocations outside TMS ownership."""
    import os

    if "torch_memory_saver" not in os.environ.get("LD_PRELOAD", ""):
        return nullcontext()
    from torch_memory_saver import torch_memory_saver

    # TMS exposes no public active-region query. Avoid nesting disable(),
    # whose contract requires an active region, and preserve caller state.
    torch_memory_saver._ensure_initialized()
    if torch_memory_saver._impl._binary_wrapper.cdll.tms_get_interesting_region():
        return torch_memory_saver.disable()
    return nullcontext()


def validate_hybridep_worker_group() -> None:
    import importlib
    import importlib.metadata as metadata
    import json
    import os
    import socket
    from pathlib import Path

    import torch.distributed as dist
    from megatron.core import mpu

    from relax.utils.logging_utils import get_logger

    group = mpu.get_expert_tensor_and_model_parallel_group()
    size = dist.get_world_size(group)
    local = {
        "rank": dist.get_global_rank(group, dist.get_rank(group)),
        "hostname": socket.gethostname(),
        "paths": {},
        "errors": [],
    }
    actual = {
        "tp": mpu.get_tensor_model_parallel_world_size(),
        "pp": mpu.get_pipeline_model_parallel_world_size(),
        "cp": mpu.get_context_parallel_world_size(),
        "ep": mpu.get_expert_model_parallel_world_size(),
        "etp": mpu.get_expert_tensor_parallel_world_size(),
        "world": dist.get_world_size(group=dist.group.WORLD),
    }
    expected_size = actual["etp"] * actual["ep"]
    # Dense TP/PP and total world size do not define physical expert peers.
    # Keep the multirank CP allowlist separate from physical peer validation.
    from relax.utils.env import Envs

    qsa_cp = (
        Envs.RELAX_QWEN38_QSA_CP
        and Envs.RELAX_QWEN38_QSA_COMMUNITY_BACKEND == "mixed"
        and Envs.RELAX_QWEN38_QSA_MIXED_LONG_BACKEND == "cute"
        and (
            (actual["tp"] == 2 and actual["pp"] == 4 and actual["cp"] in (2, 4))
            or (actual["tp"] == 1 and actual["pp"] == 2 and actual["cp"] in (8, 16))
        )
        and actual["ep"] == 8
        and actual["world"] == 32
    )
    cp_supported = (
        actual["cp"] == 1
        or actual
        in (
            {"tp": 1, "pp": 2, "cp": 4, "ep": 4, "etp": 1, "world": 16},
            {"tp": 1, "pp": 2, "cp": 16, "ep": 8, "etp": 1, "world": 32},
            {"tp": 1, "pp": 4, "cp": 8, "ep": 8, "etp": 1, "world": 32},
            {"tp": 1, "pp": 1, "cp": 8, "ep": 8, "etp": 1, "world": 8},
        )
        or qsa_cp
    )
    topology_supported = (
        all(value > 0 for value in actual.values())
        and actual["etp"] == 1
        and actual["ep"] in (4, 8)
        and cp_supported
        and actual["world"] % (actual["tp"] * actual["pp"] * actual["cp"]) == 0
        and actual["world"] % (actual["ep"] * actual["etp"] * actual["pp"]) == 0
    )
    if not topology_supported or size != expected_size:
        local["errors"].append(f"Unsupported topology: {actual}, TPxEP size={size}")
    if "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN" in os.environ:
        local["errors"].append("Forced HybridEP accessible-rank override is forbidden")
    hybrid_cpp = None
    try:
        package = metadata.distribution("relax-hybrid-ep")
        revision = os.environ["RELAX_HYBRID_EP_COMMIT"]
        if "+" not in package.version or not revision.startswith(package.version.split("+", 1)[1]):
            raise RuntimeError("HybridEP package does not match the unified image revision")
        root = Path(package.locate_file("")).resolve()
        for name in ("_relax_hybrid_ep", "_relax_hybrid_ep.deep_ep_cpp", "_relax_hybrid_ep.hybrid_ep_cpp"):
            module = importlib.import_module(name)
            path = Path(module.__file__).resolve()
            local["paths"][name] = str(path)
            if not path.is_relative_to(root):
                local["errors"].append(f"{name} loaded outside installed distribution: {path}")
            if name == "_relax_hybrid_ep.hybrid_ep_cpp":
                hybrid_cpp = module
    except Exception as exc:
        local["errors"].append(f"Installed module validation failed: {exc!r}")
    members = [None] * size
    dist.all_gather_object(members, local, group=group)
    ranks = [member["rank"] for member in members]
    if (
        size != expected_size
        or sorted(ranks) != sorted(dist.get_process_group_ranks(group))
        or len(set(ranks)) != expected_size
        or len({member["hostname"] for member in members}) != 1
        or any(member["errors"] for member in members)
    ):
        raise RuntimeError(f"HybridEP intranode preflight rejected group: {members}")
    # This detects actual accessible peers; never replace detection with a forced domain size.
    with hybrid_ep_allocation_context():
        allocator = hybrid_cpp.ExtendedMemoryAllocator()
        detected = allocator.detect_accessible_ranks(group)
        del allocator
    detections = [None] * size
    dist.all_gather_object(detections, int(detected), group=group)
    if any(value != expected_size for value in detections):
        raise RuntimeError(
            f"HybridEP accessible peers must all be {expected_size}: ranks={ranks}, detected={detections}"
        )
    if dist.get_rank(group) == 0:
        get_logger(__name__).info(
            "HYBRID_EP_PREFLIGHT %s", json.dumps({"members": members, "detected_ranks": detections})
        )
