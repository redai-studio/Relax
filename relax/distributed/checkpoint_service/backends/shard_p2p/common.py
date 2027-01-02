# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import hashlib
import os
import re
import socket
from pathlib import Path
from typing import Any
from uuid import UUID

import torch


SHARD_P2P_LOADER = "relax.backends.sglang.shard_p2p_loader.control"
_MTP_PARAM_RE = re.compile(r"(?:^|\.)(?:mtp\w*|nextn\w*|multi_token_prediction)(?:\.|$)", re.IGNORECASE)


def is_mtp_param_name(name: str) -> bool:
    """Return True when ``name`` belongs to an MTP/NextN draft module."""
    return _MTP_PARAM_RE.search(name) is not None


def ipc_namespace_id() -> str:
    """Return Linux IPC namespace identifier (e.g. ``ipc:[4026531839]``), or
    empty string on platforms without ``/proc/self/ns/ipc``."""
    try:
        return os.readlink("/proc/self/ns/ipc")
    except OSError:
        return ""


def validate_worker_identity(endpoint: dict) -> None:
    """Require an actual accelerator worker incarnation, not its Ray parent."""
    required = {"boot_id", "hostname", "pid", "gpu_uuid", "device_index", "generation"}
    allowed = required | {"ipc_ns"}
    if (
        not isinstance(endpoint, dict)
        or not required.issubset(endpoint.keys())
        or not set(endpoint).issubset(allowed)
        or any(
            not isinstance(endpoint[name], str) or not endpoint[name] for name in required - {"pid", "device_index"}
        )
        or ("ipc_ns" in endpoint and not isinstance(endpoint["ipc_ns"], str))
        or type(endpoint["pid"]) is not int
        or endpoint["pid"] <= 0
        or type(endpoint["device_index"]) is not int
        or endpoint["device_index"] < 0
    ):
        raise ValueError("Invalid accelerator worker identity")
    try:
        UUID(endpoint["boot_id"])
    except ValueError as error:
        raise ValueError("Accelerator worker requires a physical host boot identity") from error


def _device_module_for_type(device_type: str):
    if device_type == "cuda":
        return torch.cuda
    if device_type == "npu":
        mod = getattr(torch, "npu", None)
        if mod is None:
            raise RuntimeError("torch.npu is unavailable for NPU worker identity")
        return mod
    raise ValueError(f"Unsupported accelerator device type: {device_type!r}")


def worker_identity(generation: str, device: torch.device) -> dict:
    """Capture cold identity in the process owning the CUDA/NPU allocation.

    Device ordinals and container hostnames are not physical placement evidence.
    Use the boot ID and device UUID (or the physical NPU ID on older drivers)
    to identify each device across visible-device remapping and process restarts.
    """
    if device.type not in ("cuda", "npu") or device.index is None:
        raise ValueError("Worker identity requires its current CUDA or NPU device")
    dev_mod = _device_module_for_type(device.type)
    if device.index != dev_mod.current_device():
        raise ValueError("Worker identity requires its current CUDA or NPU device")
    uuid = getattr(dev_mod.get_device_properties(device), "uuid", None)
    if uuid is None:
        raise RuntimeError(f"{device.type.upper()} device properties do not expose a device UUID")
    if device.type == "npu" and str(uuid) == str(UUID(int=0)):
        import acl

        # CANN already accounts for ASCEND_RT_VISIBLE_DEVICES in this API.
        physical_id, ret = acl.rt.get_phy_dev_id_by_logic_dev_id(device.index)
        if ret != 0 or physical_id < 0:
            raise RuntimeError(f"Cannot resolve physical ID for {device} (ACL status {ret})")
        uuid = f"npu-physical-{physical_id}"
    result = dict(
        boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        hostname=socket.gethostname(),
        pid=os.getpid(),
        gpu_uuid=str(uuid),
        device_index=device.index,
        generation=generation,
    )
    if ipc_ns := ipc_namespace_id():
        result["ipc_ns"] = ipc_ns
    validate_worker_identity(result)
    return result


def snapshot_digests(weights: dict[str, torch.Tensor]) -> dict[str, str]:
    """Digest logical tensor bytes for cold source and receiver validation."""
    return {
        name: hashlib.sha256(
            tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()
        for name, tensor in weights.items()
    }


def host_boot_id() -> str:
    """Return Linux physical boot UUID, falling back to hostname-scoped UUID on
    non-Linux CPU hosts."""
    boot_path = Path("/proc/sys/kernel/random/boot_id")
    if boot_path.is_file():
        return boot_path.read_text().strip()
    return str(UUID(bytes=hashlib.md5(socket.gethostname().encode()).digest()))


def endpoint_identity_dict(device: torch.device, generation: str = "shard-p2p") -> dict:
    """Return physical worker identity for CUDA/NPU workers, or deterministic
    host identity on CPU."""
    if device.type in ("cuda", "npu"):
        return worker_identity(generation, device)
    result = {
        "boot_id": host_boot_id(),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "gpu_uuid": f"cpu-{device.index or 0}",
        "device_index": device.index or 0,
        "generation": generation,
    }
    if ipc_ns := ipc_namespace_id():
        result["ipc_ns"] = ipc_ns
    return result


IPC_DTYPES = {
    str(dtype): dtype
    for dtype in (
        torch.bfloat16,
        torch.float32,
        torch.float16,
        torch.float8_e4m3fn,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
    )
}


def shard_p2p_quantization_supported(args: Any, quantization_config: Any) -> bool:
    """Return True when online quantized Shard P2P direct sync supports
    ``quantization_config`` on the current runtime."""
    if not quantization_config:
        return True
    if not isinstance(quantization_config, dict):
        return False
    quant_method = quantization_config.get("quant_method")
    if quant_method == "compressed-tensors":
        return quantization_config.get("format") == "mxfp4-pack-quantized"
    if quant_method == "fp8":
        from relax.backends.megatron.weight_conversion.processors.quantizer_fp8 import resolve_fp8_block_quant_policy

        try:
            return resolve_fp8_block_quant_policy(args, quantization_config) is not None
        except Exception:
            return False
    return False


def shard_p2p_admission_reason(
    args: Any,
    *,
    lora_enabled: bool | None = None,
    quantization_config: Any = None,
    accelerator_type: Any = None,
) -> str | None:
    """Return None when Shard P2P weight sync is admitted, else a short
    rejection reason."""
    if not args.use_shard_p2p_weight_sync:
        return "disabled"
    backend = args.train_backend
    if backend not in ("megatron", "fsdp_turbo"):
        return f"unsupported train_backend={backend!r}"
    if accelerator_type is None:
        from relax.utils import device as device_utils

        accelerator_type = device_utils.get_accelerator_type()
    accel_val = getattr(accelerator_type, "value", str(accelerator_type))
    if backend == "megatron":
        if accel_val != "cuda":
            return f"non-CUDA accelerator ({accel_val})"
        if not (
            getattr(args, "colocate", False) or getattr(args, "fully_async", False) or getattr(args, "hybrid", False)
        ):
            return "non-colocate/non-async mode"
        mode = getattr(args, "megatron_to_hf_mode", None)
        if mode != "bridge":
            return f"megatron_to_hf_mode={mode!r}"
        if getattr(args, "use_megatron_fsdp", False):
            return "Megatron FSDP enabled"
    else:
        if accel_val not in ("cuda", "npu"):
            return f"unsupported accelerator ({accel_val}) for fsdp_turbo Shard P2P"
        if not getattr(args, "colocate", False):
            return "fsdp_turbo Shard P2P requires colocate mode"
    if getattr(args, "rollout_external", False):
        return "rollout_external enabled"
    if lora_enabled is None:
        lora_enabled = bool((getattr(args, "lora_rank", 0) or 0) > 0)
    if lora_enabled:
        return "LoRA enabled"
    if quantization_config is None:
        quantization_config = getattr(args, "quantization_config", None)
    if quantization_config and (
        backend != "megatron" or not shard_p2p_quantization_supported(args, quantization_config)
    ):
        qmethod = (
            quantization_config.get("quant_method")
            if isinstance(quantization_config, dict)
            else type(quantization_config).__name__
        )
        return f"unsupported quantized weight sync ({qmethod!r})"
    sglang_dp = max(
        int(getattr(args, "sglang_dp_size", 1) or 1),
        int(getattr(args, "sglang_data_parallel_size", 1) or 1),
    )
    # v1 counts replicas and attention groups separately. Legacy DP attention
    # uses the same dp_size for both, so only consult its flag on older engines.
    attn_dp = getattr(args, "sglang_attn_dp_size", None)
    enable_dp_attn = (
        int(attn_dp) > 1 if attn_dp is not None else bool(getattr(args, "sglang_enable_dp_attention", False))
    )
    if sglang_dp > 1 and (attn_dp is not None or not enable_dp_attn):
        return f"data parallelism without DP attention enabled (dp_size={sglang_dp})"
    sglang_pp = max(
        int(getattr(args, "sglang_pp_size", 1) or 1),
        int(getattr(args, "sglang_pipeline_parallel_size", 1) or 1),
    )
    if enable_dp_attn and sglang_pp > 1:
        return f"DP attention with pipeline parallelism enabled (pp_size={sglang_pp})"
    return None
