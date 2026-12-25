# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Merge native LoRA factors into full DCP weights before CPU-to-HF mapping."""

from __future__ import annotations

import io
import math
from argparse import Namespace
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from scripts.tools.convert_checkpoint_mapping import Conversion, TensorSlice, build_conversions


if TYPE_CHECKING:
    from pathlib import Path


class _MetadataEnum:
    """Retain unused enum values without importing their training runtime."""

    def __init__(self, value: Any) -> None:
        self.value = value


def _load_common(source: Any) -> Any:
    import torch

    enum_names = {
        "megatron.core.enums": ("ModelType", "Fp8Recipe", "Fp4Recipe"),
        "megatron.core.transformer.enums": (
            "ModelType",
            "LayerType",
            "AttnType",
            "AttnMaskType",
            "AttnBackend",
            "CudaGraphScope",
            "CudaGraphModule",
            "InferenceCudaGraphScope",
        ),
        "transfer_queue.utils.enum_utils": ("Role", "TransferQueueRole"),
        "megatron.core.rerun_state_machine": ("RerunMode", "RerunState"),
        "signal": ("Signals",),
        "relax.core.registry": (
            "ROLES",
            "ROLES_TRAIN_ONLY",
            "ROLES_COLOCATE",
            "ROLES_SFT_ONLY",
            "ROLES_FULLY_ASYNC_ON_POLICY",
            "ROLES_PPO_COLOCATE",
            "ROLES_PPO_FULLY_ASYNC",
            "ROLES_PPO_FULLY_ASYNC_ON_POLICY",
        ),
    }
    allowed = [Namespace, io.BytesIO, dict, list, int, defaultdict, Any]
    # Old streaming-data checkpoints retain connection metadata. Export only
    # needs training args; preserve this record as inert data, without Ray/ZMQ.
    allowed.append((Namespace, "transfer_queue.utils.zmq_utils.ZMQServerInfo"))
    allowed.extend(
        (Namespace, f"relax.utils.training.eval_config.{name}")
        for name in ("EvalDatasetConfig", "NamedPromptDataConfig")
    )
    # SFT args retain OmegaConf and sampler state. Their behavior is irrelevant
    # to tensor export; decode only their serialized attributes, without imports.
    allowed.extend(
        (Namespace, name)
        for name in (
            "omegaconf.nodes.AnyNode",
            "omegaconf.base.Metadata",
            "omegaconf.base.ContainerMetadata",
            "omegaconf.dictconfig.DictConfig",
            "omegaconf.listconfig.ListConfig",
            "relax.utils.data.identity_window_sampler.IdentityWindowSampler",
            "relax.utils.data.wholepack.WholepackSampler",
            "relax.utils.model_source.ModelSource",
            "transfer_queue.sampler.seqlen_balanced_sampler.SeqlenBalancedSampler",
        )
    )
    allowed.extend((_MetadataEnum, f"{module}.{name}") for module, names in enum_names.items() for name in names)
    # PyTorch removes every entry supplied to the context on exit. Preserve
    # entries already registered by Megatron for subsequent checkpoint loads.
    registered = set(torch.serialization.get_safe_globals())
    with torch.serialization.safe_globals([entry for entry in allowed if entry not in registered]):
        # Unknown runtime objects fail closed instead of importing Megatron/CUDA.
        return torch.load(source, map_location="cpu", weights_only=True)


def read_lora_args(checkpoint: Path, reader: Any) -> dict[str, Any]:
    import torch.distributed.checkpoint as dcp

    if (checkpoint / "common.pt").is_file():
        common = _load_common(checkpoint / "common.pt")
    else:
        key = "common_state/shard_0_1"
        if key not in reader.read_metadata().state_dict_metadata:
            raise ValueError("LoRA conversion requires saved training args in common.pt or DCP common_state")

        class CommonPlanner(dcp.DefaultLoadPlanner):
            def load_bytes(self, read_item: Any, read_io: Any) -> None:
                self.state_dict[read_item.dest_index.fqn] = _load_common(read_io)

        state = {key: None}
        dcp.load(
            state,
            storage_reader=reader,
            planner=CommonPlanner(flatten_state_dict=False, flatten_sharded_tensors=False),
            no_dist=True,
        )
        common = state[key]
        if isinstance(common, io.BytesIO):
            common.seek(0)
            common = _load_common(common)
        if isinstance(common, list) and len(common) == 1:
            common = common[0]
    args = common.get("args") if isinstance(common, dict) else None
    if isinstance(args, Namespace):
        args = vars(args)
    if not isinstance(args, dict):
        raise ValueError("LoRA checkpoint has no saved training args")
    return args


@dataclass(frozen=True)
class LoRAFactorPair:
    a: str
    b: str
    rank: int


def pair_lora_factors(shapes: dict[str, tuple[int, ...]]) -> dict[str, LoRAFactorPair]:
    """Pair native DCP factor keys and validate their matrix dimensions."""
    pairs = {}
    for key in shapes:
        prefix, separator, side = key.rpartition(".adapter.")
        if not separator or side not in ("linear_in.weight", "linear_out.weight"):
            raise ValueError(f"Unsupported native LoRA factor: {key}")
        if prefix in pairs:
            continue
        a, b = prefix + ".adapter.linear_in.weight", prefix + ".adapter.linear_out.weight"
        if a not in shapes or b not in shapes:
            raise ValueError(f"Checkpoint contains an incomplete LoRA adapter pair: {prefix}")
        a_shape, b_shape = shapes[a], shapes[b]
        if (
            len(a_shape) not in (2, 3)
            or len(a_shape) != len(b_shape)
            or a_shape[:-2] != b_shape[:-2]
            or a_shape[-2] != b_shape[-1]
        ):
            raise ValueError(f"Incompatible LoRA factor shapes for {prefix}: A={a_shape}, B={b_shape}")
        pairs[prefix] = LoRAFactorPair(a, b, a_shape[-2])
    return pairs


@dataclass(frozen=True)
class LoRAMerge:
    base: TensorSlice
    a: TensorSlice
    b: TensorSlice
    # The fused GDN B stores all six local projections on each training rank.
    section: tuple[int, int, int] | None

    def apply(self, state: dict[str, Any], scale: float) -> Any:
        base = state[self.base.key]
        b = state[self.b.key]
        if self.section is not None:
            tp, start, length = self.section
            b = b.reshape(tp, -1, b.shape[-1])[:, start : start + length].reshape(-1, b.shape[-1])
        delta = b.float() @ state[self.a.key].float()
        return delta.mul_(scale).add_(base).to(base.dtype)


@dataclass(frozen=True)
class LoRAConversion:
    mapping: Conversion
    inputs: tuple[TensorSlice, ...]
    merges: tuple[LoRAMerge, ...]
    scale: float
    workspace_bytes: int

    def apply(self, state: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        values = {item.key: state[item.key] for item in self.mapping.inputs}
        for merge in self.merges:
            values[merge.base.key] = merge.apply(state, self.scale)
        return self.mapping.apply(values, config)


def build_lora_conversions(
    tensors: dict[str, Any], config: dict, schema: dict, args: dict
) -> list[Conversion | LoRAConversion]:
    """Bind complete native A/B pairs to the same base slices as ordinary HF
    export."""
    import torch

    rank, alpha = args.get("lora_rank"), args.get("lora_alpha")
    if type(rank) is not int or rank < 1 or type(alpha) not in (int, float) or not math.isfinite(alpha):
        raise ValueError("Native LoRA export requires valid saved lora_rank and lora_alpha")
    if args.get("relax_lora_checkpoint_metadata") is not None:
        raise ValueError("CPU LoRA export requires a full DCP containing the base weights")
    bases = {key: value for key, value in tensors.items() if ".adapter." not in key}
    shapes = {key: tuple(value.size) for key, value in tensors.items() if key not in bases}

    bindings = {}
    floating = (torch.float16, torch.bfloat16, torch.float32)
    for prefix, pair in pair_lora_factors(shapes).items():
        a_key, b_key = pair.a, pair.b
        a_shape, b_shape = shapes[a_key], shapes[b_key]
        if pair.rank != rank:
            raise ValueError(f"LoRA rank mismatch for {prefix}: factors={pair.rank}, saved lora_rank={rank}")
        if tensors[a_key].properties.dtype not in floating or tensors[b_key].properties.dtype not in floating:
            raise ValueError(f"Expected floating-point LoRA factors for {prefix}")
        weight = prefix + ".weight"
        if prefix.endswith(".self_attention.in_proj"):
            tp = args.get("tensor_model_parallel_size")
            if type(tp) is not int or tp < 1 or len(a_shape) != 2:
                raise ValueError(f"GDN LoRA requires saved training TP and 2-D factors: {prefix}")
            start = 0
            for field in ("query", "key", "value", "z", "beta", "alpha"):
                key = f"{weight}.{field}"
                if key not in bases:
                    raise ValueError(f"Missing GDN LoRA base tensor: {key}")
                rows, cols = bases[key].size
                if cols != a_shape[-1] or rows <= 0 or rows % tp:
                    raise ValueError(f"Invalid GDN base shape for TP={tp}: {key}")
                bindings[key] = (a_key, b_key, (tp, start, rows // tp))
                start += rows // tp
            if start * tp != b_shape[0]:
                raise ValueError(f"GDN projection rows do not match LoRA B: {b_key}")
        else:
            if weight not in bases:
                raise ValueError(f"Missing LoRA base tensor in full DCP: {weight}")
            base_shape = tuple(bases[weight].size)
            expected = (*a_shape[:-2], b_shape[-2], a_shape[-1])
            if base_shape != expected:
                message = f"Incompatible LoRA base shape for {weight}: W={base_shape}, A={a_shape}, B={b_shape}"
                if (
                    prefix.endswith((".mlp.experts.experts.linear_fc1", ".mlp.experts.experts.linear_fc2"))
                    and len(base_shape) == 3
                    and base_shape[1:] == expected
                ):
                    message += (
                        ". CPU export requires an explicit expert axis on both factors. "
                        "Legacy shared 2-D factors are unsupported."
                    )
                raise ValueError(message)
            bindings[weight] = (a_key, b_key, None)

    result = []
    used = set()
    for job in build_conversions(bases, config, schema):
        merges = []
        inputs = list(job.inputs)
        workspace = 0
        for base in job.inputs:
            if base.key not in bindings:
                continue
            used.add(base.key)
            if bases[base.key].properties.dtype not in floating:
                raise ValueError(f"Expected an unquantized DCP base for LoRA: {base.key}")
            a_key, b_key, section = bindings[base.key]
            shape, offset = base.shape, base.offset
            a = TensorSlice(a_key, (*shape[:-2], rank, shape[-1]), (*offset[:-2], 0, offset[-1]))
            rows, row_offset = (tensors[b_key].size[-2], 0) if section else (shape[-2], offset[-2])
            b = TensorSlice(b_key, (*shape[:-2], rows, rank), (*offset[:-2], row_offset, 0))
            merges.append(LoRAMerge(base, a, b, section))
            inputs.extend((a, b))
            # FP32 factors/product, reordered B and cast base values live alongside the mapping inputs.
            workspace += 4 * (math.prod(a.shape) + 2 * math.prod(b.shape) + 2 * math.prod(shape))
        if merges:
            result.append(LoRAConversion(job, tuple(dict.fromkeys(inputs)), tuple(merges), alpha / rank, workspace))
        else:
            result.append(job)
    if missing := bindings.keys() - used:
        raise ValueError(f"No HF mapping for LoRA base: {min(missing)}")
    return result
