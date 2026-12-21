# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import copy
import hashlib
import inspect
import json
import os
import re
from argparse import Namespace
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path

import torch

# TODO: may need to copy those 2 functions and do refactoring.
from megatron.training.checkpointing import load_checkpoint as _load_checkpoint_megatron
from megatron.training.checkpointing import save_checkpoint as _save_checkpoint_megatron
from megatron.training.global_vars import get_args

from relax.engine.sft.runtime import is_rm_mode
from relax.models import CHECKPOINT_BASE_REQUIREMENTS
from relax.utils import megatron_bridge_utils
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.hf_page_cache import warm_hf_checkpoint_page_cache
from relax.utils.logging_utils import get_logger
from relax.utils.model_source import is_model_source_alias
from relax.utils.training.ppo_utils import (
    update_task_head_master_weights,
    use_critic_lm_head_for_hf_load,
    use_sequence_classification_lm_head_for_hf_load,
)

from .checkpoint_metadata import (
    _checkpoint_has_optimizer_state,
    _collective_checkpoint_probe,
    validate_native_checkpoint,
)
from .compat import (
    patch_hybrid_optimizer_native_fp32_checkpoint_load,
    patch_te_optimizer_remainder_initialization,
    preserve_hdo_dp_reshardable_steps_on_load,
)


try:
    # Here we patch out the `validate_non_overlapping_shards_metadata` in both functions
    # because it is really slow for large models with many shards.
    # TODO: find a less hacky way to do this.
    import torch.distributed as dist
    import torch.distributed._shard.sharding_spec as shard_spec
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
    from torch.distributed._shard.sharded_tensor.shard import Shard
    from torch.distributed._shard.sharded_tensor.utils import _parse_and_validate_remote_device
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    def __post_init__(self):
        pass

    EnumerableShardingSpec.__post_init__ = __post_init__

    @classmethod
    def _init_from_local_shards_and_global_metadata(  # type: ignore[override]
        cls,
        local_shards: list[Shard],
        sharded_tensor_metadata: ShardedTensorMetadata,
        process_group=None,
        init_rrefs=False,
        sharding_spec=None,
    ) -> ShardedTensor:
        """Initialize a ShardedTensor with local shards and a global
        ShardedTensorMetadata built on each rank.

        Warning: This API is experimental and subject to change. It does
                 not do cross rank validations, and fully rely on the user
                 for the correctness of sharded_tensor_metadata on each rank
        """
        process_group = cls._normalize_pg(process_group)
        current_rank = dist.get_rank()  # intentional to get global rank

        shards_metadata = sharded_tensor_metadata.shards_metadata

        local_shard_metadatas = []

        # collect local shard metadatas from the global sharded_tensor_metadata
        for shard_metadata in shards_metadata:  # type: ignore[attr-defined]
            rank, local_device = _parse_and_validate_remote_device(process_group, shard_metadata.placement)

            if current_rank == rank:
                local_shard_metadatas.append(shard_metadata)

        shards_metadata = sharded_tensor_metadata.shards_metadata
        tensor_properties = sharded_tensor_metadata.tensor_properties

        if sharding_spec is None:
            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)
        else:
            spec = sharding_spec

        sharded_tensor = ShardedTensor.__new__(
            ShardedTensor,
            spec,
            sharded_tensor_metadata.size,
            dtype=tensor_properties.dtype,
            layout=tensor_properties.layout,
            pin_memory=tensor_properties.pin_memory,
            requires_grad=tensor_properties.requires_grad,
        )

        # done validation, add local_shards
        sharded_tensor._local_shards = local_shards
        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)

        # run post initialization, i.e. map registration, rpc initialization
        sharded_tensor._post_init()
        return sharded_tensor

    ShardedTensor._init_from_local_shards_and_global_metadata = _init_from_local_shards_and_global_metadata

except ImportError:
    pass

logger = get_logger(__name__)

REWARD_MODEL_HEAD_TYPE = "reward_model_terminal_v1"

__all__ = ["REWARD_MODEL_HEAD_TYPE", "load_checkpoint", "save_checkpoint"]


def _checkpoint_iteration_dir(load_path: str | Path, ckpt_step: int | None = None) -> Path:
    path = Path(load_path)
    if re.fullmatch(r"iter_\d{7}", path.name):
        return path
    tracker = path / "latest_checkpointed_iteration.txt"
    try:
        metadata = tracker.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(f"cannot resolve Megatron checkpoint iteration from {tracker}") from exc
    if metadata == "release":
        return path / "release"
    try:
        iteration = int(metadata)
    except ValueError as exc:
        raise RuntimeError(f"cannot resolve Megatron checkpoint iteration from {tracker}") from exc
    if ckpt_step is not None:
        iteration = int(ckpt_step)
    if iteration < 0:
        raise RuntimeError(f"Megatron checkpoint iteration must be non-negative, got {iteration}")
    return path / f"iter_{iteration:07d}"


def _metadata_value(metadata, name: str):
    return metadata.get(name) if isinstance(metadata, dict) else getattr(metadata, name, None)


def _validate_reward_model_tensor_metadata(tensor_metadata: dict, hidden_size: int) -> None:
    head_keys = [
        str(key)
        for key in tensor_metadata
        if not str(key).startswith("optimizer.") and ("output_layer." in str(key) or "reward_model_head." in str(key))
    ]
    weight_keys = [key for key in head_keys if key.endswith("output_layer.weight")]
    if len(weight_keys) != 1:
        raise RuntimeError(
            f"RM resume requires exactly one output_layer.weight checkpoint tensor, found {weight_keys}"
        )
    unexpected = [key for key in head_keys if key != weight_keys[0]]
    if unexpected:
        raise RuntimeError(f"RM checkpoint contains unexpected scalar-head tensors: {unexpected}")
    entry = tensor_metadata[weight_keys[0]]
    shape = tuple(getattr(entry, "global_shape", getattr(entry, "shape", ())))
    expected = (1, int(hidden_size))
    if shape != expected:
        raise RuntimeError(f"RM output_layer.weight shape mismatch: checkpoint={shape}, expected={expected}")


def _load_checkpoint_metadata(args, ddp_model, checkpoint_dir: Path) -> dict:
    from megatron.core import dist_checkpointing

    role = getattr(ddp_model[0], "role", "actor")
    current_is_rm = role == "actor" and is_rm_mode(args)
    if current_is_rm and checkpoint_dir.name == "release":
        raise RuntimeError(
            "RM resume rejects release checkpoints because optimizer, scheduler, and RNG state are absent"
        )
    if not dist_checkpointing.check_is_distributed_checkpoint(str(checkpoint_dir)):
        if current_is_rm:
            raise RuntimeError(
                "RM resume requires a distributed checkpoint with contract metadata; legacy Megatron "
                "checkpoints are not supported"
            )
        return {}
    common = dist_checkpointing.load_common_state_dict(checkpoint_dir)
    saved_args = common.get("args")
    if saved_args is None:
        if current_is_rm:
            raise RuntimeError(f"checkpoint {checkpoint_dir} is missing saved args metadata")
        return common
    saved_loss_type = _metadata_value(saved_args, "loss_type")
    if saved_loss_type == "sft" and _metadata_value(saved_args, "sft_objective") == "reward_model":
        saved_loss_type = "rm"
    saved_head_type = _metadata_value(saved_args, "head_type")
    saved_role = _metadata_value(saved_args, "checkpoint_role")
    saved_is_rm = saved_loss_type == "rm" or saved_head_type == REWARD_MODEL_HEAD_TYPE

    if current_is_rm:
        if (saved_loss_type, saved_head_type, saved_role) != (
            "rm",
            REWARD_MODEL_HEAD_TYPE,
            "actor",
        ):
            raise RuntimeError(
                "RM resume requires checkpoint metadata "
                "loss_type=rm, head_type=reward_model_terminal_v1, checkpoint_role=actor; "
                f"got loss_type={saved_loss_type!r}, head_type={saved_head_type!r}, role={saved_role!r}"
            )
        incompatible_flags = [
            name
            for name in ("no_load_optim", "no_load_rng", "finetune", "reset_optimizer_states")
            if bool(getattr(args, name, False))
        ]
        if incompatible_flags:
            raise RuntimeError(
                f"RM resume must restore optimizer, scheduler, and RNG state; incompatible flags: {incompatible_flags}"
            )
        tensor_metadata = dist_checkpointing.load_tensors_metadata(str(checkpoint_dir))
        _validate_reward_model_tensor_metadata(tensor_metadata, int(args.hidden_size))
    elif saved_is_rm:
        target = "PPO critic" if role == "critic" else "non-RM actor/SFT"
        raise RuntimeError(f"{target} load rejects reward-model checkpoints")
    return common


_LORA_CHECKPOINT_METADATA_ATTR = "relax_lora_checkpoint_metadata"
_LORA_CHECKPOINT_FORMAT_VERSION = 1


def _filter_lora_checkpoint_state_dict(state_dict: dict, *, metadata: dict | None = None) -> dict:
    """Keep LoRA model shards while retaining resumable common/optimizer
    state."""
    from relax.utils.megatron_peft_utils import is_lora_adapter_param

    for key in tuple(state_dict):
        if re.fullmatch(r"model\d*", key):
            model_state = state_dict[key]
            if not isinstance(model_state, dict):
                raise TypeError(f"Expected a dict for checkpoint entry {key!r}, got {type(model_state).__name__}.")
            state_dict[key] = {name: value for name, value in model_state.items() if is_lora_adapter_param(str(name))}

    if metadata is not None:
        checkpoint_args = copy.copy(state_dict["args"])
        setattr(checkpoint_args, _LORA_CHECKPOINT_METADATA_ATTR, metadata)
        state_dict["args"] = checkpoint_args
    return state_dict


@contextmanager
def _patch_lora_checkpoint_state_dict(*, metadata: dict | None = None):
    """Temporarily filter MCore's generated model state to LoRA tensors.

    The original generator runs first so the distributed optimizer can derive
    its shard mapping from the complete model state. The optimizer itself only
    owns trainable parameters, so its state remains resumable while frozen
    base-model tensors are removed afterwards.
    """
    import megatron.training.checkpointing as checkpointing

    original_generate_state_dict = checkpointing.generate_state_dict

    def generate_lora_state_dict(*args, **kwargs):
        state_dict = original_generate_state_dict(*args, **kwargs)
        return _filter_lora_checkpoint_state_dict(state_dict, metadata=metadata)

    checkpointing.generate_state_dict = generate_lora_state_dict
    try:
        yield
    finally:
        checkpointing.generate_state_dict = original_generate_state_dict


def _global_trainable_lora_parameter_names(model) -> tuple[str, ...]:
    import torch.distributed as dist
    from megatron.core.utils import unwrap_model

    from relax.utils.megatron_peft_utils import is_lora_adapter_param

    chunks = unwrap_model(model)
    if not isinstance(chunks, list):
        chunks = [chunks]

    local_names: list[str] = []
    invalid_names: list[str] = []
    for chunk in chunks:
        for name, parameter in chunk.named_parameters():
            if not parameter.requires_grad:
                continue
            (local_names if is_lora_adapter_param(name) else invalid_names).append(name)

    gathered: list[tuple[list[str], list[str]]]
    if dist.is_initialized():
        group = get_gloo_group()
        gathered = [([], []) for _ in range(dist.get_world_size(group=group))]
        dist.all_gather_object(gathered, (local_names, invalid_names), group=group)
    else:
        gathered = [(local_names, invalid_names)]

    all_lora = sorted({name for names, _ in gathered for name in names})
    all_invalid = sorted({name for _, names in gathered for name in names})
    if all_invalid:
        preview = ", ".join(all_invalid[:8])
        raise RuntimeError(
            "--save-lora-only requires every trainable model parameter to be a LoRA adapter; "
            f"found {len(all_invalid)} non-LoRA trainable parameter(s): {preview}"
        )
    if not all_lora:
        raise RuntimeError("--save-lora-only found no trainable LoRA adapter parameters.")
    return tuple(all_lora)


def _lora_checkpoint_metadata(args, trainable_names: tuple[str, ...]) -> dict:
    return {
        "format_version": _LORA_CHECKPOINT_FORMAT_VERSION,
        "base_hf_checkpoint": _hf_checkpoint_identity(args.hf_checkpoint),
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_modules": tuple(args.lora_target_modules or ()),
        "lora_scope": args.lora_scope,
        "lora_merge_mode": args.lora_merge_mode,
        "lora_adapter_mode": args.lora_adapter_mode,
        "tensor_model_parallel_size": args.tensor_model_parallel_size,
        "pipeline_model_parallel_size": args.pipeline_model_parallel_size,
        "context_parallel_size": args.context_parallel_size,
        "expert_model_parallel_size": args.expert_model_parallel_size,
        "expert_tensor_parallel_size": getattr(args, "expert_tensor_parallel_size", 1),
        "virtual_pipeline_model_parallel_size": getattr(args, "virtual_pipeline_model_parallel_size", None),
        "pipeline_model_parallel_layout": str(getattr(args, "pipeline_model_parallel_layout", None)),
        "decoder_first_pipeline_num_layers": getattr(args, "decoder_first_pipeline_num_layers", None),
        "decoder_last_pipeline_num_layers": getattr(args, "decoder_last_pipeline_num_layers", None),
        "num_layers_per_virtual_pipeline_stage": getattr(args, "num_layers_per_virtual_pipeline_stage", None),
        "world_size": args.world_size,
        "data_parallel_size": getattr(args, "data_parallel_size", None),
        "trainable_parameter_names": trainable_names,
    }


@lru_cache(maxsize=8)
def _hf_checkpoint_identity(path: str) -> dict[str, str | None]:
    root = Path(path)

    def digest(filename: str) -> str | None:
        candidate = root / filename
        if not candidate.is_file():
            return None
        return hashlib.sha256(candidate.read_bytes()).hexdigest()

    index_path = next(
        (
            candidate
            for candidate in (
                root / "model.safetensors.index.json",
                root / "pytorch_model.bin.index.json",
            )
            if candidate.is_file()
        ),
        None,
    )
    identity = {
        "config_sha256": digest("config.json"),
        "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest() if index_path else None,
    }
    shard_names: list[str] = []
    if index_path is not None:
        index = json.loads(index_path.read_text())
        shard_names = sorted(set(index.get("weight_map", {}).values()))
    elif root.is_dir():
        shard_names = sorted(
            candidate.name for pattern in ("*.safetensors", "pytorch_model*.bin") for candidate in root.glob(pattern)
        )

    shard_stats = []
    for name in shard_names:
        shard = root / name
        if not shard.is_file():
            raise FileNotFoundError(f"HF base checkpoint shard is missing: {shard}")
        stat = shard.stat()
        shard_stats.append((name, stat.st_size, stat.st_mtime_ns))
    if shard_stats:
        encoded = json.dumps(shard_stats, separators=(",", ":"), ensure_ascii=True).encode()
        identity["shard_stat_sha256"] = hashlib.sha256(encoded).hexdigest()
        identity["shard_count"] = str(len(shard_stats))
    if not shard_stats:
        identity["path"] = str(root.resolve())
    return identity


@contextmanager
def _strict_lora_checkpoint_dcp_load(args):
    previous = args.dist_ckpt_strictness
    args.dist_ckpt_strictness = "raise_all"
    try:
        yield
    finally:
        args.dist_ckpt_strictness = previous


@contextmanager
def _preserve_hybrid_optimizer_steps_on_load():
    """Keep Adam steps when MCore rebuilds CPU-offload sub-optimizers.

    MCore reconstructs the common HybridDeviceOptimizer step from checkpoint
    param groups, but writes it into the pre-load state.  ``load_state_dict``
    then replaces that state with the distributed shards, which do not carry
    the scalar step.  Inject the reconstructed value into those incoming shards
    so the HybridDeviceOptimizer post-load hook can propagate it to the newly
    built CPU/GPU sub-optimizers.
    """
    try:
        from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    except ImportError:
        yield
        return

    original_hybrid_load = HybridDeviceOptimizer.load_state_dict
    original_distributed_load = DistributedOptimizer.load_state_dict
    loaded_steps: list[tuple[HybridDeviceOptimizer, int]] = []

    def load_state_dict_with_step(optimizer, state_dict):
        steps = {group["step"] for group in state_dict.get("param_groups", ()) if "step" in group}
        checkpoint_step = None
        if len(steps) == 1:
            checkpoint_step = next(iter(steps))
            step = torch.tensor(checkpoint_step, dtype=torch.float32, device="cpu")
            for state in state_dict.get("state", {}).values():
                if isinstance(state, dict):
                    # ``dummy_step()`` may already have populated this incoming
                    # state with step 1.  The checkpoint param group is the
                    # authoritative value and must replace that bootstrap step.
                    state["step"] = step.detach().clone()
        result = original_hybrid_load(optimizer, state_dict)
        if checkpoint_step is not None:
            step = torch.tensor(checkpoint_step, dtype=torch.float32, device="cpu")
            for state in optimizer.state.values():
                if isinstance(state, dict):
                    state["step"] = step.detach().clone()
            for sub_optimizer in optimizer.sub_optimizers:
                for state in sub_optimizer.state.values():
                    if isinstance(state, dict):
                        state["step"] = step.detach().clone()
                for group in sub_optimizer.param_groups:
                    group["step"] = int(checkpoint_step)
            for group in optimizer.param_groups:
                group["step"] = int(checkpoint_step)
        return result

    def load_distributed_state_dict_with_step(optimizer, state_dict):
        groups = state_dict.get("optimizer", {}).get("param_groups", ())
        steps = {group["step"] for group in groups if "step" in group}
        result = original_distributed_load(optimizer, state_dict)
        if isinstance(optimizer.optimizer, HybridDeviceOptimizer) and len(steps) == 1:
            loaded_steps.append((optimizer.optimizer, int(next(iter(steps)))))
        return result

    HybridDeviceOptimizer.load_state_dict = load_state_dict_with_step
    DistributedOptimizer.load_state_dict = load_distributed_state_dict_with_step
    try:
        yield
    finally:
        HybridDeviceOptimizer.load_state_dict = original_hybrid_load
        DistributedOptimizer.load_state_dict = original_distributed_load
        # Parameter-state loading happens after ``DistributedOptimizer.load_state_dict``
        # and may rebuild HDO's sub-optimizers once more.  Apply the checkpoint
        # step only after the complete DCP load has returned.
        for optimizer, checkpoint_step in loaded_steps:
            step = torch.tensor(checkpoint_step, dtype=torch.float32, device="cpu")
            for state in optimizer.state.values():
                if isinstance(state, dict):
                    state["step"] = step.detach().clone()
            for sub_optimizer in optimizer.sub_optimizers:
                for state in sub_optimizer.state.values():
                    if isinstance(state, dict):
                        state["step"] = step.detach().clone()
                for group in sub_optimizer.param_groups:
                    group["step"] = checkpoint_step
            for group in optimizer.param_groups:
                group["step"] = checkpoint_step


def _sync_hybrid_optimizer_checkpoint_steps(optimizer) -> None:
    """Copy the real Adam step back to HybridDeviceOptimizer param groups."""
    try:
        from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer
    except ImportError:
        return

    pending = [optimizer]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, HybridDeviceOptimizer):
            steps = {
                int(state["step"].item() if torch.is_tensor(state["step"]) else state["step"])
                for state in current.state.values()
                if isinstance(state, dict) and "step" in state
            }
            if len(steps) > 1:
                raise RuntimeError(f"HybridDeviceOptimizer has inconsistent checkpoint steps: {sorted(steps)}")
            if steps:
                step = next(iter(steps))
                for group in current.param_groups:
                    group["step"] = step
                for sub_optimizer in current.sub_optimizers:
                    for group in sub_optimizer.param_groups:
                        group["step"] = step
        chained = getattr(current, "chained_optimizers", None)
        if chained is not None:
            # ChainedOptimizer.optimizer only permits a single child. Walk the
            # children directly for chains containing dense and expert optimizers.
            pending.extend(chained)
            continue
        nested = getattr(current, "optimizer", None)
        if nested is not None:
            pending.append(nested)


@contextmanager
def _validate_lora_model_state_load(model):
    """Allow omitted frozen base keys, but never omit an adapter key
    silently."""
    from megatron.core.utils import unwrap_model

    from relax.utils.megatron_peft_utils import is_lora_adapter_param

    chunks = unwrap_model(model)
    chunks = chunks if isinstance(chunks, (list, tuple)) else [chunks]
    original_loaders = []
    for chunk in chunks:
        original = chunk.load_state_dict
        original_loaders.append((chunk, original))

        def checked_load_state_dict(state_dict, strict=True, _original=original):
            result = _original(state_dict, strict=False)
            missing_adapters = [key for key in result.missing_keys if is_lora_adapter_param(key)]
            if missing_adapters or result.unexpected_keys:
                raise RuntimeError(
                    "Lightweight LoRA model-state load mismatch: "
                    f"missing_adapters={missing_adapters[:8]}, unexpected={result.unexpected_keys[:8]}"
                )
            return result

        chunk.load_state_dict = checked_load_state_dict
    try:
        yield
    finally:
        for chunk, original in original_loaders:
            chunk.load_state_dict = original


def _resolve_checkpoint_iteration_dir(load_path: str | Path, ckpt_step: int | None = None) -> Path | None:
    """Resolve the concrete iteration directory megatron will load from.

    Accepts an iteration directory directly for internal metadata reads. For a
    checkpoint root, a positive ``--ckpt-step`` overrides a numeric tracker,
    while a ``release`` tracker always selects the release directory, matching
    Megatron's load behavior. Zero does not override the tracker.
    """
    path = Path(load_path)
    if re.fullmatch(r"iter_\d{7}", path.name):
        return path
    iteration = None
    tracker = path / "latest_checkpointed_iteration.txt"
    if tracker.is_file():
        value = tracker.read_text().strip()
        if value.isdigit():
            iteration = int(value)
        elif value == "release":
            return path / "release"
        else:
            raise ValueError(f"Invalid checkpoint iteration in {tracker}: {value!r}")
    if ckpt_step:
        iteration = ckpt_step
    if iteration is None:
        return None
    return path / f"iter_{iteration:07d}"


def _validate_lora_checkpoint_metadata(args, model, metadata: dict) -> None:
    if metadata.get("format_version") != _LORA_CHECKPOINT_FORMAT_VERSION:
        raise RuntimeError(
            f"Unsupported lightweight LoRA checkpoint format version: {metadata.get('format_version')!r}."
        )
    expected = _lora_checkpoint_metadata(args, _global_trainable_lora_parameter_names(model))
    mismatches = {
        key: (metadata.get(key), expected.get(key)) for key in expected if metadata.get(key) != expected.get(key)
    }
    if mismatches:
        details = ", ".join(f"{key}: checkpoint={old!r}, current={new!r}" for key, (old, new) in mismatches.items())
        raise RuntimeError(f"Lightweight LoRA checkpoint is incompatible with the current run: {details}")


def _checkpoint_base_check(model):
    config = getattr(model[0], "config", None) if model else None
    return getattr(config, "relax_checkpoint_base_check", None)


def _checkpoint_hybrid_pattern(model) -> str | None:
    """Read the built decoder's global Hybrid layout."""
    from megatron.core.models.hybrid.hybrid_model import HybridModel

    for chunk in model:
        while chunk is not None:
            for candidate in (chunk, getattr(chunk, "language_model", None)):
                if isinstance(candidate, HybridModel) and candidate.hybrid_layer_pattern:
                    return candidate.hybrid_layer_pattern
            chunk = getattr(chunk, "module", None)
    return None


_QWEN_CHECKPOINT_LAYOUT_GUIDANCE = (
    "Resume this checkpoint with the original runtime to keep optimizer and scheduler state. "
    "To start under the current runtime, export Hugging Face weights with the original runtime "
    "and initialize a new run from those weights."
)


def _probe_unmarked_qwen_checkpoint_layout(common: dict, directory: Path, runtime_pattern: str) -> str | None:
    """Recognize split Qwen layouts and reject fused checkpoints."""
    from megatron.core.dist_checkpointing import load_tensors_metadata

    saved_args = common.get("args")
    if (
        not saved_args
        or _metadata_value(saved_args, "hybrid_layer_pattern")
        or _metadata_value(saved_args, "hybrid_override_pattern")
    ):
        return None

    main_pattern = runtime_pattern.partition("/")[0].replace("|", "")
    if not re.fullmatch(r"(?:[G*][-E])+", main_pattern):
        return None
    block_count = len(main_pattern) // 2
    if _metadata_value(saved_args, "num_layers") != block_count:
        return None

    role_pattern = re.compile(r"^((?:language_model\.)?decoder\.layers\.)(\d+)\.(mlp|self_attention)\.")
    roles_by_prefix = {}
    for key in load_tensors_metadata(directory):
        if match := role_pattern.match(key):
            prefix, layer, role = match.groups()
            # Some mixer specs serialize a standalone norm under the fused
            # FC1 norm key, even though the mixer owns no FFN weights.
            if role == "mlp" and key[match.end() :].startswith("linear_fc1.layer_norm_"):
                continue
            roles_by_prefix.setdefault(prefix, {}).setdefault(int(layer), set()).add(role)
    if not roles_by_prefix:
        return None
    if len(roles_by_prefix) > 1:
        raise RuntimeError("This torch_dist checkpoint has ambiguous numbered decoder namespaces.")
    layers = next(iter(roles_by_prefix.values()))
    fused_roles = {"mlp", "self_attention"}
    if any(layer_roles == fused_roles for layer_roles in layers.values()):
        if layers.keys() == set(range(block_count)) and all(
            layer_roles == fused_roles for layer_roles in layers.values()
        ):
            raise RuntimeError(
                "This torch_dist checkpoint uses the legacy fused Qwen3.5 decoder layout. "
                f"{_QWEN_CHECKPOINT_LAYOUT_GUIDANCE}"
            )
        raise RuntimeError(
            "This torch_dist checkpoint has a mixed or incomplete numbered decoder layout. "
            f"{_QWEN_CHECKPOINT_LAYOUT_GUIDANCE}"
        )

    # A split Hybrid FFN occupies a physical position beyond the HF block count.
    if "mlp" in layers.get(len(main_pattern) - 1, ()):
        return runtime_pattern
    return None


def _validate_rank_local_qwen_hybrid_state(state_dict: dict, model, runtime_pattern: str | None) -> None:
    """Validate the rank-local decoder layout before loading weights."""
    if runtime_pattern is None:
        return
    main_pattern = runtime_pattern.partition("/")[0]
    decoder_layers = main_pattern.replace("|", "")
    # Qwen's split decoder can contain only full-attention mixers when
    # full_attention_interval=1. The alternating physical slots identify it.
    if not re.fullmatch(r"(?:[G*][-E])+", decoder_layers):
        return

    saved_args = state_dict.get("args")
    saved_pattern = _metadata_value(saved_args, "hybrid_layer_pattern") or _metadata_value(
        saved_args, "hybrid_override_pattern"
    )
    guidance = _QWEN_CHECKPOINT_LAYOUT_GUIDANCE
    if saved_pattern and (saved_main_pattern := saved_pattern.partition("/")[0]) != main_pattern:
        raise RuntimeError(
            "Rank-local torch checkpoint uses a different Qwen decoder layout or pipeline partition "
            f"(checkpoint={saved_main_pattern!r}, current={main_pattern!r}). {guidance}"
        )

    # The native writer records one explicit entry for every local chunk,
    # including empty chunks. A missing entry cannot represent partial weights.
    model_keys = ("model",) if len(model) == 1 else tuple(f"model{i}" for i in range(len(model)))
    saved_model_keys = {key for key in state_dict if re.fullmatch(r"model\d*", key)}
    if saved_model_keys != set(model_keys):
        raise RuntimeError(
            "Rank-local torch checkpoint has incompatible model chunk keys "
            f"(checkpoint={sorted(saved_model_keys)}, current={list(model_keys)}). {guidance}"
        )

    # These role prefixes describe the physical layer slots independently of
    # TE extra state and adapter parameter names. Old GPT blocks contain both
    # roles at one position, whereas each Hybrid position has only one.
    role_pattern = re.compile(r"^((?:module\.)*(?:language_model\.)?decoder\.layers\.\d+\.(?:mlp|self_attention))\.")

    def layer_roles(model_state: dict) -> set[str]:
        return {
            match[1]
            for key, value in model_state.items()
            if torch.is_tensor(value) and not key.endswith("._extra_state") and (match := role_pattern.match(key))
        }

    for model_key, chunk in zip(model_keys, model, strict=True):
        saved_chunk = state_dict[model_key]
        current_chunk = chunk.state_dict()
        if not isinstance(saved_chunk, dict) or (not saved_chunk and current_chunk):
            raise RuntimeError(f"Rank-local torch checkpoint has no usable state for {model_key}. {guidance}")
        expected = layer_roles(current_chunk)
        actual = layer_roles(saved_chunk)
        unexpected = actual - expected
        missing = expected - actual
        if unexpected or (missing and not saved_pattern):
            raise RuntimeError(
                f"Rank-local torch checkpoint has incompatible Qwen decoder layer roles in {model_key} "
                f"(unexpected={sorted(unexpected)[:4]}, missing={sorted(missing)[:4]}). {guidance}"
            )


def save_checkpoint(*args, lora_only: bool = False, **kwargs):
    """Save either the regular full DCP or a resumable LoRA-only DCP."""
    model = args[1] if len(args) > 1 else kwargs["model"]
    check_base = _checkpoint_base_check(model)
    if check_base is not None:
        from megatron.training.checkpointing import get_checkpoint_name

        iteration = args[0] if args else kwargs["iteration"]
        directory = Path(get_checkpoint_name(get_args().save, iteration, return_base_dir=True))

        def record_base() -> None:
            if not dist.is_initialized() or dist.get_rank(get_gloo_group()) == 0:
                check_base(directory, record=True)

        _collective_checkpoint_probe(record_base)
    # ROCm Core 4a4de8657 lacks the layout-aware loader. Retire the save/load
    # probes when all supported builds expose HybridModel and checkpoint_hybrid_pattern.
    if "checkpoint_hybrid_pattern" in inspect.signature(_load_checkpoint_megatron).parameters:
        if (pattern := _checkpoint_hybrid_pattern(model)) is not None:
            get_args().hybrid_layer_pattern = pattern
    if not lora_only:
        return _save_checkpoint_megatron(*args, **kwargs)

    runtime_args = get_args()
    optimizer = args[2] if len(args) > 2 else kwargs.get("optimizer")
    _sync_hybrid_optimizer_checkpoint_steps(optimizer)
    trainable_names = _global_trainable_lora_parameter_names(model)
    metadata = _lora_checkpoint_metadata(runtime_args, trainable_names)
    with _patch_lora_checkpoint_state_dict(metadata=metadata):
        return _save_checkpoint_megatron(*args, **kwargs)


def _alias_renamed_transfer_queue_enum() -> None:
    """Back-compat for checkpoints saved with transfer_queue < 0.1.10.dev0.

    The streaming dataloader persists a ``ZMQServerInfo`` (with a ``Role`` enum
    field) into Megatron's ``common.pt``. transfer_queue >= 0.1.10.dev0 (now the
    minimum required version, see ``relax/utils/arguments.py``) renamed that enum
    ``TransferQueueRole`` -> ``Role`` while keeping the member values identical.
    Older checkpoints pickle the old class path, so ``torch.load`` raises
    ``AttributeError: Can't get attribute 'TransferQueueRole'``. Re-expose the old
    name as an alias so those checkpoints unpickle to the correct ``Role`` member.
    The restored connection info is stale and gets re-initialized on resume, so
    this only affects deserialization.
    """
    try:
        from transfer_queue.utils import enum_utils
    except ImportError:
        return
    if not hasattr(enum_utils, "TransferQueueRole") and hasattr(enum_utils, "Role"):
        enum_utils.TransferQueueRole = enum_utils.Role


def _checkpoint_load_state(load_path: str, args: Namespace, load_optimizer: bool) -> dict:
    """Probe only host metadata before deciding which collective loader to
    use."""
    exists = Path(load_path).exists() and _is_dir_nonempty(load_path)
    megatron = exists and (is_megatron_checkpoint(load_path) or bool(getattr(args, "ckpt_step", None)))
    iteration_dir = (
        _resolve_checkpoint_iteration_dir(load_path, ckpt_step=getattr(args, "ckpt_step", None)) if megatron else None
    )
    valid_iteration = iteration_dir is not None and iteration_dir.is_dir()
    return {
        "load_path": str(load_path),
        "load_optimizer": load_optimizer,
        "exists": exists,
        "megatron": megatron,
        "iteration_dir": str(iteration_dir) if iteration_dir is not None else None,
        "valid_iteration": valid_iteration,
        "has_optimizer": (_checkpoint_has_optimizer_state(iteration_dir, args) if valid_iteration else True),
        "hf": exists and not megatron and _is_hf_checkpoint(load_path),
    }


def _refill_frozen_ple_tables(model) -> None:
    """Refill a frozen PLE table that the distributed checkpoint does not
    carry.

    A Megatron resume loads the DCP and skips the HF conversion, which is the
    only other path that fills the qwen4_exp n-gram table. With
    ``QWEN4_EXP_PLE_TABLE_IN_DCP=0`` the table is not in the DCP; a frozen
    table is constant, so refilling it from its own ``ple_table_dir`` restores
    the state the run had. A trainable table is left unloaded on purpose: its
    first forward raises instead of silently training against the original HF
    table.
    """
    chunks = model if isinstance(model, (list, tuple)) else [model]
    for chunk in chunks:
        for module in chunk.modules():
            load_table = getattr(module, "load_table", None)
            if load_table is None or getattr(module, "_table_loaded", True):
                continue
            weight = getattr(module, "weight", None)
            table_path = getattr(module, "table_path", None)
            if weight is None or table_path is None or weight.requires_grad:
                continue
            logger.info(f"Resuming: refilling the frozen PLE table from {table_path}")
            load_table()


def load_checkpoint(
    ddp_model,
    optimizer,
    opt_param_scheduler,
    checkpointing_context,
    skip_load_to_model_and_opt,
    *,
    sft_cache_checked: bool = False,
):
    # ref: how megatron `load_checkpoint` gets directory
    args = get_args()
    load_path = args.load

    load_optimizer = (
        optimizer is not None and not getattr(args, "no_load_optim", False) and not getattr(args, "finetune", False)
    )
    state = _collective_checkpoint_probe(lambda: _checkpoint_load_state(load_path, args, load_optimizer))
    exist = state["exists"]

    if state["megatron"]:
        from relax.backends.megatron.fsdp_pp_patch import check_fsdp_pp_checkpoint_support

        check_fsdp_pp_checkpoint_support(args)
        current_is_rm = is_rm_mode(args) and getattr(ddp_model[0], "role", "actor") == "actor"
        iter_dir = state["iteration_dir"]
        # A Megatron release checkpoint is explicitly a weights-only source.
        release = iter_dir is not None and Path(iter_dir).name == "release"
        load_optimizer = load_optimizer and not release
        resume_kwargs = {}
        # ROCm Core 4a4de865 lacks this keyword. Remove the probe when all supported loaders accept it.
        native_parameters = inspect.signature(_load_checkpoint_megatron).parameters
        if "restore_training_state" in native_parameters:
            resume_kwargs["restore_training_state"] = load_optimizer
        if "preserve_scheduler_progress" in native_parameters:
            resume_kwargs["preserve_scheduler_progress"] = True
        if not state["valid_iteration"]:
            if current_is_rm:
                raise RuntimeError(f"RM resume requires an existing checkpoint iteration: {iter_dir}")
            raise RuntimeError(
                f"Cannot resume from {load_path}: iteration directory {iter_dir} does not exist "
                "(deleted or interrupted save). Choose an explicit HF source to start a new run."
            )

        if load_optimizer and not state["has_optimizer"]:
            if current_is_rm:
                raise RuntimeError(f"RM resume requires optimizer state in checkpoint {iter_dir}")
            raise RuntimeError(
                f"Checkpoint {iter_dir} contains no optimizer state (saved with --no-save-optim). "
                "Use --no-load-optim or --finetune for intentional weights-only loading."
            )

        runtime_pattern = (
            _checkpoint_hybrid_pattern(ddp_model) if "checkpoint_hybrid_pattern" in native_parameters else None
        )
        if runtime_pattern is not None:
            args.hybrid_layer_pattern = runtime_pattern
        if "validate_rank_local_model_state" in native_parameters:

            def validate_rank_local_model_state(state_dict):
                # Every checkpoint rank agrees before any rank writes model tensors.
                _collective_checkpoint_probe(
                    lambda: _validate_rank_local_qwen_hybrid_state(state_dict, ddp_model, runtime_pattern)
                )

            resume_kwargs["validate_rank_local_model_state"] = validate_rank_local_model_state

        _alias_renamed_transfer_queue_enum()
        if load_optimizer and args.use_precision_aware_optimizer and patch_te_optimizer_remainder_initialization():
            logger.info("Applied dtype-aware TE optimizer remainder initialization for checkpoint load")
        if (
            optimizer is not None
            and getattr(args, "optimizer_cpu_offload", False)
            and patch_hybrid_optimizer_native_fp32_checkpoint_load()
        ):
            logger.info("Applied compatibility fix for native-FP32 CPU-offloaded optimizer checkpoint load")

        def probe_metadata():
            check_base = _checkpoint_base_check(ddp_model)
            if check_base is not None:
                check_base(Path(iter_dir))
            else:
                for marker, requirement in CHECKPOINT_BASE_REQUIREMENTS.items():
                    if (Path(iter_dir) / marker).is_file():
                        raise ValueError(f"This DCP requires {requirement}.")
            common = _load_checkpoint_metadata(args, ddp_model, Path(iter_dir))
            recovered_pattern = None
            if (Path(iter_dir) / ".metadata").is_file():
                common = validate_native_checkpoint(
                    iter_dir,
                    require_optimizer=load_optimizer,
                    require_rng=(
                        optimizer is not None
                        and not release
                        and not getattr(args, "finetune", False)
                        and not getattr(args, "no_load_rng", False)
                    ),
                    common_state=common or None,
                )
                if runtime_pattern is not None and (Path(iter_dir) / "metadata.json").is_file():
                    recovered_pattern = _probe_unmarked_qwen_checkpoint_layout(common, Path(iter_dir), runtime_pattern)
            return _metadata_value(common.get("args"), _LORA_CHECKPOINT_METADATA_ATTR), recovered_pattern

        lora_metadata, recovered_pattern = _collective_checkpoint_probe(probe_metadata)
        if recovered_pattern is not None:
            resume_kwargs["checkpoint_hybrid_pattern"] = recovered_pattern
        elif (
            getattr(args, "_actor_weight_version", None) is not None
            and "checkpoint_hybrid_pattern" in native_parameters
        ):
            # A private restart checkpoint was written by this same model layout.
            from megatron.core.utils import unwrap_model

            for chunk in unwrap_model(ddp_model):
                decoder = getattr(chunk, "language_model", chunk)
                if pattern := getattr(decoder, "hybrid_layer_pattern", None):
                    resume_kwargs["checkpoint_hybrid_pattern"] = pattern
                    break
        try:
            if lora_metadata is None:
                step_context = (
                    preserve_hdo_dp_reshardable_steps_on_load()
                    if optimizer is not None
                    and getattr(args, "optimizer_cpu_offload", False)
                    and not getattr(args, "no_load_optim", False)
                    and not skip_load_to_model_and_opt
                    else nullcontext()
                )
                with step_context:
                    result = _load_checkpoint_megatron(
                        ddp_model=ddp_model,
                        optimizer=optimizer,
                        opt_param_scheduler=opt_param_scheduler,
                        checkpointing_context=checkpointing_context,
                        skip_load_to_model_and_opt=skip_load_to_model_and_opt,
                        **resume_kwargs,
                    )
                    if not skip_load_to_model_and_opt:
                        _refill_frozen_ple_tables(ddp_model)
                    return result

            _validate_lora_checkpoint_metadata(args, ddp_model, lora_metadata)
            if not skip_load_to_model_and_opt:
                _load_checkpoint_hf(
                    ddp_model=ddp_model,
                    optimizer=optimizer,
                    args=args,
                    load_path=args.hf_checkpoint,
                )
            with (
                _patch_lora_checkpoint_state_dict(),
                _strict_lora_checkpoint_dcp_load(args),
                _preserve_hybrid_optimizer_steps_on_load(),
                _validate_lora_model_state_load(ddp_model),
            ):
                result = _load_checkpoint_megatron(
                    ddp_model=ddp_model,
                    optimizer=optimizer,
                    opt_param_scheduler=opt_param_scheduler,
                    checkpointing_context=checkpointing_context,
                    skip_load_to_model_and_opt=skip_load_to_model_and_opt,
                    strict=True,
                    **resume_kwargs,
                )
                if not skip_load_to_model_and_opt:
                    _refill_frozen_ple_tables(ddp_model)
                return result
        except AssertionError as e:
            if "OptimizerParamScheduler" in str(e):
                raise RuntimeError(_format_opt_param_scheduler_error(args, e)) from e
            raise
    else:
        if not exist:
            load_path = None
            logger.warning(f"{args.load=} does not exist or is an empty directory. use args.hf_checkpoint")
        elif not state["hf"]:
            logger.warning(
                f"{args.load=} exists but is not a valid HF checkpoint (no config.json). "
                "Falling back to args.hf_checkpoint"
            )
            load_path = None
        return _load_checkpoint_hf(
            ddp_model=ddp_model,
            optimizer=optimizer,
            args=args,
            load_path=load_path,
            sft_cache_checked=sft_cache_checked,
        )


def _format_opt_param_scheduler_error(args, original: AssertionError) -> str:
    # lr_decay_steps = num_rollout * rollout_batch_size * n_samples_per_prompt
    # (see relax/backends/megatron/model.py:get_optimizer_param_scheduler).
    # When any of those args change vs. the saved checkpoint, Megatron's
    # OptimizerParamScheduler refuses to load. Tell the user exactly what to do.
    return (
        f"Resume failed: {original}\n\n"
        f"Megatron's OptimizerParamScheduler rejects mismatched LR/WD schedule values "
        f"between the current run and the loaded checkpoint. This is almost always caused "
        f"by changing one of the args that feed into `lr_decay_steps` / `wd_incr_steps`:\n"
        f"    lr_decay_steps = num_rollout * rollout_batch_size * n_samples_per_prompt\n"
        f"Current values:\n"
        f"    --num-rollout            {args.num_rollout}\n"
        f"    --rollout-batch-size     {args.rollout_batch_size}\n"
        f"    --n-samples-per-prompt   {args.n_samples_per_prompt}\n"
        f"    --global-batch-size      {args.global_batch_size}\n"
        f"    --lr-decay-iters         {getattr(args, 'lr_decay_iters', None)}\n"
        f"    --lr-warmup-iters        {getattr(args, 'lr_warmup_iters', None)}\n"
        f"    --lr-warmup-fraction     {getattr(args, 'lr_warmup_fraction', None)}\n\n"
        f"Pick one:\n"
        f"  (a) Revert the changed arg to match the checkpoint, OR\n"
        f"  (b) Add `--override-opt_param-scheduler` to keep the NEW schedule "
        f"(class values overwrite checkpoint values), OR\n"
        f"  (c) Add `--use-checkpoint-opt_param-scheduler` to keep the OLD schedule "
        f"(checkpoint values overwrite class values)."
    )


def is_megatron_checkpoint(path: str | Path) -> bool:
    path = Path(path)
    if (path / "latest_checkpointed_iteration.txt").is_file():
        return True
    if not re.fullmatch(r"iter_\d{7}", path.name):
        return False

    # HF exports use the same iteration names. Native format evidence takes
    # precedence over HF config files, including for incomplete checkpoints:
    # let the native loader report corruption instead of falling back to HF.
    if (path / "metadata.json").is_file() or (path / ".metadata").is_file():
        return True
    if any(candidate.is_file() for candidate in path.glob("mp_rank_*/model_optim_rng.pt")):
        return True
    # Preserve the legacy route/error behavior for unknown iteration contents.
    return not _is_hf_checkpoint(path)


def _is_hf_checkpoint(path: str | Path) -> bool:
    return (Path(path) / "config.json").is_file()


@contextmanager
def _patch_scatter_dtype_cast():
    """Temporarily patch torch.distributed.scatter to auto-cast scatter_list
    tensors to match output dtype.

    Megatron Bridge's scatter_to_tp_ranks creates `output` with the Megatron
    model dtype (e.g. fp16) and `scatter_list` from HF weights (e.g. bf16). Not
    all mapping types (e.g. GatedMLPMapping) cast HF weights to the target
    dtype before scatter, causing a ValueError from PyTorch's dtype consistency
    check. This patch ensures scatter_list tensors are cast to match output's
    dtype.
    """
    import torch.distributed as dist

    original_scatter = dist.scatter

    def _scatter_with_dtype_cast(output, scatter_list=None, **kwargs):
        if scatter_list is not None and output is not None:
            target_dtype = output.dtype
            scatter_list = [t.to(dtype=target_dtype) if t.dtype != target_dtype else t for t in scatter_list]
        return original_scatter(output, scatter_list=scatter_list, **kwargs)

    dist.scatter = _scatter_with_dtype_cast
    try:
        yield
    finally:
        dist.scatter = original_scatter


def _select_hf_load_source(args: Namespace, load_path: str | None) -> str:
    """Choose an HF source after Megatron resume has been ruled out."""
    # Prefer ref_load (if it's an HF dir) over hf_checkpoint on fallback. INT4 QAT
    # runs set --hf-checkpoint to a compressed-tensors packed dir that the bridge
    # cannot read; --ref-load points at the BF16 HF dir that it can. Mirrors the
    # `args.load = args.ref_load or args.hf_checkpoint` remap in arguments.py.
    if load_path is not None:
        return args.hf_checkpoint if is_model_source_alias(args, load_path) else load_path
    if args.ref_load and _is_hf_checkpoint(args.ref_load):
        return args.ref_load
    return args.hf_checkpoint


def _load_checkpoint_hf(ddp_model, optimizer, args, load_path: str | None, *, sft_cache_checked: bool = False):
    assert args.megatron_to_hf_mode == "bridge", "Only bridge mode is supported for loading HF checkpoint"
    from megatron.bridge import AutoBridge

    from relax.models.qwen3_8.precision import validate_fp8_hf_import

    source_path = _select_hf_load_source(args, load_path)
    logger.info(
        f"Load checkpoint from HuggingFace model into Megatron (requested_path={load_path}, source_path={source_path})"
    )

    cache = None
    if getattr(args, "_sft_weight_cache_root", None):
        from relax.hot_tune.sft.megatron.parallel.weight_cache import SFTReshardableWeightCache, SFTWeightCache

        cache_cls = (
            SFTReshardableWeightCache if getattr(args, "_sft_reshardable_weight_cache", False) else SFTWeightCache
        )
        cache = cache_cls(args, source_path)
    capture_original = False
    if cache is None or sft_cache_checked or not cache.load(ddp_model):
        if getattr(args, "warm_hf_checkpoint_page_cache", False):
            warm_hf_checkpoint_page_cache(source_path)

        with use_critic_lm_head_for_hf_load(ddp_model):
            with use_sequence_classification_lm_head_for_hf_load(ddp_model):
                with megatron_bridge_utils.patch_megatron_model(ddp_model):
                    bridge = AutoBridge.from_hf_pretrained(source_path, trust_remote_code=True)
                    fp8_source = validate_fp8_hf_import(bridge, optimizer)
                    capture_original = optimizer is not None and (
                        fp8_source
                        or (
                            getattr(args, "fp8_param_gather", False)
                            and not getattr(args, "use_layer_wise_distributed_optimizer", False)
                            and not getattr(args, "use_megatron_fsdp", False)
                        )
                    )
                    if capture_original:
                        # Capture the HF values before copying into quantized model
                        # parameters; master weights must not start from FP8 rounding.
                        bridge.export_weight_dtype = "fp8"
                    with _patch_scatter_dtype_cast():
                        bridge.load_hf_weights(ddp_model)
        if cache is not None:
            cache.store(ddp_model)

    # Copied from Megatron-core :: load_checkpoint (with simplifications)
    if (args.fp16 or args.bf16) and optimizer is not None:
        assert not args.load_main_params_from_ckpt
        if capture_original:
            original_weights = getattr(bridge, "unquantized_state_dict", None)
            if original_weights is None:
                raise RuntimeError("FP8 initialization requires Bridge unquantized HF weight capture")
            update_task_head_master_weights(ddp_model, original_weights)
            optimizer.reload_model_params(state_dict=original_weights)
            bridge.unquantized_state_dict = None
        else:
            optimizer.reload_model_params()

    # We can see `successfully loaded checkpoint from ... [ t 1/2, p 1/1 ] at iteration 0`
    # when loading Megatron, thus it is 0
    iteration = 0
    num_floating_point_operations_so_far = 0
    return iteration, num_floating_point_operations_so_far


def _is_dir_nonempty(path):
    with os.scandir(path) as it:
        return any(it)


def _save_lora_to_checkpoint(model, checkpoint_dir: str, args, bridge=None) -> None:
    """Save the LoRA adapter as a standard HF-PEFT directory under
    ``checkpoint_dir``.

    This is a portable *export* artifact (HF ``adapter_model.safetensors`` +
    ``adapter_config.json``) for external / inference use — e.g. loading with
    ``peft.PeftModel.from_pretrained``. It is NOT the resume source: LoRA params are
    ordinary model parameters, so the native Megatron torch_dist checkpoint already
    persists and restores them on resume.

    Every rank exports its owned (TP-gathered) adapter params via Megatron-Bridge, the
    shards are gathered to global rank 0, and rank 0 writes one consolidated adapter.

    Collective: the export + ``gather_object`` MUST run in lockstep on every rank, so
    nothing before the gather is gated behind a rank check.

    Args:
        model: The training model (sequence of VPP chunks) with LoRA.
        checkpoint_dir: Directory where ``lora_adapter/`` will be written.
        args: Training arguments.
        bridge: Optional pre-built ``AutoBridge`` (reused by ``save_hf_model``); built
            from ``args.hf_checkpoint`` when not supplied.
    """

    import torch.distributed as dist

    from relax.utils.megatron_peft_utils import convert_megatron_to_hf_target_modules, write_hf_peft_adapter

    gloo = get_gloo_group()
    is_dst = dist.get_rank() == 0
    local_error = None
    local_adapter = {}
    try:
        if bridge is None:
            from megatron.bridge import AutoBridge

            bridge = AutoBridge.from_hf_pretrained(args.hf_checkpoint, trust_remote_code=True)
        # Export this rank's owned adapter params (TP already gathered by the bridge);
        # cpu=True so the tensors can travel over the gloo gather below.
        with megatron_bridge_utils.patch_megatron_model(model):
            local_adapter = {
                item.param_name: item.weight.detach().cpu() for item in bridge.export_adapter_weights(model, cpu=True)
            }
    except Exception as exc:
        local_error = f"rank {dist.get_rank()}: {type(exc).__name__}: {exc}"

    errors = [None] * dist.get_world_size(group=gloo)
    dist.all_gather_object(errors, local_error, group=gloo)
    errors = [error for error in errors if error]
    if errors:
        raise RuntimeError("LoRA adapter export failed before gather: " + "; ".join(errors))

    gathered = [None] * dist.get_world_size(group=gloo) if is_dst else None
    dist.gather_object(local_adapter, object_gather_list=gathered, dst=0, group=gloo)

    write_error = None
    if is_dst:
        try:
            merged: dict[str, torch.Tensor] = {}
            for shard in gathered:
                if shard:
                    merged.update(shard)
            if not merged:
                raise RuntimeError("LoRA enabled but no adapter parameters were gathered.")

            adapter_dir = Path(checkpoint_dir) / "lora_adapter"
            # args.lora_target_modules holds canonical Megatron names; the on-disk HF-PEFT
            # adapter_config.json must carry HF-style names so standard PEFT loaders can match
            # them against the HF module tree.
            write_hf_peft_adapter(
                merged,
                adapter_dir,
                lora_rank=args.lora_rank,
                lora_alpha=args.lora_alpha,
                target_modules=convert_megatron_to_hf_target_modules(args.lora_target_modules),
                lora_dropout=args.lora_dropout,
            )

            # Sidecar metadata for resume-time mode-mismatch diagnostics. Kept separate from
            # adapter_config.json so it can never confuse load_peft_adapter.
            import json

            metadata = {
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lora_target_modules": list(args.lora_target_modules),
                "lora_dropout": args.lora_dropout,
                "lora_merge_mode": args.lora_merge_mode,
                "lora_adapter_mode": args.lora_adapter_mode,
            }
            with open(adapter_dir / "relax_lora_meta.json", "w") as f:
                json.dump(metadata, f)

            if metadata["lora_adapter_mode"]:
                mode_str = "adapter"
            elif metadata["lora_merge_mode"]:
                mode_str = "merge"
            else:
                mode_str = "standard"
            logger.info(f"Saved LoRA adapter to {adapter_dir} ({len(merged)} tensors, mode={mode_str})")
        except Exception as exc:
            write_error = f"{type(exc).__name__}: {exc}"

    write_status = [write_error]
    dist.broadcast_object_list(write_status, src=0, group=gloo)
    if write_status[0] is not None:
        raise RuntimeError(f"Failed to write LoRA adapter: {write_status[0]}")
