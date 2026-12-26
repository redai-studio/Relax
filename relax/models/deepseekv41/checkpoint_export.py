# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU checkpoint export for DeepSeek V4.1."""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import stat
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

from relax.utils.model_assets import load_model_assets
from scripts.tools.convert_checkpoint_mapping import Conversion, TensorSlice, normalize_key


if TYPE_CHECKING:
    from pathlib import Path


assets = load_model_assets("deepseekv41")


def build_conversions(
    tensors: dict[str, Any], config: dict[str, Any], reference: dict[str, dict[str, Any]]
) -> list[Conversion]:
    """Reverse the V4.1 Bridge mappings from global DCP tensors on CPU."""
    text = config.get("text_config", config)
    names = {normalize_key(key): key for key in tensors}
    if len(names) != len(tensors):
        raise ValueError("Duplicate normalized checkpoint keys")

    def select(name: str) -> TensorSlice:
        key = names[name]
        shape = tuple(tensors[key].size)
        return TensorSlice(key, shape, (0,) * len(shape))

    top = {
        "embedding.word_embeddings.weight": "embed.weight",
        "output_layer.weight": "head.weight",
        "decoder.final_layernorm.weight": "norm.weight",
    }
    direct = {
        **assets.V41_REPLICATED_LAYER_WEIGHTS,
        "self_attention.linear_q_up_proj.weight": "attn.wq_b.weight",
        "self_attention.linear_o_group_proj": "attn.wo_a.weight",
        "self_attention.core_attention.attn_sink": "attn.attn_sink",
        "self_attention.linear_proj.weight": "attn.wo_b.weight",
        "mlp.shared_experts.linear_fc2.weight": "ffn.shared_experts.w2.weight",
    }
    jobs = []
    for name in sorted(names):
        item = select(name)
        if name in top:
            target = top[name]
            if target in ("embed.weight", "head.weight"):
                # Vocab parallel weights may include partition padding.
                shape = tuple(reference[target]["shape"])
                if len(shape) != 2 or len(item.shape) != 2 or shape[0] > item.shape[0] or shape[1] != item.shape[1]:
                    raise ValueError(f"Invalid V4.1 padded vocabulary {name}: {item.shape} vs {shape}")
                item = TensorSlice(item.key, shape, (0, 0))
            jobs.append(Conversion((item,), (target,)))
            continue
        match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)", name)
        if not match:
            raise ValueError(f"Unsupported V4.1 checkpoint tensor: {name}")
        layer, suffix = match.groups()
        prefix = f"layers.{layer}."
        if suffix in direct:
            target = prefix + direct[suffix]
            # The Bridge synthesizes a zero text-only router bias for source
            # checkpoints which omit it. Bias updates are disabled in V4.1.
            if suffix != "mlp.router.expert_bias" or target in reference:
                jobs.append(Conversion((item,), (target,)))
        elif suffix == "mlp.shared_experts.linear_fc1.weight":
            outputs = tuple(prefix + f"ffn.shared_experts.w{i}.weight" for i in (1, 3))
            jobs.append(Conversion((item,), outputs, "split_mlp"))
        elif suffix in ("mlp.experts.experts.linear_fc1.weight", "mlp.experts.experts.linear_fc2.weight"):
            if len(item.shape) != 3 or item.shape[0] != text["n_routed_experts"]:
                raise ValueError(f"Invalid V4.1 global expert shape: {name}: {item.shape}")
            fc1 = suffix.endswith("linear_fc1.weight")
            for expert in range(item.shape[0]):
                part = TensorSlice(item.key, (1, *item.shape[1:]), (expert, 0, 0), True)
                outputs = tuple(prefix + f"ffn.experts.{expert}.w{i}.weight" for i in ((1, 3) if fc1 else (2,)))
                jobs.append(Conversion((part,), outputs, "split_mlp" if fc1 else "copy"))
        else:
            hc = re.fullmatch(r"(self_attention|mlp)_hyper_connection\.(.+)", suffix)
            if not hc:
                raise ValueError(f"Unsupported V4.1 checkpoint tensor: {name}")
            field = hc[2]
            stem = prefix + ("hc_attn" if hc[1] == "self_attention" else "hc_ffn")
            if field in ("mapping_proj.weight", "bias"):
                jobs.append(Conversion((item,), (stem + ("_fn" if field == "mapping_proj.weight" else "_base"),)))
            elif field == "alpha_pre":
                group = tuple(select(name.removesuffix("pre") + part) for part in ("pre", "post", "res"))
                jobs.append(Conversion(group, (stem + "_scale",), "concat"))
            elif field not in ("alpha_post", "alpha_res") or name.rsplit("_", 1)[0] + "_pre" not in names:
                raise ValueError(f"Unsupported/incomplete V4.1 hyper connection tensor: {name}")
    return jobs


def validate_export_base(checkpoint: Path, model: Path, config: dict[str, Any]) -> None:
    if config.get("vision_config"):
        assets.check_frozen_base(checkpoint, model)
    elif (checkpoint / assets.FROZEN_BASE_RECORD).is_file():
        raise ValueError(f"This DCP requires {assets.CHECKPOINT_BASE_REQUIREMENTS[assets.FROZEN_BASE_RECORD]}.")


def frozen_tensor_groups(config: dict[str, Any], schema: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Validate and identify the non-persistent tensors that the CPU exporter
    may copy from the base."""
    groups = {}
    for layer in config.get("text_config", config).get("engram_layer_ids", ()):
        for field, allowed in (("weight", ("F8_E4M3", "U8")), ("scale", ("F8_E8M0", "U8"))):
            name = f"layers.{layer}.engram.embed.{field}"
            if schema.get(name, {}).get("dtype") not in allowed:
                raise ValueError(f"Missing or invalid frozen V4.1 Engram tensor: {name}")
            groups[name] = "engram"
    if config.get("vision_config"):
        for name, shape in assets.vision_tensor_shapes(config).items():
            if name not in schema:
                raise ValueError(f"Missing native vision tensor: {name}")
            assets.validate_vision_entry(name, schema[name], shape)
            groups[name] = "vision"
    return groups


def export_metadata(model: Path) -> dict[str, Any]:
    return {
        "base_sha256": {
            name: hashlib.sha256((model / name).read_bytes()).hexdigest()
            for name in ("config.json", "model.safetensors.index.json", "conversion.json")
            if (model / name).is_file()
        }
    }


def finalize_export(config: dict[str, Any], model: Path, staging: Path, shard_names: set[str]) -> None:
    if not config.get("vision_config"):
        return
    for asset in assets.NATIVE_VISION_FILES:
        (staging / asset).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model / asset, staging / asset)
    for license_path in model.glob("LICENSE*"):
        if license_path.is_file():
            shutil.copyfile(license_path, staging / license_path.name)
    # Publish all trained/frozen shards with the same umask-derived permissions as the HF metadata.
    file_mode = stat.S_IMODE((staging / "model.safetensors.index.json").stat().st_mode)
    for filename in shard_names:
        (staging / filename).chmod(file_mode)
    staging.chmod(stat.S_IMODE((staging / "inference").stat().st_mode))


class _LoRATarget(NamedTuple):
    a: str
    b: str
    expert: int | None
    start: int
    rows: int


def _trained_lora_modules(contract: dict, num_layers: int) -> set[str]:
    """Translate the 1017 training manifest's stage-local parameter names to
    global DCP module names."""
    pp_size = contract.get("pipeline_model_parallel_size")
    if not isinstance(pp_size, int) or pp_size < 1 or num_layers < pp_size or num_layers % pp_size:
        raise ValueError(f"Invalid V4.1 LoRA pipeline layout: {num_layers} layers, PP={pp_size}")
    names = contract.get("trainable_parameter_names")
    if not names:
        raise ValueError("LoRA DCP is missing its recorded trainable parameter names.")

    # The native 1017 provider uses uniform stages. LoRA injection and freezing match local module paths.
    layers_per_stage = num_layers // pp_size
    modules = set()
    for name in names:
        match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)\.adapter\.linear_(?:in|out)\.weight", normalize_key(name))
        if not match or int(match[1]) >= layers_per_stage:
            raise ValueError(f"Unexpected stage-local V4.1 LoRA parameter in training metadata: {name}")
        # Megatron adds an extra 'experts' component to the grouped expert's persistent key.
        suffix = match[2].replace("mlp.experts.linear_", "mlp.experts.experts.linear_", 1)
        for layer in range(int(match[1]), num_layers, layers_per_stage):
            modules.add(f"decoder.layers.{layer}.{suffix}")
    return modules


def lora_merge_plan(
    checkpoint: Path, model: Path, config: dict[str, Any]
) -> tuple[dict[str, dict[str, _LoRATarget]], float, Any, Any]:
    """Validate a native language-only LoRA DCP against its original BF16
    composite base."""
    import torch

    from relax.backends.megatron.checkpoint import _hf_checkpoint_identity
    from relax.backends.megatron.checkpoint_metadata import validate_native_checkpoint
    from scripts.tools.convert_checkpoint_to_hf_cpu import check_chunks, make_reader, read_hf_schema

    text = config.get("text_config", {})
    if (
        config.get("model_type") != "deepseek_v41"
        or not config.get("vision_config")
        or config.get("quantization_config")
        or text.get("quantization_config")
    ):
        raise ValueError("A V4.1 LoRA DCP requires its original frozen-vision BF16 composite HF base.")
    common = validate_native_checkpoint(checkpoint, require_optimizer=False, require_rng=False)
    contract = getattr(common.get("args"), "relax_lora_checkpoint_metadata", None)
    if not contract or contract.get("format_version") != 1:
        raise ValueError("Expected a native LoRA-only DCP with version 1 adapter metadata.")
    validate_export_base(checkpoint, model, config)
    if contract["base_hf_checkpoint"] != _hf_checkpoint_identity(str(model)):
        raise ValueError("LoRA DCP base identity does not match --base-hf-dir.")
    rank, alpha = contract["lora_rank"], contract["lora_alpha"]
    if not isinstance(rank, int) or rank < 1 or not math.isfinite(alpha):
        raise ValueError(f"Invalid LoRA rank or alpha: {rank}, {alpha}")
    # Scope and target patterns describe the injection request. Only matched modules carry deltas.
    supported = {
        f"decoder.layers.{layer}.{suffix}"
        for layer in range(text["num_hidden_layers"])
        for suffix in (
            "self_attention.linear_q_down_proj",
            "self_attention.linear_q_up_proj",
            "self_attention.linear_kv_proj",
            "self_attention.linear_proj",
            "mlp.shared_experts.linear_fc1",
            "mlp.shared_experts.linear_fc2",
            "mlp.experts.experts.linear_fc1",
            "mlp.experts.experts.linear_fc2",
        )
    }
    pairs: dict[str, dict[str, str]] = {}
    reader = make_reader(checkpoint, read_workers=4)
    metadata = reader.read_metadata()
    tensors = metadata.state_dict_metadata
    for key, info in tensors.items():
        if re.match(
            r"(?:(?:chained_\d+\.)*optimizer|rng_state|common_state|args|iteration|opt_param_scheduler|lr_scheduler|"
            r"checkpoint_version|content_metadata|num_floating_point_operations_so_far|rerun_state_machine)(?:[./]|$)",
            key,
        ):
            continue
        name = normalize_key(key)
        match = re.fullmatch(r"(.+)\.adapter\.linear_(in|out)\.(weight|_extra_state(?:/.*)?)", name)
        if not match or match[1] not in supported:
            raise ValueError(f"Unexpected model tensor in LoRA-only DCP: {key}")
        pair = pairs.setdefault(match[1], {})
        if match[3] != "weight" and not hasattr(info, "size"):
            continue
        if match[3] != "weight" or getattr(info, "properties", None) is None:
            raise ValueError(f"Unexpected model tensor in LoRA-only DCP: {key}")
        if match[2] in pair or info.properties.dtype != torch.bfloat16:
            raise ValueError(f"Duplicate or non-BF16 LoRA tensor: {key}")
        check_chunks(key, info)
        pair[match[2]] = key

    if not pairs:
        raise ValueError("No LoRA adapter weights found in the DCP.")
    missing = _trained_lora_modules(contract, text["num_hidden_layers"]) - pairs.keys()
    if missing:
        raise ValueError(f"Missing trained LoRA modules in the DCP: {sorted(missing)}")
    shapes = {}
    for name, pair in pairs.items():
        if pair.keys() != {"in", "out"}:
            raise ValueError(f"Incomplete LoRA pair for {name}: {sorted(pair)}")
        a, b = (tuple(tensors[pair[side]].size) for side in ("in", "out"))
        experts = (text["n_routed_experts"],) if ".experts.experts." in name else ()
        if len(a) < 2 or len(b) < 2 or a[:-2] != experts or b[:-2] != experts or a[-2] != rank or b[-1] != rank:
            raise ValueError(f"Invalid LoRA shapes for {name}: {a}, {b} (rank {rank})")
        shapes[name + ".weight"] = SimpleNamespace(size=(*experts, b[-2], a[-1]))

    index, schema = read_hf_schema(model)
    frozen_tensor_groups(config, schema)
    plan: dict[str, dict[str, _LoRATarget]] = {shard: {} for shard in sorted(set(index.values()))}
    for job in build_conversions(shapes, config, schema):
        (item,) = job.inputs
        pair = pairs[item.key.removesuffix(".weight")]
        for pos, name in enumerate(job.outputs):
            rows, cols = schema[name]["shape"]
            if schema[name]["dtype"] != "BF16" or (rows * len(job.outputs), cols) != item.shape[-2:]:
                raise ValueError(f"LoRA shape or dtype mismatch for {name}")
            plan[index[name]][name] = _LoRATarget(
                pair["in"], pair["out"], item.offset[0] if item.squeeze else None, pos * rows, rows
            )
    return plan, alpha / rank, reader, metadata


def merge_lora_shard(
    src: Path, dst: Path, targets: dict[str, _LoRATarget], scale: float, reader: Any, metadata: Any, device: str
) -> None:
    """Stream unchanged bytes, merging only the selected BF16 matrices into the
    original shard layout."""
    import torch

    from scripts.tools.convert_checkpoint_to_hf_cpu import _read_hf_header, load_slices

    if not targets:
        shutil.copyfile(src, dst)
        return
    keys = sorted({key for target in targets.values() for key in (target.a, target.b)})
    parts = []
    for key in keys:
        shape = tuple(metadata.state_dict_metadata[key].size)
        parts.append(TensorSlice(key, shape, (0,) * len(shape)))
    state = load_slices(reader, tuple(parts), metadata)
    for key, value in state.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite LoRA adapter: {key}")

    start, header = _read_hf_header(src)
    block_size = 16 * 1024**2
    with src.open("rb") as source, dst.open("xb") as output:
        for name in sorted(targets, key=lambda k: header[k]["data_offsets"][0]):
            first, last = header[name]["data_offsets"]
            remaining = start + first - source.tell()
            while remaining:
                block = source.read(min(remaining, block_size))
                if not block:
                    raise EOFError(src)
                output.write(block)
                remaining -= len(block)
            data = bytearray(last - first)
            if source.readinto(data) != len(data):
                raise EOFError(f"{src}: {name}")
            weight = torch.frombuffer(data, dtype=torch.bfloat16).reshape(header[name]["shape"]).to(device)
            target = targets[name]
            a, b = state[target.a], state[target.b]
            if target.expert is not None:
                a, b = a[target.expert], b[target.expert]
            b = b.narrow(0, target.start, target.rows)
            # Match rollout weight sync: accumulate in FP32 and round once when writing the BF16 tensor.
            merged = b.to(device=device, dtype=torch.float32) @ a.to(device=device, dtype=torch.float32)
            merged = merged.mul_(scale).add_(weight).to(device="cpu", dtype=weight.dtype)
            output.write(memoryview(merged.contiguous().view(torch.uint8).numpy()).cast("B"))
        shutil.copyfileobj(source, output, length=block_size)
    if dst.stat().st_size != src.stat().st_size:
        raise OSError(f"Incomplete merged shard: {dst}")
