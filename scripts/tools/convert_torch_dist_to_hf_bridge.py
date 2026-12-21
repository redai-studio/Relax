# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
import os
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import torch


_RELAX_ROOT = str(Path(__file__).resolve().parents[2])
if _RELAX_ROOT in sys.path:
    sys.path.remove(_RELAX_ROOT)
sys.path.insert(0, _RELAX_ROOT)

_pythonpath_entries = [
    entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry and entry != _RELAX_ROOT
]
os.environ["PYTHONPATH"] = os.pathsep.join([_RELAX_ROOT, *_pythonpath_entries])

from relax.utils.logging_utils import get_logger  # noqa: E402
from scripts.tools.convert_checkpoint_lora import pair_lora_factors  # noqa: E402


logger = get_logger(__name__)

_model_load_save_module = None
_original_load_model_config = None
_original_transformer_config_from_args = None
_original_save_file = None
_provider_override = {}
_lora_checkpoint_spec = None
_GDN_SPLIT_NAMES = ("query", "key", "value", "z", "beta", "alpha")


def _resolve_checkpoint_dir(input_dir):
    checkpoint_dir = Path(input_dir)
    latest_file = checkpoint_dir / "latest_checkpointed_iteration.txt"
    if latest_file.is_file():
        tag = latest_file.read_text().strip()
        iteration_dir = checkpoint_dir / f"iter_{int(tag):07d}"
        if iteration_dir.is_dir():
            checkpoint_dir = iteration_dir
    return checkpoint_dir


def _read_checkpoint_metadata(input_dir):
    from torch.distributed.checkpoint import FileSystemReader

    return FileSystemReader(_resolve_checkpoint_dir(input_dir)).read_metadata()


def _is_checkpoint_adapter_weight(key: str, is_adapter_param_name: Callable[[str], bool] | None) -> bool:
    is_adapter = ".adapter." in key if is_adapter_param_name is None else is_adapter_param_name(key)
    return is_adapter and key.endswith(".weight")


def _build_lora_checkpoint_spec(metadata, is_adapter_param_name: Callable[[str], bool] | None = None):
    """Describe the LoRA structure stored in a torch-dist checkpoint.

    Full module paths are recovered from the checkpoint instead of recomputing
    scope/freeze rules from launcher-only environment variables. This makes the
    converter recreate exactly the adapters that were actually saved, including
    merger-only vision LoRA and per-expert grouped MoE adapters.
    """
    adapter_shapes = {}
    for key, value in metadata.state_dict_metadata.items():
        # Model-space optimizer moments can end in the same names as the adapters.
        if re.match(r"^(?:chained_\d+\.)?optimizer(?:\.|$)", key):
            continue
        if not _is_checkpoint_adapter_weight(key, is_adapter_param_name):
            continue
        size = getattr(value, "size", None)
        if size is not None:
            adapter_shapes[key] = tuple(size)

    if not adapter_shapes:
        return None

    pairs = pair_lora_factors(adapter_shapes)
    ranks = {pair.rank for pair in pairs.values()}
    if len(ranks) != 1:
        raise ValueError(
            f"Checkpoint contains multiple LoRA ranks {sorted(ranks)}; automatic reconstruction is unsafe"
        )

    model_targets = {_checkpoint_adapter_prefix_to_model_target(prefix) for prefix in pairs}
    if len(model_targets) != len(pairs):
        raise ValueError("Multiple checkpoint LoRA paths collapse to the same model module path")

    # GDN base weights have separate DCP factory keys, but their LoRA B is
    # saved as one row-sharded tensor with all six projections on each rank.
    gdn_sections = {}
    for prefix, pair in pairs.items():
        if prefix.endswith(".self_attention.in_proj") and f"{prefix}.weight.query" in metadata.state_dict_metadata:
            gdn_sections[pair.b] = tuple(
                metadata.state_dict_metadata[f"{prefix}.weight.{field}"].size[0] for field in _GDN_SPLIT_NAMES
            )
    return {
        "rank": ranks.pop(),
        "target_modules": sorted(model_targets),
        "adapter_keys": set(adapter_shapes),
        "is_adapter_param_name": is_adapter_param_name,
        "gdn_sections": gdn_sections,
        # Vision layers also prepend a layer axis to otherwise dense adapters.
        # Only grouped MoE paths carry an expert axis.
        "share_expert_adapters": not any(
            ".mlp.experts." in prefix and len(adapter_shapes[pair.a]) == 3 for prefix, pair in pairs.items()
        ),
    }


def _checkpoint_adapter_prefix_to_model_target(prefix):
    target = prefix.replace(".mlp.experts.experts.", ".mlp.experts.")
    for vision_prefix in ("vision_model.decoder.layers.", "vision_model.decoder.deepstack_merger_list."):
        if not target.startswith(vision_prefix):
            continue
        suffix = target[len(vision_prefix) :]
        first_component = suffix.split(".", 1)[0]
        if not first_component.isdigit():
            # Qwen3-VL's vision sharded_state_dict collapses the physical layer
            # index into the ShardedTensor offsets. Recreate every concrete
            # vision layer with a wildcard; adapter coverage below still checks
            # the persistent DCP keys exactly before any weights are loaded.
            target = f"{vision_prefix}*.{suffix}"
    return target


def _assert_adapter_coverage(expected, actual):
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            "LoRA checkpoint/model structure mismatch before torch-dist load: "
            f"missing={len(missing)} {missing[:3]}, unexpected={len(unexpected)} {unexpected[:3]}"
        )


def _restore_gdn_lora_rows(model_chunks: list[torch.nn.Module], spec: dict) -> None:
    """Restore GDN LoRA B rows for the single-rank Bridge merge."""
    source_tp = spec["source_tp"]
    if source_tp == 1:
        return
    from megatron.core.utils import unwrap_model

    chunks = unwrap_model(model_chunks)
    for (index, name), sections in spec["gdn_local_sections"].items():
        weight = chunks[index].get_parameter(name)
        if weight.ndim != 2 or sum(sections) != weight.shape[0] or any(n <= 0 or n % source_tp for n in sections):
            raise ValueError(f"Invalid GDN LoRA layout for {name}: {weight.shape=}, {sections=}, {source_tp=}")
        per_rank = weight.reshape(source_tp, -1, weight.shape[1])
        parts = per_rank.split([n // source_tp for n in sections], dim=1)
        weight.copy_(torch.cat([part.reshape(-1, weight.shape[1]) for part in parts]))


def _adapter_checkpoint_paths(
    model_chunks: list[torch.nn.Module], is_adapter_param_name: Callable[[str], bool] | None = None
) -> dict[tuple[int, str], str]:
    paths = {}
    for index, chunk in enumerate(model_chunks):
        for dict_key, sharded_value in chunk.sharded_state_dict().items():
            checkpoint_key = getattr(sharded_value, "key", dict_key)
            if _is_checkpoint_adapter_weight(checkpoint_key, is_adapter_param_name):
                paths[index, dict_key] = checkpoint_key
    return paths


def _register_lora_hook(provider, checkpoint_args, spec):
    if checkpoint_args is None:
        raise ValueError(
            "LoRA checkpoint detected, but its training args are unavailable; refusing a base-only export"
        )

    rank = getattr(checkpoint_args, "lora_rank", None)
    alpha = getattr(checkpoint_args, "lora_alpha", None)
    if rank != spec["rank"]:
        raise ValueError(f"LoRA rank mismatch: checkpoint args={rank}, adapter tensors={spec['rank']}")
    if alpha is None:
        raise ValueError("LoRA checkpoint args do not contain lora_alpha; automatic merge is unsafe")

    peft_config = {
        "rank": rank,
        "alpha": alpha,
        "dropout": getattr(checkpoint_args, "lora_dropout", 0.0),
        "bias": "none",
        "target_modules": spec["target_modules"],
        "share_expert_adapters": spec["share_expert_adapters"],
        "normalize_moe_lora": getattr(checkpoint_args, "normalize_moe_lora", False),
    }

    def apply_checkpoint_lora(model_chunks):
        try:
            from megatron.bridge.peft.utils import create_peft
        except ImportError:
            # Older Bridge revisions expose LoRA directly but not the config
            # factory. Keep this fallback strict: unsupported constructor fields
            # (notably per-expert adapters) must raise instead of being dropped.
            from megatron.bridge.peft.lora import LoRA

            peft = LoRA(
                target_modules=peft_config["target_modules"],
                dim=peft_config["rank"],
                alpha=peft_config["alpha"],
                dropout=peft_config["dropout"],
                share_expert_adapters=peft_config["share_expert_adapters"],
                normalize_moe_lora=peft_config["normalize_moe_lora"],
            )
        else:
            peft = create_peft(peft_config)
        model_chunks = peft(model_chunks, training=False)
        paths = _adapter_checkpoint_paths(model_chunks, spec["is_adapter_param_name"])
        actual = set(paths.values())
        _assert_adapter_coverage(spec["adapter_keys"], actual)
        sections = spec["gdn_sections"]
        local_sections = {path: sections[key] for path, key in paths.items() if key in sections}
        if getattr(checkpoint_args, "relax_lora_checkpoint_metadata", None) is not None:
            # Adapter-only DCPs omit the base projection. The single-rank
            # attention module has the same split table used by its DCP writer.
            for (index, name), key in paths.items():
                if not key.endswith(".self_attention.in_proj.adapter.linear_out.weight"):
                    continue
                attention = model_chunks[index].get_submodule(name.rsplit(".", 4)[0])
                if tuple(getattr(attention, "in_proj_split_names", ())) == _GDN_SPLIT_NAMES:
                    local_sections[index, name] = attention.in_proj_split_sections
        if local_sections:
            source_tp = getattr(checkpoint_args, "tensor_model_parallel_size", None)
            if not isinstance(source_tp, int) or source_tp < 1:
                raise ValueError("GDN LoRA export requires the checkpoint's tensor_model_parallel_size")
            spec["source_tp"] = source_tp
            spec["gdn_local_sections"] = local_sections
        print(
            f"[convert] Reconstructed {len(actual) // 2} LoRA module(s): rank={rank}, alpha={alpha}, "
            f"share_expert_adapters={spec['share_expert_adapters']}"
        )
        return model_chunks

    provider.register_pre_wrap_hook(apply_checkpoint_lora)


# Some megatron_to_hf mappings in Megatron Bridge yield non-contiguous tensors (e.g. after
# transpose/narrow/chunk without a trailing .contiguous()). The shared-tensor dedup check in
# safetensors.save_file runs `tensor.view(-1)[-1]`, which raises
# "view size is not compatible with input tensor's size and stride" on such tensors.
# Force .contiguous() at the save boundary as a safety net.


def _save_file_ensure_contiguous(tensors, filename, metadata=None):
    fixed = {}
    for k, v in tensors.items():
        if hasattr(v, "is_contiguous") and not v.is_contiguous():
            print(
                f"[convert] forcing .contiguous() on non-contig tensor: {k} shape={tuple(v.shape)} stride={v.stride()}"
            )
            v = v.contiguous()
        fixed[k] = v
    return _original_save_file(fixed, filename, metadata=metadata)


class _ExportDtypeMapping(Mapping[str, torch.Tensor]):
    """Keep Bridge's PLE mapping lazy while casting one shard at a time."""

    def __init__(self, weights: Mapping[str, torch.Tensor], dtype: torch.dtype) -> None:
        self.weights = weights
        self.dtype = dtype

    def __iter__(self) -> Iterator[str]:
        return iter(self.weights)

    def __len__(self) -> int:
        return len(self.weights)

    def __getitem__(self, name: str) -> torch.Tensor:
        weight = self.weights[name]
        return weight.to(self.dtype) if weight.is_floating_point() else weight


def _cast_export_weight_dtype(
    weights: Mapping[str, torch.Tensor], weight_dtype: torch.dtype | None
) -> Mapping[str, torch.Tensor]:
    return weights if weight_dtype is None else _ExportDtypeMapping(weights, weight_dtype)


def _apply_checkpoint_precision(provider: Any, checkpoint_args: Any) -> None:
    """Recreate the saved precision, including flags consulted by Bridge's CPU
    loader; the HF Qwen4Exp provider otherwise defaults to FP32."""
    if getattr(checkpoint_args, "bf16", False):
        dtype = torch.bfloat16
    elif getattr(checkpoint_args, "fp16", False):
        dtype = torch.float16
    else:
        dtype = getattr(checkpoint_args, "params_dtype", None)
    if dtype is None:
        return
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported checkpoint parameter dtype: {dtype}")
    provider.params_dtype = dtype
    provider.bf16 = dtype == torch.bfloat16
    provider.fp16 = dtype == torch.float16
    logger.info("Loading Megatron parameters using checkpoint precision: %s", dtype)


def _configure_export_provider(provider, mlm_args, lora_spec):
    _apply_checkpoint_precision(provider, mlm_args)
    checkpoint_moe_layer_freq = getattr(mlm_args, "moe_layer_freq", None)
    if isinstance(checkpoint_moe_layer_freq, list):
        provider.moe_layer_freq = checkpoint_moe_layer_freq
        logger.info("Using the saved MoE layout for %d layers", len(checkpoint_moe_layer_freq))
    if lora_spec is not None and not getattr(provider, "_relax_lora_export_hook", False):
        _register_lora_hook(provider, mlm_args, lora_spec)
        provider._relax_lora_export_hook = True


def _patched_load_model_config(checkpoint_path):
    """Relax MLM checkpoints store training arguments in place of a Bridge
    provider."""
    provider = _provider_override.get("provider")
    if provider is not None:
        # The HF Bridge provider replaces the MLM TransformerConfig. Load only the
        # checkpoint Namespace here: converting old Relax args into the current
        # TransformerConfig can fail on newly-added fields even though that config
        # would immediately be discarded below.
        from megatron.bridge.training.mlm_compat.arguments import _load_args_from_checkpoint

        mlm_args = _load_args_from_checkpoint(checkpoint_path)
        _configure_export_provider(provider, mlm_args, _lora_checkpoint_spec)
        print(f"[convert] Overriding MLM TransformerConfig with Bridge provider: {type(provider).__name__}")
        return provider, mlm_args
    return _original_load_model_config(checkpoint_path)


def _initialize_bridge_patches():
    global _model_load_save_module, _original_load_model_config, _original_save_file
    global _original_transformer_config_from_args

    import megatron.bridge.training.mlm_compat.arguments as mlm_compat_args_module
    import megatron.bridge.training.model_load_save as model_load_save_module
    import safetensors.torch as safetensors_torch
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge

    _model_load_save_module = model_load_save_module
    _original_load_model_config = model_load_save_module.load_model_config
    _original_save_file = safetensors_torch.save_file
    model_load_save_module.load_model_config = _patched_load_model_config
    safetensors_torch.save_file = _save_file_ensure_contiguous
    # Older Bridge images cast the entire mapping before yielding its first shard.
    if hasattr(MegatronModelBridge, "_cast_export_weight_dtype"):
        MegatronModelBridge._cast_export_weight_dtype = staticmethod(_cast_export_weight_dtype)
    _original_transformer_config_from_args = mlm_compat_args_module._transformer_config_from_args
    mlm_compat_args_module._transformer_config_from_args = _patched_transformer_config_from_args
    # Some Bridge revisions import this helper by name.
    if (
        getattr(model_load_save_module, "_transformer_config_from_args", None)
        is _original_transformer_config_from_args
    ):
        model_load_save_module._transformer_config_from_args = _patched_transformer_config_from_args


# export_ckpt -> load_model_config rebuilds a *generic* TransformerConfig from the
# checkpoint's saved CLI args via _transformer_config_from_args. Those args carry
# cp_partition_mode='contiguous' (a real CLI flag), but NOT
# experimental_attention_variant='dsv4_hybrid' (the bridge derives that from the HF
# config; it is not a saved CLI arg). mcore's __post_init__ then raises
# "cp_partition_mode='contiguous' currently is only supported with dsv4_hybrid."
# This throwaway config is discarded and replaced by the bridge provider in
# _patched_load_model_config, and export is single-process (no CP), so neutralize the
# CP-only args before the generic rebuild.
def _patched_transformer_config_from_args(mlm_args, *args_, **kwargs_):
    if getattr(mlm_args, "cp_partition_mode", None) == "contiguous":
        mlm_args.cp_partition_mode = "zigzag"
    cp_size = getattr(mlm_args, "context_parallel_size", 1)
    if isinstance(cp_size, int) and cp_size > 1:
        mlm_args.context_parallel_size = 1
    # Same class of problem one arg over: a run using --pipeline-model-parallel-layout
    # does NOT get that layout into the saved CLI args (mlm_args.pipeline_model_parallel_layout
    # is None); only decoder_first_pipeline_num_layers survives as a leftover. mcore then
    # falls back to uniform splitting and raises e.g. for 43 layers / PP=8 / first=6:
    # "number of layers at middle stage: 37 must be divisible by the middle pipeline
    # model parallel size 7". load_megatron_model() flattens TP/PP/CP/EP to 1 immediately
    # after this config is built (model_load_save.py:462-476), so neutralize the pipeline
    # args here too. Safe: downstream, mlm_args is only read for padded_vocab_size /
    # make_vocab_size_divisible_by in build_and_load_model().
    pp_size = getattr(mlm_args, "pipeline_model_parallel_size", 1)
    if isinstance(pp_size, int) and pp_size > 1:
        mlm_args.pipeline_model_parallel_size = 1
        mlm_args.transformer_pipeline_model_parallel_size = 1
        mlm_args.decoder_first_pipeline_num_layers = None
        mlm_args.decoder_last_pipeline_num_layers = None
        mlm_args.pipeline_model_parallel_layout = None
        mlm_args.virtual_pipeline_model_parallel_size = None
        mlm_args.num_layers_per_virtual_pipeline_stage = None
        mlm_args.num_virtual_stages_per_pipeline_rank = None
    return _original_transformer_config_from_args(mlm_args, *args_, **kwargs_)


def _checkpoint_has_mtp(input_dir):
    """Return True if the torch-dist checkpoint actually stores MTP weights.

    `input_dir` may be a Megatron checkpoint root (containing
    `latest_checkpointed_iteration.txt` and `iter_*` subdirs) or a single
    checkpoint directory. Detection reads the torch DCP `.metadata` and looks
    for any `mtp` key.
    """
    metadata = _read_checkpoint_metadata(input_dir)
    return any("mtp" in k.lower() for k in metadata.state_dict_metadata)


def _restore_lora_weights(model, input_dir):
    from megatron.bridge.training.checkpointing import _generate_model_state_dict
    from megatron.core import dist_checkpointing

    from relax.backends.megatron.checkpoint import (
        _filter_lora_checkpoint_state_dict,
        _validate_lora_model_state_load,
    )

    state = _filter_lora_checkpoint_state_dict(_generate_model_state_dict(model))
    # Require each requested adapter shard, leaving optimizer and RNG state on disk.
    loaded = dist_checkpointing.load(state, input_dir, strict="raise_unexpected")
    with _validate_lora_model_state_load(model):
        for i, chunk in enumerate(model):
            chunk.load_state_dict(loaded["model" if len(model) == 1 else f"model{i}"])


def _load_lightweight_lora(bridge, input_dir, origin_hf_dir, saved_args, metadata, spec):
    from megatron.bridge.training.model_load_save import megatron_cpu_init_context

    from relax.backends.megatron.checkpoint import _LORA_CHECKPOINT_FORMAT_VERSION, _hf_checkpoint_identity

    if metadata.get("format_version") != _LORA_CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported lightweight LoRA checkpoint version: {metadata.get('format_version')}")
    if metadata.get("base_hf_checkpoint") != _hf_checkpoint_identity(origin_hf_dir):
        raise ValueError("--origin-hf-dir does not match the HF base recorded in the lightweight LoRA checkpoint")
    if spec is None:
        raise ValueError("Lightweight LoRA checkpoint has no adapter weights")
    for name in ("lora_rank", "lora_alpha", "tensor_model_parallel_size"):
        if metadata.get(name) != getattr(saved_args, name, None):
            raise ValueError(f"Lightweight LoRA checkpoint metadata disagrees with training args for {name}")

    # Layers can deepcopy their config during construction. Keep the HF reader
    # (which owns file handles and locks) out of that copy.
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.perform_initialization = False

    def load_base(chunks):
        bridge.load_hf_weights(chunks)
        return chunks

    # Import base weights before LoRA wrappers change their parameter names.
    provider.register_pre_wrap_hook(load_base)
    provider.mtp_num_layers = getattr(saved_args, "mtp_num_layers", None) or 0
    _configure_export_provider(provider, saved_args, spec)
    provider.finalize()
    with megatron_cpu_init_context(provider):
        model = provider.provide_distributed_model(wrap_with_ddp=False, use_cpu_initialization=True)

    _restore_lora_weights(model, input_dir)
    return model


@torch.no_grad()
def _export_checkpoint(
    bridge, input_dir, output_dir, strict, *, weight_dtype=None, origin_hf_dir=None, lora_spec=None
):
    """Load torch-dist weights and explicitly merge any reconstructed LoRA on
    HF export."""
    from megatron.bridge.training.model_load_save import temporary_distributed_context

    save_kwargs = {"strict": strict, "merge_adapter_weights": True}
    if weight_dtype is not None:
        save_kwargs["weight_dtype"] = weight_dtype
    with temporary_distributed_context(backend="gloo"):
        metadata = None
        if origin_hf_dir is not None:
            from megatron.bridge.training.mlm_compat.arguments import _load_args_from_checkpoint

            saved_args = _load_args_from_checkpoint(input_dir)
            metadata = getattr(saved_args, "relax_lora_checkpoint_metadata", None)
        if metadata is None:
            megatron_model = bridge.load_megatron_model(input_dir, wrap_with_ddp=False, use_cpu_initialization=True)
        else:
            megatron_model = _load_lightweight_lora(bridge, input_dir, origin_hf_dir, saved_args, metadata, lora_spec)
        if lora_spec and lora_spec.get("gdn_local_sections"):
            # Bridge can retry load_state_dict with tensors aliasing the model.
            # Repack once, after the final load and before either HF writer.
            _restore_gdn_lora_rows(megatron_model, lora_spec)
        bridge.save_hf_pretrained(megatron_model, output_dir, **save_kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert torch distributed checkpoint to HuggingFace format using Megatron Bridge"
    )
    parser.add_argument(
        "--input-dir", type=str, required=True, help="Path to the torch distributed checkpoint directory"
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Path to save the HuggingFace checkpoint")
    parser.add_argument(
        "--origin-hf-dir",
        type=str,
        required=True,
        help="Original HuggingFace model. For --save-lora-only checkpoints it supplies the frozen base weights.",
    )
    parser.add_argument(
        "-f", "--force", action="store_true", help="Force overwrite the output directory if it exists."
    )
    parser.add_argument(
        "--fp8",
        action="store_true",
        help="Quantize each exported HF tensor to FP8 before it is buffered for safetensors output.",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Export dequantized BF16 weights without scale tensors. Qwen3.8 FP8 origins require an "
        "explicit choice of --bf16 or --fp8. Other models retain their Bridge default when both flags are omitted.",
    )
    parser.add_argument(
        "--copy-config",
        action="store_true",
        help="Copy the origin --origin-hf-dir/config.json to the output verbatim instead of using the "
        "bridge-regenerated config. Use this for architecture-preserving exports (plain SFT): the bridge "
        "rewrites config in its own dialect (e.g. DSv4 `compress_rates`/`layer_types` instead of the native "
        "`compress_ratios`) and the model's native deploy stack expects the original field names. With "
        "--bf16 the copied config's quantization_config is dropped (weights are dequantized). Do NOT use "
        "when the architecture changed (e.g. layer-reduced) or with --fp8 (custom quant recipe).",
    )
    parser.add_argument(
        "--fp8-strategy",
        choices=["block", "channel", "tensor"],
        default="block",
        help="FP8 quantization strategy (default: block).",
    )
    parser.add_argument(
        "--fp8-block-size",
        type=int,
        nargs=2,
        default=None,
        metavar=("ROWS", "COLS"),
        help="Block shape for block FP8 (default: 128 128).",
    )
    parser.add_argument(
        "--fp8-device",
        type=str,
        default="cuda",
        help="Device used for one-tensor-at-a-time FP8 quantization (default: cuda).",
    )
    parser.add_argument(
        "--max-shard-size-mb",
        type=int,
        default=1024,
        help="Target BF16 safetensors shard size in MiB (default: 1024); a single tensor may exceed it. "
        "Bounds the output buffer only: loading still requires the full Megatron model in host memory.",
    )
    parser.add_argument(
        "--fp8-max-shard-size-mb",
        type=int,
        default=4096,
        help="Target FP8 safetensors shard size in MiB; one converted tensor group may exceed it (default: 4096).",
    )
    args = parser.parse_args()

    if args.fp8 and args.bf16:
        raise ValueError("--fp8 and --bf16 are mutually exclusive: pick one export precision.")
    if args.copy_config and args.fp8:
        raise ValueError(
            "--copy-config and --fp8 are mutually exclusive: --fp8 quantizes with its own recipe, "
            "so the origin config would misdescribe the exported weights."
        )
    if args.max_shard_size_mb <= 0:
        raise ValueError("--max-shard-size-mb must be positive")

    _initialize_bridge_patches()
    from megatron.bridge import AutoBridge

    if args.fp8 or args.bf16:
        try:
            output_is_origin = os.path.samefile(args.output_dir, args.origin_hf_dir)
        except FileNotFoundError:
            output_is_origin = os.path.realpath(args.output_dir) == os.path.realpath(args.origin_hf_dir)
        if output_is_origin:
            raise ValueError("--output-dir must differ from --origin-hf-dir for streaming conversion")
    if os.path.exists(args.output_dir) and not args.force:
        raise ValueError(f"Output directory {args.output_dir} already exists. Use --force to overwrite it.")

    fp8_block_size = args.fp8_block_size
    if args.fp8 and args.fp8_strategy == "block" and fp8_block_size is None:
        fp8_block_size = [128, 128]
    if args.fp8:
        from relax.utils.quant_cast.fp8 import build_quantization_config, validate_fp8_options
        from relax.utils.quant_cast.fp8_checkpoint import StreamingFP8Writer

        validate_fp8_options(args.fp8_strategy, fp8_block_size)
        if args.fp8_max_shard_size_mb <= 0:
            raise ValueError("--fp8-max-shard-size-mb must be positive")
        fp8_device = torch.device(args.fp8_device)
        if fp8_device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("--fp8-device points to CUDA, but torch.cuda.is_available() is false")

    print(f"Loading config from {args.origin_hf_dir}")
    from relax.models.qwen3_8.precision import get_bf16_reference_loader, is_qwen_fp8_source

    bridge = AutoBridge.from_hf_pretrained(args.origin_hf_dir, trust_remote_code=True)
    if not (args.fp8 or args.bf16) and is_qwen_fp8_source(bridge):
        parser.error("Qwen3.8 FP8 origins require --fp8 to requantize or --bf16 to export dequantized weights")

    # Pin metadata inspection and all subsequent reads to the same iteration.
    args.input_dir = str(_resolve_checkpoint_dir(args.input_dir))
    checkpoint_metadata = _read_checkpoint_metadata(args.input_dir)
    is_adapter_param_name = getattr(bridge._model_bridge, "_is_adapter_param_name", None)
    _lora_checkpoint_spec = _build_lora_checkpoint_spec(checkpoint_metadata, is_adapter_param_name)
    if _lora_checkpoint_spec is None:
        print("[convert] No LoRA adapter weights detected; exporting the full checkpoint directly")
    else:
        print(
            f"[convert] Detected {len(_lora_checkpoint_spec['adapter_keys']) // 2} LoRA module(s); "
            "they will be reconstructed and merged into the exported HF weights"
        )

    bf16_reference = get_bf16_reference_loader(bridge) if args.bf16 else None

    # Use Bridge's provider so the correct model class is created (e.g., Qwen3VLModel
    # instead of GPTModel). This is needed because MLM checkpoints lack run_config.yaml.
    provider = bridge.to_megatron_provider(load_weights=False)

    # Some HF configurations enable MTP layers, but RL-trained Megatron checkpoints lack MTP weights, which causes a loading error.
    allow_missing_mtp_keys = False
    if getattr(provider, "mtp_num_layers", 0) and not _checkpoint_has_mtp(args.input_dir):
        print(f"[convert] Checkpoint has no MTP weights; disabling MTP (was mtp_num_layers={provider.mtp_num_layers})")
        provider.mtp_num_layers = 0
        allow_missing_mtp_keys = True

    _provider_override["provider"] = provider
    print(f"[convert] Using Bridge provider: {type(provider).__name__}")

    fp8_writer = None
    source = None
    original_save_generator = None
    if args.fp8 or args.bf16:
        state = getattr(bridge.hf_pretrained, "state", None)
        source = getattr(state, "source", None)
        if source is None or not hasattr(source, "key_to_filename_map"):
            raise ValueError("Streaming conversion requires --origin-hf-dir to contain safetensors weights")
        original_save_generator = source.save_generator
        if args.fp8:
            fp8_writer = StreamingFP8Writer(
                source.key_to_filename_map,
                args.fp8_strategy,
                fp8_block_size,
                args.fp8_device,
                args.fp8_max_shard_size_mb * 1024**2,
                source_config=bridge.hf_pretrained.config.to_dict(),
            )
            source.save_generator = fp8_writer.save_generator
            logger.info("Enabled streaming FP8: max_shard_size_mb=%d", args.fp8_max_shard_size_mb)
        else:
            from relax.utils.quant_cast.fp8_checkpoint import StreamingHFWriter

            hf_writer = StreamingHFWriter(source.key_to_filename_map, args.max_shard_size_mb * 1024**2)
            source.save_generator = hf_writer.save_generator
            logger.info(
                "Enabled streaming BF16: max_shard_size_mb=%d; the full Megatron model still resides in CPU memory",
                args.max_shard_size_mb,
            )

    print(f"Exporting checkpoint from {args.input_dir} to {args.output_dir}")
    try:
        _export_checkpoint(
            bridge,
            args.input_dir,
            args.output_dir,
            strict=not allow_missing_mtp_keys,
            weight_dtype=torch.bfloat16 if args.bf16 else None,
            origin_hf_dir=args.origin_hf_dir,
            lora_spec=_lora_checkpoint_spec,
        )
    finally:
        if source is not None and original_save_generator is not None:
            source.save_generator = original_save_generator

    # Work around a Megatron-Bridge bug: when MTP is explicitly absent and strict=False,
    # export_ckpt writes each incomplete shard without the missing MTP tensors, yet still
    # lists those keys in model.safetensors.index.json, producing "ghost" entries that
    # point at shards which do not contain them. Reconcile the index against the shards
    # and supplement missing MTP weights from the reference model so the export stays
    # loadable/deployable (e.g. for EAGLE speculative decoding). The FP8 path uses a
    # separate streaming writer with its own index and is left untouched here.
    if not args.fp8:
        from relax.utils.hf_export import reconcile_hf_export_index

        reconcile_summary = reconcile_hf_export_index(
            args.output_dir,
            reference_hf_dir=args.origin_hf_dir,
            supplement_mtp=allow_missing_mtp_keys,
            bf16_reference_weight=bf16_reference,
        )
        if reconcile_summary["ghosts"]:
            print(
                f"[convert] reconciled index: {len(reconcile_summary['ghosts'])} ghost key(s), "
                f"{len(reconcile_summary['supplemented'])} MTP supplemented, "
                f"{len(reconcile_summary['dropped'])} dropped"
            )

    # Make the output dir consumable by older transformers 4.x releases.
    import json
    import shutil

    # Produce config.json.
    #
    # The bridge regenerates config from the (unquantized) Megatron provider in ITS OWN
    # dialect: for DSv4 it emits `compress_rates` (dict) + `layer_types` instead of the
    # native per-layer `compress_ratios` list, drops `num_hash_layers`, and omits
    # `quantization_config`. The model's native deploy stack (e.g. DeepSeek's sglang
    # script) indexes `compress_ratios[layer_id]`, so a bridge-dialect config fails with
    # "compress_ratios not found".
    #
    # --copy-config: for an architecture-preserving export (plain SFT) the ORIGIN config
    # already describes these weights exactly, so copy it verbatim — a clean, byte-for-byte
    # native config whose quantization_config matches the re-quantized weights. With --bf16
    # the weights are dequantized, so the copied config's quantization_config is removed.
    #
    # Default (no --copy-config): keep the bridge-regenerated config, make it
    # transformers-4.x consumable, carry the quantization_config over when the weights are
    # quantized, and restore native fields the bridge dropped (guarded by matching
    # model_type + num_hidden_layers). Safe for arch-changed / custom exports.
    from relax.utils.hf_export import write_bf16_export_config

    cfg_path = os.path.join(args.output_dir, "config.json")
    origin_cfg_path = os.path.join(args.origin_hf_dir, "config.json")
    if os.path.isfile(cfg_path):
        if args.copy_config:
            if not os.path.isfile(origin_cfg_path):
                raise ValueError("--copy-config requires --origin-hf-dir to contain a config.json")
            shutil.copyfile(origin_cfg_path, cfg_path)
            print(f"[convert] copied origin config.json to {cfg_path}")
        else:
            with open(cfg_path) as f:
                cfg = json.load(f)
            origin_cfg = None
            if os.path.isfile(origin_cfg_path):
                with open(origin_cfg_path) as f:
                    origin_cfg = json.load(f)
            same_arch = origin_cfg is not None and (
                origin_cfg.get("model_type") == cfg.get("model_type")
                and origin_cfg.get("num_hidden_layers") == cfg.get("num_hidden_layers")
            )
            rope_params = cfg.get("rope_parameters")
            if isinstance(rope_params, dict):
                cfg.setdefault("rope_theta", rope_params.get("rope_theta"))
                cfg.setdefault("rope_scaling", None)
            if "dtype" in cfg and "torch_dtype" not in cfg:
                cfg["torch_dtype"] = cfg["dtype"]
            cfg["transformers_version"] = "4.51.0"
            if fp8_writer is not None:
                cfg["quantization_config"] = build_quantization_config(
                    args.fp8_strategy,
                    fp8_block_size,
                    fp8_writer.result.modules_to_not_convert,
                )
                if cfg.get("model_type") in ("qwen4_exp", "qwen4_exp_text"):
                    cfg.get("text_config", cfg)["ple_embedding_dtype"] = "bfloat16"
            elif "quantization_config" not in cfg:
                index_path = os.path.join(args.output_dir, "model.safetensors.index.json")
                output_is_quantized = False
                if os.path.isfile(index_path):
                    with open(index_path) as f:
                        weight_map = json.load(f).get("weight_map", {})
                    output_is_quantized = any(
                        k.endswith(".scale") or k.endswith("weight_scale_inv") for k in weight_map
                    )
                if output_is_quantized and origin_cfg is not None and origin_cfg.get("quantization_config"):
                    cfg["quantization_config"] = origin_cfg["quantization_config"]
                    print("[convert] carried quantization_config over from origin (quantized weights).")
            if same_arch and origin_cfg is not None:
                restored = [k for k in origin_cfg if k not in cfg]
                for k in restored:
                    cfg[k] = origin_cfg[k]
                if restored:
                    print(
                        f"[convert] restored {len(restored)} native config field(s) dropped by the "
                        f"bridge: {sorted(restored)}"
                    )
            with open(cfg_path, "w") as f:
                json.dump(cfg, f, indent=2, ensure_ascii=False)
            print(
                f"[convert] post-processed {cfg_path} (bridge-config path; pass --copy-config for a "
                "byte-identical native config)"
            )

        if args.bf16:
            write_bf16_export_config(cfg_path)

    for fname in ("tokenizer_config.json", "vocab.json", "merges.txt"):
        src = os.path.join(args.origin_hf_dir, fname)
        dst = os.path.join(args.output_dir, fname)
        if os.path.isfile(src):
            shutil.copyfile(src, dst)
            print(f"[convert] copied {fname} from origin (tokenizer-compatibility)")

    if fp8_writer is not None:
        print(
            f"[convert] wrote {len(fp8_writer.result.weight_map)} FP8 checkpoint tensors "
            f"({fp8_writer.result.total_size} bytes)"
        )

    print("Done!")
