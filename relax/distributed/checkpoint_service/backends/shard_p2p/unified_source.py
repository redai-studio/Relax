# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unified Megatron source descriptor and zero-NCCL CPU-Gloo fallback for Shard
P2P.

Extracts address-free `SourceRegionSpec`s directly from each Actor rank's flat pinned CPU
backup (`weights_backuper.get("actor")`) across ALL DP/CP/EDP replicas:
- Ordinary BF16 TP / GDN / QKV / Merged MLP / VocabParallelEmbedding / ParallelLMHead
  (with automatic Megatron vocab-padding clipping).
- BF16 Routed MoE experts (`linear_fc1` -> `gate_proj` + `up_proj`, `linear_fc2` -> `down_proj`)
  across arbitrary `(PP, EP, ETP, CP, DP)` topologies.
- `<1%` remaining parameters (LayerNorms, routers, biases, conv1d, scalars, MTP, etc.)
  exported purely over CPU Gloo (`get_gloo_group()`) so ZERO Megatron NCCL process groups
  are woken during Colocate weight sync.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from relax.utils.logging_utils import get_logger

from .common import IPC_DTYPES, is_mtp_param_name
from .layout import TensorRegion
from .quant_kernels import QuantizedSourceRecipe, format_fp8_quant_mode, make_qsrc_key
from .schedule import SourceRegionSpec


def _gloo_gather_named_tensors(
    local_items: Sequence[tuple[str, torch.Tensor]],
    *,
    rank: int,
    world_size: int,
    gloo_group: Any,
) -> list[tuple[str, torch.Tensor]]:
    """Gather CPU named tensors across all Actor ranks using zero-pickle flat
    `uint8` `dist.broadcast` (10-20x faster than pickling tensors in
    `all_gather_object`)."""
    if gloo_group is None or not dist.is_initialized() or world_size <= 1:
        return list(local_items)

    meta: list[tuple[str, tuple[int, ...], str, int, int]] = []
    byte_views: list[torch.Tensor] = []
    offset = 0
    for name, tensor in local_items:
        t_cpu = tensor.detach().contiguous()
        if t_cpu.device.type != "cpu":
            t_cpu = t_cpu.cpu()
        raw = t_cpu.reshape(-1).view(torch.uint8)
        nbytes = int(raw.numel())
        meta.append((name, tuple(t_cpu.shape), str(t_cpu.dtype), offset, nbytes))
        if nbytes > 0:
            byte_views.append(raw)
        offset += nbytes

    local_flat = torch.cat(byte_views, dim=0) if byte_views else torch.empty(0, dtype=torch.uint8)
    all_meta: list[Any] = [None] * world_size
    dist.all_gather_object(all_meta, (offset, meta), group=gloo_group)

    gathered: list[tuple[str, torch.Tensor]] = []
    for src_r in range(world_size):
        total_bytes, src_meta = all_meta[src_r]
        if not src_meta:
            continue
        if total_bytes > 0:
            buf = local_flat if rank == src_r else torch.empty(total_bytes, dtype=torch.uint8)
            dist.broadcast(buf, src=src_r, group=gloo_group)
        else:
            buf = torch.empty(0, dtype=torch.uint8)
        for name, shape, dtype_str, off, nbytes in src_meta:
            dtype = IPC_DTYPES.get(dtype_str) or getattr(torch, dtype_str.removeprefix("torch."))
            if nbytes == 0:
                gathered.append((name, torch.empty(shape, dtype=dtype)))
            else:
                gathered.append((name, buf[off : off + nbytes].view(dtype).reshape(shape)))
    return gathered


def _normalize_global_name(name: str) -> str:
    from relax.backends.megatron.misc_utils import strip_param_name_prefix

    global_name = strip_param_name_prefix(name)
    if global_name.startswith("vp_stages."):
        parts = global_name.split(".", 2)
        if len(parts) >= 3:
            global_name = parts[2]
    return global_name


logger = get_logger(__name__)

_EXPERT_WEIGHT_RE = re.compile(r"\.experts\.linear_fc([12])\.weight(\d+)$")
_VOCAB_PARAM_NAMES = frozenset(
    {
        "embedding.word_embeddings.weight",
        "output_layer.weight",
        "language_model.embedding.word_embeddings.weight",
        "language_model.output_layer.weight",
        "model.language_model.embedding.word_embeddings.weight",
        "model.language_model.output_layer.weight",
    }
)


def clip_vocab_region(info_name: str, item: dict[str, Any], vocab_size: int | None) -> dict[str, Any] | None:
    """Clip Megatron vocab padding rows so `global_shape[0]` matches SGLang
    `org_vocab_size`."""
    if not vocab_size or vocab_size <= 0:
        return item
    stripped = _normalize_global_name(info_name)
    if stripped not in _VOCAB_PARAM_NAMES:
        return item
    global_rows, global_cols = item["global_shape"]
    if global_rows <= vocab_size:
        return item
    row_start, col_start = item["offset"]
    rows, cols = item["shape"]
    if row_start >= vocab_size:
        return None
    valid_rows = min(row_start + rows, vocab_size) - row_start
    clipped = dict(item)
    clipped["global_shape"] = [vocab_size, global_cols]
    clipped["offset"] = [row_start, col_start]
    clipped["shape"] = [valid_rows, cols]
    return clipped


def _expert_mapping(bridge_converter, name: str):
    global_name = _normalize_global_name(name)
    _, task = bridge_converter._lookup_task(global_name)
    return task.mapping if task is not None else bridge_converter._lookup_mapping(global_name)[1]


def _is_stacked_expert(mapping, ep_size: int) -> bool:
    shards = getattr(mapping, "stacked_expert_shards", None)
    if shards is None:
        return False
    if shards != ep_size:
        raise ValueError(f"Stacked expert layout expects {shards} EP shards, got {ep_size}")
    return True


def iter_bridge_experts(
    rank_buckets: list[list[tuple[str, torch.Tensor]]],
    bridge_converter,
    skip_names: frozenset[str],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Rebuild stacked expert tensors once, preserving rank order for ordinary per-expert mappings."""
    for rank, bucket in enumerate(rank_buckets):
        for index, (name, param) in enumerate(bucket):
            if name in skip_names:
                continue
            if len(rank_buckets) == 1 or not _is_stacked_expert(
                _expert_mapping(bridge_converter, name), len(rank_buckets)
            ):
                yield name, param
            elif rank == 0:
                shards = [part[index] for part in rank_buckets]
                if any(key != name or shard.shape != param.shape for key, shard in shards):
                    raise ValueError(f"Inconsistent stacked EP shards for {name}")
                yield name, torch.cat([shard for _, shard in shards], dim=0)


def _stacked_expert_regions(
    name: str, value: torch.Tensor, hf: str, ep_rank: int, ep_size: int, num_experts: int
) -> list[dict[str, Any]]:
    """Split contiguous EP-local [expert, row, column] blocks without copying.

    Offsets are relative to the snapshot view, not its backing pinned pool.
    Only mappings declaring this layout may use it. The receiver handles TP
    slicing and any backend-specific gate/up permutation.
    """
    if (
        value.ndim != 3
        or not isinstance(hf, str)
        or not 0 <= ep_rank < ep_size
        or value.size(0) * ep_size != num_experts
    ):
        return []
    base, _, projection = hf.rpartition(".")
    if not base.endswith(".experts") or not name.endswith("." + hf):
        return []
    if projection == "gate_up_proj" and value.size(1) % 2 == 0:
        components = ("gate", "up")
    elif projection == "down_proj":
        components = ("down",)
    else:
        return []
    count, rows, cols = value.shape
    rows //= len(components)
    return [
        {
            "hf": f"{base}.{ep_rank * count + local_id}.{component}_proj.weight",
            "source": name,
            "global_shape": [rows, cols],
            "offset": [0, 0],
            "shape": [rows, cols],
            "storage_offset": (local_id * len(components) + slot) * rows * cols,
            "stride": cols,
            "dtype": str(value.dtype),
            "itemsize": value.element_size(),
        }
        for local_id in range(count)
        for slot, component in enumerate(components)
    ]


def extract_bf16_expert_regions(
    info_name: str,
    parameter: torch.Tensor,
    mapping: Any,
    *,
    etp_rank: int,
    etp_size: int,
    transposes_down: bool,
) -> list[dict[str, Any]]:
    """Express one Megatron BF16 routed expert param as canonical HF matrix
    regions."""
    global_name = _normalize_global_name(info_name)
    match = _EXPERT_WEIGHT_RE.search(global_name)
    if match is None or is_mtp_param_name(global_name):
        return []
    if (
        parameter.dtype != torch.bfloat16
        or parameter.ndim != 2
        or not parameter.is_contiguous()
        or getattr(mapping, "transpose_on_export", False)
    ):
        return []
    fc_id, expert_id = match.group(1), match.group(2)
    hf_param = getattr(mapping, "hf_param", None)
    if hf_param is None:
        return []

    itemsize = parameter.element_size()
    dtype_str = str(parameter.dtype)
    if fc_id == "1":
        if parameter.shape[0] % 2 != 0:
            return []
        local_inter = parameter.shape[0] // 2
        hidden = parameter.shape[1]
        gate_hf: str | None = None
        up_hf: str | None = None
        if isinstance(hf_param, str) and hf_param.endswith(".experts.gate_up_proj"):
            base = hf_param[: -len(".gate_up_proj")]
            gate_hf = f"{base}.{expert_id}.gate_proj.weight"
            up_hf = f"{base}.{expert_id}.up_proj.weight"
        elif isinstance(hf_param, Mapping):
            for key, val in hf_param.items():
                if not isinstance(val, str):
                    continue
                if key in ("gate", "w1") or val.endswith((".gate_proj.weight", ".w1.weight")):
                    gate_hf = val
                elif key in ("up", "w3") or val.endswith((".up_proj.weight", ".w3.weight")):
                    up_hf = val
        if not gate_hf or not up_hf or gate_hf == up_hf:
            return []
        global_inter = local_inter * etp_size
        return [
            {
                "hf": gate_hf,
                "source": info_name,
                "global_shape": [global_inter, hidden],
                "offset": [etp_rank * local_inter, 0],
                "shape": [local_inter, hidden],
                "storage_offset": 0,
                "stride": hidden,
                "dtype": dtype_str,
                "itemsize": itemsize,
            },
            {
                "hf": up_hf,
                "source": info_name,
                "global_shape": [global_inter, hidden],
                "offset": [etp_rank * local_inter, 0],
                "shape": [local_inter, hidden],
                "storage_offset": local_inter * hidden,
                "stride": hidden,
                "dtype": dtype_str,
                "itemsize": itemsize,
            },
        ]

    # linear_fc2 -> down_proj / w2
    if transposes_down:
        return []
    hidden, local_inter = parameter.shape
    down_hf: str | None = None
    if isinstance(hf_param, str):
        if hf_param.endswith(".experts.down_proj"):
            base = hf_param[: -len(".down_proj")]
            down_hf = f"{base}.{expert_id}.down_proj.weight"
        elif hf_param.endswith((".down_proj.weight", ".w2.weight")):
            down_hf = hf_param
    elif isinstance(hf_param, Mapping) and len(hf_param) == 1:
        val = next(iter(hf_param.values()))
        if isinstance(val, str) and val.endswith((".down_proj.weight", ".w2.weight")):
            down_hf = val
    if not down_hf:
        return []
    return [
        {
            "hf": down_hf,
            "source": info_name,
            "global_shape": [hidden, local_inter * etp_size],
            "offset": [0, etp_rank * local_inter],
            "shape": [hidden, local_inter],
            "storage_offset": 0,
            "stride": local_inter,
            "dtype": dtype_str,
            "itemsize": itemsize,
        }
    ]


_MISSING = object()


def _group_rank_and_size(
    group: Any,
    *,
    rank_fn: Callable[[], int],
    size_fn: Callable[[], int] | None = None,
    global_rank: int | None = None,
) -> tuple[int, int]:
    """Read `(rank, size)` from a Megatron process group even when its inner
    NCCL communicator has been released by `ReloadableProcessGroup`."""
    if group is not None and getattr(group, "group", _MISSING) is None:
        info = group.group_info
        ranks = info.get("ranks") if isinstance(info, Mapping) else None
        if ranks:
            g_rank = int(global_rank) if global_rank is not None else int(dist.get_rank())
            return list(ranks).index(g_rank), len(ranks)
    r = int(rank_fn())
    s = int(size_fn()) if size_fn is not None else 1
    return r, s


@dataclass(frozen=True)
class _FallbackPlanItem:
    info: Any
    owner_ranks: tuple[int, ...]  # ordered by tp_rank / etp_rank (len 1 if replicated)
    is_tp_sharded: bool


_TP_ATTR_NAMES = ("tensor_model_parallel", "partition_dim", "partition_stride", "parallel_mode")


def _resolve_quantization_state(
    args: Any,
    bridge_converter: Any,
    quantization_config: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, bool, tuple[tuple[int, int], str | None] | None]:
    raw_cfg = (
        quantization_config
        if quantization_config is not None
        else getattr(bridge_converter, "_quantization_config", None)
    )
    qcfg = dict(raw_cfg) if isinstance(raw_cfg, Mapping) else None
    if not qcfg:
        return None, False, None
    is_mxfp4 = qcfg.get("quant_method") == "compressed-tensors" and qcfg.get("format") == "mxfp4-pack-quantized"
    fp8_policy: tuple[tuple[int, int], str | None] | None = None
    if qcfg.get("quant_method") == "fp8":
        from relax.backends.megatron.weight_conversion.processors.quantizer_fp8 import resolve_fp8_block_quant_policy

        try:
            fp8_policy = resolve_fp8_block_quant_policy(args, qcfg)
        except Exception:
            fp8_policy = None
    return qcfg, is_mxfp4, fp8_policy


def _expand_quantized_items(
    info_name: str,
    value: torch.Tensor,
    items: Sequence[dict[str, Any]],
    *,
    is_mxfp4_expert: bool,
    quantization_config: dict[str, Any] | None,
    fp8_policy: tuple[tuple[int, int], str | None] | None,
) -> tuple[list[dict[str, Any]], dict[str, QuantizedSourceRecipe]]:
    """Expand BF16 region descriptors into virtual ``qsrc::`` ``(weight,
    scale)`` descriptors + ``QuantizedSourceRecipe``s when quantized sync
    applies.

    All-or-nothing per ``info_name``: if any quantized region fails block/group
    alignment, returns ``([], {})`` so native fallback handles the whole
    parameter atomically.
    """
    if is_mxfp4_expert:
        expanded: list[dict[str, Any]] = []
        recipes: dict[str, QuantizedSourceRecipe] = {}
        qmode = "mxfp4_g32"
        for idx, item in enumerate(items):
            hf = item["hf"]
            if (
                value.dtype != torch.bfloat16
                or not hf.endswith(".weight")
                or len(item.get("orig_global_shape", item["global_shape"])) != 2
            ):
                return [], {}
            g_m, g_n = item["global_shape"]
            off_m, off_n = item["offset"]
            rows, cols = item["shape"]
            if g_n % 32 != 0 or cols % 32 != 0 or off_n % 32 != 0 or rows <= 0 or cols <= 0:
                return [], {}
            sub_id = str(idx)
            w_key = make_qsrc_key(qmode, "w", info_name, sub_id)
            s_key = make_qsrc_key(qmode, "s", info_name, sub_id)
            recipes[w_key] = QuantizedSourceRecipe(
                base_param=info_name,
                quant_mode=qmode,
                part="w",
                sub_id=sub_id,
                src_storage_offset=int(item["storage_offset"]),
                src_rows=int(rows),
                src_cols=int(cols),
                src_stride=int(item["stride"]),
                block_m=1,
                block_n=32,
            )
            recipes[s_key] = QuantizedSourceRecipe(
                base_param=info_name,
                quant_mode=qmode,
                part="s",
                sub_id=sub_id,
                src_storage_offset=int(item["storage_offset"]),
                src_rows=int(rows),
                src_cols=int(cols),
                src_stride=int(item["stride"]),
                block_m=1,
                block_n=32,
            )
            expanded.append(
                {
                    "hf": f"{hf}_packed",
                    "source": w_key,
                    "global_shape": [g_m, g_n // 2],
                    "offset": [off_m, off_n // 2],
                    "shape": [rows, cols // 2],
                    "storage_offset": 0,
                    "stride": cols // 2,
                    "dtype": str(torch.uint8),
                    "itemsize": 1,
                    "quant_mode": qmode,
                }
            )
            expanded.append(
                {
                    "hf": f"{hf}_scale",
                    "source": s_key,
                    "global_shape": [g_m, g_n // 32],
                    "offset": [off_m, off_n // 32],
                    "shape": [rows, cols // 32],
                    "storage_offset": 0,
                    "stride": cols // 32,
                    "dtype": str(torch.uint8),
                    "itemsize": 1,
                    "quant_mode": qmode,
                }
            )
        return expanded, recipes

    if fp8_policy is not None and quantization_config is not None:
        from relax.backends.megatron.weight_conversion.processors.quantizer_fp8 import should_fp8_quantize_param

        (bm, bn), resolved_scale_fmt = fp8_policy
        qmode = format_fp8_quant_mode(bm, bn, resolved_scale_fmt)
        expanded = []
        recipes = {}
        for idx, item in enumerate(items):
            hf = item["hf"]
            ndim = len(item.get("orig_global_shape", item["global_shape"]))
            if not should_fp8_quantize_param(info_name, hf, quantization_config, ndim=ndim, dtype=value.dtype):
                expanded.append(item)
                continue
            if value.dtype not in (torch.bfloat16, torch.float16, torch.float32) or ndim != 2:
                return [], {}
            g_m, g_n = item["global_shape"]
            off_m, off_n = item["offset"]
            rows, cols = item["shape"]
            if (
                rows <= 0
                or cols <= 0
                or off_m % bm != 0
                or off_n % bn != 0
                or (rows % bm != 0 and off_m + rows != g_m)
                or (cols % bn != 0 and off_n + cols != g_n)
            ):
                return [], {}
            s_g_m = (g_m + bm - 1) // bm
            s_g_n = (g_n + bn - 1) // bn
            s_rows = (rows + bm - 1) // bm
            s_cols = (cols + bn - 1) // bn
            sub_id = str(idx)
            w_key = make_qsrc_key(qmode, "w", info_name, sub_id)
            s_key = make_qsrc_key(qmode, "s", info_name, sub_id)
            recipes[w_key] = QuantizedSourceRecipe(
                base_param=info_name,
                quant_mode=qmode,
                part="w",
                sub_id=sub_id,
                src_storage_offset=int(item["storage_offset"]),
                src_rows=int(rows),
                src_cols=int(cols),
                src_stride=int(item["stride"]),
                block_m=bm,
                block_n=bn,
            )
            recipes[s_key] = QuantizedSourceRecipe(
                base_param=info_name,
                quant_mode=qmode,
                part="s",
                sub_id=sub_id,
                src_storage_offset=int(item["storage_offset"]),
                src_rows=int(rows),
                src_cols=int(cols),
                src_stride=int(item["stride"]),
                block_m=bm,
                block_n=bn,
            )
            expanded.append(
                {
                    "hf": hf,
                    "source": w_key,
                    "global_shape": [g_m, g_n],
                    "offset": [off_m, off_n],
                    "shape": [rows, cols],
                    "storage_offset": 0,
                    "stride": cols,
                    "dtype": str(torch.float8_e4m3fn),
                    "itemsize": 1,
                    "quant_mode": qmode,
                }
            )
            expanded.append(
                {
                    "hf": hf[: -len(".weight")] + ".weight_scale_inv",
                    "source": s_key,
                    "global_shape": [s_g_m, s_g_n],
                    "offset": [off_m // bm, off_n // bn],
                    "shape": [s_rows, s_cols],
                    "storage_offset": 0,
                    "stride": s_cols,
                    "dtype": str(torch.float32),
                    "itemsize": 4,
                    "quant_mode": qmode,
                }
            )
        return expanded, recipes

    return list(items), {}


def _is_mxfp4_expert_mapping(mapping: Any) -> bool:
    try:
        from relax.backends.megatron.weight_update.bridge_converter import _is_mxfp4_routed_expert

        return bool(_is_mxfp4_routed_expert(mapping))
    except Exception:
        return bool(getattr(mapping, "is_expert", False) and not getattr(mapping, "is_adapter", False))


def _collect_direct_sources_core(
    rank: int,
    items_iter: Iterable[tuple[str, torch.Tensor, tuple[int, ...] | None, Mapping[str, Any] | None]],
    *,
    bridge_converter: Any,
    args: Any,
    parallel_coords: tuple[int, ...] | None = None,
    quantization_config: Mapping[str, Any] | None = None,
    out_quant_recipes: dict[str, QuantizedSourceRecipe] | None = None,
) -> tuple[list[SourceRegionSpec], dict[str, set[str]], dict[str, dict[str, Any]], dict[str, torch.Tensor]]:
    """Shared Megatron-to-HF direct source projection core used by both
    Colocate (`UnifiedMegatronSource`) and Fully Async / Hybrid
    (`collect_direct_local_sources`)."""
    coords = (
        parallel_coords if parallel_coords is not None else UnifiedMegatronSource._parallel_coords(global_rank=rank)
    )
    _pp_r, ep_rank, _dp_r, tp_rank, tp_size, etp_rank, etp_size = coords[:7]
    bridge_converter.init_tasks()
    vocab_size = getattr(args, "vocab_size", None)
    use_fsdp = bool(getattr(args, "use_megatron_fsdp", False))
    transposes_down = bool(getattr(bridge_converter, "_bridge_expert_transposes_down", False))
    qcfg, is_mxfp4_model, fp8_policy = _resolve_quantization_state(args, bridge_converter, quantization_config)

    source_regions: list[SourceRegionSpec] = []
    megatron_to_logical: dict[str, set[str]] = {}
    candidate_specs: dict[str, dict[str, Any]] = {}
    source_tensors: dict[str, torch.Tensor] = {}

    if use_fsdp:
        return source_regions, megatron_to_logical, candidate_specs, source_tensors

    from relax.backends.megatron.weight_update.qwen_ple_filter import is_bridge_ple_table

    try:
        from relax.backends.megatron.weight_update.tp_shard_source import local_tp_regions
    except ImportError as exc:
        logger.warning("Shard P2P ordinary TP source disabled due to import error: %s", exc)
        local_tp_regions = None

    def _register_items(
        info_name: str,
        tensor: torch.Tensor,
        items: Sequence[dict[str, Any]],
        *,
        is_mxfp4_expert: bool = False,
    ) -> None:
        clipped_list: list[dict[str, Any]] = []
        for raw in items:
            clipped = clip_vocab_region(info_name, raw, vocab_size)
            if clipped is not None:
                clipped_list.append(clipped)
        if not clipped_list:
            return
        valid, new_recipes = _expand_quantized_items(
            info_name,
            tensor,
            clipped_list,
            is_mxfp4_expert=is_mxfp4_expert,
            quantization_config=qcfg,
            fp8_policy=fp8_policy,
        )
        if not valid:
            return
        if out_quant_recipes is not None and new_recipes:
            out_quant_recipes.update(new_recipes)
        source_tensors[info_name] = tensor
        logicals = megatron_to_logical.setdefault(info_name, set())
        for item in valid:
            hf = item["hf"]
            logicals.add(hf)
            spec_shape = list(item.get("orig_global_shape", item["global_shape"]))
            candidate_specs.setdefault(hf, {"shape": spec_shape, "dtype": item["dtype"]})
            source_regions.append(
                SourceRegionSpec(
                    source_rank=rank,
                    source_param=item["source"],
                    logical_param=hf,
                    region=TensorRegion.from_descriptor(item, itemsize=item["itemsize"]),
                    dtype=item["dtype"],
                    quant_mode=item.get("quant_mode"),
                )
            )

    for info_name, raw_tensor, expected_shape, extra_attrs in items_iter:
        if is_mtp_param_name(_normalize_global_name(info_name)):
            continue
        value = raw_tensor.detach()
        if str(value.dtype) not in IPC_DTYPES or not value.is_contiguous() or value.numel() == 0:
            continue
        if ".experts." in info_name:
            if value.dtype != torch.bfloat16:
                continue
            mapping = _expert_mapping(bridge_converter, info_name)
            if mapping is None:
                continue
            if _is_stacked_expert(mapping, getattr(args, "expert_model_parallel_size", 1)):
                if etp_size == 1 and not qcfg and not transposes_down:
                    items = _stacked_expert_regions(
                        info_name, value, mapping.hf_param, ep_rank, args.expert_model_parallel_size, args.num_experts
                    )
                    if items:
                        _register_items(info_name, value, items)
                continue
            items = extract_bf16_expert_regions(
                info_name,
                value,
                mapping,
                etp_rank=etp_rank,
                etp_size=etp_size,
                transposes_down=transposes_down,
            )
            if items:
                _register_items(
                    info_name,
                    value,
                    items,
                    is_mxfp4_expert=is_mxfp4_model and _is_mxfp4_expert_mapping(mapping),
                )
            continue

        if is_bridge_ple_table(info_name):
            continue
        if expected_shape is not None and tuple(value.shape) != expected_shape:
            continue
        if local_tp_regions is None:
            continue
        if extra_attrs is not None:
            for attr_name, attr in extra_attrs.items():
                setattr(value, attr_name, attr)
        else:
            for attr_name in _TP_ATTR_NAMES:
                if hasattr(raw_tensor, attr_name):
                    setattr(value, attr_name, getattr(raw_tensor, attr_name))
        _, task = bridge_converter._lookup_task(_normalize_global_name(info_name))
        if task is None:
            continue
        try:
            items = local_tp_regions(info_name, value, task, tp_rank, tp_size)
        except (NotImplementedError, ValueError):
            items = []
        if items:
            _register_items(info_name, value, items)

    return source_regions, megatron_to_logical, candidate_specs, source_tensors


def collect_direct_local_sources(
    rank: int,
    named_weights: Iterable[tuple[str, torch.Tensor]],
    *,
    bridge_converter: Any,
    args: Any,
    parallel_coords: tuple[int, ...] | None = None,
    quantization_config: Mapping[str, Any] | None = None,
    out_quant_recipes: dict[str, QuantizedSourceRecipe] | None = None,
) -> tuple[list[SourceRegionSpec], dict[str, set[str]], dict[str, dict[str, Any]], dict[str, torch.Tensor]]:
    """Collect direct-capable `SourceRegionSpec`s directly from `(global_name,
    tensor)` pairs using a `BridgeConverter` (supports live GPU weights in
    `fully_async` and CPU/GPU snapshots in `hybrid`)."""
    return _collect_direct_sources_core(
        rank,
        ((name, tensor, None, None) for name, tensor in named_weights),
        bridge_converter=bridge_converter,
        args=args,
        parallel_coords=parallel_coords,
        quantization_config=quantization_config,
        out_quant_recipes=out_quant_recipes,
    )


def _gather_global_direct_megatron(
    *,
    gloo_group: Any,
    world_size: int,
    local_megatron_to_logical: Mapping[str, set[str]],
    direct_logical_params: frozenset[str],
    extra_payload: Any = None,
) -> tuple[frozenset[str], list[Any]]:
    """All-gather per-rank `(megatron -> logical)` mappings (plus an optional
    caller payload) and return the globally covered Megatron parameter set."""
    local_m2l = {k: sorted(v) for k, v in local_megatron_to_logical.items()}
    my_entry = (local_m2l, extra_payload)
    if gloo_group is not None and dist.is_initialized() and world_size > 1:
        gathered: list[Any] = [None] * world_size
        dist.all_gather_object(gathered, my_entry, group=gloo_group)
    else:
        gathered = [my_entry]
    global_m2l: dict[str, set[str]] = {}
    extras: list[Any] = []
    for part_m2l, extra in gathered:
        for k, vals in part_m2l.items():
            global_m2l.setdefault(k, set()).update(vals)
        extras.append(extra)
    direct_megatron = frozenset(
        m_name for m_name, logicals in global_m2l.items() if logicals and logicals.issubset(direct_logical_params)
    )
    return direct_megatron, extras


def _iter_dedup_local_param_sizes(
    local_weights: Iterable[tuple[str, torch.Tensor]],
    parallel_coords: tuple[int, ...],
) -> Iterator[tuple[str, int, bool]]:
    """Yield single-replica deduplicated `(name, shard_nbytes, is_tp)` entries
    owned by this rank (`dp_r == 0` for non-experts, `edp_r == 0` for
    experts)."""
    _pp_r, _ep_r, dp_r, tp_r, tp_sz, etp_r, etp_sz = parallel_coords[:7]
    edp_r = parallel_coords[7] if len(parallel_coords) > 7 else dp_r
    for name, raw_tensor in local_weights:
        nbytes = raw_tensor.numel() * raw_tensor.element_size()
        if nbytes <= 0:
            continue
        is_expert = ".experts." in name
        if is_expert:
            if edp_r != 0:
                continue
            is_tp = bool(
                getattr(raw_tensor, "tensor_model_parallel", False)
                and getattr(raw_tensor, "parallel_mode", None) != "duplicated"
                and etp_sz > 1
            )
            if is_tp or etp_r == 0:
                yield name, nbytes, is_tp
        else:
            if dp_r != 0:
                continue
            is_tp = bool(
                getattr(raw_tensor, "tensor_model_parallel", False)
                and getattr(raw_tensor, "parallel_mode", None) != "duplicated"
                and tp_sz > 1
            )
            if is_tp or tp_r == 0:
                yield name, nbytes, is_tp


def log_fallback_param_summary(
    fallback_items: Sequence[tuple[str, int, bool]],
    *,
    label: str = "Shard P2P",
    top_k: int = 8,
) -> int:
    """Log fallback parameter count, total MiB, and top-`top_k` largest entries
    on rank 0; return total fallback bytes."""
    total_bytes = sum(nbytes for _, nbytes, _ in fallback_items)
    if not fallback_items:
        return 0
    top = sorted(fallback_items, key=lambda it: (-it[1], it[0]))[:top_k]
    summary = ", ".join(f"{name}({nbytes / 1024**2:.1f}MiB,tp={is_tp})" for name, nbytes, is_tp in top)
    logger.info(
        "[%s] fallback_params=%d fallback_mib=%.2f top%d=[%s]",
        label,
        len(fallback_items),
        total_bytes / 1024**2,
        top_k,
        summary,
    )
    return total_bytes


def compute_logical_model_bytes(
    local_weights: Iterable[tuple[str, torch.Tensor]],
    *,
    parallel_coords: tuple[int, ...] | None = None,
    gloo_group: Any = None,
    rank: int = 0,
) -> int:
    """Compute exact single-replica logical model bytes across all Actor ranks
    using Megatron parallel coordinates (`dp_r == 0` for non-experts with TP
    deduplication, `edp_r == 0` for experts)."""
    coords = (
        parallel_coords if parallel_coords is not None else UnifiedMegatronSource._parallel_coords(global_rank=rank)
    )
    local_bytes = sum(nbytes for _, nbytes, _ in _iter_dedup_local_param_sizes(local_weights, coords))
    if gloo_group is not None and dist.is_initialized():
        total_t = torch.tensor([local_bytes], dtype=torch.int64, device="cpu")
        dist.all_reduce(total_t, op=dist.ReduceOp.SUM, group=gloo_group)
        return int(total_t.item())
    return local_bytes


def resolve_direct_megatron_params(
    *,
    rank: int,
    world_size: int,
    gloo_group: Any,
    local_megatron_to_logical: Mapping[str, set[str]],
    direct_logical_params: frozenset[str],
    local_weights: Iterable[tuple[str, torch.Tensor]] | None = None,
    parallel_coords: tuple[int, ...] | None = None,
    log_label: str = "Shard P2P async",
) -> frozenset[str]:
    """Agree across all Actor ranks on which Megatron parameters are 100%
    covered by `direct_logical_params` and may be skipped on native fallback.

    When `local_weights` is provided, also logs the top fallback Megatron
    parameters on rank 0 using the same `log_fallback_param_summary` format as
    Colocate (`UnifiedMegatronSource.finalize_fallback_plan`).
    """
    local_specs: list[tuple[str, int, bool]] | None = None
    if local_weights is not None:
        coords = (
            parallel_coords
            if parallel_coords is not None
            else UnifiedMegatronSource._parallel_coords(global_rank=rank)
        )
        local_specs = list(_iter_dedup_local_param_sizes(local_weights, coords))
    direct_megatron, gathered_specs = _gather_global_direct_megatron(
        gloo_group=gloo_group,
        world_size=world_size,
        local_megatron_to_logical=local_megatron_to_logical,
        direct_logical_params=direct_logical_params,
        extra_payload=local_specs,
    )
    if rank == 0 and local_weights is not None:
        fb_sizes: dict[str, int] = {}
        fb_is_tp: dict[str, bool] = {}
        for part_specs in gathered_specs:
            if not part_specs:
                continue
            for name, nbytes, is_tp in part_specs:
                if name in direct_megatron:
                    continue
                fb_sizes[name] = fb_sizes.get(name, 0) + nbytes
                fb_is_tp[name] = fb_is_tp.get(name, False) or is_tp
        log_fallback_param_summary(
            [(name, nbytes, fb_is_tp[name]) for name, nbytes in fb_sizes.items()],
            label=log_label,
        )
    return direct_megatron


def _logical_bytes(info: Any) -> int:
    # Stacked experts share one parameter name across EP ranks. ParamInfo
    # describes only the rank-local rows, even after the PP/EP inventory merge.
    return info.size * info.attrs.get("stacked_expert_shards", 1)


class UnifiedMegatronSource:
    """Extracts direct `SourceRegionSpec`s and exports fallback params via
    native GPU Bridge collectives (or CPU Gloo when NCCL is unavailable)."""

    def __init__(self, iterator: Any, args: Any) -> None:
        self.iterator = iterator
        self.args = args
        self._fallback_plan: list[_FallbackPlanItem] = []
        self._expert_fb_phase_caches: list[tuple[dict[str, Any], dict[str, Any]]] = []
        self._direct_megatron_params: frozenset[str] = frozenset()
        self.quant_recipes: dict[str, QuantizedSourceRecipe] = {}
        self._rank = 0
        self._world_size = 1

    @property
    def required_fallback_group_kinds(self) -> frozenset[str]:
        """Exact Megatron NCCL group kinds (`tp`, `pp`, `ep`, `etp`) needed by
        `_fallback_plan` under native GPU Bridge export."""
        from relax.backends.megatron.weight_update.qwen_ple_filter import is_bridge_ple_table, is_mindspeed_ple_table

        if not self._fallback_plan:
            return frozenset()
        kinds: set[str] = {"pp"}
        for item in self._fallback_plan:
            name = item.info.name
            if is_bridge_ple_table(name):
                kinds.add("ep" if is_mindspeed_ple_table(name) else "tp")
                continue
            is_expert = ".experts." in name
            is_sharded = bool(
                item.info.attrs.get("tensor_model_parallel")
                and item.info.attrs.get("parallel_mode") != "duplicated"
                and "expert_bias" not in name
            )
            if is_expert:
                kinds.add("ep")
                if is_sharded:
                    kinds.add("etp")
            elif is_sharded:
                kinds.add("tp")
        return frozenset(kinds)

    @staticmethod
    def _parallel_coords(global_rank: int | None = None) -> tuple[int, int, int, int, int, int, int, int]:
        from megatron.core import mpu

        def _get_group(fn_name: str, **kwargs: Any) -> Any:
            fn = getattr(mpu, fn_name, None)
            return fn(**kwargs) if callable(fn) else None

        pp_r, _ = _group_rank_and_size(
            _get_group("get_pipeline_model_parallel_group"),
            rank_fn=mpu.get_pipeline_model_parallel_rank,
            global_rank=global_rank,
        )
        ep_r, _ = _group_rank_and_size(
            _get_group("get_expert_model_parallel_group"),
            rank_fn=mpu.get_expert_model_parallel_rank,
            global_rank=global_rank,
        )
        dp_r, _ = _group_rank_and_size(
            _get_group("get_data_parallel_group", with_context_parallel=True),
            rank_fn=lambda: mpu.get_data_parallel_rank(with_context_parallel=True),
            global_rank=global_rank,
        )
        tp_r, tp_sz = _group_rank_and_size(
            _get_group("get_tensor_model_parallel_group"),
            rank_fn=mpu.get_tensor_model_parallel_rank,
            size_fn=mpu.get_tensor_model_parallel_world_size,
            global_rank=global_rank,
        )
        etp_r, etp_sz = _group_rank_and_size(
            _get_group("get_expert_tensor_parallel_group"),
            rank_fn=mpu.get_expert_tensor_parallel_rank,
            size_fn=mpu.get_expert_tensor_parallel_world_size,
            global_rank=global_rank,
        )
        edp_fn = getattr(mpu, "get_expert_data_parallel_rank", None)
        if callable(edp_fn):
            edp_r, _ = _group_rank_and_size(
                _get_group("get_expert_data_parallel_group"),
                rank_fn=edp_fn,
                global_rank=global_rank,
            )
        else:
            edp_r = dp_r
        return (pp_r, ep_r, dp_r, tp_r, tp_sz, etp_r, etp_sz, edp_r)

    def logical_model_bytes(self, *, parallel_coords: tuple[int, ...] | None = None, rank: int = 0) -> int:
        """Compute exact single-replica logical model bytes from the Bridge
        `ParamInfo` inventory (matches `finalize_fallback_plan`'s denominator
        without extra collectives)."""
        coords = parallel_coords if parallel_coords is not None else self._parallel_coords(global_rank=rank)
        tp_sz = coords[4]
        etp_sz = coords[6]
        total = 0
        for bucket in (*self.iterator._non_expert_buckets, *self.iterator._expert_buckets):
            for info in bucket:
                is_expert = ".experts." in info.name
                expected_sz = etp_sz if is_expert else tp_sz
                is_tp = bool(
                    info.attrs.get("tensor_model_parallel", False)
                    and info.attrs.get("parallel_mode") != "duplicated"
                    and expected_sz > 1
                )
                total += _logical_bytes(info) * (expected_sz if is_tp else 1)
        return total

    def collect_local_sources(
        self,
        rank: int,
        weights: Mapping[str, torch.Tensor],
        *,
        parallel_coords: tuple[int, ...] | None = None,
    ) -> tuple[list[SourceRegionSpec], dict[str, set[str]], dict[str, dict[str, Any]], dict[str, torch.Tensor]]:
        """Collect all direct-capable `SourceRegionSpec`s owned locally by this
        Actor rank."""
        self.quant_recipes = {}

        def _iter_bucket_items() -> Iterator[
            tuple[str, torch.Tensor, tuple[int, ...] | None, Mapping[str, Any] | None]
        ]:
            for bucket in self.iterator._non_expert_buckets:
                for info in bucket:
                    vkey = self.iterator._vanilla_key_map.get(info.name)
                    if vkey is not None and vkey in weights:
                        yield info.name, weights[vkey], tuple(info.shape), info.attrs
            for bucket in self.iterator._expert_buckets:
                for info in bucket:
                    vkey = self.iterator._vanilla_key_map.get(info.name)
                    if vkey is not None and vkey in weights:
                        yield info.name, weights[vkey], None, None

        return _collect_direct_sources_core(
            rank,
            _iter_bucket_items(),
            bridge_converter=self.iterator._bridge_converter,
            args=self.args,
            parallel_coords=parallel_coords,
            quantization_config=getattr(self.iterator, "quantization_config", None),
            out_quant_recipes=self.quant_recipes,
        )

    def finalize_fallback_plan(
        self,
        *,
        rank: int,
        world_size: int,
        gloo_group: Any,
        local_megatron_to_logical: Mapping[str, set[str]],
        direct_logical_params: frozenset[str],
        parallel_coords: tuple[int, ...] | None = None,
    ) -> tuple[frozenset[str], int]:
        """Compute deterministic CPU-Gloo ownership for every `<1%` fallback
        Megatron param."""
        self._rank = rank
        self._world_size = world_size
        coords = parallel_coords if parallel_coords is not None else self._parallel_coords(global_rank=rank)
        local_owned = sorted(self.iterator._vanilla_key_map.keys())
        direct_megatron, gathered_owners = _gather_global_direct_megatron(
            gloo_group=gloo_group,
            world_size=world_size,
            local_megatron_to_logical=local_megatron_to_logical,
            direct_logical_params=direct_logical_params,
            extra_payload=(rank, coords, local_owned),
        )
        owners_by_param: dict[str, list[tuple[int, tuple[int, ...]]]] = {}
        for r, r_coords, owned_names in gathered_owners:
            for name in owned_names:
                owners_by_param.setdefault(name, []).append((r, r_coords))
        self._direct_megatron_params = direct_megatron

        all_infos = [info for bucket in self.iterator._non_expert_buckets for info in bucket] + [
            info for bucket in self.iterator._expert_buckets for info in bucket
        ]
        plan: list[_FallbackPlanItem] = []
        fallback_bytes = 0
        total_model_bytes = 0
        for info in all_infos:
            candidates = owners_by_param.get(info.name, [])
            if not candidates:
                continue
            is_expert = ".experts." in info.name
            expected_sz = candidates[0][1][6] if is_expert else candidates[0][1][4]
            is_tp = bool(
                info.attrs.get("tensor_model_parallel", False)
                and info.attrs.get("parallel_mode") != "duplicated"
                and expected_sz > 1
            )
            full_param_bytes = _logical_bytes(info) * (expected_sz if is_tp else 1)
            total_model_bytes += full_param_bytes
            if info.name in direct_megatron:
                continue
            stacked = info.attrs.get("stacked_expert_shards", 1)
            if stacked > 1:
                # Gloo needs one owner for each contiguous expert block.
                owners = {coord[1]: r for r, coord in sorted(candidates)}
                if set(owners) != set(range(stacked)):
                    raise RuntimeError(f"Incomplete EP ownership for {info.name}")
                plan.append(
                    _FallbackPlanItem(
                        info=info, owner_ranks=tuple(owners[i] for i in range(stacked)), is_tp_sharded=True
                    )
                )
                fallback_bytes += full_param_bytes
                continue
            if not is_tp:
                ordered = sorted(r for r, _ in candidates)
                chosen_rank = ordered[len(plan) % len(ordered)]
                plan.append(_FallbackPlanItem(info=info, owner_ranks=(chosen_rank,), is_tp_sharded=False))
                fallback_bytes += full_param_bytes
                continue
            # Non-expert TP groups share `(pp_r, dp_with_cp_r)` — NOT `ep_r`, which varies
            # across TP ranks whenever `EP > 1` (e.g. Qwen3.5-35B TP=2, EP=8).
            # Expert ETP groups share `(pp_r, ep_r, edp_r)`.
            by_replica: dict[tuple[int, ...], list[tuple[int, int]]] = {}
            for r, r_coords in candidates:
                pp_r, ep_r, dp_r, tp_r, _tp_sz, etp_r, _etp_sz = r_coords[:7]
                edp_r = r_coords[7] if len(r_coords) > 7 else dp_r
                shard_idx = etp_r if is_expert else tp_r
                rep_key = (pp_r, ep_r, edp_r) if is_expert else (pp_r, dp_r)
                by_replica.setdefault(rep_key, []).append((shard_idx, r))
            complete_groups: list[tuple[int, ...]] = []
            for _rep_key, pairs in sorted(by_replica.items()):
                dedup = dict(sorted(pairs))
                if len(dedup) == expected_sz and all(i in dedup for i in range(expected_sz)):
                    complete_groups.append(tuple(dedup[i] for i in range(expected_sz)))
            if not complete_groups:
                raise RuntimeError(
                    f"Shard P2P fallback could not assemble complete {'ETP' if is_expert else 'TP'} group "
                    f"for {info.name}: expected={expected_sz}, groups={by_replica}"
                )
            # Round-robin across complete DP replicas so CPU conversion & Gloo broadcasts
            # run balanced across all ranks instead of bottlenecking on rank 0.
            chosen_owners = complete_groups[len(plan) % len(complete_groups)]
            plan.append(_FallbackPlanItem(info=info, owner_ranks=chosen_owners, is_tp_sharded=True))
            fallback_bytes += full_param_bytes

        self._fallback_plan = plan
        self._expert_fb_phase_caches = []
        self.last_total_model_bytes = total_model_bytes
        self.last_fallback_bytes = fallback_bytes
        if rank == 0 and plan:
            log_fallback_param_summary(
                [(it.info.name, it.info.size * len(it.owner_ranks), it.is_tp_sharded) for it in plan],
                label="Shard P2P",
            )
        return direct_megatron, fallback_bytes

    def iter_fallback_hf_chunks(
        self,
        weights: Mapping[str, torch.Tensor],
        *,
        gloo_group: Any,
        chunk_bytes: int,
        device: torch.device | None = None,
    ) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """Yield converted HF fallback chunks purely via CPU Gloo (ZERO
        Megatron NCCL groups)."""
        if not self._fallback_plan:
            return
        try:
            from relax.backends.megatron.weight_update.hf_weight_iterator_bridge import _chunk_with_mla_pairing
        except ImportError:
            _chunk_with_mla_pairing = None

        converter = self.iterator._bridge_converter
        split_sizes_map = getattr(self.iterator, "_gdn_split_sizes", {}) or {}
        param_filter = getattr(self.iterator, "param_filter", None)
        active_items = [
            item
            for item in self._fallback_plan
            if param_filter is None or not param_filter.should_skip(item.info.name)
        ]
        if not active_items:
            return

        def _convert_one(info_name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
            try:
                converted = converter.convert(info_name, tensor)
            except RuntimeError:
                if device is not None and device.type == "cuda" and tensor.device.type != "cuda":
                    gpu_t = tensor.to(device=device)
                    converted = [(k, v.detach().cpu()) for k, v in converter.convert(info_name, gpu_t)]
                    del gpu_t
                else:
                    raise
            return [(k, v.detach().cpu().clone()) for k, v in converted]

        def _iter_converted() -> Iterator[tuple[str, torch.Tensor]]:
            # Process in bounded raw-byte batches so peak host & Gloo memory stays bounded
            batch: list[_FallbackPlanItem] = []
            batch_bytes = 0

            def _flush_batch(cur_batch: list[_FallbackPlanItem]) -> list[tuple[str, torch.Tensor]]:
                # Phase 1: gather TP-sharded fallback shards via zero-pickle flat uint8 Gloo broadcast
                tp_local_pairs: list[tuple[str, torch.Tensor]] = []
                for item in cur_batch:
                    if item.is_tp_sharded and self._rank in item.owner_ranks:
                        shard_idx = item.owner_ranks.index(self._rank)
                        vkey = self.iterator._vanilla_key_map[item.info.name]
                        tp_local_pairs.append((f"{shard_idx}\x00{item.info.name}", weights[vkey].detach()))

                shards_by_name: dict[str, dict[int, torch.Tensor]] = {}
                if any(item.is_tp_sharded for item in cur_batch):
                    gathered_tp = _gloo_gather_named_tensors(
                        tp_local_pairs,
                        rank=self._rank,
                        world_size=self._world_size,
                        gloo_group=gloo_group,
                    )
                    for key, tensor in gathered_tp:
                        sidx_str, pname = key.split("\x00", 1)
                        shards_by_name.setdefault(pname, {})[int(sidx_str)] = tensor

                # Phase 2: owner_ranks[0] converts each param locally (balanced across replicas, 0 NCCL!)
                local_hf: list[tuple[str, torch.Tensor]] = []
                for item in cur_batch:
                    if self._rank != item.owner_ranks[0]:
                        continue
                    info = item.info
                    if item.is_tp_sharded:
                        from relax.backends.megatron.weight_update.common import _restore_tp_weight

                        shard_dict = shards_by_name[info.name]
                        partitions = [shard_dict[i] for i in range(len(item.owner_ranks))]
                        if info.attrs.get("stacked_expert_shards", 1) > 1:
                            local_hf.extend(_convert_one(info.name, torch.cat(partitions, dim=0)))
                            continue
                        norm_name = info.name.replace(".to_wrap.", ".")
                        pdim = info.attrs.get("partition_dim", 0)
                        restored = _restore_tp_weight(norm_name, partitions, pdim, split_sizes_map.get(norm_name))
                        local_hf.extend(_convert_one(info.name, restored))
                    else:
                        vkey = self.iterator._vanilla_key_map[info.name]
                        tensor = weights[vkey].detach().cpu().clone()
                        local_hf.extend(_convert_one(info.name, tensor))

                # Phase 3: share converted tiny HF tensors across Actor ranks via zero-pickle flat Gloo broadcast
                return _gloo_gather_named_tensors(
                    local_hf,
                    rank=self._rank,
                    world_size=self._world_size,
                    gloo_group=gloo_group,
                )

            for item in active_items:
                item_bytes = item.info.size * len(item.owner_ranks)
                if batch and batch_bytes + item_bytes > chunk_bytes:
                    yield from _flush_batch(batch)
                    batch = []
                    batch_bytes = 0
                batch.append(item)
                batch_bytes += item_bytes
            if batch:
                yield from _flush_batch(batch)

        fusion_groups = getattr(self.iterator, "_hf_weight_fusion_groups", ())
        if _chunk_with_mla_pairing is not None:
            yield from _chunk_with_mla_pairing(_iter_converted(), chunk_bytes, extra_fused_groups=fusion_groups)
            return
        cur_chunk: list[tuple[str, torch.Tensor]] = []
        cur_bytes = 0
        for name, tensor in _iter_converted():
            nbytes = tensor.numel() * tensor.element_size()
            if cur_chunk and cur_bytes + nbytes > chunk_bytes:
                yield cur_chunk
                cur_chunk = []
                cur_bytes = 0
            cur_chunk.append((name, tensor))
            cur_bytes += nbytes
        if cur_chunk:
            yield cur_chunk

    def iter_fallback_hf_chunks_gpu(
        self,
        weights: Mapping[str, torch.Tensor],
        *,
        chunk_bytes: int,
        device: torch.device,
    ) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """Export fallback params via native Bridge GPU collectives (`tp_group`

        + `pp_group` for non-experts, plus `ep_group` / `etp_group` on demand
        only when `.experts.` parameters actually fall back).
        """
        if not self._fallback_plan:
            return
        from megatron.core import mpu

        from relax.backends.megatron.weight_update.common import all_gather_param, all_gather_params_async
        from relax.backends.megatron.weight_update.hf_weight_iterator_bridge import (
            _broadcast_converted_bucket,
            _chunk_with_mla_pairing,
            _load_to_gpu,
            _pp_broadcast,
        )
        from relax.backends.megatron.weight_update.qwen_ple_filter import is_bridge_ple_table

        converter = self.iterator._bridge_converter
        converter.broadcast_and_apply_configs()
        split_sizes_map = getattr(self.iterator, "_gdn_split_sizes", {}) or {}
        param_filter = getattr(self.iterator, "param_filter", None)
        active_items = [
            item
            for item in self._fallback_plan
            if param_filter is None or not param_filter.should_skip(item.info.name)
        ]
        if not active_items:
            return

        non_expert_infos = [item.info for item in active_items if ".experts." not in item.info.name]
        expert_infos = [item.info for item in active_items if ".experts." in item.info.name]

        def _safe_group_size(group_fn: Any, size_fn: Any) -> int:
            if not mpu.model_parallel_is_initialized():
                return 1
            _, size = _group_rank_and_size(group_fn(), rank_fn=lambda: 0, size_fn=size_fn)
            return max(1, size)

        tp_size = _safe_group_size(mpu.get_tensor_model_parallel_group, mpu.get_tensor_model_parallel_world_size)

        def _iter_expert_gpu() -> Iterator[tuple[str, torch.Tensor]]:
            etp_size = _safe_group_size(
                mpu.get_expert_tensor_parallel_group, mpu.get_expert_tensor_parallel_world_size
            )
            rank = dist.get_rank()
            expert_buckets: list[list[Any]] = []
            cur_bucket: list[Any] = []
            cur_bytes = 0
            for info in expert_infos:
                est_bytes = _logical_bytes(info) * etp_size
                if cur_bucket and cur_bytes + est_bytes > chunk_bytes:
                    expert_buckets.append(cur_bucket)
                    cur_bucket = []
                    cur_bytes = 0
                cur_bucket.append(info)
                cur_bytes += est_bytes
            if cur_bucket:
                expert_buckets.append(cur_bucket)

            while len(self._expert_fb_phase_caches) < len(expert_buckets):
                self._expert_fb_phase_caches.append(({}, {}))

            for bucket_infos, phase_caches in zip(expert_buckets, self._expert_fb_phase_caches):
                params = _load_to_gpu(bucket_infos, weights, self.iterator._vanilla_key_map, device, rank)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                all_converted: list[list[tuple[str, torch.Tensor]] | None] = []
                for info, param in zip(bucket_infos, params, strict=True):
                    gathered = all_gather_param(self.args, info.name, param)
                    if rank == info.src_rank:
                        all_converted.append(converter.convert(info.name, gathered))
                    else:
                        all_converted.append(None)
                    del gathered
                del params
                results = _broadcast_converted_bucket(bucket_infos, all_converted, device, phase_caches=phase_caches)
                yield from results
                del all_converted, results

        def _iter_non_expert_gpu() -> Iterator[tuple[str, torch.Tensor]]:
            batch: list[Any] = []
            batch_bytes = 0

            def _flush(cur_infos: list[Any]) -> Iterator[tuple[str, torch.Tensor]]:
                params: list[torch.Tensor] = []
                for info in cur_infos:
                    vkey = self.iterator._vanilla_key_map.get(info.name)
                    if self._rank == info.src_rank and vkey is not None and vkey in weights:
                        tensor = weights[vkey].detach().to(device=device, non_blocking=True)
                    else:
                        tensor = torch.empty(info.shape, dtype=info.dtype, device=device)
                    for attr_name, attr_val in info.attrs.items():
                        setattr(tensor, attr_name, attr_val)
                    params.append(tensor)
                _pp_broadcast(cur_infos, params)
                non_ple_pairs = [
                    (info, param)
                    for info, param in zip(cur_infos, params, strict=True)
                    if not is_bridge_ple_table(info.name)
                ]
                gathered_iter = (
                    iter(all_gather_params_async(non_ple_pairs, gdn_split_sizes=split_sizes_map))
                    if non_ple_pairs
                    else iter(())
                )
                for info, param in zip(cur_infos, params, strict=True):
                    if is_bridge_ple_table(info.name):
                        # Mirror native Bridge: assemble one HF PLE shard per TP
                        # collective instead of materializing the full n-gram table.
                        for converted in converter.iter_ple_shards(info.name, param):
                            yield converted
                            del converted
                        del param
                        continue
                    gathered = next(gathered_iter)
                    converted = converter.convert(info.name, gathered)
                    yield from converted
                    del gathered, converted
                del params, non_ple_pairs, gathered_iter

            for info in non_expert_infos:
                est_bytes = info.size if is_bridge_ple_table(info.name) else info.size * tp_size
                if batch and batch_bytes + est_bytes > chunk_bytes:
                    yield from _flush(batch)
                    batch = []
                    batch_bytes = 0
                batch.append(info)
                batch_bytes += est_bytes
            if batch:
                yield from _flush(batch)

        def _iter_all_gpu() -> Iterator[tuple[str, torch.Tensor]]:
            if expert_infos:
                yield from _iter_expert_gpu()
            if non_expert_infos:
                yield from _iter_non_expert_gpu()

        fusion_groups = getattr(self.iterator, "_hf_weight_fusion_groups", ())
        yield from _chunk_with_mla_pairing(_iter_all_gpu(), chunk_bytes, extra_fused_groups=fusion_groups)
