# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Checkpoint names for native copy loaders; conversion stays in adapters."""

import inspect
import re
import sys


_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

_MUSE_GLIMMER_OFFSET_NORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attn_norm.weight",
    "post_attention_layernorm.weight",
    "post_ffn_norm.weight",
)


def _default_weight_loader():
    mod = sys.modules.get("sglang.srt.model_loader.weight_utils")
    return getattr(mod, "default_weight_loader", None)


def full_copy_module(module, param) -> bool:
    """Recognize native full-parameter copies; forward scaling stays native."""
    if (
        getattr(module, "use_presharded_weights", False)
        or getattr(param, "packed_dim", None) is not None
        or getattr(param, "is_transposed", False)
        or getattr(param, "is_shuffled", False)
    ):
        return False
    is_weight = getattr(module, "weight", None) is param
    embedding = sys.modules.get("sglang.srt.models.gemma3_causal")
    if is_weight and type(module) is getattr(embedding, "Gemma3TextScaledWordEmbedding", None):
        return not hasattr(param, "weight_loader") and not hasattr(module, "quant_method")
    linear = sys.modules.get("sglang.srt.layers.linear")
    if is_weight and type(module) is getattr(linear, "ReplicatedLinear", None):
        loader = getattr(param, "weight_loader", None)
        unquant = sys.modules.get("sglang.srt.layers.quantization.unquant")
        return (
            getattr(loader, "__self__", None) is module
            and getattr(loader, "__func__", None) is type(module).weight_loader
            and type(getattr(module, "quant_method", None)) is getattr(unquant, "UnquantizedLinearMethod", None)
            and getattr(param, "input_dim", None) == 1
            and getattr(param, "output_dim", None) == 0
        )
    # Generic plain-copy parameters (RMSNorm / LayerNorm / GemmaRMSNorm / Conv1d / Conv3d /
    # nn.Embedding / nn.Linear / bare nn.Parameter): no quant_method, no TP shard dims,
    # and either no custom weight_loader or pure SGLang default_weight_loader.
    if getattr(module, "quant_method", None) is not None:
        return False
    if getattr(param, "output_dim", None) is not None or getattr(param, "input_dim", None) is not None:
        return False
    params_map = getattr(module, "_parameters", None)
    if isinstance(params_map, dict):
        if not any(p is param for p in params_map.values()):
            return False
    elif not is_weight and getattr(module, "bias", None) is not param:
        return False
    loader = getattr(param, "weight_loader", None)
    if loader is None:
        return True
    default_loader = _default_weight_loader()
    return default_loader is not None and loader is default_loader


def packed_copy_loader(module, param):
    """Qualify the native tuple-splitting wrapper without changing its
    loader."""
    loader = getattr(param, "weight_loader", None)
    if not inspect.isfunction(loader):
        return None
    closure = inspect.getclosurevars(loader).nonlocals
    cls, owner, original = (closure.get(key) for key in ("cls", "module", "original_weight_loader"))
    native = sys.modules.get("sglang.srt.models.qwen3_5")
    if cls is None or cls is not getattr(native, "Qwen3_5GatedDeltaNet", None) or owner is not module:
        return None
    reference = cls._make_packed_weight_loader(module, original)
    return original if loader.__code__ is reference.__code__ else None


def _resolve_module_and_param(model, name: str):
    """Return ``(parent_module, param)`` if ``name`` is a registered parameter
    path matching ``model.named_parameters(remove_duplicate=False)``, else
    ``None``."""
    if not isinstance(getattr(model, "_modules", None), dict):
        try:
            param = model.get_parameter(name)
        except AttributeError:
            return None
        mod_path = name.rpartition(".")[0]
        try:
            parent = model.get_submodule(mod_path) if mod_path else model
        except AttributeError:
            return None
        return parent, param
    parts = name.split(".")
    if not parts:
        return None
    cur = model
    for attr in parts[:-1]:
        submodules = getattr(cur, "_modules", None)
        if not isinstance(submodules, dict) or attr not in submodules:
            return None
        cur = submodules[attr]
        if cur is None:
            return None
    params = getattr(cur, "_parameters", None)
    if isinstance(params, dict) and params.get(parts[-1]) is not None:
        return cur, params[parts[-1]]
    return None


def _has_parameter(model, name: str) -> bool:
    """Return True only when ``name`` is a registered parameter path matching
    ``model.named_parameters(remove_duplicate=False)``, ignoring Python
    ``@property`` aliases such as ``Gemma4ForConditionalGeneration.model``."""
    return _resolve_module_and_param(model, name) is not None


def _native_copy_name(model, name: str) -> str:
    """Resolve a text-only namespace or model weight mapper only when the
    native parameter exists."""
    if _has_parameter(model, name):
        return name
    candidates = [name]
    mapper = getattr(model, "hf_to_sglang_mapper", None)
    if mapper is not None:
        mapped = mapper.apply_list([name])
        if mapped and mapped[0] not in candidates:
            if _has_parameter(model, mapped[0]):
                return mapped[0]
            candidates.append(mapped[0])
    for base in candidates:
        for prefix, replacement in (
            ("model.language_model.", "language_model."),
            ("model.language_model.", "language_model.model."),
            ("model.language_model.", "model."),
            ("language_model.", ""),
            ("model.", ""),
        ):
            if base.startswith(prefix):
                candidate = replacement + base[len(prefix) :]
                if _has_parameter(model, candidate):
                    return candidate
    return name


def _k_eq_v_layers(model) -> set[int] | None:
    """Return layer indices where K and V share weights, or ``None`` if the
    model enables ``attention_k_eq_v`` without exposing layer indices."""
    fn = getattr(model, "_get_k_eq_v_layers", None)
    if not callable(fn):
        fn = getattr(getattr(model, "language_model", None), "_get_k_eq_v_layers", None)
    if callable(fn):
        return {int(layer_idx) for layer_idx in fn()}
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    if getattr(text_config, "attention_k_eq_v", False):
        return None
    return set()


def _kv_shared_layers(model) -> set[int] | None:
    """Return layer indices whose KV cache is shared from an earlier layer (no
    independent K/V projections), or ``None`` if config is incomplete."""
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    num_kv_shared = getattr(text_config, "num_kv_shared_layers", 0) or 0
    if num_kv_shared <= 0:
        return set()
    num_layers = getattr(text_config, "num_hidden_layers", 0) or 0
    if type(num_layers) is not int or num_layers <= 0 or num_kv_shared > num_layers:
        return None
    return set(range(num_layers - num_kv_shared, num_layers))


_PACKED_CONFLICT = object()


def _packed_modules_mapping(model) -> dict | None:
    """Merge `packed_modules_mapping` across wrapper and inner `language_model`,
    marking any conflicting declaration for the same fused key as fail-closed."""
    outer = getattr(model, "packed_modules_mapping", None)
    inner = getattr(getattr(model, "language_model", None), "packed_modules_mapping", None)
    dicts = [d for d in (inner, outer) if isinstance(d, dict)]
    if not dicts:
        return None
    merged: dict = {}
    for d in dicts:
        for k, v in d.items():
            if k in merged and merged[k] != v:
                merged[k] = _PACKED_CONFLICT
            else:
                merged[k] = v
    return merged


def _supports_packed_qkv(model, resolved_param_name: str) -> bool:
    """Qualify generic split q/k/v -> QKVParallelLinear stacking, including
    Gemma-4 ``attention_k_eq_v`` layers where SGLang declares
    ``_get_k_eq_v_layers``."""
    if resolved_param_name.startswith(("vision_tower.", "visual.", "vision_model.")):
        return False
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    if getattr(text_config, "attention_output_gate", False) or getattr(text_config, "head_wise_attn_gate", False):
        return False
    k_eq_v = _k_eq_v_layers(model)
    if k_eq_v is None:
        return False
    kv_shared = _kv_shared_layers(model)
    if kv_shared is None:
        return False
    if kv_shared:
        match = _LAYER_INDEX_RE.search(resolved_param_name)
        if match is None or int(match.group(1)) in kv_shared:
            return False
    packed = _packed_modules_mapping(model)
    if packed is not None and "qkv_proj" in packed:
        qkv_sources = packed["qkv_proj"]
        return isinstance(qkv_sources, (list, tuple)) and tuple(qkv_sources) == ("q_proj", "k_proj", "v_proj")
    return resolved_param_name.endswith((".self_attn.qkv_proj.weight", ".self_attn.qkv_proj.weight_scale_inv"))


_UNSAFE_DIRECT_TOKENS = (
    ".compressor.",
    ".engram.",
    "rotary_emb.",
    ".q_conv1d.",
    ".k_conv1d.",
    ".v_conv1d.",
    ".qkv_conv1d.",
    ".conv1d.",
    ".hc_attn_",
    ".hc_ffn_",
    ".attn_hc.",
    ".ffn_hc.",
    "hc_head_scale",
    ".indexer.",
)

# Layer-level fused linear projection groups (KDA / GDN linear attention).
# Matched by inspecting the actual fused submodule on the layer rather than
# hardcoding model class names.
_FUSED_LINEAR_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fused_qkvg_proj", ("q_proj", "k_proj", "v_proj", "g_proj")),
    ("fused_qkvbfg_a_proj", ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj")),
    ("fused_bfg_a_proj", ("b_proj", "f_a_proj", "g_a_proj")),
    ("fused_fg_b_proj", ("f_b_proj", "g_b_proj")),
)
_KNOWN_LINEAR_OR_EMBED_STEMS = (
    ".q_proj",
    ".k_proj",
    ".v_proj",
    ".gate_proj",
    ".up_proj",
    ".down_proj",
    ".o_proj",
    ".attn.proj",
    ".merger.proj",
    ".embed_tokens",
    ".embed_tokens_per_layer",
    ".per_layer_model_projection",
    ".lm_head",
    # Unfused MLA & KDA projections (verified downstream by tp_shard_layout._linear_module)
    ".q_a_proj",
    ".q_b_proj",
    ".kv_a_proj_with_mqa",
    ".wq_a",
    ".wq_b",
    ".wkv",
    ".wo_a",
    ".wo_b",
    ".b_proj",
    ".f_a_proj",
    ".g_a_proj",
    ".f_b_proj",
    ".g_b_proj",
    ".g_proj",
)
_KNOWN_POST_LOAD_REFRESH_MODS = (
    "sglang.srt.models.glm5_next",
    "sglang.srt.models.glm_moe_dsa",
    "sglang.srt.models.deepseek_v2",
    "sglang.srt.models.deepseek_v4",
    "sglang.srt.models.kimi_k3",
    "sglang.srt.models.qwen3_5",
    "sglang.srt.models.qwen4_exp",
)


def _fused_partition_count(module, param) -> int | None:
    """Return the declared fused shard count of a SGLang merged/batched linear
    layer, or ``None`` if the layer exposes no verifiable partition metadata."""
    out_sizes = getattr(module, "output_sizes", None)
    if isinstance(out_sizes, (list, tuple)) and out_sizes:
        return len(out_sizes)
    out_parts = getattr(module, "output_partition_sizes", None)
    if isinstance(out_parts, (list, tuple)) and out_parts:
        return len(out_parts)
    if type(module).__name__ == "ColumnParallelBatchedLinear" and getattr(param, "ndim", 0) == 3:
        return int(param.shape[0])
    return None


def _mla_fused_target(model, name: str) -> tuple[bool, tuple[str, slice] | None]:
    """Layer-level MLA fused input projection adapter (`fused_qkv_a_proj_with_mqa`
    and `wqkv_a`), verified by introspecting the parent attention submodule."""
    packed = _packed_modules_mapping(model)
    lang = getattr(model, "language_model", None)
    for orig, fused, is_q, flag, attr_a, attr_b_names, expected_pair in (
        (
            ".q_a_proj.",
            ".fused_qkv_a_proj_with_mqa.",
            True,
            "fuse_qkv_a_proj",
            "q_lora_rank",
            ("kv_lora_rank", "qk_rope_head_dim"),
            ("q_a_proj", "kv_a_proj_with_mqa"),
        ),
        (
            ".kv_a_proj_with_mqa.",
            ".fused_qkv_a_proj_with_mqa.",
            False,
            "fuse_qkv_a_proj",
            "q_lora_rank",
            ("kv_lora_rank", "qk_rope_head_dim"),
            ("q_a_proj", "kv_a_proj_with_mqa"),
        ),
        (".wq_a.", ".wqkv_a.", True, "fuse_wqa_wkv", "q_lora_rank", ("head_dim",), ("wq_a", "wkv")),
        (".wkv.", ".wqkv_a.", False, "fuse_wqa_wkv", "q_lora_rank", ("head_dim",), ("wq_a", "wkv")),
    ):
        if orig not in name:
            continue
        cand = _native_copy_name(model, name.replace(orig, fused))
        pair = _resolve_module_and_param(model, cand)
        if pair is None:
            return False, None
        fused_leaf = fused.strip(".")
        declared_ok = False
        if packed is not None and fused_leaf in packed:
            declared = packed[fused_leaf]
            if declared is _PACKED_CONFLICT or not (
                isinstance(declared, (list, tuple)) and tuple(declared) == expected_pair
            ):
                return True, None
            declared_ok = True
        apath = cand.rpartition(".")[0].rpartition(".")[0]
        try:
            amod = model.get_submodule(apath) if apath else None
        except AttributeError:
            amod = None
        fused_flag = (
            declared_ok
            or any(getattr(obj, flag, False) for obj in (amod, model, lang) if obj is not None)
            or (fused_leaf == "fused_qkv_a_proj_with_mqa" and bool(getattr(amod, "has_fused_proj", False)))
        )
        first_rows = getattr(amod, attr_a, None)
        rest_vals = tuple((attr, getattr(amod, attr, None)) for attr in attr_b_names)
        if (
            fused_flag
            and type(first_rows) is int
            and first_rows > 0
            and all(type(v) is int and (v >= 0 if attr == "qk_rope_head_dim" else v > 0) for attr, v in rest_vals)
            and sum(v for _, v in rest_vals) > 0
        ):
            second_rows = sum(v for _, v in rest_vals)
            return True, (cand, slice(0, first_rows) if is_q else slice(first_rows, first_rows + second_rows))
        return True, None
    return False, None


def _fused_linear_target(
    model, name: str, *, allow_default_gdn: bool = False
) -> tuple[bool, tuple[str, int | tuple[int, ...]] | None]:
    """Layer-level KDA / GDN fused linear adapter driven by inspecting actual
    fused parameters, partition counts, and declared packed ordering."""
    stem, _, suffix = name.rpartition(".")
    parent, _, leaf = stem.rpartition(".")
    if not leaf or not suffix:
        return False, None

    def _cand(fused_name: str) -> str:
        raw = f"{parent}.{fused_name}.{suffix}" if parent else f"{fused_name}.{suffix}"
        return _native_copy_name(model, raw)

    packed = _packed_modules_mapping(model)
    for fused_name, default_sources in _FUSED_LINEAR_GROUPS:
        sources = default_sources
        if packed is not None and fused_name in packed:
            declared = packed[fused_name]
            valid_decl = (
                isinstance(declared, (list, tuple))
                and len(declared) == len(default_sources)
                and all(isinstance(s, str) for s in declared)
                and len(set(declared)) == len(default_sources)
                and set(declared) == set(default_sources)
            )
            if not valid_decl:
                if (
                    leaf in default_sources or (isinstance(declared, (list, tuple)) and leaf in declared)
                ) and _has_parameter(model, _cand(fused_name)):
                    return True, None
                continue
            sources = tuple(declared)
        if leaf not in sources:
            continue
        cand = _cand(fused_name)
        pair = _resolve_module_and_param(model, cand)
        if pair is None:
            continue
        if _fused_partition_count(pair[0], pair[1]) != len(sources):
            return True, None
        return True, (cand, sources.index(leaf))

    for fused_name, default_order, expected_parts in (
        ("in_proj_ba", ("in_proj_b", "in_proj_a"), 2),
        ("in_proj_qkvz", ("in_proj_qkv", "in_proj_z"), 4),
    ):
        if leaf not in default_order:
            continue
        cand = _cand(fused_name)
        pair = _resolve_module_and_param(model, cand)
        if pair is None:
            continue
        if _fused_partition_count(pair[0], pair[1]) != expected_parts:
            return True, None
        has_decl = packed is not None and fused_name in packed
        if has_decl:
            declared = packed[fused_name]
            if not isinstance(declared, (list, tuple)) or len(declared) != 2 or set(declared) != set(default_order):
                return True, None
            order = tuple(declared)
        elif allow_default_gdn or packed_copy_loader(pair[0], pair[1]) is not None:
            order = default_order
        else:
            return True, None
        if fused_name == "in_proj_ba":
            return True, (cand, order.index(leaf))
        if order == ("in_proj_qkv", "in_proj_z"):
            return True, (cand, (0, 1, 2) if leaf == "in_proj_qkv" else 3)
        return True, (cand, 0 if leaf == "in_proj_z" else (1, 2, 3))
    return False, None


def target_parameter(
    model, hf_name: str
) -> tuple[str, str | int | slice | tuple[str, ...] | tuple[int, ...] | None] | None:
    """Return the native parameter name and fused shard selected by
    load_weights."""
    name = hf_name
    remap = getattr(model, "remap_weight_name_to_dpsk_hf_format", None)
    if remap is not None:
        name = remap(name)
    mapper = getattr(model, "hf_to_sglang_mapper", None)
    if mapper is not None:
        mapped = mapper.apply_list([name])
        if mapped:
            name = mapped[0]

    model_name = type(model).__name__
    model_mod = type(model).__module__
    if model_name in ("MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration") and "muse_glimmer" in model_mod:
        resolved = _native_copy_name(model, name)
        if not getattr(model, "checkpoint_norms_are_absolute", False) and resolved.endswith(
            _MUSE_GLIMMER_OFFSET_NORM_SUFFIXES
        ):
            # MuseGlimmerForCausalLM.load_weights folds a +1.0 offset into these
            # four per-layer RMSNorm weights; keep them on the native fallback path.
            return None
        if ".self_attn.gate_proj." in hf_name or ".self_attn.output_gate_proj." in name:
            return (resolved, None) if _has_parameter(model, resolved) else None
    qwen = (
        model_name.startswith("Qwen3")
        and model_mod
        in (
            "sglang.srt.models.qwen3",
            "sglang.srt.models.qwen3_5",
            "sglang.srt.models.qwen3_vl",
        )
    ) or (model_name.startswith("Qwen4Exp") and model_mod == "sglang.srt.models.qwen4_exp")

    if qwen and name.startswith("model.language_model."):
        name = "model." + name[len("model.language_model.") :]
    elif qwen and name.startswith("model.visual."):
        name = "visual." + name[len("model.visual.") :]
    if qwen and ("Qwen3_5" in model_name or "Qwen4Exp" in model_name) and ".self_attn." in name:
        name = name.replace(".self_attn.", ".")
    if qwen and name.startswith("visual."):
        return name.replace(".attn.qkv.", ".attn.qkv_proj."), None
    if ".experts." in name:
        return (name, None) if qwen else None
    if any(tok in name for tok in _UNSAFE_DIRECT_TOKENS):
        return None
    if getattr(model, "num_fused_shared_experts", 0) > 0 and "mlp.shared_experts" in name:
        return None
    if not getattr(model, "wo_a_fp8", False) and ".wo_a." in name and name.endswith(".weight_scale_inv"):
        return None
    stem = name.rpartition(".")[0]
    leaf_stem = stem.rsplit(".", 1)[-1] if stem else ""
    if leaf_stem in ("kv_b_proj", "wkv_b"):
        if not needs_native_refresh(model):
            return None
        resolved = _native_copy_name(model, name)
        return (resolved, None) if _has_parameter(model, resolved) else None

    matched, mla_res = _mla_fused_target(model, name)
    if matched:
        return mla_res
    matched, fused_res = _fused_linear_target(model, name, allow_default_gdn=qwen)
    if matched:
        return fused_res

    for original, fused, shard in (
        (".gate_proj.", ".gate_up_proj.", 0),
        (".up_proj.", ".gate_up_proj.", 1),
        (".q_proj.", ".qkv_proj.", "q"),
        (".k_proj.", ".qkv_proj.", "k"),
        (".v_proj.", ".qkv_proj.", "v"),
    ):
        if original in name:
            resolved = _native_copy_name(model, name.replace(original, fused))
            if not _has_parameter(model, resolved):
                unfused = _native_copy_name(model, name)
                if _has_parameter(model, unfused):
                    return unfused, None
            if fused == ".gate_up_proj.":
                packed = _packed_modules_mapping(model)
                if packed is not None and "gate_up_proj" in packed:
                    gu = packed["gate_up_proj"]
                    if not isinstance(gu, (list, tuple)) or len(gu) != 2 or set(gu) != {"gate_proj", "up_proj"}:
                        return None
                    shard = list(gu).index("gate_proj" if original == ".gate_proj." else "up_proj")
            elif not qwen and shard in ("q", "k", "v"):
                if not _supports_packed_qkv(model, resolved):
                    return None
                k_eq_v = _k_eq_v_layers(model)
                if k_eq_v:
                    match = _LAYER_INDEX_RE.search(resolved)
                    if match is None:
                        return None
                    if int(match.group(1)) in k_eq_v:
                        if shard == "k":
                            return resolved, ("k", "v")
                        if shard == "v":
                            return None
            return resolved, shard

    known_linear_or_embed = stem.endswith(_KNOWN_LINEAR_OR_EMBED_STEMS) or name in (
        "lm_head.weight",
        "lm_head.weight_scale_inv",
    )
    if not qwen and not known_linear_or_embed:
        resolved = _native_copy_name(model, name)
        resolved_pair = _resolve_module_and_param(model, resolved)
        if resolved_pair is not None and full_copy_module(resolved_pair[0], resolved_pair[1]):
            return resolved, None
        return None
    return _native_copy_name(model, name), None


def needs_native_refresh(model) -> bool:
    """Return True when the model has a verified post-load cache refresh hook
    that updates derived buffers/caches after direct weight sync (e.g. MLA
    `kv_b_proj` -> `w_kc`/`w_vc` via `post_load_weights()`, Qwen3.5/Qwen4Exp
    LazyValue, DeepSeek-V4 mHC/sink/wo_a caches, Kimi-K3 / GLM-5.3-Flash MLA +
    fused KDA decode caches)."""
    mod, name = type(model).__module__, type(model).__name__
    if callable(getattr(model, "post_load_weights", None)) and (
        mod in _KNOWN_POST_LOAD_REFRESH_MODS
        or any(mod.startswith(p + ".") for p in _KNOWN_POST_LOAD_REFRESH_MODS)
        or bool(getattr(model, "_relax_post_load_refresh_verified", False))
    ):
        return True
    if (
        (mod == "sglang.srt.models.qwen3_5" and name == "Qwen3_5MoeForConditionalGeneration")
        or (
            mod == "sglang.srt.models.qwen4_exp"
            and name in ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM")
        )
    ) and getattr(model, "_routed_experts_weights_of_layer", None) is not None:
        return True
    if mod.startswith("sglang.srt.models.deepseek_v4") and name.startswith("DeepseekV4"):
        return True
    if mod.startswith("sglang.srt.models.kimi_k3") and name in (
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
        "KimiK3LinearForCausalLM",
    ):
        return True
    if "muse_glimmer" in mod and name in (
        "MuseGlimmerForCausalLM",
        "MuseGlimmerForConditionalGeneration",
    ):
        # Restore has_weight=False RMSNorm unit scales (embed_norm, qk_norm, perception_emb_norm)
        # via load_weights([]) after torch_memory_saver resume in colocated RL.
        return True
    return False
