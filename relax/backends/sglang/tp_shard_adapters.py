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


def _packed_modules_mapping(model) -> dict | None:
    packed = getattr(model, "packed_modules_mapping", None)
    if isinstance(packed, dict):
        return packed
    lang = getattr(model, "language_model", None)
    packed = getattr(lang, "packed_modules_mapping", None)
    return packed if isinstance(packed, dict) else None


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


def _kimi_k3_target(model, name: str):
    """Map Kimi-K3 / KimiK3LinearForCausalLM HF parameters (excluding routed
    experts, which are handled by ``_fused_moe_targets``)."""
    mapper = getattr(model, "hf_to_sglang_mapper", None)
    if mapper is not None:
        mapped = mapper.apply_list([name])
        if mapped:
            name = mapped[0]
    if ".experts." in name:
        return None
    if any(tok in name for tok in (".q_conv1d.", ".k_conv1d.", ".v_conv1d.", ".qkv_conv1d.", "rotary_emb.")):
        return None
    lang = getattr(model, "language_model", model)
    lang_cfg = getattr(lang, "config", getattr(model, "config", None))
    text_cfg = getattr(lang_cfg, "text_config", lang_cfg)
    linear_attn_cfg = getattr(text_cfg, "linear_attn_config", None) or {}
    use_full_rank_gate = bool(linear_attn_cfg.get("use_full_rank_gate", False))
    if use_full_rank_gate:
        fused_mappings = (
            (".q_proj.", ".fused_qkvg_proj.", 0),
            (".k_proj.", ".fused_qkvg_proj.", 1),
            (".v_proj.", ".fused_qkvg_proj.", 2),
            (".g_proj.", ".fused_qkvg_proj.", 3),
        )
    else:
        fused_mappings = (
            (".q_proj.", ".fused_qkvbfg_a_proj.", 0),
            (".k_proj.", ".fused_qkvbfg_a_proj.", 1),
            (".v_proj.", ".fused_qkvbfg_a_proj.", 2),
            (".b_proj.", ".fused_qkvbfg_a_proj.", 3),
            (".f_a_proj.", ".fused_qkvbfg_a_proj.", 4),
            (".g_a_proj.", ".fused_qkvbfg_a_proj.", 5),
            (".f_b_proj.", ".fused_fg_b_proj.", 0),
            (".g_b_proj.", ".fused_fg_b_proj.", 1),
        )
    for original, fused, shard in (
        (".gate_proj.", ".gate_up_proj.", 0),
        (".up_proj.", ".gate_up_proj.", 1),
        *fused_mappings,
    ):
        if original in name:
            cand = _native_copy_name(model, name.replace(original, fused))
            if _has_parameter(model, cand):
                return cand, shard
    for original, fused, shard in (
        (".q_proj.", ".qkv_proj.", "q"),
        (".k_proj.", ".qkv_proj.", "k"),
        (".v_proj.", ".qkv_proj.", "v"),
    ):
        if original in name:
            cand = _native_copy_name(model, name.replace(original, fused))
            if _has_parameter(model, cand):
                return cand, shard
    resolved = _native_copy_name(model, name)
    return (resolved, None) if _has_parameter(model, resolved) else None


def _deepseek_v4_target(model, name: str):
    """Map DeepSeek-V4 HF parameters (BF16 + blockwise FP8 linears/scales and
    plain-copy norms/routers), strictly keeping fused/derived-cache weights on
    native fallback."""
    if ".experts." in name:
        return None
    if any(
        tok in name
        for tok in (".compressor.", ".engram.", "rotary_emb.", ".hc_attn_scale", ".hc_ffn_scale", "hc_head_scale")
    ):
        return None
    if getattr(model, "num_fused_shared_experts", 0) > 0 and "mlp.shared_experts" in name:
        return None
    if not getattr(model, "wo_a_fp8", False) and ".wo_a." in name and name.endswith(".weight_scale_inv"):
        return None
    for original, fused, is_q in (
        (".wq_a.", ".wqkv_a.", True),
        (".wkv.", ".wqkv_a.", False),
    ):
        if original in name:
            cand = _native_copy_name(model, name.replace(original, fused))
            if _has_parameter(model, cand):
                attn_path = cand.rpartition(".")[0].rpartition(".")[0]
                try:
                    attn_mod = model.get_submodule(attn_path) if attn_path else None
                except AttributeError:
                    attn_mod = None
                q_rows = getattr(attn_mod, "q_lora_rank", None)
                kv_rows = getattr(attn_mod, "head_dim", None)
                if (
                    getattr(attn_mod, "fuse_wqa_wkv", False)
                    and type(q_rows) is int
                    and type(kv_rows) is int
                    and q_rows > 0
                    and kv_rows > 0
                ):
                    return cand, (slice(0, q_rows) if is_q else slice(q_rows, q_rows + kv_rows))
                return None
    for original, fused, shard in (
        (".gate_proj.", ".gate_up_proj.", 0),
        (".up_proj.", ".gate_up_proj.", 1),
    ):
        if original in name:
            cand = _native_copy_name(model, name.replace(original, fused))
            if _has_parameter(model, cand):
                return cand, shard
    resolved = _native_copy_name(model, name)
    return (resolved, None) if _has_parameter(model, resolved) else None


def target_parameter(
    model, hf_name: str
) -> tuple[str, str | int | slice | tuple[str, ...] | tuple[int, ...] | None] | None:
    """Return the native parameter name and fused shard selected by
    load_weights."""
    name = hf_name
    remap = getattr(model, "remap_weight_name_to_dpsk_hf_format", None)
    if remap is not None:
        name = remap(name)
    model_name = type(model).__name__
    model_mod = type(model).__module__
    if model_name.startswith("DeepseekV4") and "deepseek_v4" in model_mod:
        return _deepseek_v4_target(model, name)
    if (
        model_name in ("KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration", "KimiK3LinearForCausalLM")
        and "kimi_k3" in model_mod
    ):
        return _kimi_k3_target(model, name)
    if model_name in ("MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration") and "muse_glimmer" in model_mod:
        resolved = _native_copy_name(model, name)
        if not getattr(model, "checkpoint_norms_are_absolute", False) and resolved.endswith(
            _MUSE_GLIMMER_OFFSET_NORM_SUFFIXES
        ):
            # MuseGlimmerForCausalLM.load_weights folds a +1.0 offset into these
            # four per-layer RMSNorm weights; keep them on the native fallback path.
            return None
        if ".self_attn.gate_proj." in name:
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

    stem = name.rpartition(".")[0]
    known_linear_or_embed = stem.endswith(
        (
            ".q_proj",
            ".k_proj",
            ".v_proj",
            ".gate_proj",
            ".up_proj",
            ".down_proj",
            ".o_proj",
            ".embed_tokens",
            ".embed_tokens_per_layer",
            ".per_layer_model_projection",
            ".lm_head",
        )
    ) or name in ("lm_head.weight", "lm_head.weight_scale_inv")
    if not qwen and not known_linear_or_embed:
        if any(tok in name for tok in (".experts.", ".compressor.", "kv_b_proj", "rotary_emb.")):
            return None
        resolved = _native_copy_name(model, name)
        resolved_pair = _resolve_module_and_param(model, resolved)
        if resolved_pair is not None and full_copy_module(resolved_pair[0], resolved_pair[1]):
            return resolved, None
        return None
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
    if qwen and ".linear_attn." in name:
        for original, fused, shard in (
            (".in_proj_qkv.", ".in_proj_qkvz.", (0, 1, 2)),
            (".in_proj_z.", ".in_proj_qkvz.", 3),
            (".in_proj_b.", ".in_proj_ba.", 0),
            (".in_proj_a.", ".in_proj_ba.", 1),
        ):
            if original in name:
                return name.replace(original, fused), shard
    for original, fused, shard in (
        (".gate_proj.", ".gate_up_proj.", 0),
        (".up_proj.", ".gate_up_proj.", 1),
        (".q_proj.", ".qkv_proj.", "q"),
        (".k_proj.", ".qkv_proj.", "k"),
        (".v_proj.", ".qkv_proj.", "v"),
    ):
        if original in name:
            resolved = _native_copy_name(model, name.replace(original, fused))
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
    return _native_copy_name(model, name), None


def needs_native_refresh(model) -> bool:
    """Return True when the model requires an empty ``load_weights([])``
    refresh after direct weight sync to update derived caches (Qwen3.5/Qwen4Exp
    LazyValue, DeepSeek-V4 mHC/sink/wo_a caches, Kimi-K3 MLA/attn_res/merged
    decode caches)."""
    mod, name = type(model).__module__, type(model).__name__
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
    if mod.startswith("sglang.srt.models.muse_glimmer") and name in (
        "MuseGlimmerForCausalLM",
        "MuseGlimmerForConditionalGeneration",
    ):
        # Restore has_weight=False RMSNorm unit scales (embed_norm, qk_norm, perception_emb_norm)
        # via load_weights([]) after torch_memory_saver resume in colocated RL.
        return True
    return False
