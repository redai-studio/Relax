# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Checkpoint names for native copy loaders; conversion stays in adapters."""

import inspect
import re
import sys


_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def full_copy_module(module, param) -> bool:
    """Recognize native full-parameter copies; forward scaling stays native."""
    if (
        getattr(module, "weight", None) is not param
        or getattr(module, "use_presharded_weights", False)
        or getattr(param, "packed_dim", None) is not None
    ):
        return False
    embedding = sys.modules.get("sglang.srt.models.gemma3_causal")
    if type(module) is getattr(embedding, "Gemma3TextScaledWordEmbedding", None):
        return not hasattr(param, "weight_loader") and not hasattr(module, "quant_method")
    linear = sys.modules.get("sglang.srt.layers.linear")
    if type(module) is not getattr(linear, "ReplicatedLinear", None):
        return False
    loader = getattr(param, "weight_loader", None)
    unquant = sys.modules.get("sglang.srt.layers.quantization.unquant")
    return (
        getattr(loader, "__self__", None) is module
        and getattr(loader, "__func__", None) is type(module).weight_loader
        and type(getattr(module, "quant_method", None)) is getattr(unquant, "UnquantizedLinearMethod", None)
        and getattr(param, "input_dim", None) == 1
        and getattr(param, "output_dim", None) == 0
    )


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


def _has_parameter(model, name: str) -> bool:
    """Return True only when ``name`` is a registered parameter path matching
    ``model.named_parameters(remove_duplicate=False)``, ignoring Python
    ``@property`` aliases such as ``Gemma4ForConditionalGeneration.model``."""
    if not isinstance(getattr(model, "_modules", None), dict):
        try:
            model.get_parameter(name)
        except AttributeError:
            return False
        return True
    parts = name.split(".")
    if not parts:
        return False
    cur = model
    for attr in parts[:-1]:
        submodules = getattr(cur, "_modules", None)
        if not isinstance(submodules, dict) or attr not in submodules:
            return False
        cur = submodules[attr]
        if cur is None:
            return False
    params = getattr(cur, "_parameters", None)
    return isinstance(params, dict) and params.get(parts[-1]) is not None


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
    return resolved_param_name.endswith(".self_attn.qkv_proj.weight")


def target_parameter(model, hf_name: str) -> tuple[str, str | int | tuple[str, ...] | tuple[int, ...] | None] | None:
    """Return the native parameter name and fused shard selected by
    load_weights."""
    name = hf_name
    remap = getattr(model, "remap_weight_name_to_dpsk_hf_format", None)
    if remap is not None:
        name = remap(name)
    model_name = type(model).__name__
    model_mod = type(model).__module__
    qwen = (
        model_name.startswith("Qwen3")
        and model_mod
        in (
            "sglang.srt.models.qwen3",
            "sglang.srt.models.qwen3_5",
            "sglang.srt.models.qwen3_vl",
        )
    ) or (model_name.startswith("Qwen4Exp") and model_mod == "sglang.srt.models.qwen4_exp")
    if not qwen and not (
        name.rpartition(".")[0].endswith(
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
        )
        or name == "lm_head.weight"
    ):
        # MLA projections and AttnRes weights feed derived native caches.
        # Packed/quantized families and other transforms remain native.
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
    """Qwen3.5 / Qwen4Exp MoE rebuilds its routed-expert LazyValue on an empty
    load."""
    mod, name = type(model).__module__, type(model).__name__
    return (
        (mod == "sglang.srt.models.qwen3_5" and name == "Qwen3_5MoeForConditionalGeneration")
        or (
            mod == "sglang.srt.models.qwen4_exp"
            and name in ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM")
        )
    ) and getattr(model, "_routed_experts_weights_of_layer", None) is not None
