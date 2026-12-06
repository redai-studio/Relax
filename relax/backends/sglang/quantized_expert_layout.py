# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Describe the native fused-MoE loading layout for quantized expert shards."""

import re
import sys
from collections import defaultdict

import torch

from .native_expert_layout import static_expert_layout


_EXPERT_COMPONENT = re.compile(
    r"(?P<module>.*\.experts)\.(?P<expert>\d+)\."
    r"(?P<projection>w[123]|gate_proj|down_proj|up_proj)\."
    r"(?P<component>weight_packed|weight_scale|weight|weight_scale_inv|scale)"
)
_PROJECTION = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}


def mxfp4_loading_parameter(model: torch.nn.Module, name: str) -> torch.nn.Parameter | None:
    """Resolve the serialized parameter kept by SGLang during inference."""
    module_name, _, parameter_name = name.rpartition(".")
    try:
        module = model.get_submodule(module_name)
    except AttributeError:
        return None
    return getattr(module, "_mxfp4_pristine_params", {}).get(parameter_name)


def _native_layout(model, hf, modules, parameters, expert_layout):
    remap = getattr(model, "remap_weight_name_to_dpsk_hf_format", None)
    name = remap(hf) if remap is not None else hf
    mapper = getattr(model, "hf_to_sglang_mapper", None)
    if mapper is not None:
        names = mapper.apply_list([name])
        if not names:
            return None
        name = names[0]
    match = _EXPERT_COMPONENT.fullmatch(name)
    if match is None:
        return None
    module_name = match["module"]
    module = modules.get(module_name)
    fused_moe, locations = expert_layout
    if not isinstance(module, fused_moe) or module.scheme is not None:
        return None
    method = module.quant_method
    fp4 = sys.modules.get("sglang.srt.layers.quantization.mxfp4")
    fp8 = sys.modules.get("sglang.srt.layers.quantization.fp8")
    part = match["component"]
    if type(method) is getattr(fp4, "Mxfp4MoEMethod", None) and part in ("weight_packed", "weight_scale"):
        suffix = "weight" if part == "weight_packed" else "weight_scale"
        dtype = torch.uint8
    elif (
        type(method) is getattr(fp8, "Fp8MoEMethod", None)
        and method.block_quant
        and not method.is_fp4_expert
        and part in ("weight", "weight_scale_inv", "scale")
    ):
        suffix = "weight" if part == "weight" else "weight_scale_inv"
        dtype = torch.float8_e4m3fn if suffix == "weight" else torch.float32
    else:
        return None

    projection = _PROJECTION.get(match["projection"], match["projection"])
    name = f"{module_name}.{'w2' if projection == 'w2' else 'w13'}_{suffix}"
    param = parameters.get(name)
    if (
        param is None
        or param.dtype != dtype
        or param.ndim != 3
        or not param.is_contiguous()
        or getattr(param, "is_transposed", False)
        or getattr(param, "_sglang_require_global_experts", False)
        or module.use_triton_kernels
        or module.use_presharded_weights
        or getattr(param, "weight_loader", None) != fused_moe.weight_loader.__get__(module)
        or not module.moe_runner_config.is_gated
    ):
        return None
    if suffix != "weight" and getattr(param, "quant_method", None) not in ("group", "block"):
        return None
    if suffix != "weight" and getattr(param, "format_ue8m0", False) and dtype == torch.float32:
        return None

    expert = int(match["expert"])
    if expert >= (module._num_global_routed if locations is None else locations.num_logical_experts):
        return None
    physical = (expert,) if locations is None else locations.logical_to_all_physical(module.layer_id, expert, False)
    owned = [local for p in physical if (local := module._map_global_expert_id_to_local_expert_id(p)) >= 0]
    if len(owned) > 1:
        return None
    # FP8 FlashInfer and the native w13 loader can independently swap the two halves.
    swap = bool(getattr(method, "load_up_proj_weight_first", False))
    if type(method) is getattr(fp8, "Fp8MoEMethod", None):
        swap ^= module.use_flashinfer_trtllm_moe
    return name, param, module, projection, owned[0] if owned else None, swap


def quantized_expert_targets(model, sources, specs, modules, parameters, aliased) -> tuple[dict, set[str]]:
    targets, unowned = defaultdict(list), set()
    experts = [hf for hf in sources if hf in specs and specs[hf]["dtype"] != "torch.bfloat16"]
    layout = static_expert_layout() if experts else None
    if layout is None:
        return targets, unowned
    for hf in experts:
        native = _native_layout(model, hf, modules, parameters, layout)
        if native is None:
            continue
        name, param, module, projection, expert, swap = native
        if name in aliased:
            continue
        if expert is None:
            unowned.add(hf)
            continue
        spec = specs[hf]
        source_shape = spec["shape"]
        if len(source_shape) != 2 or spec["dtype"] != str(param.dtype):
            continue
        _, rows, columns = param.shape
        gate_or_up = projection != "w2"
        if expert >= param.shape[0] or gate_or_up and rows % 2:
            continue
        shape = [rows // 2 if gate_or_up else rows, columns]
        axis = 0 if gate_or_up else 1
        expected = shape.copy()
        expected[axis] *= module.moe_tp_size
        if source_shape != expected:
            continue
        offset = [0, 0]
        offset[axis] = module.moe_tp_rank * shape[axis]
        dest_row = (projection == ("w1" if swap else "w3")) * shape[0] if gate_or_up else 0
        targets[name].append(
            dict(
                hf=hf,
                param=name,
                global_shape=source_shape,
                offset=offset,
                shape=shape,
                storage_offset=expert * rows * columns + dest_row * columns,
                stride=columns,
                dtype=spec["dtype"],
                itemsize=param.element_size(),
            )
        )
    return targets, unowned
