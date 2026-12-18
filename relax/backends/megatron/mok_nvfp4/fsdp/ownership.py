# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Audit actual MFSDP owners against the native optimizer's trainable-only
contract.

This reads Python/tensor metadata only. It neither reads CUDA values nor
changes parameter, optimizer, buffer, or communication state. Unknown/missing
trainable owners are errors; frozen ordinary parameters are accounted for,
never exempted.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def inspect_ownership(owner, optimizer) -> dict:
    buffer = owner.param_and_grad_buffer
    named = tuple(buffer.optimizer_named_parameters)
    actual = tuple(optimizer.get_parameters())
    native_ids = [id(parameter) for _, parameter in named]
    actual_ids = [id(parameter) for parameter in actual]
    actual_id_set = set(actual_ids)
    names = [name for name, _ in named]
    trainable_ids = {id(parameter) for _, parameter in named if parameter.requires_grad}
    frozen_ids = set(native_ids) - trainable_ids
    errors = []
    if len(set(names)) != len(names) or len(set(native_ids)) != len(native_ids):
        errors.append("duplicate native owner name or identity")
    if len(set(actual_ids)) != len(actual_ids):
        errors.append("duplicate actual optimizer parameter identity")
    if set(names) != set(owner.raw_param):
        errors.append("native owner names do not cover the complete raw parameter map")
    missing = trainable_ids - set(actual_ids)
    unexpected = set(actual_ids) - trainable_ids
    if missing or unexpected:
        errors.append("actual optimizer is not exactly the native trainable owner set")
    if not buffer.only_create_grad_buffer_and_main_weight_buffer_for_param_requires_grad:
        errors.append("unqualified allocation policy for frozen parameters")
    rows = []
    for name, parameter in named:
        original = getattr(parameter, "orig_param", None)
        group_id = buffer.param_to_param_group.get(original)
        group = buffer.parameter_groups[group_id] if group_id is not None else None
        value = parameter.to_local() if hasattr(parameter, "to_local") else parameter
        row = {
            "name": name,
            "owner_id": id(parameter),
            "raw_id": id(original),
            "requires_grad": bool(parameter.requires_grad),
            "original_requires_grad": bool(original.requires_grad) if original is not None else None,
            "in_actual_optimizer": id(parameter) in actual_id_set,
            "bucket_id": group_id,
            "native_embedding_or_output_parameter": bool(
                getattr(parameter, "is_embedding_or_output_parameter", False)
            ),
            "logical_shape": list(parameter.shape),
            "local_shape": list(value.shape),
            "local_elements": value.numel(),
            "empty_owner": value.numel() == 0,
            "owner_dtype": str(parameter.dtype),
            "raw_dtype": str(original.dtype) if original is not None else None,
            "native_orig_identity_exact": owner.raw_param.get(name) is original,
            "expert": bool(group.is_expert_param) if group is not None else None,
        }
        if (
            original is None
            or group is None
            or owner.raw_param.get(name) is not original
            or buffer.param_to_name.get(original) != name
            or not hasattr(parameter, "placements")
            or parameter.requires_grad != original.requires_grad
            or not getattr(parameter, "__fsdp_param__", False)
        ):
            errors.append(name + ": native DTensor/original/name identity contract changed")
        if group is not None:
            mbuf, gbuf, wbuf = group.main_weight_buffer, group.main_grad_buffer, group.model_weight_buffer
            row.update(
                group_requires_grad=bool(group.requires_grad),
                fsdp_unit_id=group.fsdp_unit_id,
                has_master_buffer=mbuf is not None,
                has_gradient_buffer=gbuf is not None,
                model_buffer_dtype=str(wbuf.dtype) if wbuf is not None else None,
            )
            if group.requires_grad != parameter.requires_grad or wbuf is None:
                errors.append(name + ": native group trainability/model storage mismatch")
            if parameter.requires_grad:
                if (
                    mbuf is None
                    or gbuf is None
                    or str(parameter.dtype) != "torch.float32"
                    or str(mbuf.dtype) != "torch.float32"
                    or str(gbuf.dtype) != "torch.float32"
                ):
                    errors.append(name + ": trainable native FP32 master/gradient storage changed")
            elif (
                group.is_expert_param
                or mbuf is not None
                or gbuf is not None
                or str(parameter.dtype) != str(wbuf.dtype)
            ):
                errors.append(name + ": frozen owner is not a native ordinary compute-weight DTensor")
        rows.append(row)
    by_id = {row["owner_id"]: row for row in rows}
    extras = [
        {
            "owner_id": id(parameter),
            "requires_grad": bool(parameter.requires_grad),
            "dtype": str(parameter.dtype),
            "logical_shape": list(parameter.shape),
            "native_name": by_id.get(id(parameter), {}).get("name"),
        }
        for parameter in actual
        if id(parameter) in unexpected
    ]
    flags = {
        "trainable_native_owner_ids_exact": not missing and not unexpected and len(set(actual_ids)) == len(actual_ids),
        "frozen_native_owner_ids_excluded": not (frozen_ids & set(actual_ids)),
        "all_native_parameter_names_accounted": set(names) == set(owner.raw_param),
        "native_parameter_identities_and_storage_valid": not errors,
        "routed_trainable_owners_and_empty_shards_retained": any(row["expert"] for row in rows)
        and all(row["requires_grad"] and row["in_actual_optimizer"] for row in rows if row["expert"]),
    }
    return {
        "version": 2,
        "scope": "all actual native owners; optimizer contains exactly trainable owners",
        "flags": flags,
        "counts": {
            "native": len(rows),
            "optimizer": len(actual),
            "trainable": len(trainable_ids),
            "frozen": len(frozen_ids),
            "trainable_routed": sum(row["requires_grad"] and row["expert"] is True for row in rows),
            "trainable_ordinary": sum(row["requires_grad"] and row["expert"] is False for row in rows),
            "empty_trainable": sum(row["requires_grad"] and row["empty_owner"] for row in rows),
        },
        "parameters": rows,
        "missing_trainable": [by_id[value]["name"] for value in sorted(missing)],
        "unexpected_optimizer_parameters": extras,
        "frozen_parameters": [row["name"] for row in rows if not row["requires_grad"]],
        "legacy_all_owner_ids_equal": set(native_ids) == set(actual_ids),
        "errors": errors,
    }


def verify_ownership(owner, optimizer, *, report_label: str | None = None) -> dict:
    receipt = inspect_ownership(owner, optimizer)
    receipt["strategy"] = owner.ddp_config.data_parallel_sharding_strategy
    receipt["outer_strategy"] = owner.ddp_config.outer_dp_sharding_strategy
    if receipt["strategy"] != "optim_grads_params" or receipt["outer_strategy"] != "no_shard":
        receipt["errors"].append("only BASE OGP with outer no_shard is qualified")
    if report_label is not None:
        import torch.distributed as dist

        if not report_label.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid ownership metadata label")
        rank = dist.get_rank(group=dist.group.WORLD)
        path = Path(os.environ["QWEN38_RUN_DIR"]) / f"owner-parameter-ownership-rank-{rank}-{report_label}.json"
        data = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(data)
        temporary.replace(path)
        receipt["metadata_file"] = {"path": str(path), "sha256": hashlib.sha256(data.encode()).hexdigest()}
    if receipt["errors"]:
        raise RuntimeError("Native owner classification failed: " + "; ".join(receipt["errors"][:12]))
    return receipt
