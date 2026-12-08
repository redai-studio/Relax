# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Opt-in row labels and step reduction for metadata-grouped SFT metrics."""

import json
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

import torch
import torch.distributed as dist

from relax.utils.env import Envs


METADATA_GROUP_FIELD = "sft_metric_groups"
GROUP_METRIC_PREFIX = "_sft_group/"


def metadata_metric_keys() -> tuple[str, ...]:
    return tuple(dict.fromkeys(key.strip() for key in Envs.RELAX_SFT_METADATA_METRICS.split(",") if key.strip()))


def encode_metadata_groups(metadata: Mapping[str, Any]) -> torch.Tensor:
    if not isinstance(metadata, Mapping):
        raise ValueError("SFT metadata must be an object when metadata-group metrics are enabled")
    labels = {}
    for key in metadata_metric_keys():
        value = metadata.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"SFT metadata group {key!r} must be a nonempty string or null")
        labels[key] = value
    return torch.tensor(list(json.dumps(labels, ensure_ascii=False).encode("utf-8")), dtype=torch.uint8)


def decode_metadata_groups(rows: Sequence[torch.Tensor]) -> list[dict[str, str]]:
    labels = []
    for row in rows:
        if row.device.type != "cpu":
            raise ValueError("SFT metadata labels must be decoded before moving the batch to the accelerator")
        labels.append(json.loads(bytes(row.tolist()).decode("utf-8")))
    return labels


@torch.no_grad()
def metadata_loss_sums(
    groups: Sequence[Mapping[str, str]],
    token_losses: torch.Tensor,
    local_masks: Sequence[torch.Tensor],
    *,
    count_samples: bool,
) -> dict[str, torch.Tensor]:
    from relax.utils.training.dataset_metrics import _row_loss_sums

    if len(groups) != len(local_masks):
        raise ValueError("metadata groups and loss masks must have the same sample count")
    entries = [
        (f"{quote(key, safe='')}/{quote(value, safe='')}", i)
        for i, row in enumerate(groups)
        for key, value in row.items()
    ]
    if not entries:
        return {}
    losses, row_nll, row_tokens = _row_loss_sums(token_losses, local_masks)
    names = sorted({name for name, _ in entries})
    name_ids = {name: i for i, name in enumerate(names)}
    ids = torch.tensor([name_ids[name] for name, _ in entries], dtype=torch.long, device=losses.device)
    rows = torch.tensor([row for _, row in entries], dtype=torch.long, device=losses.device)
    sums = losses.new_zeros((3, len(names)))
    sums[0].scatter_add_(0, ids, row_nll.index_select(0, rows))
    sums[1].scatter_add_(0, ids, row_tokens.index_select(0, rows))
    if count_samples:
        sums[2].scatter_add_(0, ids, torch.ones_like(rows, dtype=losses.dtype))
    return {
        f"{GROUP_METRIC_PREFIX}{name}/{stat}": sums[row, idx]
        for idx, name in enumerate(names)
        for row, stat in enumerate(("nll_sum", "tokens", "samples"))
    }


def align_metadata_step_metrics(
    microbatches: Sequence[dict[str, Any]], *, process_group: Any, known_keys: Sequence[str] = ()
) -> tuple[list[str], torch.Tensor]:
    """Align sparse labels before the existing DP+CP tensor all-reduce.

    All last-stage ranks participate, including ranks with no labels.
    Historical group keys keep absent groups' token counts at zero in
    subsequent steps. This runs once after backward, never inside a microbatch
    or dynamic CP group.
    """
    local_keys = {key for batch in microbatches for key in batch["keys"]} | set(known_keys)
    gathered: list[Any] = [None] * dist.get_world_size(group=process_group)
    dist.all_gather_object(gathered, sorted(local_keys), group=process_group)
    keys = sorted({key for rank_keys in gathered for key in rank_keys})
    positions = {key: index + 1 for index, key in enumerate(keys)}
    values = microbatches[0]["values"].new_zeros(len(keys) + 1)
    for batch in microbatches:
        indices = torch.tensor([0, *[positions[key] for key in batch["keys"]]], device=values.device)
        values.index_add_(0, indices, batch["values"])
    return keys, values


def finalize_metadata_loss_metrics(metrics: dict[str, float]) -> dict[str, float]:
    groups: dict[str, dict[str, float]] = {}
    for key in list(metrics):
        if key.startswith(GROUP_METRIC_PREFIX):
            group, stat = key[len(GROUP_METRIC_PREFIX) :].rsplit("/", 1)
            groups.setdefault(group, {})[stat] = metrics.pop(key)
    result = {}
    for group, stats in groups.items():
        tokens = stats["tokens"]
        result[f"group/{group}/tokens"] = tokens
        result[f"group/{group}/samples"] = stats["samples"]
        if tokens > 0:
            result[f"group/{group}/loss"] = stats["nll_sum"] / tokens
        elif stats["nll_sum"] != 0:
            raise RuntimeError(f"Metadata group {group!r} has nonzero NLL with no supervised tokens")
    return result
