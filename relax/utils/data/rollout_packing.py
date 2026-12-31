# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Sealed GRPO assignment shared by TransferQueue and frozen debug rollouts."""

from collections import Counter
from collections.abc import Sequence
from typing import Any

from relax.utils.data.greedy_packing import PackingBudget, PackingPlan
from relax.utils.data.packed_length_rounds import sealed_assignments
from relax.utils.data.packing_consumer import plan_rollout


def rollout_metadata(samples: Sequence[Any], metadata: list[dict]) -> None:
    """Preserve actual policy annotations; unknown is distinct from a known version."""
    by_identity = {s.index: s for s in samples}
    if len(by_identity) != len(samples) or len(metadata) != len(samples):
        raise ValueError("Sealed GRPO requires one row per response")
    for row in metadata:
        sample = by_identity[row["sample_index"]]
        versions = [*sample.weight_versions, *(span.version for span in sample.weight_version_spans)]
        known = {str(v) for v in versions if v is not None}
        if len(known) > 1 or (known and None in versions):
            raise ValueError("Mixed or partially unknown weight versions in one response")
        if sample.group_index is None:
            raise ValueError("Missing GRPO group identity")
        row.update(group_index=int(sample.group_index), policy_version=next(iter(known), None))


def rollout_assignments(
    metadata: dict[int, dict], dp_size: int, domain: str, options: dict
) -> tuple[list[list[int]], dict]:
    """Pack after group statistics, in sample order independent of queue arrival order."""
    if len(metadata) != options["rows"] or len({r["sample_index"] for r in metadata.values()}) != len(metadata):
        raise ValueError("Sealed GRPO requires the complete set of unique rollout identities")
    counts = Counter(r["group_index"] for r in metadata.values())
    if set(counts.values()) != {options["group_size"]}:
        raise ValueError("Incomplete GRPO reward group")
    versions = {r["policy_version"] for r in metadata.values()}
    if len(versions) != 1:
        raise ValueError("Cannot mix policy versions in a GRPO update")
    # Synchronous rollout partitions (or frozen replay files) are the only fallback
    # domain when every engine response lacks version annotations.
    version = f"{domain}/policy={versions.pop()}"
    ids = sorted(metadata, key=lambda i: metadata[i]["sample_index"])
    lengths = {i: int(metadata[i]["total_lengths"]) for i in ids}
    geometry = {k: options[k] for k in ("limit", "cp", "ratio", "mbs")}
    alignment = options["cp"] * options["ratio"] if options["cp"] > 1 else 1
    update = plan_rollout(
        lengths,
        dict.fromkeys(ids, version),
        PackingPlan(**options["plan"]),
        PackingBudget(options["limit"], alignment),
        version=version,
        dp_size=dp_size,
        update_id=options["update_id"],
    )
    if options["rounds"] is not None and len(update.ranks[0]) != options["rounds"]:
        raise ValueError("GRPO update_rounds would split the sealed rollout")
    return sealed_assignments(update, lengths, **geometry)
