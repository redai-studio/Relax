# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class DynamicFilterOutput:
    keep: bool
    reason: str | None = None


def call_dynamic_filter(fn, *args, **kwargs):
    if fn is None:
        return DynamicFilterOutput(keep=True)

    output = fn(*args, **kwargs)

    # compatibility for legacy version
    if not isinstance(output, DynamicFilterOutput):
        output = DynamicFilterOutput(keep=output)

    return output


class MetricGatherer:
    """Collect completed logical Group selection decisions in one reporting
    window."""

    def __init__(self) -> None:
        self._dynamic_filter_drop_reason_count = defaultdict(lambda: 0)
        self._accepted_group_count: int = 0
        self._custom_advantage_filtered_group_count: int = 0
        self._dynamic_filtered_group_count: int = 0

    def on_group_accepted(self) -> None:
        self._accepted_group_count += 1

    def on_custom_advantage_drop(self) -> None:
        self._custom_advantage_filtered_group_count += 1

    def on_dynamic_filter_drop(self, reason: str | None) -> None:
        self._dynamic_filtered_group_count += 1
        if reason:
            self._dynamic_filter_drop_reason_count[reason] += 1

    def collect(self) -> dict[str, int | float]:
        filtered_groups = self._custom_advantage_filtered_group_count + self._dynamic_filtered_group_count
        total_groups = self._accepted_group_count + filtered_groups
        return {
            **{
                f"rollout/dynamic_filter/drop_{reason}": count
                for reason, count in self._dynamic_filter_drop_reason_count.items()
            },
            "rollout/groups_total": total_groups,
            "rollout/groups_accepted": self._accepted_group_count,
            "rollout/groups_filtered": filtered_groups,
            "rollout/groups_filtered_custom_advantage": self._custom_advantage_filtered_group_count,
            "rollout/groups_filtered_dynamic": self._dynamic_filtered_group_count,
            "rollout/groups_filter_ratio": filtered_groups / total_groups if total_groups else 0.0,
        }
