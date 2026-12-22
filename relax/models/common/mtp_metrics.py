# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""MTP tracker capabilities and metric scaling for loss reporting."""

import inspect
from argparse import Namespace
from collections.abc import Callable
from functools import lru_cache


@lru_cache(maxsize=None)
def mtp_tracker_parameters(save_loss: Callable | None) -> frozenset[str]:
    """Inspect the writer once across recording and reporting."""
    if save_loss is None:
        return frozenset()
    return frozenset(inspect.signature(save_loss).parameters)


def mtp_metric_scales(args: Namespace, num_microbatches: int, *, tracker_helper: type) -> tuple[float, float | None]:
    """Return objective and raw CE scales for each reduced depth."""

    # Untagged legacy trackers can already hold weighted values. Only the
    # native and chunked writers that actually emitted raw CE opt into scaling.
    if tracker_helper.tracker.pop("_relax_mtp_unscaled_ce", False):
        raw_scale = 1 / num_microbatches
        return raw_scale * args.mtp_loss_scaling_factor / args.mtp_num_layers, raw_scale

    parameters = mtp_tracker_parameters(getattr(tracker_helper, "save_loss_to_tracker", None))
    token_tracker = "num_tokens" in parameters
    objective_scale = 1.0 if token_tracker and args.calculate_per_token_loss else 1 / num_microbatches
    factor = args.mtp_loss_scaling_factor
    raw_scale = objective_scale * args.mtp_num_layers / factor if token_tracker and factor else None
    return objective_scale, raw_scale
