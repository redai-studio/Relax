# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CI fault injection and optional evaluation thresholds are independent."""

from argparse import Namespace

import pytest

from relax.utils.metrics.metric_checker import MetricChecker


def test_ci_fault_injection_does_not_require_a_metric():
    assert MetricChecker.maybe_create(Namespace(ci_test=True, use_fault_tolerance=True)) is None


def test_explicit_ci_threshold_still_requires_a_passing_eval():
    checker = MetricChecker.maybe_create(
        Namespace(ci_test=True, ci_metric_checker_key="eval/accuracy", ci_metric_checker_threshold=0.75)
    )
    checker.on_eval({"eval/accuracy": 0.5})
    with pytest.raises(AssertionError, match="accuracy check failed"):
        checker.dispose()
    checker.on_eval({"eval/accuracy": 0.75})
    checker.dispose()
