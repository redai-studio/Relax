# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Reject incompatible remote GPU reports before submitting MoK training."""

import pytest

from scripts.tools.validate_mok_architecture import validate_capabilities


def test_mok_architecture_rejects_mixed_or_missing_capability():
    validate_capabilities("node", ["10.3", "10.3"])
    for report in (["10.3", "10.0"], [], ["N/A"]):
        with pytest.raises(ValueError, match="SM103"):
            validate_capabilities("node", report)
