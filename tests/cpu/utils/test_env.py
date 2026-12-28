# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from relax.utils.env import validate_env


@pytest.mark.parametrize("variable", ["RELAX_COLOCATE_NCCL_TIMEOUT_SECS", "RELAX_COLOCATE_EVICTION_GRACE_SECS"])
@pytest.mark.parametrize("value", ["nan", "inf", "0", "-1"])
def test_colocate_timeouts_reject_invalid_values_at_startup(variable, value):
    with pytest.raises(ValueError, match=variable):
        validate_env({variable: value})
