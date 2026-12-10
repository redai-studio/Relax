from types import SimpleNamespace

import pytest

from relax.backends.fsdp_turbo.turbo_config_utils import validate_turbo_config


def test_grpo_chunk_loss_rejects_mtp():
    config = SimpleNamespace(
        distributed=SimpleNamespace(),
        memory=SimpleNamespace(chunk_loss=True),
        model=SimpleNamespace(mtp_num_layers=0),
    )
    validate_turbo_config(config, allow_cp=False, native_cp=True)
    config.model.mtp_num_layers = 1
    with pytest.raises(ValueError, match="MTP"):
        validate_turbo_config(config, allow_cp=False, native_cp=True)
