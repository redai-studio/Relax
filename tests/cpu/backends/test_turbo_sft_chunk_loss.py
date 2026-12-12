from types import SimpleNamespace

import pytest

from relax.backends.fsdp_turbo.turbo_config_utils import validate_turbo_config


@pytest.mark.parametrize("cp_size", [1, 2])
def test_sft_chunk_loss_allows_mtp_with_ulysses(cp_size):
    config = SimpleNamespace(
        distributed=SimpleNamespace(ulysses_parallel_size=cp_size),
        memory=SimpleNamespace(chunk_loss=True),
        model=SimpleNamespace(mtp_num_layers=1),
        module_patches=[],
    )
    validate_turbo_config(config, allow_cp=True, native_cp=True)
    config.distributed.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="TP=1"):
        validate_turbo_config(config, allow_cp=True, native_cp=True)
