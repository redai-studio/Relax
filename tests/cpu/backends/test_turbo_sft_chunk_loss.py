from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.fsdp_turbo.model_utils import _forward_token_nll
from relax.backends.fsdp_turbo.turbo_config_utils import validate_turbo_config


@pytest.mark.parametrize("cp_size", [1, 2])
def test_sft_chunk_loss_allows_mtp_with_ulysses(cp_size):
    config = SimpleNamespace(
        distributed=SimpleNamespace(ulysses_parallel_size=cp_size),
        memory=SimpleNamespace(chunk_loss=True),
        model=SimpleNamespace(mtp_num_layers=1),
        module_patches=[],
    )
    validate_turbo_config(config, single_replica_only=False, native_cp=True)
    config.distributed.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="TP=1"):
        validate_turbo_config(config, single_replica_only=False, native_cp=True)


@pytest.mark.parametrize("with_labels", [False, True])
def test_chunked_sft_only_forwards_mtp_arguments_with_labels(with_labels):
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    labels = ids if with_labels else None
    model = Mock()
    targets = ids[:, 1:]
    _forward_token_nll(model, ids, mask, sft_targets=targets, labels=labels, mtp_loss_mask=mask)

    expected = {"labels": labels, "mtp_loss_mask": mask} if with_labels else {}
    model.assert_called_once_with(input_ids=ids, attention_mask=mask, use_cache=False, sft_targets=targets, **expected)
