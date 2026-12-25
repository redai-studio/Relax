from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.fsdp_turbo.model_utils import _forward_token_log_probs
from relax.backends.fsdp_turbo.turbo_config_utils import validate_turbo_config


def test_grpo_chunk_loss_accepts_mtp_with_ulysses_without_packing():
    # Unpacked GRPO trains with Ulysses CP and MTP: the plan validator gates
    # chunk loss on TP=1 only, and the RL DP/TP contract lives in
    # validate_fsdp_turbo_args at parse time (see test_turbo_config_utils.py).
    config = SimpleNamespace(
        distributed=SimpleNamespace(ulysses_parallel_size=4),
        module_patches=None,
        memory=SimpleNamespace(chunk_loss=True),
        model=SimpleNamespace(mtp_num_layers=1),
    )
    validate_turbo_config(config, single_replica_only=True, native_cp=True)


@pytest.mark.parametrize("temperature", [1.0, 0.61])
def test_grpo_chunk_loss_forwards_next_tokens_and_temperature(temperature):
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    mask = torch.ones_like(ids)
    nll = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    model = Mock(model=SimpleNamespace(sft_chunk_rows=2), return_value=nll)

    result = _forward_token_log_probs(model, ids, mask, temperature=temperature)

    torch.testing.assert_close(result, -nll)
    kwargs = model.call_args.kwargs
    torch.testing.assert_close(kwargs["sft_targets"], ids[:, 1:])
    if temperature == 1.0:
        assert "sft_temperature" not in kwargs
    else:
        assert kwargs["sft_temperature"] == temperature


def test_grpo_without_chunk_loss_uses_dense_logits():
    ids = torch.tensor([[0, 1, 2]])
    mask = torch.ones_like(ids)
    logits = torch.tensor([[[1.0, 0.0, 2.0], [2.0, 3.0, 1.0], [0.0, 0.0, 0.0]]])
    model = Mock(spec=["model"], model=SimpleNamespace(), return_value=SimpleNamespace(logits=logits))

    result = _forward_token_log_probs(model, ids, mask, temperature=0.5)

    model.assert_called_once()
    assert model.call_args.args == ()
    kwargs = model.call_args.kwargs
    assert set(kwargs) == {"input_ids", "attention_mask", "use_cache"}
    torch.testing.assert_close(kwargs["input_ids"], ids, rtol=0, atol=0)
    torch.testing.assert_close(kwargs["attention_mask"], mask, rtol=0, atol=0)
    assert kwargs["use_cache"] is False
    expected = (logits[:, :-1] / 0.5).log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(result, expected)
