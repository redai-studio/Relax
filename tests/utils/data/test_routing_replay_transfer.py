# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-GPU routing replay postprocess checks."""

from argparse import Namespace

import pytest
import torch


def _check_postprocess_keeps_full_batch_on_cpu(monkeypatch: pytest.MonkeyPatch, device: torch.device) -> None:
    from relax.backends.megatron import cp_utils
    from relax.utils.data import stream_dataloader

    monkeypatch.setattr(cp_utils, "maybe_padded_total_lengths", lambda *args, **kwargs: None)
    monkeypatch.setattr(cp_utils, "slice_log_prob_with_cp", lambda values, *args, **kwargs: values)
    monkeypatch.setattr(stream_dataloader.device_utils, "make_current_torch_device", lambda: device)
    monkeypatch.setattr(stream_dataloader, "_add_sft_token_lengths", lambda *args: None)
    monkeypatch.setattr(stream_dataloader, "iter_opd_cp_float_fields", lambda: ())
    routes = [torch.tensor([[4, 1], [2, 9]], dtype=torch.int64), torch.tensor([[3, 7]], dtype=torch.int64)]
    data = {
        "tokens": [[1, 2, 3], [4, 5]],
        "loss_masks": [[0, 1, 1], [0, 1]],
        "total_lengths": [3, 2],
        "response_lengths": [2, 1],
        "rollout_routed_experts": routes,
    }
    args = Namespace(
        qkv_format="thd",
        use_opd=False,
        optimize_routing_replay=True,
        train_backend="megatron",
        use_rollout_indexer_replay=False,
        opd_fkl_entropy_gate=False,
    )

    stream_dataloader.post_process_rollout_data(args, data)

    assert all(value.device == device for value in data["tokens"])
    for actual, expected in zip(data["rollout_routed_experts"], routes, strict=True):
        assert actual.device.type == "cpu"
        assert actual.dtype == torch.int32
        assert torch.equal(actual, expected.to(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_routing_replay_postprocess_keeps_full_batch_on_cpu_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    _check_postprocess_keeps_full_batch_on_cpu(monkeypatch, torch.device("cuda", 0))
