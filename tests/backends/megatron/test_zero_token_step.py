# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CUDA host-synchronization checks for zero-token step handling."""

import warnings

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("megatron.core")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA to observe host synchronizations")
@pytest.mark.parametrize("pp_size", [1, 2])
def test_is_global_zero_token_step_single_host_sync(monkeypatch, pp_size):
    """The zero-token decision runs every step, so it may only materialize the
    final decision on the host once."""
    from relax.backends.megatron import model as model_module

    mpu = model_module.mpu
    dist = model_module.torch.distributed
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda ignore_virtual=False: True)
    monkeypatch.setattr(mpu, "get_data_parallel_group", lambda with_context_parallel=False: object())
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: pp_size)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_group", lambda: object())
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_last_rank", lambda: 0)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, group=None: None)
    monkeypatch.setattr(dist, "broadcast", lambda tensor, src=0, group=None: None)

    losses = [{"num_tokens": torch.tensor(n, dtype=torch.int, device="cuda")} for n in (0, 0)]
    torch.cuda.synchronize()
    previous_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert model_module._is_global_zero_token_step(losses) is True
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)
    sync_warnings = [w for w in caught if "synchronizing CUDA operation" in str(w.message)]
    assert len(sync_warnings) == 1
