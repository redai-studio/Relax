# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise Relax's iteration boundary with real TE Adam and asynchronous CPU
offload.

This single-GPU check verifies optimizer state and allocator residency. It does
not substitute for distributed parameter-gather or whole-device memory tests.
"""

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Precision-aware TE Adam requires CUDA")
def test_checkpoint_initialization_preserves_fp32_masters_with_bf16_remainders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    te = pytest.importorskip("transformer_engine.pytorch.optimizers", exc_type=ImportError)
    from relax.backends.megatron.compat import patch_te_optimizer_remainder_initialization

    # Restore the process-wide compatibility patch when this test finishes.
    monkeypatch.setattr(te.FusedAdam, "initialize_state", te.FusedAdam.initialize_state)
    patch_te_optimizer_remainder_initialization()
    parameters = [
        torch.nn.Parameter(torch.linspace(-0.5, 0.5, 32, device="cuda", dtype=dtype))
        for dtype in (torch.bfloat16, torch.float32)
    ]
    reference_parameters = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
    options = dict(
        lr=0.003,
        master_weights=True,
        master_weight_dtype=torch.float32,
        store_param_remainders=True,
        use_decoupled_grad=True,
    )
    optimizer = te.FusedAdam(parameters, **options)
    reference = te.FusedAdam(reference_parameters, **options)
    for parameter in parameters:
        # This is the global setting passed by MCore's checkpoint initializer.
        optimizer.initialize_state(parameter, store_param_remainders=True)
    saved = optimizer.state_dict()  # Previously asserted on the FP32 parameter.
    assert saved["state"][0]["master_param"].dtype == torch.int16
    assert saved["state"][1]["master_param"].dtype == torch.float32
    torch.testing.assert_close(saved["state"][1]["master_param"], parameters[1], rtol=0, atol=0)
    for parameter, expected in zip(parameters, reference_parameters, strict=True):
        parameter.decoupled_grad = torch.ones_like(parameter, dtype=torch.float32)
        expected.decoupled_grad = parameter.decoupled_grad.clone()
    optimizer.step()
    reference.step()  # TE's normal lazy initialization is the independent reference.
    for parameter, expected in zip(parameters, reference_parameters, strict=True):
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
        for name in ("master_param", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                optimizer.state[parameter][name], reference.state[expected][name], rtol=0, atol=0
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Optimizer DMA and TE Adam require CUDA")
@pytest.mark.parametrize(
    ("chunk_size_bytes", "offload_fraction"),
    [(0, 1.0), (1024 * 1024, 0.5)],
    ids=["full_window", "multiple_chunks_partial_offload"],
)
def test_forward_offload_preserves_adam_updates_and_cpu_residency(
    monkeypatch: pytest.MonkeyPatch, chunk_size_bytes: int, offload_fraction: float
) -> None:
    offload_module = pytest.importorskip(
        "megatron.core.optimizer.cpu_offloading.chunked_optimizer_state_offload", exc_type=ImportError
    )
    te_optimizers = pytest.importorskip("transformer_engine.pytorch.optimizers", exc_type=ImportError)
    from megatron.core.optimizer.optimizer import MegatronOptimizer
    from torch.multiprocessing.reductions import StorageWeakRef

    from relax.backends.megatron import model as module
    from relax.hot_tune.sft.megatron.operators.optimizer import _storage

    parameters = [
        torch.nn.Parameter(torch.linspace(-0.75, 0.75, count, device="cuda", dtype=torch.bfloat16))
        for count in (2**18, 2**20, 2**18)
    ]
    reference_parameters = [torch.nn.Parameter(parameter.detach().clone()) for parameter in parameters]
    identity = [(id(parameter), parameter.data_ptr()) for parameter in parameters]
    optimizer_options = dict(
        lr=0.003,
        betas=(0.9, 0.98),
        eps=1e-8,
        weight_decay=0.1,
        master_weights=True,
        master_weight_dtype=torch.float32,
        exp_avg_dtype=torch.float32,
        exp_avg_sq_dtype=torch.float32,
        store_param_remainders=False,
        use_decoupled_grad=True,
    )
    inner = te_optimizers.FusedAdam(parameters, **optimizer_options)
    reference = te_optimizers.FusedAdam(reference_parameters, **optimizer_options)
    offloader = offload_module.ChunkedOptimizerStateOffloader(
        optimizer=inner,
        master_params=[],
        chunk_size_bytes=chunk_size_bytes,
        offload_fraction=offload_fraction,
        state_dtypes=(torch.float32, torch.float32),
        optimizer_owned_master_dtypes={parameter: torch.float32 for parameter in parameters},
    )
    if chunk_size_bytes:
        assert len(offloader.chunks) > 1
        assert len(offloader.selected_params) < len(parameters)
    args = Namespace(
        empty_unused_memory_level=0,
        custom_megatron_before_train_step_hook_path=None,
        ci_test=False,
        seq_length=8,
        micro_batch_size=1,
        decoder_seq_length=None,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        overlap_param_gather=False,
        enable_mtp_training=False,
        recompute_loss_function=False,
        use_dynamic_batch_size=False,
        use_rollout_indexer_replay=False,
        mtp_only_training=False,
    )
    monkeypatch.setattr(module, "get_args", lambda: args)
    monkeypatch.setattr(module.capture_hooks, "begin_step_for", Mock())
    monkeypatch.setattr(module.capture_hooks, "end_step_for", Mock())
    monkeypatch.setattr(module, "maybe_verify_critic_value_head_movement", Mock())
    monkeypatch.setattr(module.mpu, "is_pipeline_last_stage", lambda **_: False)
    monkeypatch.setattr(module, "_is_global_zero_token_step", lambda _: False)

    iteration = 0
    forward_count = 0
    persistent_storage = None

    def check_storage() -> None:
        nonlocal persistent_storage
        current = _storage(wrapped)
        if persistent_storage is not None:
            assert current[0] == persistent_storage[0]
            # Masters first offload at the next forward, after moments exist.
            assert set(persistent_storage[1]) <= set(current[1])
            if iteration >= 2:
                assert current == persistent_storage
        persistent_storage = current

    def assert_offloaded(parameter: torch.nn.Parameter) -> None:
        state = inner.state[parameter]
        for key in ("master_param", "exp_avg", "exp_avg_sq"):
            assert state[key].device.type == "cpu"
        assert state["master_param"].is_pinned()

    def offload(*, offload_master: bool) -> None:
        assert offload_master
        MegatronOptimizer.offload_optimizer_state_for_forward(wrapped, offload_master=offload_master)

    def forward_backward(**_) -> list:
        nonlocal forward_count
        forward_count += 1
        for index, (parameter, expected) in enumerate(zip(parameters, reference_parameters, strict=True)):
            assert parameter.is_cuda
            if iteration and offloader.is_param_offloaded(parameter):
                assert_offloaded(parameter)
        if iteration:
            check_storage()
        for index, (parameter, expected) in enumerate(zip(parameters, reference_parameters, strict=True)):
            # Changing gradients, LR and weight decay make stale state or an
            # extra/missing optimizer update visible across several iterations.
            parameter.decoupled_grad = parameter.detach().float() * (iteration + 1) + 0.125 * (index + 1)
            expected.decoupled_grad = expected.detach().float() * (iteration + 1) + 0.125 * (index + 1)
        return []

    def optimizer_step() -> tuple[bool, float, int]:
        master_storages = {}

        def record_masters(optimizer, _args, _kwargs) -> None:
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    master = optimizer.state[parameter]["master_param"]
                    assert master.is_cuda
                    master_storages[id(parameter)] = StorageWeakRef(master.untyped_storage())

        hook = inner.register_step_post_hook(record_masters)
        try:
            offloader.step()
        finally:
            hook.remove()
        torch.cuda.synchronize()
        assert set(master_storages) == {id(parameter) for parameter in parameters}
        for parameter in parameters:
            if offloader.is_param_offloaded(parameter):
                assert master_storages[id(parameter)].expired()
                assert_offloaded(parameter)
        return True, 1.0, 0

    def advance_lr(**_) -> None:
        inner.param_groups[0]["lr"] *= 0.9

    wrapped = SimpleNamespace(
        config=SimpleNamespace(
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_fraction=offload_fraction,
            mtp_only_training=False,
        ),
        _optimizer_state_offloader=offloader,
        optimizer=inner,
        offload_optimizer_state_for_forward=offload,
        optimizer_state_offload_requires_pre_forward_param_sync=lambda: False,
        zero_grad=inner.zero_grad,
        step=optimizer_step,
        mtp_only_training=False,
    )
    scheduler = SimpleNamespace(step=advance_lr)
    model = SimpleNamespace(zero_grad_buffer=Mock())
    monkeypatch.setattr(module, "get_forward_backward_func", lambda: forward_backward)

    for iteration in range(4):
        reference.zero_grad()
        assert module.train_one_step(args, 0, iteration, [], [model], wrapped, scheduler, 1, 8) == ({}, 1.0)
        reference.step()
        reference.param_groups[0]["lr"] *= 0.9
        torch.cuda.synchronize()
        check_storage()
        for parameter, expected in zip(parameters, reference_parameters, strict=True):
            torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
            assert reference.state[expected]["master_param"].is_cuda
            for key in ("master_param", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    inner.state[parameter][key].detach().cpu(),
                    reference.state[expected][key].detach().cpu(),
                    rtol=0,
                    atol=0,
                )
        assert inner.param_groups[0]["step"] == reference.param_groups[0]["step"] == iteration + 1
        assert inner.param_groups[0]["lr"] == reference.param_groups[0]["lr"]
        assert [(id(parameter), parameter.data_ptr()) for parameter in parameters] == identity

    assert forward_count == 4
    parameter = parameters[0]
    canonical = offloader._cpu_state[parameter]["exp_avg"]
    working = inner.state[parameter]["exp_avg"]
    try:
        # CPU aliases are legal bindings; a new CPU destination loses residency.
        inner.state[parameter]["exp_avg"] = canonical.view_as(canonical)
        check_storage()
        inner.state[parameter]["exp_avg"] = canonical.clone()
        assert _storage(wrapped) != persistent_storage
        inner.state[parameter]["exp_avg"] = working
        offloader._cpu_state[parameter]["exp_avg"] = canonical.clone()
        assert _storage(wrapped) != persistent_storage
    finally:
        inner.state[parameter]["exp_avg"] = working
        offloader._cpu_state[parameter]["exp_avg"] = canonical
    for parameter in parameters:
        if offloader.is_param_offloaded(parameter):
            continue
        resident = inner.state[parameter]["exp_avg"]
        try:
            inner.state[parameter]["exp_avg"] = resident.clone()
            assert _storage(wrapped) != persistent_storage
        finally:
            inner.state[parameter]["exp_avg"] = resident
