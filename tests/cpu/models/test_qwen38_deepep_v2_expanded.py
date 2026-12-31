# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU behavioral tests for Qwen3.8/Qwen4 expanded DeepEP v2 manager."""

from __future__ import annotations

import os
import runpy
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from relax.engine.sft.dataset.oversize import keep_within_sequence_limit
from relax.models.qwen3_8.ops.moe_deepep_v2_expanded import (
    derive_deepep_v2_max_tokens_per_rank,
    install_deepep_v2_expanded,
)


class _FakeGroup:
    def __init__(self, world_size: int = 1):
        self._size = world_size

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return 0


class _FakeElasticBuffer:
    """Emulate expert-major transport within one rank and record the shared buffer's mode."""

    def __init__(self, capacity: int, physical_domain: tuple[int, int]):
        self.num_max_tokens_per_rank = capacity
        self.deterministic = True
        self._physical_domain = physical_domain
        self.calls: list[tuple[str, bool]] = []
        self.fail_on = None

    def get_physical_domain_size(self) -> tuple[int, int]:
        return self._physical_domain

    def get_logical_domain_size(self) -> tuple[int, int]:
        return self._physical_domain

    def _record(self, operation: str) -> None:
        self.calls.append((operation, self.deterministic))
        if self.fail_on == operation:
            raise RuntimeError("transport failure")

    def dispatch(
        self,
        x,
        *,
        topk_idx=None,
        topk_weights=None,
        handle=None,
        num_experts=None,
        num_max_tokens_per_rank=None,
        do_expand=False,
        expert_alignment=None,
        num_sms=None,
        **kwargs,
    ):
        if not do_expand:
            self._record("standard dispatch")
            return x, topk_idx, topk_weights, SimpleNamespace(do_expand=False), None
        if handle is not None:
            self._record("combine backward")
            assert num_sms == handle.num_sms
            return x[handle.rows], None, None, None, None

        self._record("dispatch")
        assert expert_alignment == 1 and num_max_tokens_per_rank == self.num_max_tokens_per_rank
        experts = topk_idx.flatten()
        order = experts.argsort(stable=True)
        handle = SimpleNamespace(
            num_sms=num_sms,
            num_recv_tokens_per_expert_list=torch.bincount(experts, minlength=num_experts).tolist(),
            do_expand=True,
            topk_idx=topk_idx,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            rows=order // topk_idx.shape[1],
            order=order,
        )
        return x[handle.rows], None, topk_weights.flatten()[order], handle, None

    def combine(self, x, handle, *, topk_weights=None, num_sms=None, **kwargs):
        if not handle.do_expand:
            self._record("standard combine")
            return x, None, None
        self._record("combine" if topk_weights is None else "dispatch backward")
        assert num_sms == handle.num_sms
        out = x.new_zeros((handle.topk_idx.shape[0], x.shape[1]))
        out.index_add_(0, handle.rows, x)
        dp = None
        if topk_weights is not None:
            assert topk_weights.ndim == 1 and topk_weights.dtype == torch.float32
            dp = torch.empty_like(topk_weights)
            dp[handle.order] = topk_weights
            dp = dp.view_as(handle.topk_idx)
        return out, dp, None


def _install_fake_megatron(monkeypatch, *, physical_domain: tuple[int, int] = (1, 8), install=True):
    base_calls: list[str] = []
    cached_group = None
    cached_buffer = None

    def get_elastic_buffer(group, num_max_tokens_per_rank, hidden, num_topk):
        nonlocal cached_group, cached_buffer
        if group is not cached_group or cached_buffer.num_max_tokens_per_rank < num_max_tokens_per_rank:
            cached_group = group
            cached_buffer = _FakeElasticBuffer(num_max_tokens_per_rank, physical_domain)
        return cached_buffer

    class _BaseDeepepV2Manager:
        def __init__(self, group, num_local_experts, router_topk, num_experts, config):
            self.group = group
            self.num_local_experts = num_local_experts
            self.router_topk = router_topk
            self.num_experts = num_experts
            self.config = config
            self.num_sms = config.moe_flex_dispatcher_num_sms
            configured = os.getenv("DEEPEP_V2_MAX_TOKENS_PER_RANK")
            self.max_tokens_per_rank = int(configured) if configured else None
            self.buffer = None

        def _get_buffer(self, hidden_states):
            self.buffer = get_elastic_buffer(
                self.group,
                self.max_tokens_per_rank or len(hidden_states),
                hidden_states.shape[1],
                self.token_indices.shape[1],
            )
            return self.buffer

        def dispatch(self, hidden_states, async_finish=False, allocate_on_comm_stream=False):
            base_calls.append("dispatch")
            buffer = self._get_buffer(hidden_states)
            out, _, _, self.handle, _ = buffer.dispatch(
                hidden_states, topk_idx=self.token_indices, topk_weights=self.token_probs
            )
            return out

        def get_permuted_hidden_states_by_experts(self, hidden_states):
            base_calls.append("permute")
            return hidden_states, self.token_probs

        def get_restored_hidden_states_by_experts(self, hidden_states):
            base_calls.append("unpermute")
            return hidden_states

        def combine(self, hidden_states, async_finish=False, allocate_on_comm_stream=False):
            base_calls.append("combine")
            return self.buffer.combine(hidden_states, self.handle)[0]

    class _FlexDispatcher:
        def __init__(
            self, num_local_experts, local_expert_indices, config, pg_collection, num_global_physical_experts=None
        ):
            self.config = config
            self.tp_ep_group = pg_collection.tp_ep
            self.num_local_experts = num_local_experts
            if config.moe_flex_dispatcher_backend == "deepepv2":
                manager_cls = (
                    td.qwen35_manager if getattr(config, "_relax_qwen35_optimized", False) else td._DeepepV2Manager
                )
                self._comm_manager = manager_cls(
                    self.tp_ep_group,
                    num_local_experts,
                    config.moe_router_topk,
                    num_global_physical_experts or config.num_moe_experts,
                    config,
                )
            else:
                self._comm_manager = object()
            self.original_manager = self._comm_manager

    moe = ModuleType("megatron.core.transformer.moe")
    moe.fused_a2a = SimpleNamespace(HAVE_DEEP_EP_V2=True, get_elastic_buffer=get_elastic_buffer)
    td = moe.token_dispatcher = SimpleNamespace(
        _DeepepV2Manager=_BaseDeepepV2Manager, MoEFlexTokenDispatcher=_FlexDispatcher
    )
    monkeypatch.setitem(sys.modules, moe.__name__, moe)
    if install:
        assert install_deepep_v2_expanded()
    return td, _BaseDeepepV2Manager, base_calls


@pytest.fixture(autouse=True)
def _dispatch_environment(monkeypatch):
    monkeypatch.delenv("EP_DISABLE_GIN", raising=False)
    monkeypatch.delenv("DEEPEP_V2_MAX_TOKENS_PER_RANK", raising=False)

    def forbid_reduce(*args, **kwargs):
        pytest.fail("Dispatch capacity must not require a per-step collective")

    monkeypatch.setattr(torch.distributed, "all_reduce", forbid_reduce)


def _make_config(**overrides):
    defaults = dict(
        fp8=None,
        fp4=None,
        moe_router_padding_for_quantization=False,
        moe_combine_in_fp32=False,
        moe_apply_probs_on_input=False,
        moe_expert_capacity_factor=None,
        moe_router_dtype="fp32",
        moe_router_topk=2,
        moe_flex_dispatcher_backend="deepepv2",
        moe_flex_dispatcher_num_sms=64,
        deterministic_mode=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _manager(td, group, *, expanded=True, **kwargs):
    config = _make_config(**kwargs)
    if expanded:
        config._relax_deepep_v2_expanded = True
    config.num_moe_experts = 4 * group.size()
    mgr = td.MoEFlexTokenDispatcher(4, list(range(4)), config, SimpleNamespace(tp_ep=group))._comm_manager
    mgr.token_indices = torch.tensor([[2, 0], [3, 2], [0, 2], [2, 3], [0, 2]])
    mgr.token_probs = (torch.arange(1, 11).float().view(5, 2) / 16).requires_grad_()
    return mgr


def _expanded_forward(mgr, x):
    dispatched = mgr.dispatch(x)
    out, out_probs = mgr.get_permuted_hidden_states_by_experts(dispatched)
    counts = mgr.tokens_per_expert.tolist()
    assert counts == [3, 0, 5, 2]
    assert out is dispatched and out_probs.ndim == 1
    assert out.shape[0] == out_probs.numel() == sum(counts)
    chunks = [chunk.float() * (i + 1) for i, chunk in enumerate(out.split(counts))]
    weighted = (torch.cat(chunks) * out_probs[:, None]).to(x.dtype)
    restored = mgr.get_restored_hidden_states_by_experts(weighted)
    assert restored is weighted
    return mgr.combine(restored)


def test_deepep_v2_expanded_nonuniform_routing_and_gradients(monkeypatch):
    td, _, base_calls = _install_fake_megatron(monkeypatch)
    mgr = _manager(td, _FakeGroup())
    x = torch.arange(15, dtype=torch.bfloat16).view(5, 3).requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    ref_probs = mgr.token_probs.detach().clone().requires_grad_()

    # Standard permute by expert, then unpermute into token/top-k slots before reducing.
    slots = torch.zeros(5, 2, 3, dtype=x.dtype)
    for expert in range(4):
        rows, choices = torch.where(mgr.token_indices == expert)
        values = ref_x[rows].float() * (expert + 1)
        slots[rows, choices] = (values * ref_probs[rows, choices, None]).to(x.dtype)
    expected = slots.sum(dim=1)
    actual = _expanded_forward(mgr, x)
    assert not base_calls
    grad = torch.arange(1, 16, dtype=x.dtype).view_as(x)
    actual.backward(grad)
    expected.backward(grad)
    for result, reference in ((actual, expected), (x.grad, ref_x.grad), (mgr.token_probs.grad, ref_probs.grad)):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_deepep_v2_expanded_shared_buffer_isolated_across_managers(monkeypatch):
    td, base_cls, _ = _install_fake_megatron(monkeypatch)
    group = _FakeGroup()
    x = torch.ones(5, 3, dtype=torch.bfloat16, requires_grad=True)
    calls = ["dispatch", "combine", "combine backward", "dispatch backward"]
    mgr = _manager(td, group, deterministic_mode=False)
    out = _expanded_forward(mgr, x)
    buf = mgr.buffer
    assert buf.deterministic is True
    out.sum().backward()
    assert buf.calls == [(op, False) for op in calls]
    assert buf.deterministic is True

    standard = _manager(td, group, expanded=False)
    assert type(standard) is base_cls
    standard.combine(standard.dispatch(x))
    assert standard.buffer is buf
    assert buf.calls[-2:] == [("standard dispatch", True), ("standard combine", True)]

    deterministic = _manager(td, group, deterministic_mode=True)
    _expanded_forward(deterministic, x).sum().backward()
    assert deterministic.buffer is buf
    assert buf.calls[-4:] == [(op, True) for op in calls]
    assert buf.deterministic is True

    # A different buffer default must also survive a deterministic manager.
    buf.deterministic = False
    _expanded_forward(deterministic, x).sum().backward()
    assert buf.calls[-4:] == [(op, True) for op in calls]
    assert buf.deterministic is False


@pytest.mark.parametrize("operation", ["dispatch", "combine", "combine backward", "dispatch backward"])
def test_deepep_v2_expanded_restores_after_failure(monkeypatch, operation):
    td, _, _ = _install_fake_megatron(monkeypatch)
    mgr = _manager(td, _FakeGroup())
    x = torch.ones(5, 3, dtype=torch.bfloat16, requires_grad=True)
    buf = mgr._get_buffer(x)
    buf.fail_on = operation
    with pytest.raises(RuntimeError, match="transport failure"):
        _expanded_forward(mgr, x).sum().backward()
    assert buf.calls[-1] == (operation, False)
    assert buf.deterministic is True


@pytest.mark.parametrize("gin", [None, "0", "1"])
def test_deepep_v2_expanded_intra_node_independent_of_gin(monkeypatch, gin):
    if gin is not None:
        monkeypatch.setenv("EP_DISABLE_GIN", gin)
    td, _, _ = _install_fake_megatron(monkeypatch, physical_domain=(1, 8))
    mgr = _manager(td, _FakeGroup(8), _relax_deepep_v2_max_tokens_per_rank=16)
    mgr.dispatch(torch.ones(5, 3, dtype=torch.bfloat16))
    assert os.getenv("EP_DISABLE_GIN") == gin
    assert mgr.buffer.calls == [("dispatch", False)]


_STATIC_BATCHES = (
    dict(
        use_dynamic_batch_size=False,
        loss_type="sft",
        qkv_format="bshd",
        micro_batch_size=1,
        seq_length=4096,
        max_tokens_per_gpu=16384,
        sft_oversize_strategy="skip",
    ),
    dict(
        use_dynamic_batch_size=False,
        loss_type="policy_loss",
        micro_batch_size=1,
        seq_length=4096,
        rollout_max_response_len=8192,
    ),
    dict(use_dynamic_batch_size=False, micro_batch_size=3, seq_length=11, context_parallel_size=4),
)


@pytest.mark.parametrize(
    ("batch", "parallel", "expected"),
    [
        (
            dict(
                use_dynamic_batch_size=True,
                loss_type="sft",
                sft_oversize_strategy="truncate_left",
                max_tokens_per_gpu=17,
                data_pad_size_multiplier=4,
            ),
            dict(tensor_model_parallel_size=2, context_parallel_size=4),
            24,
        ),
        (dict(use_dynamic_batch_size=True, loss_type="sft", max_tokens_per_gpu=64), {}, None),
        (
            dict(
                use_dynamic_batch_size=True,
                loss_type="sft",
                sft_oversize_strategy="truncate_right",
                max_tokens_per_gpu=17,
                data_pad_size_multiplier=4,
            ),
            dict(tensor_model_parallel_size=2, sequence_parallel=True),
            12,
        ),
        (
            dict(
                use_dynamic_batch_size=True,
                loss_type="dpo",
                sft_oversize_strategy="skip",
                max_tokens_per_gpu=8,
                log_probs_max_tokens_per_gpu=20,
            ),
            {},
            20,
        ),
        (dict(use_dynamic_batch_size=True, loss_type="sft", sft_oversize_strategy="skip"), {}, None),
        (
            dict(
                use_dynamic_batch_size=True,
                loss_type="sft",
                sft_oversize_strategy="skip",
                max_tokens_per_gpu=32768,
                data_pad_size_multiplier=128,
                is_vl_model=True,
            ),
            dict(context_parallel_size=8, tensor_model_parallel_size=1),
            32768,
        ),
        *((batch, {}, None) for batch in _STATIC_BATCHES),
        (
            dict(micro_batch_size=3, seq_length=11),
            dict(context_parallel_size=4, tensor_model_parallel_size=2, sequence_parallel=True),
            None,
        ),
    ],
)
def test_deepep_v2_expanded_derive_capacity(batch, parallel, expected):
    assert derive_deepep_v2_max_tokens_per_rank(SimpleNamespace(**batch), SimpleNamespace(**parallel)) == expected


@pytest.mark.parametrize(("limit", "rows"), [(786432, 49152), (1048576, 65536)])
def test_deepep_v2_expanded_dispatches_kept_long_singleton(monkeypatch, limit, rows):
    args = SimpleNamespace(
        use_dynamic_batch_size=True,
        loss_type="sft",
        sft_oversize_strategy="custom",
        sft_oversize_custom_function_path="relax.engine.sft.dataset.oversize.keep_within_sequence_limit",
        max_tokens_per_gpu=32768,
        seq_length=limit,
        data_pad_size_multiplier=4096,
        is_vl_model=True,
        qwen38_sft_mok_packing=False,
    )
    provider = SimpleNamespace(context_parallel_size=16, tensor_model_parallel_size=1)
    tokens = torch.arange(limit)
    kept = keep_within_sequence_limit(
        tokens=tokens, loss_mask=torch.ones_like(tokens), capacity=524288, idx=0, seq_length=limit
    )
    assert kept is not None and kept[0] is tokens
    capacity = derive_deepep_v2_max_tokens_per_rank(args, provider)
    assert capacity == rows
    td, _, _ = _install_fake_megatron(monkeypatch)
    mgr = _manager(td, _FakeGroup(8), _relax_deepep_v2_max_tokens_per_rank=capacity)
    mgr.token_indices = torch.tensor([[0, 1]]).expand(rows, 2)
    mgr.token_probs = torch.full((rows, 2), 0.5)
    local = kept[0].chunk(16)[0].to(torch.bfloat16).view(rows, 1)
    assert mgr.dispatch(local).shape == (2 * rows, 1)
    assert mgr.buffer.calls == [("dispatch", False)]


def test_deepep_v2_expanded_rounds_singleton_before_sequence_parallel():
    args = SimpleNamespace(
        use_dynamic_batch_size=True,
        loss_type="sft",
        sft_oversize_strategy="custom",
        sft_oversize_custom_function_path="relax.engine.sft.dataset.oversize.keep_within_sequence_limit",
        max_tokens_per_gpu=12,
        seq_length=65,
        data_pad_size_multiplier=3,
        is_vl_model=True,
        qwen38_sft_mok_packing=False,
    )
    provider = SimpleNamespace(context_parallel_size=4, tensor_model_parallel_size=2, sequence_parallel=True)
    # 65 tokens occupy 80 aligned global slots, 20 local rows, padded to 24 and split across TP2.
    assert derive_deepep_v2_max_tokens_per_rank(args, provider) == 12


@pytest.mark.parametrize(("env_cap", "derived", "expected"), [("", 12, 12), ("16", 12, 16)])
def test_deepep_v2_expanded_static_capacity(monkeypatch, env_cap, derived, expected):
    monkeypatch.setenv("DEEPEP_V2_MAX_TOKENS_PER_RANK", env_cap)
    td, _, base_calls = _install_fake_megatron(monkeypatch)
    mgr = _manager(td, _FakeGroup(2), _relax_deepep_v2_max_tokens_per_rank=derived)
    mgr.dispatch(torch.ones(5, 3, dtype=torch.bfloat16))
    assert not base_calls
    assert mgr.buffer.num_max_tokens_per_rank == expected
    with pytest.raises(ValueError, match=f"exceeding capacity {expected}"):
        mgr.dispatch(torch.ones(expected + 1, 3, dtype=torch.bfloat16))


def test_deepep_v2_expanded_explicit_capacity_for_static_batch(monkeypatch):
    # Zigzag CP pads each 11-token document to 16, giving 3 * 4 local rows.
    args = SimpleNamespace(use_dynamic_batch_size=False, micro_batch_size=3, seq_length=11, context_parallel_size=4)
    capacity = derive_deepep_v2_max_tokens_per_rank(args, SimpleNamespace())
    assert capacity is None
    monkeypatch.setenv("DEEPEP_V2_MAX_TOKENS_PER_RANK", "16")
    td, _, _ = _install_fake_megatron(monkeypatch)
    mgr = _manager(td, _FakeGroup(2), _relax_deepep_v2_max_tokens_per_rank=capacity)
    mgr.token_indices = torch.tensor([[0, 1]]).expand(12, 2)
    mgr.token_probs = torch.full((12, 2), 0.5)
    assert mgr.dispatch(torch.ones(12, 3, dtype=torch.bfloat16)).shape == (24, 3)
    assert mgr.buffer.num_max_tokens_per_rank == 16
    with pytest.raises(ValueError, match="exceeding capacity 16"):
        mgr.dispatch(torch.ones(17, 3, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "policy",
    [
        *_STATIC_BATCHES,
        dict(loss_type="dpo"),
        dict(loss_type="rm"),
        dict(
            loss_type="rm",
            sft_oversize_strategy="custom",
            sft_oversize_custom_function_path="relax.engine.sft.dataset.oversize.keep_within_sequence_limit",
            seq_length=10,
        ),
        dict(loss_type="sft", sft_oversize_strategy="skip", custom_dataset_class_path="other.dataset"),
        dict(loss_type="sft", sft_oversize_strategy="skip", context_parallel_size=4, is_vl_model=False),
        dict(loss_type="sft", sft_oversize_strategy="custom", sft_oversize_custom_function_path="other.hook"),
        dict(
            loss_type="sft",
            sft_oversize_strategy="custom",
            sft_oversize_custom_function_path="relax.engine.sft.dataset.oversize.keep_within_sequence_limit",
        ),
        dict(loss_type="policy_loss", rollout_max_context_len=4, seq_length=4),
        dict(loss_type="custom_loss"),
    ],
)
def test_deepep_v2_expanded_unbounded_ep_uses_standard_on_all_ranks(monkeypatch, policy):
    td, _, _ = _install_fake_megatron(monkeypatch)
    args = SimpleNamespace(**({"use_dynamic_batch_size": True, "max_tokens_per_gpu": 4} | policy))
    capacity = derive_deepep_v2_max_tokens_per_rank(args, SimpleNamespace())
    assert capacity is None
    for local_tokens in (2, 5):
        mgr = _manager(td, _FakeGroup(2), _relax_deepep_v2_max_tokens_per_rank=capacity)
        mgr.token_indices = mgr.token_indices[:local_tokens]
        mgr.token_probs = mgr.token_probs[:local_tokens]
        mgr.dispatch(torch.ones(local_tokens, 3, dtype=torch.bfloat16))
        assert mgr.buffer.calls == [("standard dispatch", True)]


@pytest.mark.parametrize(
    ("ep_size", "physical_domain", "dtype", "config"),
    [
        (16, (2, 8), torch.bfloat16, {}),
        (8, (2, 4), torch.bfloat16, {}),
        (8, (1, 8), torch.float32, {}),
        (8, (1, 8), torch.bfloat16, {"expert_tensor_parallel_size": 2}),
        (8, (1, 8), torch.bfloat16, {"moe_apply_probs_on_input": True}),
        (8, (1, 8), torch.bfloat16, {"fp8": "hybrid"}),
    ],
)
def test_deepep_v2_expanded_falls_back_cleanly(monkeypatch, ep_size, physical_domain, dtype, config):
    td, _, base_calls = _install_fake_megatron(monkeypatch, physical_domain=physical_domain)
    mgr = _manager(td, _FakeGroup(ep_size), _relax_deepep_v2_max_tokens_per_rank=16, **config)
    h = mgr.dispatch(torch.ones(5, 3, dtype=dtype))
    p, _ = mgr.get_permuted_hidden_states_by_experts(h)
    mgr.combine(mgr.get_restored_hidden_states_by_experts(p))
    assert base_calls == ["dispatch", "permute", "unpermute", "combine"]
    assert mgr.buffer.calls == [("standard dispatch", True), ("standard combine", True)]
    assert mgr.buffer.deterministic is True


@pytest.mark.parametrize("import_first", [True, False])
def test_deepep_v2_expanded_preserves_qwen35_warmup_identity(monkeypatch, import_first):
    monkeypatch.setenv("EP_DISABLE_GIN", "1")
    td, original, _ = _install_fake_megatron(monkeypatch, install=not import_first)
    # Load against this test's Megatron without caching its fake base class in sys.modules.
    q35 = runpy.run_module("relax.models.qwen3_5.deepep_expanded")
    td.qwen35_manager = q35["ExpandedManager"]
    assert install_deepep_v2_expanded()
    installed = td.MoEFlexTokenDispatcher.__init__
    assert install_deepep_v2_expanded() and td.MoEFlexTokenDispatcher.__init__ is installed
    assert td._DeepepV2Manager is original
    group = _FakeGroup(8)
    config = _make_config(
        _relax_qwen35_optimized=True,
        _relax_deepep_v2_expanded=True,
        moe_router_topk=8,
        num_moe_experts=256,
        use_transformer_engine_op_fuser=False,
        deterministic_mode=True,
    )
    dispatcher = td.MoEFlexTokenDispatcher(32, list(range(32)), config, SimpleNamespace(tp_ep=group))
    mgr = dispatcher._comm_manager
    assert mgr is dispatcher.original_manager
    assert type(mgr) is q35["ExpandedManager"]
    assert isinstance(mgr, td._DeepepV2Manager)
    q38 = _manager(td, group, _relax_deepep_v2_max_tokens_per_rank=16)
    assert isinstance(q38, td._DeepepV2Manager) and type(q38) is not original
    mgr.token_indices = torch.arange(8).view(1, 8)
    mgr.token_probs = torch.full((1, 8), 0.125, requires_grad=True)
    x = torch.ones(1, 2048, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(AssertionError):
        mgr.dispatch(x[:, :8])
    buf = mgr._get_buffer(x)
    buf.deterministic = False
    out, probs = mgr.get_permuted_hidden_states_by_experts(mgr.dispatch(x))
    assert mgr.handle.num_max_tokens_per_rank == q35["CAPACITY"] == 131072
    combined = mgr.combine((out * probs[:, None]).to(x.dtype))
    combined.sum().backward()
    torch.testing.assert_close(combined, x)
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    torch.testing.assert_close(mgr.token_probs.grad, torch.full_like(mgr.token_probs, 2048))
    assert buf.calls == [(op, False) for op in ("dispatch", "combine", "combine backward", "dispatch backward")]


def test_deepep_v2_expanded_preserves_dispatcher_selection(monkeypatch):
    td, original, _ = _install_fake_megatron(monkeypatch)
    groups = SimpleNamespace(tp_ep=_FakeGroup(8))
    config = _make_config(num_moe_experts=30)
    standard = td.MoEFlexTokenDispatcher(4, list(range(4)), config, groups, num_global_physical_experts=32)
    assert standard._comm_manager is standard.original_manager
    assert type(standard._comm_manager) is original
    config._relax_deepep_v2_expanded = True
    config._relax_deepep_v2_max_tokens_per_rank = 16
    expanded = td.MoEFlexTokenDispatcher(4, list(range(4)), config, groups, num_global_physical_experts=32)
    mgr = expanded._comm_manager
    assert mgr is not expanded.original_manager
    assert mgr.num_experts == 32 and mgr.router_topk == 2
    assert mgr.group is groups.tp_ep and mgr.config is config
    config.moe_flex_dispatcher_backend = "deepep"
    other = td.MoEFlexTokenDispatcher(4, list(range(4)), config, groups)
    assert other._comm_manager is other.original_manager
