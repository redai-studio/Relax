# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU behavioral tests for Qwen3.8/Qwen4 expanded DeepEP v2 manager."""

from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


class _FakeGroup:
    def __init__(self, world_size: int = 8):
        self._size = world_size

    def size(self) -> int:
        return self._size


class _FakeElasticBuffer:
    def __init__(self, num_max_tokens_per_rank: int, physical_domain: tuple[int, int] = (1, 8)):
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.deterministic = True
        self._physical_domain = physical_domain
        self.dispatch_calls: list[dict] = []
        self.combine_calls: list[dict] = []

    def get_physical_domain_size(self) -> tuple[int, int]:
        return self._physical_domain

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
        num_sms=None,
        **kwargs,
    ):
        self.dispatch_calls.append(
            {
                "do_expand": do_expand,
                "num_max_tokens_per_rank": num_max_tokens_per_rank,
                "num_sms": num_sms,
                "handle": handle,
            }
        )
        if handle is not None:
            # Combine backward calls buffer.dispatch(grad, handle=..., do_expand=True)
            return x * 2.0, None, None, None, None
        out_handle = SimpleNamespace(
            num_sms=num_sms,
            num_recv_tokens_per_expert_list=[x.shape[0], 0],
            do_expand=do_expand,
        )
        out_probs = topk_weights.reshape(-1) if topk_weights is not None else None
        return x * 3.0, None, out_probs, out_handle, None

    def combine(self, x, handle, *, topk_weights=None, num_sms=None, **kwargs):
        self.combine_calls.append({"num_sms": num_sms, "has_weights": topk_weights is not None})
        if topk_weights is not None:
            # Dispatch backward calls buffer.combine(dx, handle, topk_weights=dp)
            return x * 3.0, topk_weights.reshape(x.shape[0], -1), None
        return x * 2.0, None, None


def _install_fake_megatron(monkeypatch, *, physical_domain: tuple[int, int] = (1, 8)):
    base_calls: list[str] = []
    created_buffers: list[_FakeElasticBuffer] = []

    class _BaseDeepepV2Manager:
        def __init__(self, group, num_local_experts, router_topk, num_experts, config):
            self.group = group
            self.num_local_experts = num_local_experts
            self.router_topk = router_topk
            self.num_experts = num_experts
            self.config = config
            self.num_sms = getattr(config, "moe_flex_dispatcher_num_sms", 64)
            configured = os.getenv("DEEPEP_V2_MAX_TOKENS_PER_RANK")
            self.max_tokens_per_rank = int(configured) if configured else None
            if self.max_tokens_per_rank is not None and self.max_tokens_per_rank <= 0:
                raise ValueError("DEEPEP_V2_MAX_TOKENS_PER_RANK must be positive")
            self.buffer = None
            self.handle = None
            self.token_indices = None
            self.token_probs = None
            self.tokens_per_expert = None

        def _get_buffer(self, hidden_states):
            base_calls.append("_get_buffer")
            return self.buffer

        def dispatch(self, hidden_states, async_finish=False, allocate_on_comm_stream=False):
            base_calls.append("dispatch")
            return hidden_states + 1.0

        def get_permuted_hidden_states_by_experts(self, hidden_states):
            base_calls.append("permute")
            return hidden_states, self.token_probs

        def get_restored_hidden_states_by_experts(self, hidden_states):
            base_calls.append("unpermute")
            return hidden_states

        def combine(self, hidden_states, async_finish=False, allocate_on_comm_stream=False):
            base_calls.append("combine")
            return hidden_states - 1.0

    def _get_elastic_buffer(group, num_max_tokens_per_rank, hidden, num_topk):
        buf = _FakeElasticBuffer(num_max_tokens_per_rank, physical_domain=physical_domain)
        created_buffers.append(buf)
        return buf

    fa_mod = ModuleType("megatron.core.transformer.moe.fused_a2a")
    fa_mod.HAVE_DEEP_EP_V2 = True
    fa_mod.get_elastic_buffer = _get_elastic_buffer

    td_mod = ModuleType("megatron.core.transformer.moe.token_dispatcher")
    td_mod._DeepepV2Manager = _BaseDeepepV2Manager

    moe_pkg = ModuleType("megatron.core.transformer.moe")
    moe_pkg.fused_a2a = fa_mod
    moe_pkg.token_dispatcher = td_mod

    transformer_pkg = ModuleType("megatron.core.transformer")
    transformer_pkg.moe = moe_pkg
    core_pkg = ModuleType("megatron.core")
    core_pkg.transformer = transformer_pkg
    megatron_pkg = ModuleType("megatron")
    megatron_pkg.core = core_pkg

    for name, mod in (
        ("megatron", megatron_pkg),
        ("megatron.core", core_pkg),
        ("megatron.core.transformer", transformer_pkg),
        ("megatron.core.transformer.moe", moe_pkg),
        ("megatron.core.transformer.moe.fused_a2a", fa_mod),
        ("megatron.core.transformer.moe.token_dispatcher", td_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return td_mod, _BaseDeepepV2Manager, created_buffers, base_calls


def _make_config(**overrides):
    defaults = dict(
        fp8=None,
        fp4=None,
        moe_router_padding_for_quantization=False,
        moe_combine_in_fp32=False,
        moe_apply_probs_on_input=False,
        moe_expert_capacity_factor=None,
        moe_router_dtype="fp32",
        moe_flex_dispatcher_num_sms=64,
        deterministic_mode=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_deepep_v2_expanded_default_off_and_no_global_gin_mutation(monkeypatch):
    from relax.models.qwen3_8.ops.moe_deepep_v2_expanded import install_deepep_v2_expanded

    td_mod, base_cls, _, _ = _install_fake_megatron(monkeypatch)
    monkeypatch.delenv("RELAX_QWEN38_DEEPEP_V2_EXPANDED", raising=False)
    monkeypatch.delenv("EP_DISABLE_GIN", raising=False)

    assert install_deepep_v2_expanded() is False
    assert td_mod._DeepepV2Manager is base_cls
    assert "EP_DISABLE_GIN" not in os.environ

    monkeypatch.setenv("RELAX_QWEN38_DEEPEP_V2_EXPANDED", "1")
    monkeypatch.setenv("DEEPEP_V2_MAX_TOKENS_PER_RANK", "")
    assert install_deepep_v2_expanded() is True
    assert td_mod._DeepepV2Manager is not base_cls
    assert "EP_DISABLE_GIN" not in os.environ


@pytest.mark.parametrize(
    ("env_det", "cfg_det", "expected_det"),
    [
        (None, False, False),
        ("0", False, False),
        ("1", False, True),
        (None, True, True),
        ("0", True, True),
    ],
)
def test_deepep_v2_expanded_manager_dispatch_combine_and_determinism(
    monkeypatch, env_det: str | None, cfg_det: bool, expected_det: bool
):
    from relax.models.qwen3_8.ops import moe_deepep_v2_expanded as mod

    td_mod, _, created_buffers, base_calls = _install_fake_megatron(monkeypatch)
    monkeypatch.setenv("RELAX_QWEN38_DEEPEP_V2_EXPANDED", "1")
    monkeypatch.setenv("DEEPEP_V2_MAX_TOKENS_PER_RANK", "16")
    if env_det is None:
        monkeypatch.delenv("RELAX_QWEN38_DEEPEP_V2_DETERMINISTIC", raising=False)
    else:
        monkeypatch.setenv("RELAX_QWEN38_DEEPEP_V2_DETERMINISTIC", env_det)

    def _forbid_all_reduce(*_args, **_kwargs):
        pytest.fail("Configured DEEPEP_V2_MAX_TOKENS_PER_RANK must not trigger per-step all_reduce")

    monkeypatch.setattr(mod.dist, "all_reduce", _forbid_all_reduce)
    assert mod.install_deepep_v2_expanded() is True

    mgr = td_mod._DeepepV2Manager(
        _FakeGroup(8),
        num_local_experts=2,
        router_topk=2,
        num_experts=16,
        config=_make_config(deterministic_mode=cfg_det),
    )
    x = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
    probs = torch.rand(4, 2, dtype=torch.float32, requires_grad=True)
    mgr.token_indices = torch.zeros(4, 2, dtype=torch.int64)
    mgr.token_probs = probs

    dispatched = mgr.dispatch(x)
    permuted, permuted_probs = mgr.get_permuted_hidden_states_by_experts(dispatched)
    restored = mgr.get_restored_hidden_states_by_experts(permuted)
    combined = mgr.combine(restored)

    assert not base_calls
    assert len(created_buffers) == 1
    buf = created_buffers[0]
    assert buf.num_max_tokens_per_rank == 16
    assert buf.deterministic is expected_det
    assert buf.dispatch_calls == [{"do_expand": True, "num_max_tokens_per_rank": 16, "num_sms": 64, "handle": None}]
    assert buf.combine_calls == [{"num_sms": 64, "has_weights": False}]
    assert permuted is dispatched
    assert permuted_probs.ndim == 1
    assert restored is permuted
    assert mgr.tokens_per_expert.tolist() == [4, 0]
    torch.testing.assert_close(combined, x * 6.0, rtol=0.0, atol=0.0)

    (combined.float().sum() + permuted_probs.sum()).backward()
    assert x.grad is not None and probs.grad is not None
    torch.testing.assert_close(x.grad, torch.full_like(x, 6.0), rtol=0.0, atol=0.0)
    torch.testing.assert_close(probs.grad, torch.ones_like(probs), rtol=0.0, atol=0.0)
    assert len(buf.dispatch_calls) == 2 and buf.dispatch_calls[1]["do_expand"] is True
    assert len(buf.combine_calls) == 2 and buf.combine_calls[1]["has_weights"] is True


def test_deepep_v2_expanded_unset_capacity_syncs_across_ep_without_131072_cap(monkeypatch):
    from relax.models.qwen3_8.ops import moe_deepep_v2_expanded as mod

    td_mod, _, created_buffers, _ = _install_fake_megatron(monkeypatch)
    monkeypatch.setenv("RELAX_QWEN38_DEEPEP_V2_EXPANDED", "1")
    monkeypatch.setenv("DEEPEP_V2_MAX_TOKENS_PER_RANK", "")

    peer_max = 150000
    all_reduce_calls = 0

    def _fake_all_reduce(tensor, op=None, group=None):
        nonlocal all_reduce_calls
        all_reduce_calls += 1
        assert op == mod.dist.ReduceOp.MAX
        tensor.fill_(max(int(tensor.item()), peer_max))

    monkeypatch.setattr(mod.dist, "all_reduce", _fake_all_reduce)
    assert mod.install_deepep_v2_expanded() is True

    mgr = td_mod._DeepepV2Manager(
        _FakeGroup(8), num_local_experts=2, router_topk=2, num_experts=16, config=_make_config()
    )
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    mgr.token_indices = torch.zeros(4, 2, dtype=torch.int64)
    mgr.token_probs = torch.rand(4, 2, dtype=torch.float32)

    mgr.dispatch(x)
    assert all_reduce_calls == 1
    assert created_buffers[0].num_max_tokens_per_rank == 150000
    assert created_buffers[0].dispatch_calls[0]["num_max_tokens_per_rank"] == 150000


def test_deepep_v2_expanded_configured_capacity_rejects_overflow(monkeypatch):
    from relax.models.qwen3_8.ops import moe_deepep_v2_expanded as mod

    td_mod, _, _, _ = _install_fake_megatron(monkeypatch)
    monkeypatch.setenv("RELAX_QWEN38_DEEPEP_V2_EXPANDED", "1")
    monkeypatch.setenv("DEEPEP_V2_MAX_TOKENS_PER_RANK", "2")
    assert mod.install_deepep_v2_expanded() is True

    mgr = td_mod._DeepepV2Manager(
        _FakeGroup(8), num_local_experts=2, router_topk=2, num_experts=16, config=_make_config()
    )
    mgr.token_indices = torch.zeros(4, 2, dtype=torch.int64)
    mgr.token_probs = torch.rand(4, 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="DEEPEP_V2_MAX_TOKENS_PER_RANK=2"):
        mgr.dispatch(torch.randn(4, 8, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    ("ep_size", "physical_domain", "dtype"),
    [
        (16, (2, 8), torch.bfloat16),
        (8, (2, 4), torch.bfloat16),
        (8, (1, 8), torch.float32),
    ],
    ids=["ep16_multinode", "cross_node_ep8", "non_bf16"],
)
def test_deepep_v2_expanded_falls_back_cleanly(monkeypatch, ep_size: int, physical_domain: tuple[int, int], dtype):
    from relax.models.qwen3_8.ops import moe_deepep_v2_expanded as mod

    td_mod, _, created_buffers, base_calls = _install_fake_megatron(monkeypatch, physical_domain=physical_domain)
    monkeypatch.setenv("RELAX_QWEN38_DEEPEP_V2_EXPANDED", "1")
    monkeypatch.setenv("DEEPEP_V2_MAX_TOKENS_PER_RANK", "16")
    assert mod.install_deepep_v2_expanded() is True

    mgr = td_mod._DeepepV2Manager(
        _FakeGroup(ep_size),
        num_local_experts=2,
        router_topk=2,
        num_experts=ep_size * 2,
        config=_make_config(),
    )
    mgr.token_indices = torch.zeros(4, 2, dtype=torch.int64)
    mgr.token_probs = torch.rand(4, 2, dtype=torch.float32)
    x = torch.randn(4, 8, dtype=dtype)

    h = mgr.dispatch(x)
    p, _ = mgr.get_permuted_hidden_states_by_experts(h)
    r = mgr.get_restored_hidden_states_by_experts(p)
    mgr.combine(r)

    assert base_calls == ["dispatch", "permute", "unpermute", "combine"]
    for buf in created_buffers:
        assert buf.dispatch_calls == []
        assert buf.deterministic is True


def test_deepep_v2_expanded_combine_replay_works_without_qsa_cp_and_isolates_inplace_add(monkeypatch):
    """Verify `_Qwen38ExpandedCombine` replays when QSA_CP=0 and clones cached
    output so downstream in-place `+= shared_output` cannot corrupt replay."""
    from relax.models.qwen3_8 import qsa_cp
    from relax.models.qwen3_8.ops.moe_deepep_v2_expanded import _Qwen38ExpandedCombine

    calls: list[str] = []

    class _FakeBuffer:
        def combine(self, x, handle, num_sms=None, **kwargs):
            calls.append("combine")
            return x * 2.0, None, None

        def dispatch(self, grad, handle=None, do_expand=True, num_sms=None, **kwargs):
            calls.append("dispatch_bwd")
            return grad * 2.0, None, None, None, None

    handle = SimpleNamespace(num_sms=64)
    buf = _FakeBuffer()

    # 1. Without replay enabled, combine executes directly every call.
    monkeypatch.setenv("RELAX_QWEN38_QSA_CP", "0")
    monkeypatch.setenv("RELAX_QWEN38_QSA_RECOMPUTE_REPLAY", "0")
    x = torch.randn(4, 8, requires_grad=True)
    y = _Qwen38ExpandedCombine.apply(buf, x, handle, False, False)
    torch.testing.assert_close(y, x * 2.0, rtol=0.0, atol=0.0)
    assert calls == ["combine"]
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2.0), rtol=0.0, atol=0.0)
    assert calls == ["combine", "dispatch_bwd"]

    # 2. With QSA_CP=0 and RECOMPUTE_REPLAY=1, replay still engages and
    #    in-place mutation on the first output must not pollute the replay output.
    cached: dict[str, tuple[torch.Tensor]] = {}

    def _fake_replay_output(kind, owner, build):
        if kind not in cached:
            cached[kind] = build()
        return cached[kind]

    monkeypatch.setenv("RELAX_QWEN38_QSA_CP", "0")
    monkeypatch.setenv("RELAX_QWEN38_QSA_RECOMPUTE_REPLAY", "1")
    monkeypatch.setattr(qsa_cp, "replay_output", _fake_replay_output, raising=False)
    calls.clear()
    x1 = torch.ones(4, 8, requires_grad=True)
    y1 = _Qwen38ExpandedCombine.apply(buf, x1, handle, False, False)
    # Simulate MoEFlexTokenDispatcher.combine_postprocess: hidden_states += shared_output
    with torch.no_grad():
        y1.add_(10.0)
    y2 = _Qwen38ExpandedCombine.apply(buf, x1, handle, False, False)
    torch.testing.assert_close(y2, torch.full_like(x1, 2.0), rtol=0.0, atol=0.0)
    assert calls == ["combine"]
    y2.sum().backward()
    torch.testing.assert_close(x1.grad, torch.full_like(x1, 2.0), rtol=0.0, atol=0.0)
    assert calls == ["combine", "dispatch_bwd"]
