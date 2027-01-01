# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Routed-expert capture, host-cache preservation and PD completion."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
from sglang.srt.runtime_context import get_flags, get_parallel, get_resources
from sglang.srt.state_capturer.routed_experts_host_cache import RoutedExpertsHostCache


if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.state_capturer.routed_experts import RoutedExpertsCapturer


def test_capture_excludes_padding_without_changing_dispatch() -> None:
    from sglang.srt.layers.moe import topk

    captured = []
    capturer = SimpleNamespace(needs_topk_indices=True, capture=lambda **kwargs: captured.append(kwargs))
    config = topk.TopKConfig(top_k=2)
    ids = torch.tensor([[2, 3], [0, 1], [0, 0]], dtype=torch.int32)
    original = ids.clone()
    with get_resources().override(experts_capturer=capturer):
        topk.capture_routed_experts_if_allowed(config, 2, ids, torch.tensor(2))
        assert len(captured) == 1 and captured[0]["layer_id"] == 2
        expected = original.clone()
        expected[-1] = -1
        torch.testing.assert_close(captured[0]["topk_indices"], expected)
        torch.testing.assert_close(ids, original)
        config.allow_routed_experts_capture = False
        topk.capture_routed_experts_if_allowed(config, 2, ids, torch.tensor(2))
        assert len(captured) == 1


def _capturer(rows: torch.Tensor) -> RoutedExpertsCapturer:
    from sglang.srt.state_capturer.routed_experts import RoutedExpertsCapturer

    # Supply small CPU buffers without starting a scheduler or allocating pinned memory.
    capturer = RoutedExpertsCapturer.__new__(RoutedExpertsCapturer)
    capturer.is_pipelined = False
    capturer.topk_size = 2
    capturer.stage_start_layer = 0
    capturer.stage_end_layer = rows.shape[1]
    capturer.device_cache = SimpleNamespace(buffer=rows)
    capturer.host_cache = SimpleNamespace(buffer=torch.full((32, rows.shape[1], 2), -7, dtype=torch.int32))
    return capturer


def test_glm_loop_capture_preserves_second_pass_at_host_writeback(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.srt.runtime_context import get_context
    from sglang.srt.state_capturer import base, routed_experts

    from relax.models.glm_loop.sglang.cache import _init_capture

    # Three physical layers, one repeated. Keep the KV allocation at three.
    text = SimpleNamespace(num_hidden_layers=3, loop_layers=1, num_experts_per_tok=2)
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type="glm_loop"), hf_text_config=text)
    monkeypatch.setitem(base.ALLOC_MEMORY_FUNCS, "cpu", lambda shape, dtype, **_: torch.empty(shape, dtype=dtype))
    monkeypatch.setattr(routed_experts, "is_scheduler_io_rank", lambda: True)
    cls = routed_experts.RoutedExpertsCapturer
    capturer = cls.__new__(cls)
    with get_context().override_server_args(chunked_prefill_size=2):
        _init_capture(cls.__init__, capturer, model, 4, 2, 0, stage_start_layer=0, stage_end_layer=3, device="cpu")
        routes = torch.tensor([[2, 5], [4, 3], [7, 1], [5, 6]], dtype=torch.int32)
        for layer, ids in enumerate(routes):
            capturer.capture(layer, ids[None])
        batch = SimpleNamespace(out_cache_loc=torch.tensor([2]), out_cache_loc_virtual=None)
        capturer.on_forward_end(batch, True, 1)
    torch.testing.assert_close(capturer.host_cache.buffer[2], routes)
    assert text.num_hidden_layers == 3


def test_dp_local_routing_reads_from_buffer_start(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.srt.state_capturer import routed_experts

    monkeypatch.setattr(routed_experts, "is_moe_input_scattered_across_dp_ranks", lambda: True)
    monkeypatch.setattr(
        routed_experts, "get_dp_local_slice_cpu", lambda *_: pytest.fail("DP-local routing must not offset by DP rank")
    )
    rows = torch.arange(12, dtype=torch.int32).reshape(4, 1, 3)
    batch = SimpleNamespace(out_cache_loc=torch.tensor([3, 2]))
    with get_flags().dp.override(enabled=True):
        torch.testing.assert_close(_capturer(rows)._get_local_slice(batch, True, 2), rows[:2, :, :2])


def _graph_runner(decode: bool, stride: int, local_count: int) -> ModelRunner:
    """Use the real runner dispatch and prefill execute without loading model weights or launching graphs."""
    from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    logits = LogitsProcessorOutput(next_token_logits=torch.zeros(stride, 1))
    prefill = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
    prefill.can_run_graph = lambda _: True
    prefill.capture_hidden_mode = CaptureHiddenMode.NULL
    prefill.backend = SimpleNamespace(replay_session=nullcontext)
    prefill.model_context = nullcontext
    prefill.raw_num_tokens = local_count
    prefill._capture_chunked_prefix = False
    prefill.device_module = None
    prefill.enable_cp_bcg_capture = False
    prefill.prefill_backend_name = Backend.TC_PIECEWISE
    prefill._is_full_backend = False
    prefill._execute_tc_piecewise = lambda *_, **__: logits
    prefill.load_batch = lambda *_: (SimpleNamespace(input_ids=torch.zeros(stride)), SharedReadEnds.UNKNOWN)

    runner = ModelRunner.__new__(ModelRunner)
    prefill.model_runner = runner
    runner.spec_algorithm = SpeculativeAlgorithm.NONE
    runner.device = "cpu"
    # The stale decode size of 4 * 3 must not replace either replay stride.
    runner.decode_cuda_graph_runner = SimpleNamespace(
        can_run_graph=lambda _: True,
        execute=lambda *_, **__: logits,
        captured_req_width=3,
        bs=4,
        ragged_verify_mode=decode,
        _replay_graph_key=SimpleNamespace(size=stride),
    )
    runner.prefill_cuda_graph_runner = prefill
    runner.hisparse_coordinator = None
    runner.uocr_greedy_graph = None
    runner.req_to_token_pool = SimpleNamespace(holds_state_slots=False)
    runner.token_to_kv_pool_allocator = None
    runner.attn_backend = None
    runner.model = SimpleNamespace(shared_experts_config=None)
    runner._prepare_eager_forward_batch = lambda *_: None
    runner.pp_group = SimpleNamespace(is_last_rank=True)
    runner.support_pp = False
    runner.is_generation = True
    runner.device_timer = None
    runner.forward_pass_id = 0
    runner.msprobe_debugger = None
    runner.is_draft_worker = False
    runner.canary_manager = None
    runner.enable_elastic_ep = False
    runner.eplb_manager = None
    runner.server_args = SimpleNamespace(enable_prefill_weight_versions=False)
    return runner


@pytest.mark.parametrize("mode,dp_rank,overlap", [("decode_ragged", 1, True), ("prefill_after_decode", 0, False)])
def test_graph_routing_reaches_only_real_local_host_cache_rows(
    monkeypatch: pytest.MonkeyPatch, mode: str, dp_rank: int, overlap: bool
) -> None:
    """Exercise dispatch, replay size propagation and host readback with CPU stand-ins for graph launches."""
    from sglang.srt.model_executor import model_runner
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
    from sglang.srt.state_capturer import routed_experts

    decode = mode == "decode_ragged"
    stride = 8 if decode else 16
    counts = [6, 5] if decode else [3, 2]
    local_count = counts[dp_rank]
    slots = torch.arange(5, 5 + local_count)
    # Slot zero is live. Padding must never write to it.
    batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        batch_size=local_count,
        input_ids=torch.zeros(stride, dtype=torch.long),
        req_pool_indices=torch.arange(local_count),
        seq_lens=torch.ones(local_count, dtype=torch.int32),
        seq_lens_sum=local_count,
        out_cache_loc=torch.cat([slots, torch.zeros(stride - local_count, dtype=torch.long)]),
        spec_info=SimpleNamespace(num_tokens_per_req=3, num_tokens_for_logprob_per_req=3) if decode else None,
    )
    batch.init_mlp_sync_metadata(
        SimpleNamespace(
            dp_spec_prefill_coordination_applied=decode,
            global_num_tokens=counts,
            global_num_tokens_for_logprob=counts,
            can_run_decode_cuda_graph=True,
            can_run_dp_draft_cuda_graph=True,
        ),
        "cpu",
    )
    assert batch.original_global_num_tokens_cpu == counts
    batch.global_num_tokens_cpu = [stride, stride]
    routes = torch.cat([torch.full((stride, 2, 2), value, dtype=torch.int32) for value in (11, 29)])
    capturer = _capturer(routes)
    indexer_calls = []
    indexer = SimpleNamespace(on_forward_end=lambda **kw: indexer_calls.append(kw))
    monkeypatch.setattr(routed_experts, "is_moe_input_scattered_across_dp_ranks", lambda: False)
    monkeypatch.setattr(model_runner, "get_schedule", lambda: SimpleNamespace(disable_overlap_schedule=not overlap))
    monkeypatch.setattr(
        model_runner, "get_exec", lambda: SimpleNamespace(moe=SimpleNamespace(elastic_ep_backend=None))
    )
    monkeypatch.setattr(model_runner, "get_model", lambda: SimpleNamespace(override=lambda **_: nullcontext()))
    monkeypatch.setattr(model_runner, "get_cp_strategy", lambda: None)

    runner = _graph_runner(decode, stride, local_count)
    with (
        get_flags().dp.override(enabled=True),
        get_parallel().override(attn_dp_size=2, attn_dp_rank=dp_rank),
        get_resources().override(
            experts_capturer=capturer, indexer_capturer=indexer, expert_distribution_recorder=None
        ),
    ):
        result = runner.forward(batch)
    if overlap:
        # The next forward can reuse both buffers before the overlap copy finishes.
        routes.fill_(-1)
        batch.out_cache_loc.zero_()
        result.routed_experts_output.map_device_tensors(lambda tensor: tensor.cpu())
        result.routed_experts_output.finalize()
    expected = torch.full_like(capturer.host_cache.buffer, -7)
    expected[slots] = 11 if dp_rank == 0 else 29
    torch.testing.assert_close(capturer.host_cache.buffer, expected)
    assert indexer_calls[0]["cuda_graph_batch"] == stride
    assert result.can_run_graph


def test_fused_replay_skips_autotune_and_resumes_for_real_tokens() -> None:
    from sglang.srt.layers.logits_processor import autotune_dummy_run_mode
    from sglang.srt.layers.moe.topk import TopKConfig
    from sglang.srt.state_capturer.base import BaseDeviceCache
    from sglang.srt.state_capturer.routed_experts import capture_fused_routed_experts

    cache = BaseDeviceCache(max_batch_size=3, num_layers=1, topk_size=2, device="cpu", name="routes")
    config = TopKConfig(top_k=2)
    cache.buffer.fill_(-1)
    with get_resources().override(experts_capturer=cache):
        # FlashInfer may profile four rows on a three-token dummy forward.
        with (
            autotune_dummy_run_mode(run_lm_head=False),
            capture_fused_routed_experts(config, 0, 3, torch.device("cpu")) as routes,
        ):
            assert routes is None
        assert torch.equal(cache.buffer, torch.full_like(cache.buffer, -1))

        expected = torch.tensor([[0, 7], [4, 5], [3, 1]], dtype=torch.int32)
        with capture_fused_routed_experts(config, 0, 3, torch.device("cpu")) as routes:
            routes.copy_(expected)
        torch.testing.assert_close(cache.buffer[:, 0], expected)


def _route_rows() -> torch.Tensor:
    return torch.arange(16 * 2 * 3, dtype=torch.int32).reshape(16, 2, 3)


def test_routes_survive_host_backup_and_different_device_slots() -> None:
    source = _route_rows()
    cache = RoutedExpertsHostCache(8, source)
    host, device = torch.tensor([5, 2]), torch.tensor([7, 3])
    expected = source[device].clone()
    cache.backup(source, host, device)
    source.fill_(-999)  # KV slots have since been reused by another request.
    destination = torch.tensor([9, 2])
    cache.restore(source, host, destination)
    torch.testing.assert_close(source[destination], expected)
    assert cache.covers(host)
    assert not cache.covers(torch.tensor([0, 6]))
    assert (source[0] == -999).all()
    cache.invalidate(host[:1])
    assert not cache.covers(host)
    cache.backup(source, host, destination)
    cache.reset()
    assert not cache.covers(host)


@pytest.mark.parametrize("owner", [True, False])
def test_retraction_restores_routes_after_request_mapping_changes(owner: bool) -> None:
    from sglang.srt.mem_cache.common import RetractionBackup, backup_kv_cache, restore_kv_cache

    source = _route_rows()
    cache = SimpleNamespace(buffer=source) if owner else None
    req = SimpleNamespace(seqlen=3, kv=SimpleNamespace(req_pool_idx=0, retraction_backup=None))
    pool = SimpleNamespace(req_to_token=torch.tensor([[3, 7, 0]]))
    req.offload_kv_cache = lambda *_: setattr(req.kv, "retraction_backup", RetractionBackup())
    req.load_kv_cache = lambda *_: setattr(req.kv, "retraction_backup", None)
    expected = source[torch.tensor([3, 7])].clone()
    allocator = SimpleNamespace(state=None, get_kvcache=lambda: None)
    with get_resources().override(experts_capturer=SimpleNamespace(host_cache=cache)):
        assert backup_kv_cache(req, None, pool, allocator, "cpu_tensor")
        assert (req.kv.retraction_backup.routed_experts is not None) == owner
        source.fill_(-999)
        pool.req_to_token[0, :2] = torch.tensor([9, 2])
        restore_kv_cache(req, None, pool, allocator, "cpu_tensor")
    torch.testing.assert_close(source[torch.tensor([9, 2])], expected if owner else torch.full_like(expected, -999))
    assert req.kv.retraction_backup is None


@pytest.mark.parametrize("mode,expected", [("prefill", True), ("decode", False)])
def test_storage_only_prefixes_recompute_when_routes_are_required(
    monkeypatch: pytest.MonkeyPatch, mode: str, expected: bool
) -> None:
    from sglang.srt.mem_cache import unified_radix_cache

    monkeypatch.setattr(unified_radix_cache, "get_disagg", lambda: SimpleNamespace(disaggregation_mode=mode))
    with get_resources().override(experts_capturer=object()):
        assert unified_radix_cache.UnifiedRadixCache._needs_cached_routed_experts() is expected


def test_hicache_route_coverage_agrees_across_scheduler_ranks() -> None:
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    host = torch.tensor([2, 5])
    device = torch.tensor([3, 7])
    destination = torch.tensor([9, 0])
    for owner in (True, False):
        source = _route_rows()
        cache = SimpleNamespace(buffer=source) if owner else None
        anchor = SimpleNamespace(host_pool=SimpleNamespace(logical_size=8))
        tree = UnifiedRadixCache.__new__(UnifiedRadixCache)
        tree.cache_controller = SimpleNamespace(mem_pool_host=SimpleNamespace(anchor_entry=anchor))
        tree._host_routed_experts = None
        expected = source[device].clone()
        with get_resources().override(experts_capturer=SimpleNamespace(host_cache=cache)):
            tree._backup_routed_experts(None, host, device)
            routes = tree._host_routed_experts
            assert (routes.buffer is not None) == owner
            assert routes.covers(host)
            assert not routes.covers(torch.tensor([1, 2]))
            source.fill_(-1)
            tree._restore_routed_experts(None, host, destination)
        torch.testing.assert_close(source[destination], expected if owner else torch.full_like(expected, -1))
        routes.invalidate(host[:1])
        assert not routes.covers(host)
        assert routes.covers(host[1:])
        routes.reset()
        assert not routes.covers(host[1:])
