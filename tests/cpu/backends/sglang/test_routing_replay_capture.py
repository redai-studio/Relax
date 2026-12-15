# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Routed-expert capture, host-cache preservation and PD completion."""

import sys
from contextlib import nullcontext
from importlib import metadata
from types import MethodType, SimpleNamespace
from typing import NamedTuple

import pytest
from packaging.version import Version


torch = pytest.importorskip("torch")
try:
    _version = metadata.version("sglang")
except metadata.PackageNotFoundError:
    pytest.skip("SGLang is not installed", allow_module_level=True)
pytestmark = pytest.mark.skipif(Version(_version) < Version("0.5.21"), reason="SGLang 0.5.21 fused R3")


@pytest.mark.parametrize("mode,dp_rank,overlap", [("decode_ragged", 1, True), ("prefill_after_decode", 0, False)])
def test_graph_routing_reaches_only_real_local_host_cache_rows(monkeypatch, mode, dp_rank, overlap):
    """Run the actual model dispatch, graph-size propagation, slicing and
    finalization.

    Graph launch/model arithmetic are CPU doubles; DP ranks have distinct
    routes and padded cache slot zero is a live sentinel that must not be
    overwritten.
    """
    from sglang.srt.layers import dp_attention
    from sglang.srt.model_executor import model_runner
    from sglang.srt.model_executor.runner import prefill_cuda_graph_runner
    from sglang.srt.state_capturer import routed_experts

    graph = mode not in {"eager", "split"}
    decode_mode = mode.startswith("decode")
    stride = 8 if mode == "decode_ragged" else 12 if decode_mode else 16 if graph else 4
    real_counts = [6, 5] if mode == "decode_ragged" else [9, 6] if decode_mode else [3, 2]
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_cuda_graph=lambda: decode_mode,
            is_decode=lambda: decode_mode,
            is_split_prefill=lambda: mode == "split",
            is_extend=lambda **_: mode.startswith("prefill"),
            is_target_verify=lambda: False,
        ),
        global_num_tokens_cpu=[stride, stride],
        out_cache_loc=torch.tensor(list(range(5, 5 + real_counts[dp_rank])) + [0] * (stride - real_counts[dp_rank])),
        out_cache_loc_virtual=None,
        token_indices_to_pool=None,
        apply_deprecated_skip_attn_backend_init=lambda *_: None,
        post_forward_mlp_sync_batch=lambda *_: None,
        spec_info=SimpleNamespace(num_tokens_per_req=3, num_tokens_for_logprob_per_req=3) if decode_mode else None,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    init_metadata = ForwardBatch.init_mlp_sync_metadata
    coordinated = mode in {"decode_coordinated", "decode_ragged"}
    counts = real_counts if coordinated else [3, 2]
    init_metadata(
        batch,
        SimpleNamespace(
            dp_spec_prefill_coordination_applied=coordinated,
            global_num_tokens=counts,
            global_num_tokens_for_logprob=counts,
            can_run_decode_cuda_graph=True,
            can_run_dp_draft_cuda_graph=True,
        ),
        "cpu",
    )
    # The original counts remain request counts for uncoordinated spec decode;
    # capture needs the expanded token counts even after buffer padding.
    assert batch.original_global_num_tokens_cpu == counts
    batch.global_num_tokens_cpu = [stride, stride]
    monkeypatch.setattr(dp_attention, "dp_slot_in", lambda _: dp_rank)
    monkeypatch.setattr(routed_experts, "is_dp_attention_enabled", lambda: True)
    monkeypatch.setattr(routed_experts, "_is_scattered_a2a_backend", lambda: False)
    routes = torch.cat([torch.full((stride, 2, 2), value, dtype=torch.int32) for value in (11, 29)])
    capturer = object.__new__(routed_experts.RoutedExpertsCapturer)
    capturer.topk_size = 2
    capturer.stage_start_layer, capturer.stage_end_layer = 0, 2
    capturer.is_pipelined = False
    capturer.device_cache = SimpleNamespace(buffer=routes)
    capturer.host_cache = SimpleNamespace(buffer=torch.full((32, 2, 2), -7, dtype=torch.int32))
    indexer_calls = []
    boundaries = {
        "has_forward_context": lambda: True,
        "get_forward_context": lambda: None,
        "forward_context": lambda *_, **__: nullcontext(),
        "get_model": lambda: SimpleNamespace(override=lambda **_: nullcontext()),
        "get_global_dwdp_manager": lambda: None,
        "_prefill_cuda_graph_allows_context_parallel": lambda *_: True,
        "device_timer_ctx": lambda *_: nullcontext(),
        "profile_range": lambda *_: nullcontext(),
        "build_step_span_name": lambda *_, **__: "test",
        "get_global_expert_distribution_recorder": lambda: SimpleNamespace(
            with_forward_pass=lambda *_: nullcontext({})
        ),
        "get_global_experts_capturer": lambda: capturer,
        "get_global_indexer_capturer": lambda: SimpleNamespace(on_forward_end=lambda **kw: indexer_calls.append(kw)),
        "get_schedule": lambda: SimpleNamespace(disable_overlap_schedule=not overlap),
        "get_exec": lambda: SimpleNamespace(moe=SimpleNamespace(elastic_ep_backend=None)),
        "dumper": SimpleNamespace(may_enable=False),
    }
    for name, value in boundaries.items():
        monkeypatch.setattr(model_runner, name, value)
    monkeypatch.setattr(model_runner.KvWeightVersionRecord, "maybe_capture", lambda **_: None)
    monkeypatch.setattr(prefill_cuda_graph_runner, "maybe_publish_prefill_shared_read_done", lambda *_: None)
    # Exercise PrefillCudaGraphRunner.execute itself; only backend launch and
    # padded batch creation are replaced, so stale/missing replay sizes fail.
    prefill = SimpleNamespace(
        _validate_capture_hidden_mode=lambda *_: None,
        backend=SimpleNamespace(replay_session=nullcontext),
        load_batch=lambda *_, **__: (SimpleNamespace(input_ids=torch.zeros(stride)), None),
        model_context=nullcontext,
        _wait_for_layer_loads=lambda: None,
        raw_num_tokens=real_counts[dp_rank],
        _shape_key=lambda *_: SimpleNamespace(variant_label=None),
        model_runner=None,
        device_module=None,
        enable_cp_bcg_capture=False,
        _uses_eager_prefill_tail=lambda: False,
        _execute_tc_piecewise=lambda *_, **__: "logits",
        _finalize_execute_output=lambda output: output,
        can_run_graph=lambda _: True,
    )
    prefill.execute = MethodType(prefill_cuda_graph_runner.PrefillCudaGraphRunner.execute, prefill)
    decode = SimpleNamespace(
        can_run_graph=lambda _: True,
        execute=lambda *_, **__: "logits",
        captured_req_width=3,
        ragged_verify_mode=mode == "decode_ragged",
        _replay_graph_key=SimpleNamespace(size=stride),
    )
    if mode != "prefill_first":
        decode.bs = 4
    runner = SimpleNamespace(
        device="cuda",
        model=SimpleNamespace(shared_experts_config=None),
        uocr_greedy_graph=None,
        _reset_new_request_rows=lambda: None,
        decode_cuda_graph_runner=decode,
        prefill_cuda_graph_runner=prefill,
        hisparse_coordinator=None,
        _prepare_eager_forward_batch=lambda *_: None,
        _maybe_execute_deferred_mamba_cow_and_clear=lambda *_: None,
        forward_split_prefill=lambda *_, **__: "logits",
        _extend_forward_kwargs=lambda *_: {},
        eager_runner=SimpleNamespace(execute=lambda *_, **__: "logits"),
        pp_group=SimpleNamespace(is_last_rank=True),
        device_timer=None,
        forward_pass_id=0,
        msprobe_debugger=None,
        is_draft_worker=False,
        canary_manager=None,
        enable_elastic_ep=False,
        eplb_manager=None,
    )
    runner._forward_raw = MethodType(model_runner.ModelRunner._forward_raw, runner)
    result = model_runner.ModelRunner.forward(runner, batch)
    if overlap:
        result.routed_experts_output.map_device_tensors(lambda tensor: tensor.cpu())
        result.routed_experts_output.finalize()
    expected = torch.full_like(capturer.host_cache.buffer, -7)
    expected[batch.out_cache_loc[: real_counts[dp_rank]]] = 11 if dp_rank == 0 else 29
    torch.testing.assert_close(capturer.host_cache.buffer, expected)
    assert indexer_calls[0]["cuda_graph_batch"] == (stride if graph else None)
    assert result.can_run_graph == graph


@pytest.mark.parametrize("backend,mode", [("mxint4", "enabled"), ("bf16", "enabled")])
def test_fused_kernel_routes_reach_native_cache(monkeypatch, backend, mode):
    tokens, topk, layer_id = 3, 2, 1
    cache = SimpleNamespace(buffer=torch.full((tokens, 2, topk), -7, dtype=torch.int32))
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w4a4_mxint4_moe as mxint4,
    )
    from sglang.srt.state_capturer import routed_experts
    from sglang.srt.state_capturer.base import BaseDeviceCache

    events = []

    def publish(*, layer_id, topk_indices):
        events.append("capture")
        BaseDeviceCache.capture(cache, layer_id, topk_indices)

    capturer = None if mode == "disabled" else SimpleNamespace(capture=publish)
    monkeypatch.setattr(routed_experts, "get_global_experts_capturer", lambda: capturer)
    monkeypatch.setattr(TopKOutputChecker, "format_is_standard", lambda _: False)
    monkeypatch.setattr(TopKOutputChecker, "format_is_bypassed", lambda _: True)
    expected = torch.tensor([[5, 2], [3, 7], [6, 1]], dtype=torch.int16)
    x = torch.randn(tokens, 4, dtype=torch.bfloat16)

    def kernel(**kwargs):
        events.append("kernel")
        output = kwargs["routing_replay_out"]
        if mode in {"disabled", "draft"}:
            assert output is None
        else:
            assert output.shape == (tokens, topk)
            assert output.dtype == torch.int16 and output.is_contiguous()
            output.copy_(expected)
        if mode == "kernel_error":
            raise RuntimeError("kernel failed")
        if "output" in kwargs:
            kwargs["output"].copy_(x + 1)
        return x + 1

    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", SimpleNamespace(trtllm_bf16_moe=kernel))
    config = SimpleNamespace(
        top_k=topk,
        correction_bias=None,
        num_expert_group=1,
        topk_group=1,
        allow_routed_experts_capture=mode != "draft",
        renormalize=True,
    )
    dispatch = SimpleNamespace(hidden_states=x, topk_output=SimpleNamespace(router_logits=x, topk_config=config))
    runner = SimpleNamespace(
        is_gated=True,
        moe_ep_rank=0,
        num_local_experts=8,
        num_experts=8,
        layer_id=layer_id,
        routed_scaling_factor=1.0,
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        intermediate_size_per_partition=128,
        activation="silu",
        num_fused_shared_experts=0,
        routing_method_type=0,
    )
    module = mxint4 if backend == "mxint4" else flashinfer_trtllm
    monkeypatch.setattr(module, "use_symmetric_memory", lambda *_, **__: nullcontext())
    monkeypatch.setattr(module, "get_parallel", lambda: SimpleNamespace(tp_group=None))
    monkeypatch.setattr(module, "is_allocation_symmetric", lambda: False)
    if backend == "mxint4":
        monkeypatch.setattr(mxint4, "trtllm_mxint4_block_scale_moe", kernel, raising=False)
        function = mxint4.CompressedTensorsMxInt4MoE.apply_weights
        layer = SimpleNamespace(
            layer_id=layer_id,
            routing_method_type=0,
            w13_weight_packed=None,
            w13_weight_scale=None,
            w2_weight_packed=None,
            w2_weight_scale=None,
        )

        def run():
            return function(SimpleNamespace(moe_runner_config=runner, moe_ep_rank=0), layer, dispatch)
    else:
        monkeypatch.setattr(flashinfer_trtllm, "get_activation_type", lambda *_, **__: 0)
        function = flashinfer_trtllm.fused_experts_none_to_flashinfer_trtllm_bf16
        quant = SimpleNamespace(gemm1_weights=None, gemm2_weights=None, global_num_experts=8, local_expert_offset=0)

        def run():
            return function(dispatch, quant, runner)

    if mode == "kernel_error":
        with pytest.raises(RuntimeError, match="kernel failed"):
            run()
        assert events == ["kernel"]
    else:
        result = run()
        torch.testing.assert_close(result.hidden_states, x + 1)
        assert events == (["kernel", "capture"] if mode == "enabled" else ["kernel"])
    torch.testing.assert_close(cache.buffer[:, 0], torch.full((tokens, topk), -7, dtype=torch.int32))
    torch.testing.assert_close(
        cache.buffer[:, layer_id],
        expected.to(torch.int32) if mode == "enabled" else torch.full((tokens, topk), -7, dtype=torch.int32),
    )


def make_cache():
    from sglang.srt.state_capturer.routed_experts_host_cache import RoutedExpertsHostCache

    source = torch.arange(16 * 2 * 3, dtype=torch.int32).reshape(16, 2, 3)
    return RoutedExpertsHostCache(8, source), source


@pytest.mark.parametrize("host,device", [([5, 2], [7, 3])])
def test_routes_survive_host_backup_and_different_device_slots(host, device):
    cache, source = make_cache()
    host, device = torch.tensor(host), torch.tensor(device)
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


@pytest.mark.parametrize("backend", ["cpu_tensor"])
def test_retraction_restores_routes_after_request_mapping_changes(backend, monkeypatch):
    class Backup(NamedTuple):
        routed_experts: object = None

    _, source = make_cache()
    resources = SimpleNamespace(experts_capturer=SimpleNamespace(host_cache=SimpleNamespace(buffer=source)))
    from sglang.srt.mem_cache import common

    monkeypatch.setattr(common, "get_resources", lambda: resources)
    allocator = SimpleNamespace(state=None, get_kvcache=lambda: None)
    req = SimpleNamespace(seqlen=3, kv=SimpleNamespace(req_pool_idx=0, retraction_backup=None))
    pool = SimpleNamespace(req_to_token=torch.tensor([[3, 7, 0]]))
    req.offload_kv_cache = lambda *_: setattr(req.kv, "retraction_backup", Backup())
    req.load_kv_cache = lambda *_: setattr(req.kv, "retraction_backup", None)
    tree = SimpleNamespace(backup_kv_cache=lambda _: Backup(), restore_kv_cache=lambda *_: None)
    expected = source[torch.tensor([3, 7])].clone()
    assert common.backup_kv_cache(req, tree, pool, allocator, backend)
    source.fill_(-999)
    pool.req_to_token[0, :2] = torch.tensor([9, 2])
    common.restore_kv_cache(req, tree, pool, allocator, backend)
    torch.testing.assert_close(source[torch.tensor([9, 2])], expected)
    assert req.kv.retraction_backup is None


@pytest.mark.parametrize("mode,expected", [("prefill", True), ("decode", False)])
def test_storage_only_prefixes_recompute_when_routes_are_required(mode, expected, monkeypatch):
    from sglang.srt.mem_cache import unified_radix_cache

    monkeypatch.setattr(unified_radix_cache, "get_resources", lambda: SimpleNamespace(experts_capturer=object()))
    monkeypatch.setattr(unified_radix_cache, "get_disagg", lambda: SimpleNamespace(disaggregation_mode=mode))
    assert unified_radix_cache.UnifiedRadixCache._needs_cached_routed_experts() is expected
