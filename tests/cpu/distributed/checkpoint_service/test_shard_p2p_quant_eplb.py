# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Core CPU unit tests for Shard P2P online FP8/MXFP4 quantization, zero-
fallback layouts, and dynamic EPLB."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.weight_conversion.processors.quantizer_fp8 import (
    resolve_fp8_block_quant_policy,
    should_fp8_quantize_param,
)
from relax.backends.sglang import native_expert_layout
from relax.backends.sglang.shard_p2p_loader import (
    _handle_zero_params,
    control,
    describe_target_regions_with_rejections,
    deserialize_target_regions,
    encode_command,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ColocateShardP2PDriver
from relax.distributed.checkpoint_service.backends.shard_p2p.common import (
    shard_p2p_admission_reason,
    shard_p2p_quantization_supported,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.layout import TensorRegion
from relax.distributed.checkpoint_service.backends.shard_p2p.quant_kernels import (
    quantize_fp8_blockwise,
    quantize_mxfp4_e2m1,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import (
    SourceRegionSpec,
    build_slot_schedule,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.staging import execute_schedule_cpu_sim
from relax.distributed.checkpoint_service.backends.shard_p2p.topology import EndpointIdentity
from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import _expand_quantized_items


def _base_args(**overrides) -> SimpleNamespace:
    defaults = dict(
        use_shard_p2p_weight_sync=True,
        colocate=True,
        fully_async=False,
        hybrid=False,
        rollout_external=False,
        megatron_to_hf_mode="bridge",
        use_megatron_fsdp=False,
        sglang_speculative_algorithm=None,
        sglang_enable_dp_attention=False,
        sglang_pp_size=1,
        sglang_pipeline_parallel_size=1,
        enable_mtp_training=False,
        fp8=None,
        fp8_recipe=None,
        sglang_fp8_gemm_runner_backend="auto",
        sglang_moe_runner_backend="auto",
        sglang_moe_a2a_backend="none",
        sglang_dtype="bfloat16",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _raw_desc(
    hf: str,
    src: str,
    gshape: list[int],
    shape: list[int],
    *,
    off: list[int] | None = None,
    soff: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    return {
        "hf": hf,
        "source": src,
        "global_shape": gshape,
        "offset": off or [0, 0],
        "shape": shape,
        "storage_offset": soff,
        "stride": shape[1],
        "dtype": str(dtype),
        "itemsize": dtype.itemsize,
    }


def _append_expanded(
    src_rank: int,
    expanded: list[dict],
    src_regions: list[SourceRegionSpec],
    candidate_specs: dict[str, dict],
) -> None:
    for it in expanded:
        candidate_specs.setdefault(it["hf"], {"shape": list(it["global_shape"]), "dtype": it["dtype"]})
        src_regions.append(
            SourceRegionSpec(
                source_rank=src_rank,
                source_param=it["source"],
                logical_param=it["hf"],
                region=TensorRegion.from_descriptor(it, itemsize=it["itemsize"]),
                dtype=it["dtype"],
                quant_mode=it.get("quant_mode"),
            )
        )


def _install_fake_sglang_classes(monkeypatch: pytest.MonkeyPatch):
    """Install minimal SGLang linear/MoE/parameter stubs under the module paths
    checked by ``tp_shard_layout`` and ``shard_p2p_loader``."""
    linear_mod = types.ModuleType("sglang.srt.layers.linear")
    vocab_mod = types.ModuleType("sglang.srt.layers.vocab_parallel_embedding")
    param_mod = types.ModuleType("sglang.srt.layers.parameter")

    class ModelWeightParameter(torch.nn.Parameter):
        pass

    class BlockQuantScaleParameter(torch.nn.Parameter):
        pass

    class PackedvLLMParameter(torch.nn.Parameter):
        pass

    class UnquantizedLinearMethod:
        pass

    class UnquantizedEmbeddingMethod:
        pass

    class Fp8LinearMethod:
        def __init__(self, block_size=(128, 128)):
            self.block_quant = True
            self.use_mxfp8 = self.convert_mxfp8_to_block = self.block_fp8_as_mxfp8 = self.use_marlin = False
            self.weight_block_size = list(block_size)

    def _init_linear_params(mod, out_rows: int, in_cols: int, *, fp8_bs=None, use_v2: bool = False):
        loader = mod.weight_loader_v2 if use_v2 else mod.weight_loader
        if fp8_bs is not None:
            bm, bn = fp8_bs
            mod.quant_method = Fp8LinearMethod(fp8_bs)
            mod.weight = ModelWeightParameter(
                torch.zeros((out_rows, in_cols), dtype=torch.float8_e4m3fn), requires_grad=False
            )
            mod.weight_scale_inv = BlockQuantScaleParameter(
                torch.zeros(((out_rows + bm - 1) // bm, (in_cols + bn - 1) // bn), dtype=torch.float32),
                requires_grad=False,
            )
            for p in (mod.weight, mod.weight_scale_inv):
                p.input_dim, p.output_dim, p.weight_loader = 1, 0, loader
        else:
            mod.quant_method = UnquantizedLinearMethod()
            mod.weight = torch.nn.Parameter(
                torch.zeros((out_rows, in_cols), dtype=torch.bfloat16), requires_grad=False
            )
            mod.weight.input_dim, mod.weight.output_dim, mod.weight.weight_loader = 1, 0, loader

    class _BaseLinear(torch.nn.Module):
        def weight_loader(self, param, loaded_weight, shard_id=None):
            return None

        def weight_loader_v2(self, param, loaded_weight, shard_id=None):
            return None

    class ReplicatedLinear(_BaseLinear):
        def __init__(self, out_f: int, in_f: int, *, fp8_bs=None):
            super().__init__()
            self.tp_rank, self.tp_size = 0, 1
            _init_linear_params(self, out_f, in_f, fp8_bs=fp8_bs, use_v2=False)

    class ColumnParallelLinear(_BaseLinear):
        def __init__(self, out_f: int, in_f: int, tp_rank: int, tp_size: int, *, fp8_bs=None):
            super().__init__()
            self.tp_rank, self.tp_size = tp_rank, tp_size
            self.output_size_per_partition, self.input_size_per_partition = out_f // tp_size, in_f
            _init_linear_params(self, out_f // tp_size, in_f, fp8_bs=fp8_bs, use_v2=fp8_bs is not None)

    class RowParallelLinear(_BaseLinear):
        def __init__(self, out_f: int, in_f: int, tp_rank: int, tp_size: int, *, fp8_bs=None):
            super().__init__()
            self.tp_rank, self.tp_size = tp_rank, tp_size
            self.output_size_per_partition, self.input_size_per_partition = out_f, in_f // tp_size
            _init_linear_params(self, out_f, in_f // tp_size, fp8_bs=fp8_bs, use_v2=fp8_bs is not None)

    class MergedColumnParallelLinear(_BaseLinear):
        def __init__(self, output_sizes: list[int], in_f: int, tp_rank: int, tp_size: int, *, fp8_bs=None):
            super().__init__()
            self.tp_rank, self.tp_size = tp_rank, tp_size
            self.output_sizes = list(output_sizes)
            self.output_partition_sizes = [s // tp_size for s in output_sizes]
            _init_linear_params(self, sum(self.output_partition_sizes), in_f, fp8_bs=fp8_bs, use_v2=fp8_bs is not None)

    class VocabParallelEmbedding(torch.nn.Module):
        def __init__(self, vocab: int, dim: int, tp_rank: int, tp_size: int):
            super().__init__()
            self.tp_rank, self.tp_size = tp_rank, tp_size
            self.org_vocab_size = self.num_embeddings = vocab
            local_v = vocab // tp_size
            self.shard_indices = SimpleNamespace(
                org_vocab_start_index=tp_rank * local_v, org_vocab_end_index=(tp_rank + 1) * local_v
            )
            self.quant_method = UnquantizedEmbeddingMethod()
            self.weight = torch.nn.Parameter(torch.zeros((local_v, dim), dtype=torch.bfloat16), requires_grad=False)
            self.weight.output_dim, self.weight.weight_loader = 0, self.weight_loader

        def weight_loader(self, param, loaded_weight):
            return None

    class ParallelLMHead(VocabParallelEmbedding):
        pass

    class FusedMoE(torch.nn.Module):
        def __init__(
            self, layer_id: int, num_global: int, local_map: dict[int, int], quant_method, moe_tp_rank=0, moe_tp_size=1
        ):
            super().__init__()
            self.layer_id = layer_id
            self._num_global_routed = num_global
            self._local_map = dict(local_map)
            self.quant_method = quant_method
            self.moe_tp_rank, self.moe_tp_size = moe_tp_rank, moe_tp_size
            self.moe_runner_config = SimpleNamespace(is_gated=True)

        def _map_global_expert_id_to_local_expert_id(self, global_id: int) -> int:
            return self._local_map.get(global_id, -1)

    class UnquantizedFusedMoEMethod:
        load_up_proj_weight_first = False

    class Fp8MoEMethod:
        block_quant = True
        is_fp4_expert = use_mxfp8 = use_marlin = use_aiter_and_is_supported = load_up_proj_weight_first = False

    class Mxfp4MoEMethod:
        load_up_proj_weight_first = False

        def restore_weights_before_loading(self, layer):
            pristine = getattr(layer, "_mxfp4_pristine_params", None)
            if pristine is None or layer._mxfp4_loading:
                return
            for name, param in pristine.items():
                if name in layer._mxfp4_bias_values:
                    param.copy_(layer._mxfp4_bias_values[name])
                else:
                    param.fill_(127 if "scale" in name else 0)
                layer.register_parameter(name, param)
            layer._mxfp4_loading = True

    for cls in (ModelWeightParameter, BlockQuantScaleParameter, PackedvLLMParameter):
        cls.__module__ = "sglang.srt.layers.parameter"
        setattr(param_mod, cls.__name__, cls)
    for cls in (ReplicatedLinear, ColumnParallelLinear, RowParallelLinear, MergedColumnParallelLinear):
        cls.__module__ = "sglang.srt.layers.linear"
        setattr(linear_mod, cls.__name__, cls)
    for cls in (VocabParallelEmbedding, ParallelLMHead):
        cls.__module__ = "sglang.srt.layers.vocab_parallel_embedding"
        setattr(vocab_mod, cls.__name__, cls)

    monkeypatch.setitem(sys.modules, "sglang.srt.layers.parameter", param_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.linear", linear_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.vocab_parallel_embedding", vocab_mod)
    return SimpleNamespace(
        PackedvLLMParameter=PackedvLLMParameter,
        ReplicatedLinear=ReplicatedLinear,
        ColumnParallelLinear=ColumnParallelLinear,
        RowParallelLinear=RowParallelLinear,
        MergedColumnParallelLinear=MergedColumnParallelLinear,
        VocabParallelEmbedding=VocabParallelEmbedding,
        ParallelLMHead=ParallelLMHead,
        FusedMoE=FusedMoE,
        UnquantizedFusedMoEMethod=UnquantizedFusedMoEMethod,
        Fp8MoEMethod=Fp8MoEMethod,
        Mxfp4MoEMethod=Mxfp4MoEMethod,
    )


def test_quantization_admission_and_fp8_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    import relax.backends.megatron.weight_conversion.processors.quantizer_fp8 as qfp8

    monkeypatch.setattr(qfp8, "should_deepgemm_weight_requant_ue8m0", lambda **_: False)
    args = _base_args()
    fp8_cfg = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}

    assert shard_p2p_quantization_supported(args, fp8_cfg) is True
    assert shard_p2p_admission_reason(args, quantization_config=fp8_cfg, accelerator_type="cuda") is None
    assert resolve_fp8_block_quant_policy(args, fp8_cfg) == ((128, 128), None)

    # Unsupported per-tensor FP8 and non-MXFP4 compressed-tensors stay rejected
    assert shard_p2p_quantization_supported(args, {"quant_method": "fp8", "activation_scheme": "dynamic"}) is False
    assert (
        shard_p2p_quantization_supported(
            args, {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
        )
        is True
    )
    assert (
        shard_p2p_quantization_supported(args, {"quant_method": "compressed-tensors", "format": "pack-quantized"})
        is False
    )

    # Blackwell packed int32 UE8M0 receiver falls back cleanly unless runner uses triton
    monkeypatch.setattr(qfp8, "should_deepgemm_weight_requant_ue8m0", lambda **_: True)
    assert resolve_fp8_block_quant_policy(args, fp8_cfg) is None
    triton_args = _base_args(sglang_fp8_gemm_runner_backend="triton", sglang_moe_runner_backend="triton")
    assert resolve_fp8_block_quant_policy(triton_args, fp8_cfg) == ((128, 128), None)

    # Allowlist & ignore-list parity
    assert should_fp8_quantize_param(
        "module.module.decoder.layers.0.inner_layer.mlp.experts.linear_fc1.weight0",
        "layers.0.ffn.experts.0.w1.weight",
        fp8_cfg,
    )
    assert not should_fp8_quantize_param(
        "module.module.decoder.layers.0.self_attention.linear_o_group_proj", "layers.0.attn.wo_a.weight", fp8_cfg
    )
    ignore_cfg = dict(fp8_cfg, modules_to_not_convert=["lm_head"])
    assert should_fp8_quantize_param("any", "model.layers.0.self_attn.o_proj.weight", ignore_cfg)
    assert not should_fp8_quantize_param("any", "lm_head.weight", ignore_cfg)

    # UE8M0 amax clamp matches SGLang's 1e-4 floor (2**ceil(log2(1e-4 / 448)) == 2**-22)
    _, s_ue = quantize_fp8_blockwise(torch.full((128, 128), 1e-6, dtype=torch.bfloat16), 128, 128, use_ue8m0=True)
    assert torch.equal(s_ue, torch.full((1, 1), 2.0**-22, dtype=torch.float32))


def test_fp8_blockwise_linear_dsv4_and_moe_e2e(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bit-exact FP8 CPU sim across vLLM param subclasses (`weight_loader_v2`),
    fused DSV4 `wqkv_a`, Column/Row/Merged linear layers, and `Fp8MoEMethod`
    routed experts, plus alignment and unsafe-layout rejection guards."""
    stubs = _install_fake_sglang_classes(monkeypatch)
    monkeypatch.setattr("relax.backends.sglang.shard_p2p_loader.static_expert_layout", lambda: (stubs.FusedMoE, None))

    actors = [EndpointIdentity(r, "a0", "boot-a", r) for r in (0, 1)]
    rollouts = [EndpointIdentity(r, "r0", "boot-r", r, replica_id=0, tp_rank=r) for r in (0, 1)]

    torch.manual_seed(7)
    wqa, wkv = torch.randn((128, 256), dtype=torch.bfloat16), torch.randn((128, 256), dtype=torch.bfloat16)
    wqb, wob = torch.randn((512, 128), dtype=torch.bfloat16), torch.randn((256, 512), dtype=torch.bfloat16)
    full_gate, full_up = torch.randn((256, 256), dtype=torch.bfloat16), torch.randn((256, 256), dtype=torch.bfloat16)
    exp_w1 = [torch.randn((256, 256), dtype=torch.bfloat16) for _ in range(2)]
    exp_w3 = [torch.randn((256, 256), dtype=torch.bfloat16) for _ in range(2)]
    exp_w2 = [torch.randn((256, 256), dtype=torch.bfloat16) for _ in range(2)]

    fp8_cfg = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    fp8_policy = ((128, 128), None)
    actor_weights: dict[int, dict[str, torch.Tensor]] = {0: {}, 1: {}}
    quant_recipes_by_src: dict[int, dict] = {0: {}, 1: {}}
    src_regions: list[SourceRegionSpec] = []
    candidate_specs: dict[str, dict] = {}

    def _add(rank: int, mname: str, tensor: torch.Tensor, raw_items: list[dict]) -> None:
        actor_weights[rank][mname] = tensor
        exp, recs = _expand_quantized_items(
            mname, tensor, raw_items, is_mxfp4_expert=False, quantization_config=fp8_cfg, fp8_policy=fp8_policy
        )
        assert exp and recs
        quant_recipes_by_src[rank].update(recs)
        _append_expanded(rank, exp, src_regions, candidate_specs)

    # Replicated / TP1 attention weights owned by rank 0 (fused wqkv_a + TP2 target wq_b/wo_b)
    for mname, hf, t in (
        ("module.module.decoder.layers.0.self_attention.linear_q_down_proj.weight", "layers.0.attn.wq_a.weight", wqa),
        ("module.module.decoder.layers.0.self_attention.linear_kv_proj.weight", "layers.0.attn.wkv.weight", wkv),
        ("module.module.decoder.layers.0.self_attention.linear_q_up_proj.weight", "layers.0.attn.wq_b.weight", wqb),
        ("module.module.decoder.layers.0.self_attention.linear_proj.weight", "layers.0.attn.wo_b.weight", wob),
    ):
        _add(0, mname, t, [_raw_desc(hf, mname, list(t.shape), list(t.shape))])

    # TP2 shared_experts FC1 + EP2 routed experts across ranks 0 and 1
    fc1_name = "module.module.decoder.layers.0.mlp.shared_experts.linear_fc1.weight"
    for r in (0, 1):
        fc1_t = torch.cat([full_gate[r * 128 : (r + 1) * 128], full_up[r * 128 : (r + 1) * 128]], dim=0).contiguous()
        _add(
            r,
            fc1_name,
            fc1_t,
            [
                _raw_desc("layers.0.ffn.shared_experts.w1.weight", fc1_name, [256, 256], [128, 256], off=[r * 128, 0]),
                _raw_desc(
                    "layers.0.ffn.shared_experts.w3.weight",
                    fc1_name,
                    [256, 256],
                    [128, 256],
                    off=[r * 128, 0],
                    soff=128 * 256,
                ),
            ],
        )
        e1_name = f"module.module.decoder.layers.0.mlp.experts.linear_fc1.weight{r}"
        e1_t = torch.cat([exp_w1[r], exp_w3[r]], dim=0).contiguous()
        _add(
            r,
            e1_name,
            e1_t,
            [
                _raw_desc(f"layers.0.ffn.experts.{r}.w1.weight", e1_name, [256, 256], [256, 256]),
                _raw_desc(f"layers.0.ffn.experts.{r}.w3.weight", e1_name, [256, 256], [256, 256], soff=256 * 256),
            ],
        )
        e2_name = f"module.module.decoder.layers.0.mlp.experts.linear_fc2.weight{r}"
        _add(
            r, e2_name, exp_w2[r], [_raw_desc(f"layers.0.ffn.experts.{r}.w2.weight", e2_name, [256, 256], [256, 256])]
        )

    # Misaligned non-last FP8 shard must fall back atomically
    bad_exp, bad_recs = _expand_quantized_items(
        fc1_name,
        actor_weights[0][fc1_name][:64],
        [_raw_desc("layers.0.ffn.shared_experts.w1.weight", fc1_name, [256, 256], [64, 256])],
        is_mxfp4_expert=False,
        quantization_config=fp8_cfg,
        fp8_policy=fp8_policy,
    )
    assert bad_exp == [] and bad_recs == {}

    class DeepseekV4ForCausalLM(torch.nn.Module):
        num_fused_shared_experts = 0
        wo_a_fp8 = False

        @staticmethod
        def remap_weight_name_to_dpsk_hf_format(name: str) -> str:
            if name.startswith("layers."):
                name = "model." + name
            return (
                name.replace(".attn.", ".self_attn.")
                .replace(".ffn.", ".mlp.")
                .replace(".w1.", ".gate_proj.")
                .replace(".w2.", ".down_proj.")
                .replace(".w3.", ".up_proj.")
            )

        def __init__(self, tp_r: int, tp_sz: int = 2):
            super().__init__()
            attn = torch.nn.Module()
            attn.fuse_wqa_wkv, attn.q_lora_rank, attn.head_dim = True, 128, 128
            attn.wqkv_a = stubs.ReplicatedLinear(256, 256, fp8_bs=(128, 128))
            attn.wq_b = stubs.ColumnParallelLinear(512, 128, tp_r, tp_sz, fp8_bs=(128, 128))
            attn.wo_b = stubs.RowParallelLinear(256, 512, tp_r, tp_sz, fp8_bs=(128, 128))
            shared = torch.nn.Module()
            shared.gate_up_proj = stubs.MergedColumnParallelLinear([256, 256], 256, tp_r, tp_sz, fp8_bs=(128, 128))
            ex = stubs.FusedMoE(0, 2, {0: 0, 1: 1}, stubs.Fp8MoEMethod(), moe_tp_rank=tp_r, moe_tp_size=tp_sz)
            ex.w13_weight = torch.nn.Parameter(
                torch.zeros((2, 256, 256), dtype=torch.float8_e4m3fn), requires_grad=False
            )
            ex.w13_weight_scale_inv = torch.nn.Parameter(
                torch.zeros((2, 2, 2), dtype=torch.float32), requires_grad=False
            )
            ex.w2_weight = torch.nn.Parameter(
                torch.zeros((2, 256, 256 // tp_sz), dtype=torch.float8_e4m3fn), requires_grad=False
            )
            ex.w2_weight_scale_inv = torch.nn.Parameter(
                torch.zeros((2, 2, 2 // tp_sz), dtype=torch.float32), requires_grad=False
            )
            mlp = torch.nn.Module()
            mlp.shared_experts, mlp.experts = shared, ex
            layer = torch.nn.Module()
            layer.self_attn, layer.mlp = attn, mlp
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([layer])

    DeepseekV4ForCausalLM.__module__ = "sglang.srt.models.deepseek_v4"
    models = {r: DeepseekV4ForCausalLM(r) for r in (0, 1)}
    replies = []
    for r in (0, 1):
        regs, rejs = describe_target_regions_with_rejections(
            models[r], r, candidate_specs, valid_tp_pairs={(r, 2), (0, 1)}
        )
        assert rejs == []
        replies.append({"rollout_rank": r, "target_regions": regs})

    sched = build_slot_schedule(
        actors,
        rollouts,
        src_regions,
        deserialize_target_regions(replies),
        slot_bytes=512 * 1024,
        all_logical_params=sorted(candidate_specs),
        enable_host_ipc_relay=True,
    )
    assert sched.fallback_logical_params == frozenset()
    execute_schedule_cpu_sim(
        sched.slots_by_src,
        actor_weights,
        {r: dict(models[r].named_parameters()) for r in (0, 1)},
        slot_bytes=512 * 1024,
        quant_recipes_by_src=quant_recipes_by_src,
    )

    q_wqa, s_wqa = quantize_fp8_blockwise(wqa, 128, 128)
    q_wkv, s_wkv = quantize_fp8_blockwise(wkv, 128, 128)
    q_wqb, s_wqb = quantize_fp8_blockwise(wqb, 128, 128)
    q_wob, s_wob = quantize_fp8_blockwise(wob, 128, 128)
    q_g, s_g = quantize_fp8_blockwise(full_gate, 128, 128)
    q_u, s_u = quantize_fp8_blockwise(full_up, 128, 128)
    for r in (0, 1):
        attn = models[r].model.layers[0].self_attn
        assert torch.equal(attn.wqkv_a.weight.view(torch.uint8), torch.cat([q_wqa, q_wkv], dim=0).view(torch.uint8))
        assert torch.equal(attn.wqkv_a.weight_scale_inv, torch.cat([s_wqa, s_wkv], dim=0))
        assert torch.equal(attn.wq_b.weight.view(torch.uint8), q_wqb[r * 256 : (r + 1) * 256].view(torch.uint8))
        assert torch.equal(attn.wq_b.weight_scale_inv, s_wqb[r * 2 : (r + 1) * 2])
        assert torch.equal(attn.wo_b.weight.view(torch.uint8), q_wob[:, r * 256 : (r + 1) * 256].view(torch.uint8))
        assert torch.equal(attn.wo_b.weight_scale_inv, s_wob[:, r * 2 : (r + 1) * 2])
        se = models[r].model.layers[0].mlp.shared_experts.gate_up_proj
        assert torch.equal(
            se.weight.view(torch.uint8),
            torch.cat([q_g[r * 128 : (r + 1) * 128], q_u[r * 128 : (r + 1) * 128]], dim=0).view(torch.uint8),
        )
        assert torch.equal(se.weight_scale_inv, torch.cat([s_g[r : r + 1], s_u[r : r + 1]], dim=0))
        ex = models[r].model.layers[0].mlp.experts
        for e in (0, 1):
            qw1, qs1 = quantize_fp8_blockwise(exp_w1[e], 128, 128)
            qw3, qs3 = quantize_fp8_blockwise(exp_w3[e], 128, 128)
            qw2, qs2 = quantize_fp8_blockwise(exp_w2[e], 128, 128)
            assert torch.equal(
                ex.w13_weight[e].view(torch.uint8),
                torch.cat([qw1[r * 128 : (r + 1) * 128], qw3[r * 128 : (r + 1) * 128]], dim=0).view(torch.uint8),
            )
            assert torch.equal(ex.w13_weight_scale_inv[e], torch.cat([qs1[r : r + 1], qs3[r : r + 1]], dim=0))
            assert torch.equal(ex.w2_weight[e].view(torch.uint8), qw2[:, r * 128 : (r + 1) * 128].view(torch.uint8))
            assert torch.equal(ex.w2_weight_scale_inv[e], qs2[:, r : r + 1])

    # Unsafe FP8 guards stay rejected: PackedvLLMParameter, format_ue8m0, aiter_bpreshuffled, unaligned wqkv_a
    bad = DeepseekV4ForCausalLM(tp_r=0, tp_sz=1)
    bad.model.layers[0].self_attn.wq_b.weight = stubs.PackedvLLMParameter(
        bad.model.layers[0].self_attn.wq_b.weight.data, requires_grad=False
    )
    bad.model.layers[0].self_attn.wq_b.weight.weight_loader = bad.model.layers[0].self_attn.wq_b.weight_loader_v2
    bad.model.layers[0].self_attn.wo_b.weight_scale_inv.format_ue8m0 = True
    bad.model.layers[0].mlp.shared_experts.gate_up_proj.aiter_bpreshuffled = True
    bad.model.layers[0].self_attn.q_lora_rank = 64
    _, bad_rej = describe_target_regions_with_rejections(bad, 0, candidate_specs, valid_tp_pairs={(0, 1)})
    assert {
        "layers.0.attn.wq_b.weight",
        "layers.0.attn.wo_b.weight_scale_inv",
        "layers.0.ffn.shared_experts.w1.weight",
        "layers.0.attn.wq_a.weight_scale_inv",
    }.issubset(bad_rej)

    # BF16 DSV4 fused wqkv_a on ReplicatedLinear must retain slice support (not misclassified as ReplicatedCopy)
    bf16_dsv4 = DeepseekV4ForCausalLM(tp_r=0, tp_sz=1)
    bf16_dsv4.model.layers[0].self_attn.wqkv_a = stubs.ReplicatedLinear(256, 256, fp8_bs=None)
    bf16_specs = {
        "layers.0.attn.wq_a.weight": {"shape": [128, 256], "dtype": str(torch.bfloat16)},
        "layers.0.attn.wkv.weight": {"shape": [128, 256], "dtype": str(torch.bfloat16)},
    }
    bf16_regs, bf16_rej = describe_target_regions_with_rejections(bf16_dsv4, 0, bf16_specs, valid_tp_pairs={(0, 1)})
    assert bf16_rej == [] and {r["hf"] for r in bf16_regs} == set(bf16_specs)

    # Bounded cross-slot quant cache reuses 1x quantization across slots and respects byte cap
    from relax.distributed.checkpoint_service.backends.shard_p2p import quant_kernels as qk
    from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
        _BoundedQuantCache,
        load_source_chunk_into_buffer,
    )

    q_calls = 0
    real_mat = qk.materialize_quantized_pair

    def _counting_mat(*a, **kw):
        nonlocal q_calls
        q_calls += 1
        return real_mat(*a, **kw)

    monkeypatch.setattr(qk, "materialize_quantized_pair", _counting_mat)
    wq_slots = build_slot_schedule(
        [actors[0]],
        rollouts,
        [s for s in src_regions if s.logical_param.startswith("layers.0.attn.wq_b.")],
        [t for t in deserialize_target_regions(replies) if t.logical_param.startswith("layers.0.attn.wq_b.")],
        slot_bytes=16384,
    ).slots_by_src[0]
    assert len(wq_slots) >= 2
    qcache = _BoundedQuantCache(max_bytes=65536)
    quses: dict[tuple[int, str, str, str], int] = {}
    for sl in wq_slots:
        for pn, _, _, _ in sl.source_chunk.param_slices:
            rec = quant_recipes_by_src[0][pn]
            pk = (int(sl.wave_id), rec.base_param, rec.sub_id, rec.quant_mode)
            quses[pk] = quses.get(pk, 0) + 1
    buf = torch.empty(16384, dtype=torch.uint8)
    for sl in wq_slots:
        load_source_chunk_into_buffer(
            sl, actor_weights[0], buf, quant_recipes=quant_recipes_by_src[0], quant_cache=qcache, quant_uses=quses
        )
    assert q_calls == 1 and len(qcache._items) == 0
    tiny_cache = _BoundedQuantCache(max_bytes=32)
    tiny_cache.put((0, "a", "", "fp8"), (torch.zeros(24, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)))
    tiny_cache.put((0, "b", "", "fp8"), (torch.zeros(24, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)))
    assert (0, "a", "", "fp8") not in tiny_cache and (0, "b", "", "fp8") in tiny_cache


def test_mxfp4_moe_e2e_and_pristine_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    stubs = _install_fake_sglang_classes(monkeypatch)
    monkeypatch.setattr("relax.backends.sglang.shard_p2p_loader.static_expert_layout", lambda: (stubs.FusedMoE, None))

    torch.manual_seed(11)
    w1, w3, w2 = (
        torch.randn((64, 128), dtype=torch.bfloat16),
        torch.randn((64, 128), dtype=torch.bfloat16),
        torch.randn((128, 64), dtype=torch.bfloat16),
    )
    fc1_name = "module.module.decoder.layers.1.mlp.experts.linear_fc1.weight0"
    fc2_name = "module.module.decoder.layers.1.mlp.experts.linear_fc2.weight0"
    fc1_t = torch.cat([w1, w3], dim=0).contiguous()
    quant_recipes, src_regions, candidate_specs = {}, [], {}
    for mname, tensor, raw in (
        (
            fc1_name,
            fc1_t,
            [
                _raw_desc(
                    "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight",
                    fc1_name,
                    [64, 128],
                    [64, 128],
                ),
                _raw_desc(
                    "language_model.model.layers.1.block_sparse_moe.experts.0.w3.weight",
                    fc1_name,
                    [64, 128],
                    [64, 128],
                    soff=64 * 128,
                ),
            ],
        ),
        (
            fc2_name,
            w2,
            [
                _raw_desc(
                    "language_model.model.layers.1.block_sparse_moe.experts.0.w2.weight",
                    fc2_name,
                    [128, 64],
                    [128, 64],
                )
            ],
        ),
    ):
        exp, recs = _expand_quantized_items(
            mname, tensor, raw, is_mxfp4_expert=True, quantization_config=None, fp8_policy=None
        )
        quant_recipes.update(recs)
        _append_expanded(0, exp, src_regions, candidate_specs)

    class KimiK3ForConditionalGeneration(torch.nn.Module):
        hf_to_sglang_mapper = SimpleNamespace(
            apply_list=lambda names: [n.replace("block_sparse_moe", "mlp") for n in names]
        )

        def __init__(self, tp_r: int):
            super().__init__()
            ex = stubs.FusedMoE(1, 1, {0: 0}, stubs.Mxfp4MoEMethod(), moe_tp_rank=tp_r, moe_tp_size=2)
            ex._mxfp4_loading = True
            ex.w13_weight = torch.nn.Parameter(torch.zeros((1, 64, 64), dtype=torch.uint8), requires_grad=False)
            ex.w13_weight_scale = torch.nn.Parameter(torch.zeros((1, 64, 4), dtype=torch.uint8), requires_grad=False)
            ex.w2_weight = torch.nn.Parameter(torch.zeros((1, 128, 16), dtype=torch.uint8), requires_grad=False)
            ex.w2_weight_scale = torch.nn.Parameter(torch.zeros((1, 128, 1), dtype=torch.uint8), requires_grad=False)
            mlp, layer1 = torch.nn.Module(), torch.nn.Module()
            mlp.experts, layer1.mlp = ex, mlp
            lm = torch.nn.Module()
            lm.layers = torch.nn.ModuleList([torch.nn.Module(), layer1])
            self.language_model = torch.nn.Module()
            self.language_model.model = lm

    KimiK3ForConditionalGeneration.__module__ = "sglang.srt.models.kimi_k3"
    models = {r: KimiK3ForConditionalGeneration(r) for r in (0, 1)}
    replies = []
    for r in (0, 1):
        regs, rejs = describe_target_regions_with_rejections(
            models[r], r, candidate_specs, valid_tp_pairs={(r, 2), (0, 1)}
        )
        assert rejs == []
        replies.append({"rollout_rank": r, "target_regions": regs})

    sched = build_slot_schedule(
        [EndpointIdentity(0, "n0", "b0", 0)],
        [EndpointIdentity(r, "n0", "b0", r, replica_id=0, tp_rank=r) for r in (0, 1)],
        src_regions,
        deserialize_target_regions(replies),
        slot_bytes=64 * 1024,
        all_logical_params=sorted(candidate_specs),
    )
    assert sched.fallback_logical_params == frozenset()
    execute_schedule_cpu_sim(
        sched.slots_by_src,
        {0: {fc1_name: fc1_t, fc2_name: w2}},
        {r: dict(models[r].named_parameters()) for r in (0, 1)},
        slot_bytes=64 * 1024,
        quant_recipes_by_src={0: quant_recipes},
    )
    ref_p1, ref_s1 = quantize_mxfp4_e2m1(w1)
    ref_p3, ref_s3 = quantize_mxfp4_e2m1(w3)
    ref_p2, ref_s2 = quantize_mxfp4_e2m1(w2)
    for r in (0, 1):
        ex = models[r].language_model.model.layers[1].mlp.experts
        assert torch.equal(
            ex.w13_weight[0], torch.cat([ref_p1[r * 32 : (r + 1) * 32], ref_p3[r * 32 : (r + 1) * 32]], dim=0)
        )
        assert torch.equal(
            ex.w13_weight_scale[0], torch.cat([ref_s1[r * 32 : (r + 1) * 32], ref_s3[r * 32 : (r + 1) * 32]], dim=0)
        )
        assert torch.equal(ex.w2_weight[0], ref_p2[:, r * 16 : (r + 1) * 16])
        assert torch.equal(ex.w2_weight_scale[0], ref_s2[:, r : r + 1])

    # Pristine zero_params restores MXFP4 biases and scale=127
    ex0 = models[0].language_model.model.layers[1].mlp.experts
    ex0.w13_weight_bias = torch.nn.Parameter(torch.full((1, 8), 3.0, dtype=torch.bfloat16), requires_grad=False)
    ex0._mxfp4_pristine_params = dict(ex0.named_parameters(recurse=False))
    ex0._mxfp4_bias_values = {"w13_weight_bias": torch.full((1, 8), 3.0, dtype=torch.bfloat16)}
    _handle_zero_params(ex0, 0)
    assert torch.equal(ex0.w13_weight, torch.zeros_like(ex0.w13_weight))
    assert torch.equal(ex0.w13_weight_scale, torch.full_like(ex0.w13_weight_scale, 127))
    assert torch.equal(ex0.w13_weight_bias, torch.full_like(ex0.w13_weight_bias, 3.0))


def test_eplb_redundant_experts_and_dynamic_rebind(monkeypatch: pytest.MonkeyPatch) -> None:
    stubs = _install_fake_sglang_classes(monkeypatch)

    class _FakeLocations:
        def __init__(self, p2l: list[int]):
            self.ep_size, self.num_logical_experts = 2, 2
            self.physical_to_logical_map_cpu = self.physical_to_logical_map = torch.tensor([p2l], dtype=torch.int64)

        def logical_to_all_physical(self, layer_id: int, logical_id: int, _flag: bool = False):
            return tuple(
                i for i, v in enumerate(self.physical_to_logical_map_cpu[layer_id].tolist()) if v == logical_id
            )

    locs = _FakeLocations([0, 0, 0, 1])
    monkeypatch.setattr("relax.backends.sglang.shard_p2p_loader.static_expert_layout", lambda: (stubs.FusedMoE, locs))
    monkeypatch.setattr("relax.backends.sglang.shard_p2p_loader.is_eplb_dynamic", lambda: True)
    monkeypatch.setattr(
        "relax.backends.sglang.shard_p2p_loader.expert_location_fingerprint",
        lambda loc=None: native_expert_layout.expert_location_fingerprint(locs),
    )

    def _make_moe(ep_r: int):
        m = torch.nn.Module()
        ex = stubs.FusedMoE(0, 2, {ep_r * 2: 0, ep_r * 2 + 1: 1}, stubs.UnquantizedFusedMoEMethod())
        ex.w13_weight = torch.nn.Parameter(torch.zeros((2, 16, 8), dtype=torch.bfloat16), requires_grad=False)
        ex.w2_weight = torch.nn.Parameter(torch.zeros((2, 8, 8), dtype=torch.bfloat16), requires_grad=False)
        layer, mlp = torch.nn.Module(), torch.nn.Module()
        mlp.experts, layer.mlp = ex, mlp
        m.model = torch.nn.Module()
        m.model.layers = torch.nn.ModuleList([layer])
        return m

    models = [_make_moe(0), _make_moe(1)]
    torch.manual_seed(19)
    e_w1, e_w3, e_w2 = (
        [torch.randn((8, 8), dtype=torch.bfloat16) for _ in range(2)],
        [torch.randn((8, 8), dtype=torch.bfloat16) for _ in range(2)],
        [torch.randn((8, 8), dtype=torch.bfloat16) for _ in range(2)],
    )
    aw = {
        0: {f"e{e}.fc1": torch.cat([e_w1[e], e_w3[e]], dim=0).contiguous() for e in (0, 1)}
        | {f"e{e}.fc2": e_w2[e] for e in (0, 1)}
    }
    specs, src_regions = {}, []
    for e in (0, 1):
        for proj, mkey, soff in (
            ("gate_proj", f"e{e}.fc1", 0),
            ("up_proj", f"e{e}.fc1", 64),
            ("down_proj", f"e{e}.fc2", 0),
        ):
            hf = f"model.layers.0.mlp.experts.{e}.{proj}.weight"
            _append_expanded(0, [_raw_desc(hf, mkey, [8, 8], [8, 8], soff=soff)], src_regions, specs)

    def _run_rpc(workers, cmd):
        replies = []
        for lr, wm in enumerate(workers):
            monkeypatch.setattr(
                "relax.backends.sglang.shard_p2p_loader._get_worker_context", lambda _lr=lr: (0, 0, _lr, None)
            )
            control(wm, cmd)
            replies.extend(json.loads(wm._relax_shard_p2p_reply)["replies"])
        return {"success": True, "message": json.dumps({"replies": replies})}

    driver = ColocateShardP2PDriver(
        rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=64 * 1024, device=torch.device("cpu")
    )
    sched = driver.plan_and_bind(
        rollout_engines=[models],
        source_regions=src_regions,
        all_logical_params=sorted(specs),
        rpc_caller=_run_rpc,
        candidate_specs=specs,
        enable_host_ipc_relay=False,
    )
    assert driver.eplb_dynamic is True and sched.fallback_logical_params == frozenset()
    execute_schedule_cpu_sim(
        sched.slots_by_src, aw, {i: dict(models[i].named_parameters()) for i in (0, 1)}, slot_bytes=64 * 1024
    )
    exp0, exp1 = torch.cat([e_w1[0], e_w3[0]], dim=0), torch.cat([e_w1[1], e_w3[1]], dim=0)
    assert torch.equal(models[0].model.layers[0].mlp.experts.w13_weight[0], exp0)
    assert torch.equal(models[0].model.layers[0].mlp.experts.w13_weight[1], exp0)
    assert torch.equal(models[1].model.layers[0].mlp.experts.w13_weight[0], exp0)
    assert torch.equal(models[1].model.layers[0].mlp.experts.w13_weight[1], exp1)

    # Rebalance [0,0,0,1] -> [1,0,1,1]: detect change, fail closed on execute_sync, then rebind cleanly
    locs.physical_to_logical_map_cpu = locs.physical_to_logical_map = torch.tensor([[1, 0, 1, 1]], dtype=torch.int64)
    assert (
        driver.check_eplb_layout_changed(rollout_engines=[models], async_rpc_launcher=_run_rpc, rpc_waiter=list)
        is True
    )
    with pytest.raises(RuntimeError, match="EPLB expert layout changed"):
        control(models[0], encode_command("execute_sync", {"version": 1}))
    sched2 = driver.plan_and_bind(
        rollout_engines=[models],
        source_regions=src_regions,
        all_logical_params=sorted(specs),
        rpc_caller=_run_rpc,
        candidate_specs=specs,
        enable_host_ipc_relay=False,
    )
    execute_schedule_cpu_sim(
        sched2.slots_by_src, aw, {i: dict(models[i].named_parameters()) for i in (0, 1)}, slot_bytes=64 * 1024
    )
    assert torch.equal(models[0].model.layers[0].mlp.experts.w13_weight[0], exp1)
    assert torch.equal(models[1].model.layers[0].mlp.experts.w13_weight[0], exp1)

    # Missing rank reply or empty live fingerprint forces fail-closed rebind detection
    assert (
        driver.check_eplb_layout_changed(rollout_engines=[models[:1]], async_rpc_launcher=_run_rpc, rpc_waiter=list)
        is True
    )
    monkeypatch.setattr("relax.backends.sglang.shard_p2p_loader.expert_location_fingerprint", lambda loc=None: "")
    with pytest.raises(RuntimeError, match="expert_location_fingerprint is empty"):
        control(models[0], encode_command("init_endpoint", {"slot_bytes": 64 * 1024, "allocate_rx": False}))
    with pytest.raises(RuntimeError, match="EPLB expert layout changed or unavailable"):
        control(models[0], encode_command("execute_sync", {"version": 2}))
    driver.close()


def test_zero_fallback_tied_embeddings_and_lazy_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    stubs = _install_fake_sglang_classes(monkeypatch)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.embed_tokens = stubs.VocabParallelEmbedding(64, 16, 0, 1)
    model.lm_head = model.model.embed_tokens  # Qwen3-VL module-level tied alias
    model.model.norm = torch.nn.Module()
    model.model.norm.weight = torch.nn.Parameter(torch.zeros((16,), dtype=torch.float32), requires_grad=False)
    model.patch_embed = torch.nn.Module()
    model.patch_embed.weight = torch.nn.Parameter(
        torch.zeros((8, 3, 2, 4, 4), dtype=torch.bfloat16), requires_grad=False
    )

    specs = {
        "model.embed_tokens.weight": {"shape": [64, 16], "dtype": str(torch.bfloat16)},
        "model.norm.weight": {"shape": [16], "dtype": str(torch.float32)},
        "patch_embed.weight": {"shape": [8, 3, 2, 4, 4], "dtype": str(torch.bfloat16)},
    }
    regs, rejs = describe_target_regions_with_rejections(model, 0, specs, valid_tp_pairs={(0, 1)})
    assert rejs == [] and {r["hf"] for r in regs} == set(specs)
    # Dual-write safety: both tied names present must fail closed
    _, dual_rejs = describe_target_regions_with_rejections(
        model, 0, {**specs, "lm_head.weight": specs["model.embed_tokens.weight"]}, valid_tp_pairs={(0, 1)}
    )
    assert "model.embed_tokens.weight" in dual_rejs or "lm_head.weight" in dual_rejs

    # PP>1 tied embeddings: PP1 owns standalone ParallelLMHead without embed_tokens -> must reject so native writes both
    pp0, pp1 = torch.nn.Module(), torch.nn.Module()
    pp0.model = torch.nn.Module()
    pp0.model.embed_tokens = stubs.VocabParallelEmbedding(64, 16, 0, 1)
    pp1.lm_head = stubs.ParallelLMHead(64, 16, 0, 1)
    pp1.config = SimpleNamespace(tie_word_embeddings=True)
    tied_spec = {"model.embed_tokens.weight": specs["model.embed_tokens.weight"]}
    _, pp0_rej = describe_target_regions_with_rejections(pp0, 0, tied_spec, valid_tp_pairs={(0, 1)})
    _, pp1_rej = describe_target_regions_with_rejections(pp1, 0, tied_spec, valid_tp_pairs={(0, 1)})
    assert pp0_rej == [] and pp1_rej == ["model.embed_tokens.weight"]

    # SGLang loader import must never pull training-side Megatron / flash_mla modules
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[4])}
    code = (
        "import sys, relax.backends.sglang.shard_p2p_loader, relax.distributed.checkpoint_service.backends.device_direct; "
        "bad = [m for m in sys.modules if m.startswith(('relax.backends.megatron', 'megatron', 'flash_mla'))]; "
        "assert not bad, f'unexpected training imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
