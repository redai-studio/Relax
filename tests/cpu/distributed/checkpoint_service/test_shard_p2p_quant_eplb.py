# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Core CPU unit tests for Shard P2P online FP8/MXFP4 quant, zero-fallback
layouts, and dynamic EPLB."""

from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.weight_conversion.processors import quantizer_fp8 as qfp8
from relax.backends.sglang import native_expert_layout as nel
from relax.backends.sglang import shard_p2p_loader as ldr
from relax.distributed.checkpoint_service.backends.shard_p2p import (
    colocate_driver,
    common,
    layout,
    quant_kernels,
    schedule,
    staging,
    topology,
    unified_source,
)


_FP8 = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
_eq, _u8 = torch.equal, lambda t: t.view(torch.uint8)
_bf = lambda *s: torch.randn(s, dtype=torch.bfloat16)
_zp = lambda s, d=torch.bfloat16: torch.nn.Parameter(torch.zeros(s, dtype=d), requires_grad=False)
_dtr = ldr.describe_target_regions_with_rejections


def _mod(**kw) -> torch.nn.Module:
    m = torch.nn.Module()
    [setattr(m, k, v) for k, v in kw.items()]
    return m


def _args(**kw) -> SimpleNamespace:
    d = dict(
        use_shard_p2p_weight_sync=True,
        train_backend="megatron",
        colocate=True,
        megatron_to_hf_mode="bridge",
        sglang_dtype="bfloat16",
    )
    d |= dict(sglang_fp8_gemm_runner_backend="auto", sglang_moe_runner_backend="auto", sglang_moe_a2a_backend="none")
    return SimpleNamespace(**(d | kw))


def _raw(hf: str, src: str, gsh: list[int], sh: list[int], off=None, soff: int = 0) -> dict:
    ks = ("hf", "source", "global_shape", "offset", "shape", "storage_offset", "stride", "dtype", "itemsize")
    return dict(zip(ks, (hf, src, gsh, off or [0, 0], sh, soff, sh[1], "torch.bfloat16", 2), strict=True))


def _add_exp(r: int, items: list[dict], srcs: list, specs: dict[str, dict]) -> None:
    for it in items:
        specs.setdefault(it["hf"], {"shape": list(it["global_shape"]), "dtype": it["dtype"]})
        reg = layout.TensorRegion.from_descriptor(it, itemsize=it["itemsize"])
        srcs.append(schedule.SourceRegionSpec(r, it["source"], it["hf"], reg, it["dtype"], it.get("quant_mode")))


def _run_e2e(actors, rollouts, srcs, specs, models, aw, qrec, slot_b: int, relay: bool = False):
    replies = []
    for r, m in models.items():
        regs, rejs = _dtr(m, r, specs, valid_tp_pairs={(r, len(models)), (0, 1)})
        assert rejs == []
        replies.append({"rollout_rank": r, "target_regions": regs})
    tregs = ldr.deserialize_target_regions(replies)
    kw = dict(slot_bytes=slot_b, all_logical_params=sorted(specs), enable_host_ipc_relay=relay)
    sched = schedule.build_slot_schedule(actors, rollouts, srcs, tregs, **kw)
    assert sched.fallback_logical_params == frozenset()
    rw = {r: dict(m.named_parameters()) for r, m in models.items()}
    staging.execute_schedule_cpu_sim(sched.slots_by_src, aw, rw, slot_b, quant_recipes_by_src=qrec)
    return tregs


def _stubs(mp: pytest.MonkeyPatch):
    pm, lm, vm = (
        types.ModuleType(f"sglang.srt.layers.{x}") for x in ("parameter", "linear", "vocab_parallel_embedding")
    )
    pcls = ("ModelWeightParameter", "BlockQuantScaleParameter", "PackedvLLMParameter")
    MWP, BQSP, PVP = (type(n, (torch.nn.Parameter,), {}) for n in pcls)
    ULM, UEM = type("UnquantizedLinearMethod", (), {}), type("UnquantizedEmbeddingMethod", (), {})
    UFM = type("UnquantizedFusedMoEMethod", (), {"load_up_proj_weight_first": False})
    f8k = ("is_fp4_expert", "use_mxfp8", "use_marlin", "use_aiter_and_is_supported", "load_up_proj_weight_first")
    F8M = type("Fp8MoEMethod", (), dict.fromkeys(f8k, False) | {"block_quant": True})
    f8la = dict.fromkeys(("use_mxfp8", "convert_mxfp8_to_block", "block_fp8_as_mxfp8", "use_marlin"), False)
    F8L = type("Fp8LinearMethod", (), f8la | {"block_quant": True, "weight_block_size": [128, 128]})

    class _Lin(torch.nn.Module):
        weight_loader = weight_loader_v2 = lambda self, p, w, shard_id=None: None

        def __init__(self, o: int, i: int, r: int = 0, sz: int = 1, *, fp8: bool = False):
            super().__init__()
            nm = type(self).__name__
            self.tp_rank, self.tp_size = (0, 1) if nm == "ReplicatedLinear" else (r, sz)
            rows, cols = (o // sz, i) if nm[0] == "C" else (o, i // sz) if nm[:3] == "Row" else (o, i)
            self.output_size_per_partition, self.input_size_per_partition = rows, cols
            fn = self.weight_loader_v2 if (fp8 and nm != "ReplicatedLinear") else self.weight_loader
            if fp8:
                self.quant_method = F8L()
                self.weight = MWP(torch.zeros((rows, cols), dtype=torch.float8_e4m3fn), requires_grad=False)
                self.weight_scale_inv = BQSP(torch.zeros((rows // 128, cols // 128)), requires_grad=False)
                ps = (self.weight, self.weight_scale_inv)
            else:
                self.quant_method, self.weight = ULM(), _zp((rows, cols))
                ps = (self.weight,)
            for p in ps:
                p.input_dim, p.output_dim, p.weight_loader = 1, 0, fn

    Rep, Col, Row = (type(n, (_Lin,), {}) for n in ("ReplicatedLinear", "ColumnParallelLinear", "RowParallelLinear"))

    class Emb(torch.nn.Module):
        weight_loader = lambda self, p, w: None

        def __init__(self, v: int, d: int, r: int, sz: int):
            super().__init__()
            lv = v // sz
            self.tp_rank, self.tp_size, self.org_vocab_size, self.num_embeddings = r, sz, v, v
            self.shard_indices = SimpleNamespace(org_vocab_start_index=r * lv, org_vocab_end_index=(r + 1) * lv)
            self.quant_method, self.weight = UEM(), _zp((lv, d))
            self.weight.output_dim, self.weight.weight_loader = 0, self.weight_loader

    Emb.__name__, Head = "VocabParallelEmbedding", type("ParallelLMHead", (Emb,), {})

    class MoE(torch.nn.Module):
        def __init__(self, lid: int, ng: int, lmap: dict[int, int], qm, r: int = 0, sz: int = 1):
            super().__init__()
            self.layer_id, self._num_global_routed, self._local_map = lid, ng, dict(lmap)
            self.quant_method, self.moe_tp_rank, self.moe_tp_size = qm, r, sz
            self.moe_runner_config = SimpleNamespace(is_gated=True)
            self._map_global_expert_id_to_local_expert_id = lambda gid: self._local_map.get(gid, -1)

    MoE.__name__ = "FusedMoE"

    def _restore(self, lay):
        pr = getattr(lay, "_mxfp4_pristine_params", None)
        if pr and not lay._mxfp4_loading:
            for k, p in pr.items():
                bv = lay._mxfp4_bias_values
                p.copy_(bv[k]) if k in bv else p.fill_(127 if "scale" in k else 0)
                lay.register_parameter(k, p)
            lay._mxfp4_loading = True

    MXM = type("Mxfp4MoEMethod", (), {"load_up_proj_weight_first": False, "restore_weights_before_loading": _restore})
    for mod, cs in ((pm, (MWP, BQSP, PVP)), (lm, (Rep, Col, Row)), (vm, (Emb, Head))):
        for c in cs:
            c.__module__ = mod.__name__
            setattr(mod, c.__name__, c)
        mp.setitem(sys.modules, mod.__name__, mod)
    return SimpleNamespace(**{k: v for k, v in locals().items() if k[0].isupper()})


def test_quantization_admission_and_fp8_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qfp8, "should_deepgemm_weight_requant_ue8m0", lambda **_: False)
    a, qok = _args(), common.shard_p2p_quantization_supported
    assert qok(a, _FP8)
    assert common.shard_p2p_admission_reason(a, quantization_config=_FP8, accelerator_type="cuda") is None
    assert qfp8.resolve_fp8_block_quant_policy(a, _FP8) == ((128, 128), None)
    assert not qok(a, {"quant_method": "fp8", "activation_scheme": "dynamic"})
    assert qok(a, {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"})
    assert not qok(a, {"quant_method": "compressed-tensors", "format": "pack-quantized"})
    monkeypatch.setattr(qfp8, "should_deepgemm_weight_requant_ue8m0", lambda **_: True)
    assert qfp8.resolve_fp8_block_quant_policy(a, _FP8) is None
    ta = _args(sglang_fp8_gemm_runner_backend="triton", sglang_moe_runner_backend="triton")
    assert qfp8.resolve_fp8_block_quant_policy(ta, _FP8) == ((128, 128), None)
    m_ok = "module.module.decoder.layers.0.inner_layer.mlp.experts.linear_fc1.weight0"
    m_no = "module.module.decoder.layers.0.self_attention.linear_o_group_proj"
    assert qfp8.should_fp8_quantize_param(m_ok, "layers.0.ffn.experts.0.w1.weight", _FP8)
    assert not qfp8.should_fp8_quantize_param(m_no, "layers.0.attn.wo_a.weight", _FP8)
    ign = _FP8 | {"modules_to_not_convert": ["lm_head"]}
    assert qfp8.should_fp8_quantize_param("x", "model.layers.0.self_attn.o_proj.weight", ign)
    assert not qfp8.should_fp8_quantize_param("x", "lm_head.weight", ign)
    t_small = torch.full((128, 128), 1e-6, dtype=torch.bfloat16)
    _, s_ue = quant_kernels.quantize_fp8_blockwise(t_small, 128, 128, use_ue8m0=True)
    assert _eq(s_ue, torch.full((1, 1), 2.0**-22, dtype=torch.float32))

    # Independent spec-derived numerical checks for FP8 (FP32 scale & UE8M0) and MXFP4
    fp8_in = torch.tensor(
        [
            [0.0, 224.0, 0.0, 0.0],
            [-448.0, 112.0, 0.0, 0.0],
            [672.0, -336.0, 640.0, -320.0],
            [336.0, 0.0, 160.0, 0.0],
        ],
        dtype=torch.float32,
    )
    qf, sf = quant_kernels.quantize_fp8_blockwise(fp8_in, 2, 2, use_ue8m0=False)
    assert torch.allclose(sf, torch.tensor([[1.0, 1e-10 / 448.0], [1.5, 640.0 / 448.0]]), rtol=0, atol=1e-7)
    assert _u8(qf[:2, :2]).tolist() == [[0x00, 0x76], [0xFE, 0x6E]]
    assert _u8(qf[:2, 2:]).tolist() == [[0x00, 0x00], [0x00, 0x00]]
    assert _u8(qf[2:, :2]).tolist() == [[0x7E, 0xF6], [0x76, 0x00]]
    qu, su = quant_kernels.quantize_fp8_blockwise(fp8_in, 2, 2, use_ue8m0=True)
    assert _eq(su, torch.tensor([[1.0, 2.0**-22], [2.0, 2.0]], dtype=torch.float32))
    assert _u8(qu[2:, 2:]).tolist() == [[0x7A, 0xF2], [0x6A, 0x00]]

    mx_in = torch.zeros((3, 32), dtype=torch.float32)
    mx_in[0, :16] = torch.tensor(
        [0.0, -0.0, 0.25, 0.26, -0.5, 0.75, 0.76, -1.5, 2.0, -3.0, 4.0, -6.0, -0.26, 5.0, 5.01, -5.01]
    )
    mx_in[2, :2] = torch.tensor([12.0, -2.0])
    mp, ms = quant_kernels.quantize_mxfp4_e2m1(mx_in)
    assert ms.tolist() == [[127], [127], [128]]
    assert mp[0, :8].tolist() == [0x00, 0x10, 0x19, 0xB2, 0xD4, 0xF6, 0x69, 0xF7]
    assert mp[0, 8:].tolist() == [0] * 8 and mp[1].tolist() == [0] * 16
    assert mp[2, 0].item() == 0xA7 and mp[2, 1:].tolist() == [0] * 15


def test_fp8_blockwise_linear_dsv4_and_moe_e2e(monkeypatch: pytest.MonkeyPatch) -> None:
    sb = _stubs(monkeypatch)
    monkeypatch.setattr(ldr, "static_expert_layout", lambda: (sb.MoE, None))
    actors = [topology.EndpointIdentity(r, "a0", "ba", r) for r in (0, 1)]
    rollouts = [topology.EndpointIdentity(r, "r0", "br", r, replica_id=0, tp_rank=r) for r in (0, 1)]
    torch.manual_seed(7)
    wqa, wkv, wqb, wob = _bf(128, 256), _bf(128, 256), _bf(512, 128), _bf(256, 512)
    ew1, ew3, ew2 = (_bf(256, 256) for _ in range(3))
    aw, qrec, srcs, specs = {0: {}, 1: {}}, {0: {}, 1: {}}, [], {}
    qkw = dict(is_mxfp4_expert=False, quantization_config=_FP8, fp8_policy=((128, 128), None))

    def _add(r: int, mn: str, t: torch.Tensor, raw: list[dict]) -> None:
        aw[r][mn] = t
        exp, recs = unified_source._expand_quantized_items(mn, t, raw, **qkw)
        assert exp and recs
        qrec[r].update(recs)
        _add_exp(r, exp, srcs, specs)

    P, L = "module.module.decoder.layers.0", "layers.0"
    for s, hf, t in (("q_down", "wq_a", wqa), ("kv", "wkv", wkv), ("q_up", "wq_b", wqb), ("", "wo_b", wob)):
        mn = f"{P}.self_attention.linear_{s}_proj.weight" if s else f"{P}.self_attention.linear_proj.weight"
        _add(0, mn, t, [_raw(f"{L}.attn.{hf}.weight", mn, list(t.shape), list(t.shape))])
    e1, e2 = f"{P}.mlp.experts.linear_fc1.weight0", f"{P}.mlp.experts.linear_fc2.weight0"
    r13 = [_raw(f"{L}.ffn.experts.0.w1.weight", e1, [256, 256], [256, 256])]
    r13.append(_raw(f"{L}.ffn.experts.0.w3.weight", e1, [256, 256], [256, 256], soff=65536))
    _add(1, e1, torch.cat([ew1, ew3]).contiguous(), r13)
    _add(1, e2, ew2, [_raw(f"{L}.ffn.experts.0.w2.weight", e2, [256, 256], [256, 256])])
    bad_r = [_raw(f"{L}.ffn.experts.0.w1.weight", e1, [256, 256], [64, 256])]
    assert unified_source._expand_quantized_items(e1, ew1[:64], bad_r, **qkw) == ([], {})

    rmap = ((".attn.", ".self_attn."), (".ffn.", ".mlp."), (".w1.", ".gate_proj."), (".w2.", ".down_proj."))

    def _remap(n: str) -> str:
        n = ("model." + n) if n.startswith("layers.") else n
        for a, b in (*rmap, (".w3.", ".up_proj.")):
            n = n.replace(a, b)
        return n

    da = {"__module__": "sglang.srt.models.deepseek_v4", "num_fused_shared_experts": 0, "wo_a_fp8": False}
    da["remap_weight_name_to_dpsk_hf_format"] = staticmethod(_remap)
    d_cls = type("DeepseekV4ForCausalLM", (torch.nn.Module,), da)

    def _mk_dsv4(r: int, sz: int = 2):
        qa_m, qb_m, ob_m = (
            sb.Rep(256, 256, fp8=True),
            sb.Col(512, 128, r, sz, fp8=True),
            sb.Row(256, 512, r, sz, fp8=True),
        )
        at = _mod(fuse_wqa_wkv=True, q_lora_rank=128, head_dim=128, wqkv_a=qa_m, wq_b=qb_m, wo_b=ob_m)
        ex = sb.MoE(0, 1, {0: 0}, sb.F8M(), r, sz)
        ex.w13_weight, ex.w13_weight_scale_inv = _zp((1, 256, 256), torch.float8_e4m3fn), _zp((1, 2, 2), torch.float32)
        ex.w2_weight = _zp((1, 256, 256 // sz), torch.float8_e4m3fn)
        ex.w2_weight_scale_inv = _zp((1, 2, 2 // sz), torch.float32)
        m = d_cls()
        m.model = _mod(layers=torch.nn.ModuleList([_mod(self_attn=at, mlp=_mod(experts=ex))]))
        return m

    models = {r: _mk_dsv4(r) for r in (0, 1)}
    tregs = _run_e2e(actors, rollouts, srcs, specs, models, aw, qrec, 512 * 1024, relay=True)
    qs = [quant_kernels.quantize_fp8_blockwise(x, 128, 128) for x in (wqa, wkv, wqb, wob, ew1, ew3, ew2)]
    (qa, sa0), (qkv, skv), (qb, sb0), (qo, so), (qw1, qs1), (qw3, qs3), (qw2, qs2) = qs
    chk = lambda w, s, ew, es: _eq(_u8(w), _u8(ew)) and _eq(s, es)
    for r in (0, 1):
        at, ex = models[r].model.layers[0].self_attn, models[r].model.layers[0].mlp.experts
        s0, s1, s2 = slice(r * 128, (r + 1) * 128), slice(r, r + 1), slice(r * 256, (r + 1) * 256)
        assert chk(at.wqkv_a.weight, at.wqkv_a.weight_scale_inv, torch.cat([qa, qkv]), torch.cat([sa0, skv]))
        assert chk(at.wq_b.weight, at.wq_b.weight_scale_inv, qb[s2], sb0[r * 2 : (r + 1) * 2])
        assert chk(at.wo_b.weight, at.wo_b.weight_scale_inv, qo[:, s2], so[:, r * 2 : (r + 1) * 2])
        ew13, es13 = torch.cat([qw1[s0], qw3[s0]]), torch.cat([qs1[s1], qs3[s1]])
        assert chk(ex.w13_weight[0], ex.w13_weight_scale_inv[0], ew13, es13)
        assert chk(ex.w2_weight[0], ex.w2_weight_scale_inv[0], qw2[:, s0], qs2[:, s1])

    # Unsafe FP8 guards, BF16 DSV4 wqkv_a slice support, and bounded cross-slot quant cache
    bad = _mk_dsv4(0, 1)
    bat = bad.model.layers[0].self_attn
    bat.wq_b.weight = sb.PVP(bat.wq_b.weight.data, requires_grad=False)
    bat.wq_b.weight.weight_loader = bat.wq_b.weight_loader_v2
    bat.wo_b.weight_scale_inv.format_ue8m0, bat.wo_b.aiter_bpreshuffled, bat.q_lora_rank = True, True, 64
    b_keys = ("attn.wq_b.weight", "attn.wo_b.weight", "attn.wo_b.weight_scale_inv", "attn.wq_a.weight_scale_inv")
    assert {f"{L}.{k}" for k in b_keys}.issubset(_dtr(bad, 0, specs, valid_tp_pairs={(0, 1)})[1])

    bm = _mk_dsv4(0, 1)
    bm.model.layers[0].self_attn.wqkv_a = sb.Rep(256, 256, fp8=False)
    bsp = {f"{L}.attn.{k}.weight": {"shape": [128, 256], "dtype": "torch.bfloat16"} for k in ("wq_a", "wkv")}
    bregs, brej2 = _dtr(bm, 0, bsp, valid_tp_pairs={(0, 1)})
    assert brej2 == [] and {r["hf"] for r in bregs} == set(bsp)

    calls, real_mat = [], quant_kernels.materialize_quantized_pair
    monkeypatch.setattr(
        quant_kernels, "materialize_quantized_pair", lambda *a, **kw: (calls.append(1), real_mat(*a, **kw))[1]
    )
    ws_s, ws_t = [s for s in srcs if "wq_b." in s.logical_param], [t for t in tregs if "wq_b." in t.logical_param]
    ws = schedule.build_slot_schedule([actors[0]], rollouts, ws_s, ws_t, slot_bytes=16384).slots_by_src[0]
    qc, buf = staging._BoundedQuantCache(65536), torch.empty(16384, dtype=torch.uint8)
    _pk = lambda sl, p: (int(sl.wave_id), qrec[0][p].base_param, qrec[0][p].sub_id, qrec[0][p].quant_mode)
    qus = dict(collections.Counter(_pk(sl, p) for sl in ws for p, _, _, _ in sl.source_chunk.param_slices))
    for sl in ws:
        staging.load_source_chunk_into_buffer(sl, aw[0], buf, quant_recipes=qrec[0], quant_cache=qc, quant_uses=qus)
    assert len(ws) >= 2 and len(calls) == 1 and len(qc._items) == 0
    tc, z24, z4 = staging._BoundedQuantCache(32), torch.zeros(24, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)
    tc.put((0, "a", "", "fp8"), (z24, z4))
    tc.put((0, "b", "", "fp8"), (z24, z4))
    assert (0, "a", "", "fp8") not in tc and (0, "b", "", "fp8") in tc


def test_mxfp4_moe_e2e_and_pristine_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    sb = _stubs(monkeypatch)
    monkeypatch.setattr(ldr, "static_expert_layout", lambda: (sb.MoE, None))
    torch.manual_seed(11)
    w1, w3, w2 = _bf(64, 128), _bf(64, 128), _bf(128, 64)
    P, H = "module.module.decoder.layers.1.mlp.experts", "language_model.model.layers.1.block_sparse_moe.experts.0"
    fc1, fc2, fc1_t = f"{P}.linear_fc1.weight0", f"{P}.linear_fc2.weight0", torch.cat([w1, w3]).contiguous()
    qrec, srcs, specs = {}, [], {}
    r1 = _raw(f"{H}.w1.weight", fc1, [64, 128], [64, 128])
    r3 = _raw(f"{H}.w3.weight", fc1, [64, 128], [64, 128], soff=8192)
    r2 = _raw(f"{H}.w2.weight", fc2, [128, 64], [128, 64])
    mkw = dict(is_mxfp4_expert=True, quantization_config=None, fp8_policy=None)
    for mn, t, raw in ((fc1, fc1_t, [r1, r3]), (fc2, w2, [r2])):
        exp, recs = unified_source._expand_quantized_items(mn, t, raw, **mkw)
        qrec.update(recs)
        _add_exp(0, exp, srcs, specs)

    mpr = SimpleNamespace(apply_list=lambda ns: [n.replace("block_sparse_moe", "mlp") for n in ns])
    ka = {"__module__": "sglang.srt.models.kimi_k3", "hf_to_sglang_mapper": mpr}
    k3, models = type("KimiK3ForConditionalGeneration", (torch.nn.Module,), ka), {}
    for r in (0, 1):
        ex = sb.MoE(1, 1, {0: 0}, sb.MXM(), r, 2)
        ex._mxfp4_loading = True
        ex.w13_weight, ex.w13_weight_scale = _zp((1, 64, 64), torch.uint8), _zp((1, 64, 4), torch.uint8)
        ex.w2_weight, ex.w2_weight_scale = _zp((1, 128, 16), torch.uint8), _zp((1, 128, 1), torch.uint8)
        m, l1 = k3(), _mod(mlp=_mod(experts=ex))
        m.language_model = _mod(model=_mod(layers=torch.nn.ModuleList([torch.nn.Module(), l1])))
        models[r] = m
    ea = [topology.EndpointIdentity(0, "n0", "b0", 0)]
    er = [topology.EndpointIdentity(r, "n0", "b0", r, replica_id=0, tp_rank=r) for r in (0, 1)]
    _run_e2e(ea, er, srcs, specs, models, {0: {fc1: fc1_t, fc2: w2}}, {0: qrec}, 65536)
    (p1, s1), (p3, s3), (p2, s2) = (quant_kernels.quantize_mxfp4_e2m1(x) for x in (w1, w3, w2))
    for r in (0, 1):
        ex, sl = models[r].language_model.model.layers[1].mlp.experts, slice(r * 32, (r + 1) * 32)
        assert _eq(ex.w13_weight[0], torch.cat([p1[sl], p3[sl]]))
        assert _eq(ex.w13_weight_scale[0], torch.cat([s1[sl], s3[sl]]))
        assert _eq(ex.w2_weight[0], p2[:, r * 16 : (r + 1) * 16]) and _eq(ex.w2_weight_scale[0], s2[:, r : r + 1])

    ex0, b3 = models[0].language_model.model.layers[1].mlp.experts, torch.full((1, 8), 3.0, dtype=torch.bfloat16)
    ex0.w13_weight_bias = torch.nn.Parameter(b3.clone(), requires_grad=False)
    ex0._mxfp4_pristine_params = dict(ex0.named_parameters(recurse=False))
    ex0._mxfp4_bias_values = {"w13_weight_bias": b3}
    ldr._handle_zero_params(ex0, 0)
    assert _eq(ex0.w13_weight, torch.zeros_like(ex0.w13_weight)) and _eq(ex0.w13_weight_bias, b3)
    assert _eq(ex0.w13_weight_scale, torch.full_like(ex0.w13_weight_scale, 127))


def test_eplb_redundant_experts_and_dynamic_rebind(monkeypatch: pytest.MonkeyPatch) -> None:
    sb = _stubs(monkeypatch)
    locs = SimpleNamespace(ep_size=2, num_logical_experts=2)
    locs.physical_to_logical_map = locs.physical_to_logical_map_cpu = torch.tensor([[0, 0, 0, 1]], dtype=torch.int64)
    locs.logical_to_all_physical = lambda lid, gid, _f=False: tuple(
        i for i, v in enumerate(locs.physical_to_logical_map_cpu[lid].tolist()) if v == gid
    )
    monkeypatch.setattr(ldr, "static_expert_layout", lambda: (sb.MoE, locs))
    monkeypatch.setattr(ldr, "is_eplb_dynamic", lambda: True)
    monkeypatch.setattr(ldr, "expert_location_fingerprint", lambda _=None: nel.expert_location_fingerprint(locs))

    models = []
    for ep_r in (0, 1):
        ex = sb.MoE(0, 2, {ep_r * 2: 0, ep_r * 2 + 1: 1}, sb.UFM())
        ex.w2_weight = _zp((2, 8, 8))
        models.append(_mod(model=_mod(layers=torch.nn.ModuleList([_mod(mlp=_mod(experts=ex))]))))
    torch.manual_seed(19)
    ew2 = [_bf(8, 8), _bf(8, 8)]
    aw0, specs, srcs = {f"e{e}": ew2[e] for e in (0, 1)}, {}, []
    for e in (0, 1):
        _add_exp(0, [_raw(f"model.layers.0.mlp.experts.{e}.down_proj.weight", f"e{e}", [8, 8], [8, 8])], srcs, specs)

    def _rpc(workers, cmd):
        out = []
        for lr, wm in enumerate(workers):
            monkeypatch.setattr(ldr, "_get_worker_context", lambda _lr=lr: (0, 0, _lr, None))
            ldr.control(wm, cmd)
            out.extend(json.loads(wm._relax_shard_p2p_reply)["replies"])
        return {"success": True, "message": json.dumps({"replies": out})}

    dkw = dict(rank=0, local_rank=0, world_size=1, gloo_group=None, slot_bytes=65536, device=torch.device("cpu"))
    drv = colocate_driver.ColocateShardP2PDriver(**dkw)
    bkw = dict(rollout_engines=[models], source_regions=srcs, all_logical_params=sorted(specs), rpc_caller=_rpc)
    bkw |= dict(candidate_specs=specs, enable_host_ipc_relay=False)
    rw_map, sched = {i: dict(models[i].named_parameters()) for i in (0, 1)}, drv.plan_and_bind(**bkw)
    assert drv.eplb_dynamic and sched.fallback_logical_params == frozenset()
    staging.execute_schedule_cpu_sim(sched.slots_by_src, {0: aw0}, rw_map, 65536)
    w2 = lambda i, j: models[i].model.layers[0].mlp.experts.w2_weight[j]
    assert _eq(w2(0, 0), ew2[0]) and _eq(w2(0, 1), ew2[0]) and _eq(w2(1, 0), ew2[0]) and _eq(w2(1, 1), ew2[1])

    locs.physical_to_logical_map = locs.physical_to_logical_map_cpu = torch.tensor([[1, 0, 1, 1]], dtype=torch.int64)
    assert drv.check_eplb_layout_changed(rollout_engines=[models], async_rpc_launcher=_rpc, rpc_waiter=list)
    with pytest.raises(RuntimeError, match="EPLB expert layout changed"):
        ldr.control(models[0], ldr.encode_command("execute_sync", {"version": 1}))
    staging.execute_schedule_cpu_sim(drv.plan_and_bind(**bkw).slots_by_src, {0: aw0}, rw_map, 65536)
    assert _eq(w2(0, 0), ew2[1]) and _eq(w2(1, 0), ew2[1])
    assert drv.check_eplb_layout_changed(rollout_engines=[models[:1]], async_rpc_launcher=_rpc, rpc_waiter=list)
    monkeypatch.setattr(ldr, "expert_location_fingerprint", lambda _=None: "")
    with pytest.raises(RuntimeError, match="expert_location_fingerprint is empty"):
        ldr.control(models[0], ldr.encode_command("init_endpoint", {"slot_bytes": 65536, "allocate_rx": False}))
    with pytest.raises(RuntimeError, match="EPLB expert layout changed or unavailable"):
        ldr.control(models[0], ldr.encode_command("execute_sync", {"version": 2}))
    drv.close()


def test_zero_fallback_tied_embeddings_and_lazy_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    sb = _stubs(monkeypatch)
    emb = sb.Emb(64, 16, 0, 1)
    m = _mod(model=_mod(embed_tokens=emb), lm_head=emb)
    sp = {"model.embed_tokens.weight": {"shape": [64, 16], "dtype": "torch.bfloat16"}}
    regs, rejs = _dtr(m, 0, sp, valid_tp_pairs={(0, 1)})
    assert rejs == [] and {r["hf"] for r in regs} == set(sp)
    dr = _dtr(m, 0, sp | {"lm_head.weight": sp["model.embed_tokens.weight"]}, valid_tp_pairs={(0, 1)})[1]
    assert "model.embed_tokens.weight" in dr or "lm_head.weight" in dr
    pp0 = _mod(model=_mod(embed_tokens=sb.Emb(64, 16, 0, 1)))
    pp1 = _mod(lm_head=sb.Head(64, 16, 0, 1), config=SimpleNamespace(tie_word_embeddings=True))
    pp1_vlm = _mod(
        lm_head=sb.Head(64, 16, 0, 1),
        config=SimpleNamespace(tie_word_embeddings=False, text_config=SimpleNamespace(tie_word_embeddings=True)),
    )
    pp1_untied = _mod(
        lm_head=sb.Head(64, 16, 0, 1),
        config=SimpleNamespace(tie_word_embeddings=False, text_config=SimpleNamespace(tie_word_embeddings=False)),
    )
    assert _dtr(pp0, 0, sp, valid_tp_pairs={(0, 1)})[1] == []
    assert _dtr(pp1, 0, sp, valid_tp_pairs={(0, 1)})[1] == ["model.embed_tokens.weight"]
    assert _dtr(pp1_vlm, 0, sp, valid_tp_pairs={(0, 1)})[1] == ["model.embed_tokens.weight"]
    assert _dtr(pp1_untied, 0, sp, valid_tp_pairs={(0, 1)})[1] == []
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[4])}
    code = "import sys, relax.backends.sglang.shard_p2p_loader, relax.distributed.checkpoint_service.backends.device_direct; bad = [x for x in sys.modules if x.startswith(('relax.backends.megatron', 'megatron', 'flash_mla'))]; assert not bad, bad"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
