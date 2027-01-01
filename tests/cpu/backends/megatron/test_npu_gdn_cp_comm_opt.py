# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU/Gloo regression tests for the Megatron v0.18 GDN CP communication patch."""

from __future__ import annotations

import inspect
import json
import math
import os
import subprocess
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from relax.utils.env import Envs, known_env_names, validate_env
from relax.utils.utils import post_process_env


REPO_ROOT = Path(__file__).resolve().parents[4]


def _require_npu_megatron_patch():
    """Return patched (PackedSeqParams, gated_delta_net, mamba_context_parallel) or skip.

    Relax's default CPU CI container builds against the CUDA Megatron tree where
    ``docker/npu_patch/megatron.patch`` is not applied. Skip the patched-module
    Gloo tests cleanly there while running them in full whenever the NPU patch
    is present.
    """
    packed_mod = pytest.importorskip("megatron.core.packed_seq_params")
    gdn = pytest.importorskip("megatron.core.ssm.gated_delta_net")
    mcp = pytest.importorskip("megatron.core.ssm.mamba_context_parallel")
    if not hasattr(gdn, "_PermuteAlongDim") or not hasattr(gdn, "_build_thd_cp_a2a_perm"):
        pytest.skip("Requires Megatron with docker/npu_patch/megatron.patch applied")
    if "skip_sections" not in inspect.signature(mcp._all_to_all_cp2hp).parameters:
        pytest.skip("Requires Megatron with docker/npu_patch/megatron.patch applied")
    return packed_mod.PackedSeqParams, gdn, mcp


def test_env_registers_and_propagates_gdn_cp_flags(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("RELAX_", "SLIME_")):
            monkeypatch.delenv(name, raising=False)
    assert {"RELAX_GDN_A2A_ALIGN_BYTES", "RELAX_GDN_LOCAL_GATE"} <= known_env_names()
    assert Envs.RELAX_GDN_A2A_ALIGN_BYTES == 512
    assert Envs.RELAX_GDN_LOCAL_GATE is True

    monkeypatch.setenv("RELAX_STRICT_ENV", "1")
    monkeypatch.setenv("RELAX_GDN_A2A_ALIGN_BYTES", "0")
    monkeypatch.setenv("RELAX_GDN_LOCAL_GATE", "0")
    validate_env()
    assert Envs.RELAX_GDN_A2A_ALIGN_BYTES == 0
    assert Envs.RELAX_GDN_LOCAL_GATE is False

    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    args = SimpleNamespace(
        fully_async=False,
        use_dynamic_batch_size=False,
        rollout_batch_size=1,
        n_samples_per_prompt=1,
        partial_rollout=False,
        use_dynamic_global_batch_size=False,
        over_sampling_batch_size=1,
    )
    runtime_env = post_process_env(args, {"env_vars": {}})["env_vars"]
    assert runtime_env["RELAX_GDN_A2A_ALIGN_BYTES"] == "0"
    assert runtime_env["RELAX_GDN_LOCAL_GATE"] == "0"

    monkeypatch.setenv("RELAX_GDN_A2A_ALIGN_BYTES", "not-an-int")
    with pytest.raises(ValueError, match="RELAX_GDN_A2A_ALIGN_BYTES"):
        validate_env()

    monkeypatch.setenv("RELAX_GDN_A2A_ALIGN_BYTES", "512")
    monkeypatch.setenv("RELAX_GDN_LOCAL_GATE", "maybe")
    with pytest.raises(ValueError, match="RELAX_GDN_LOCAL_GATE"):
        validate_env()


def test_runtime_env_npu_forwards_gdn_cp_flags():
    script = REPO_ROOT / "scripts/entrypoint/runtime-env-npu.sh"
    build_res = subprocess.run(
        [
            "bash",
            "-c",
            (
                f'source "{script}"; '
                'export RELAX_GDN_A2A_ALIGN_BYTES="0" RELAX_GDN_LOCAL_GATE="0"; '
                "build_910c_runtime_env <<< '{\"env_vars\":{}}'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    built = json.loads(build_res.stdout)["env_vars"]
    assert built["RELAX_GDN_A2A_ALIGN_BYTES"] == "0"
    assert built["RELAX_GDN_LOCAL_GATE"] == "0"
    propagated = set(built["RELAX_PROPAGATE_ENV_VARS"].split(","))
    assert {"RELAX_GDN_A2A_ALIGN_BYTES", "RELAX_GDN_LOCAL_GATE"} <= propagated

    merge_res = subprocess.run(
        [
            "bash",
            "-c",
            (
                f'unset RUNTIME_ENV_JSON; source "{script}"; '
                'export RELAX_GDN_A2A_ALIGN_BYTES="256" RELAX_GDN_LOCAL_GATE="0"; '
                "merge_910c_recipe_runtime_env 0"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    merged = json.loads(merge_res.stdout)["env_vars"]
    assert merged["RELAX_GDN_A2A_ALIGN_BYTES"] == "256"
    assert merged["RELAX_GDN_LOCAL_GATE"] == "0"
    merged_propagated = set(merged["RELAX_PROPAGATE_ENV_VARS"].split(","))
    assert {"RELAX_GDN_A2A_ALIGN_BYTES", "RELAX_GDN_LOCAL_GATE"} <= merged_propagated


def test_dcp_gdn_forward_tolerates_missing_linear_cp_mode():
    pytest.importorskip("megatron.core.ssm.gated_delta_net")
    from relax.backends.megatron import model as gdn_model

    calls = []

    def spy_orig(self, hidden_states, attention_mask, inference_context=None, packed_seq_params=None, *args, **kwargs):
        calls.append((hidden_states, attention_mask, inference_context, packed_seq_params, args, kwargs))
        return ("orig", hidden_states)

    fake_gdn_cls = type("FakeGatedDeltaNet", (), {"forward": spy_orig})
    with patch("megatron.core.ssm.gated_delta_net.GatedDeltaNet", fake_gdn_cls):
        gdn_model._patch_gdn_for_dynamic_cp(None)

    class _FakeGroup:
        def size(self):
            return 4

        def rank(self):
            return 1

    module = SimpleNamespace(
        pg_collection=SimpleNamespace(cp=_FakeGroup()),
        cp_size=4,
        config=SimpleNamespace(),
    )
    packed = SimpleNamespace(cp_group=_FakeGroup(), local_cp_size=4, qkv_format="thd")
    out = fake_gdn_cls.forward(module, "hs", "mask", None, packed, extra=1)
    assert out == ("orig", "hs")
    assert calls == [("hs", "mask", None, packed, (), {"extra": 1})]


@contextmanager
def _environment(**updates):
    previous = {name: os.environ.get(name) for name in updates}
    try:
        for name, value in updates.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = str(value)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _a2a_spy():
    records = []
    original = dist.all_to_all_single

    def spy(output, input_, *args, **kwargs):
        group = kwargs.get("group")
        if group is None and len(args) >= 5:
            group = args[4]
        world_size = group.size() if group is not None else dist.get_world_size()
        records.append(
            {
                "bytes_per_peer": input_.numel() // world_size * input_.element_size(),
                "contiguous": input_.is_contiguous(),
                "width": input_.shape[-1],
            }
        )
        return original(output, input_, *args, **kwargs)

    dist.all_to_all_single = spy
    try:
        yield records
    finally:
        dist.all_to_all_single = original


class _RecordOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.add(func)
        return func(*args, **(kwargs or {}))


def _reference_cp2hp(mcp, input_, group, split_sections=None, skip_sections=None):
    if split_sections is not None:
        sections = torch.split(input_, split_sections, dim=-1)
        outputs = [
            _reference_cp2hp(mcp, section, group)
            for index, section in enumerate(sections)
            if skip_sections is None or not skip_sections[index]
        ]
        return torch.cat(outputs, dim=-1)
    sequence, batch, hidden = input_.shape
    cp_size = group.size()
    flat = input_.reshape(-1, hidden)
    send = torch.cat(torch.split(flat, hidden // cp_size, dim=1), dim=0)
    received = mcp.all_to_all(group, send)
    return received.reshape(sequence * cp_size, batch, hidden // cp_size)


def _reference_hp2cp(mcp, input_, group):
    sequence, batch, hidden = input_.shape
    cp_size = group.size()
    received = mcp.all_to_all(group, input_.reshape(-1, hidden))
    pieces = torch.split(received, (sequence // cp_size) * batch, dim=0)
    return torch.cat(pieces, dim=-1).reshape(sequence // cp_size, batch, hidden * cp_size)


def _run_exchange(function, values, grad, group, align_bytes):
    source = values.detach().clone().requires_grad_(True)
    with _environment(RELAX_GDN_A2A_ALIGN_BYTES=align_bytes), _a2a_spy() as records:
        output = function(source, group)
        output.backward(grad)
    return output.detach(), source.grad.detach(), records


def _assert_aligned(records, cp_size):
    if cp_size == 1:
        assert records == []
        return
    assert len(records) == 2
    for record in records:
        assert record["contiguous"]
        assert record["bytes_per_peer"] % 512 == 0


def _exchange_worker(rank, store, cp_size):
    from megatron.core.ssm import mamba_context_parallel as mcp

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=cp_size, timeout=timedelta(seconds=120))
    try:
        group = dist.group.WORLD
        generator = torch.Generator().manual_seed(1700 + rank)
        t_local = 11
        hidden = 3
        for direction in ("cp2hp", "hp2cp"):
            sequence = t_local if direction == "cp2hp" else t_local * cp_size
            width = hidden * cp_size if direction == "cp2hp" else hidden
            values = torch.randn(sequence, 1, width, dtype=torch.bfloat16, generator=generator)
            reference_function = (
                (lambda x, g: _reference_cp2hp(mcp, x, g))
                if direction == "cp2hp"
                else (lambda x, g: _reference_hp2cp(mcp, x, g))
            )
            optimized_function = mcp._all_to_all_cp2hp if direction == "cp2hp" else mcp._all_to_all_hp2cp
            reference_input = values.detach().clone().requires_grad_(True)
            reference_output = reference_function(reference_input, group)
            grad = torch.randn(reference_output.shape, dtype=torch.bfloat16, generator=generator)
            reference_output.backward(grad)

            aligned = _run_exchange(optimized_function, values, grad, group, 512)
            disabled = _run_exchange(optimized_function, values, grad, group, 0)
            for actual in (aligned, disabled):
                torch.testing.assert_close(actual[0], reference_output.detach(), rtol=0, atol=0)
                torch.testing.assert_close(actual[1], reference_input.grad, rtol=0, atol=0)
            torch.testing.assert_close(aligned[0], disabled[0], rtol=0, atol=0)
            torch.testing.assert_close(aligned[1], disabled[1], rtol=0, atol=0)
            _assert_aligned(aligned[2], cp_size)
            if cp_size > 1:
                assert disabled[2][0]["bytes_per_peer"] % 512 != 0

        sections = (8, 16, 8)
        skipped = (False, True, False)
        values = torch.randn(t_local, 1, sum(sections), dtype=torch.bfloat16, generator=generator)

        def optimized(source, group):
            return mcp._all_to_all_cp2hp(source, group, split_sections=sections, skip_sections=skipped)

        def reference(source, group):
            return _reference_cp2hp(mcp, source, group, split_sections=sections, skip_sections=skipped)

        reference_input = values.detach().clone().requires_grad_(True)
        reference_output = reference(reference_input, group)
        grad = torch.randn(reference_output.shape, dtype=torch.bfloat16, generator=generator)
        reference_output.backward(grad)
        aligned = _run_exchange(optimized, values, grad, group, 512)
        disabled = _run_exchange(optimized, values, grad, group, 0)
        for actual in (aligned, disabled):
            torch.testing.assert_close(actual[0], reference_output.detach(), rtol=0, atol=0)
            torch.testing.assert_close(actual[1], reference_input.grad, rtol=0, atol=0)
            skipped_gradient = actual[1][..., sections[0] : sections[0] + sections[1]]
            torch.testing.assert_close(skipped_gradient, torch.zeros_like(skipped_gradient), rtol=0, atol=0)
        _assert_aligned(aligned[2], cp_size)
        if cp_size > 1:
            assert disabled[2][0]["bytes_per_peer"] % 512 != 0
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("cp_size", [1, 2, 4, 8])
def test_gdn_a2a_alignment_matches_unpadded_reference(cp_size, tmp_path):
    _require_npu_megatron_patch()
    torch.multiprocessing.spawn(
        _exchange_worker, args=((tmp_path / "gloo").as_uri(), cp_size), nprocs=cp_size, join=True
    )


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_permute_along_dim_inverse_gather_forward_backward(dim):
    _, gdn, _ = _require_npu_megatron_patch()
    torch.manual_seed(41)
    shape = (7, 3, 5)
    size = shape[dim]
    permutation = torch.randperm(size)
    inverse = torch.argsort(permutation)
    values = torch.randn(shape, dtype=torch.float64)
    grad = torch.randn(shape, dtype=torch.float64)
    inputs = [values.detach().clone().requires_grad_(True) for _ in range(2)]
    expected = inputs[0].index_select(dim, permutation)
    actual = gdn._PermuteAlongDim.apply(inputs[1], permutation, inverse, dim)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected.backward(grad)
    with _RecordOps() as backward:
        actual.backward(grad)
    torch.testing.assert_close(inputs[1].grad, inputs[0].grad, rtol=0, atol=0)
    assert backward.ops.isdisjoint(
        {
            torch.ops.aten.index_add.default,
            torch.ops.aten.index_add_.default,
            torch.ops.aten.scatter_add.default,
            torch.ops.aten.scatter_add_.default,
        }
    )


def _reference_thd_permutation(lengths, cp_size):
    total = sum(lengths)
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    rank_blocks = []
    for rank in range(cp_size):
        for start, end in zip(starts[:-1], starts[1:], strict=True):
            chunk = (end - start) // (2 * cp_size)
            for owner in (rank, 2 * cp_size - rank - 1):
                rank_blocks.append(torch.arange(start + owner * chunk, start + (owner + 1) * chunk))
    buffer_to_natural = torch.cat(rank_blocks)
    assert buffer_to_natural.numel() == total
    return torch.argsort(buffer_to_natural), buffer_to_natural


@pytest.mark.parametrize("cp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("length_factors", [[3, 1, 2], [1, 4, 2]])
def test_thd_cp_permutation_matches_multidoc_partition(cp_size, length_factors):
    _, gdn, _ = _require_npu_megatron_patch()
    lengths = [2 * cp_size * factor for factor in length_factors]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    idx, inv = gdn._build_thd_cp_a2a_perm(cu, cp_size, sum(lengths))
    expected_idx, expected_inv = _reference_thd_permutation(lengths, cp_size)
    torch.testing.assert_close(idx, expected_idx, rtol=0, atol=0)
    torch.testing.assert_close(inv, expected_inv, rtol=0, atol=0)

    torch.manual_seed(53)
    natural = torch.randn(sum(lengths), 1, 5, dtype=torch.float64)
    buffer = natural.index_select(0, expected_inv).detach().requires_grad_(True)
    reference = buffer.index_select(0, expected_idx)
    actual = gdn._PermuteAlongDim.apply(buffer, idx, inv, 0)
    grad = torch.randn(natural.shape, dtype=torch.float64)
    reference_grad = torch.autograd.grad(reference, buffer, grad, retain_graph=True)[0]
    actual_grad = torch.autograd.grad(actual, buffer, grad)[0]
    torch.testing.assert_close(actual, natural, rtol=0, atol=0)
    torch.testing.assert_close(actual_grad, reference_grad, rtol=0, atol=0)


class _FakeProj(nn.Module):
    def __init__(self, in_dim, out_dim, dtype):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False, dtype=dtype)

    def forward(self, input_):
        return self.linear(input_), None


def _reference_causal_conv1d(x, weight, bias=None, activation=None, cu_seqlens=None, **kwargs):
    width = weight.shape[-1]
    channels = x.shape[-1]
    weight = weight.unsqueeze(1).float()
    bias = bias.float() if bias is not None else None

    def run(segment):
        length = segment.shape[1]
        input_ = segment.float().transpose(1, 2).contiguous()
        output = F.conv1d(input_, weight, bias, padding=width - 1, groups=channels)[:, :, :length]
        return output.transpose(1, 2)

    if cu_seqlens is None:
        output = run(x)
    else:
        boundaries = cu_seqlens.tolist()
        output = torch.cat([run(x[:, boundaries[i] : boundaries[i + 1]]) for i in range(len(boundaries) - 1)], dim=1)
    if activation in ("silu", "swish"):
        output = F.silu(output)
    return output.to(x.dtype), None


def _reference_gdr(query, key, value, g, beta, cu_seqlens=None, **kwargs):
    output_dtype = query.dtype
    query, key, value, g, beta = (item.float() for item in (query, key, value, g, beta))
    if cu_seqlens is None:
        boundaries = [0, query.shape[1]]
    else:
        boundaries = cu_seqlens.tolist()
    outputs = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        q = query[:, start:end].transpose(1, 2)
        k = key[:, start:end].transpose(1, 2)
        v = value[:, start:end].transpose(1, 2)
        decay = g[:, start:end].cumsum(dim=1).transpose(1, 2)
        b = beta[:, start:end].transpose(1, 2)
        length = end - start
        mask = torch.tril(torch.ones(length, length, dtype=torch.bool, device=query.device))
        decay = ((decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp()) * mask
        attention = (q @ k.transpose(-1, -2)) * decay * b.unsqueeze(-1)
        outputs.append((attention @ v).transpose(1, 2))
    return torch.cat(outputs, dim=1).to(output_dtype), None


def _build_gdn(gdn, group, dtype):
    torch.manual_seed(99)
    module = object.__new__(gdn.GatedDeltaNet)
    nn.Module.__init__(module)
    module.config = SimpleNamespace(
        deterministic_mode=False,
        sequence_parallel=False,
        fp8=False,
        activation_func=F.silu,
        layernorm_epsilon=1e-6,
        params_dtype=dtype,
    )
    module.pg_collection = SimpleNamespace(cp=group, tp=None)
    module.cp_size = group.size()
    module.tp_size = 2
    module.sp_size = 1
    module.hidden_size = 16
    module.act_fn = F.silu
    module.activation = "silu"
    module.conv_kernel_dim = 4
    module.conv_bias = False
    module.key_head_dim = 128
    module.value_head_dim = 128
    module.num_key_heads = 8
    module.num_value_heads = 24
    module.qk_dim = module.key_head_dim * module.num_key_heads
    module.v_dim = module.value_head_dim * module.num_value_heads
    module.qk_dim_local_tp = module.qk_dim // module.tp_size
    module.v_dim_local_tp = module.v_dim // module.tp_size
    module.num_v_heads_local_tp = module.num_value_heads // module.tp_size
    in_dim = 2 * module.qk_dim_local_tp + 2 * module.v_dim_local_tp + 2 * module.num_v_heads_local_tp
    module.in_proj = _FakeProj(module.hidden_size, in_dim, dtype)
    module.out_proj = _FakeProj(module.v_dim_local_tp, module.hidden_size, dtype)
    module.conv_dim_local_tp = 2 * module.qk_dim_local_tp + module.v_dim_local_tp
    module.use_qk_l2norm = True
    module.conv1d = nn.Conv1d(
        module.conv_dim_local_tp,
        module.conv_dim_local_tp,
        kernel_size=module.conv_kernel_dim,
        groups=module.conv_dim_local_tp,
        bias=False,
        padding=module.conv_kernel_dim - 1,
        dtype=dtype,
    )
    module.A_log = nn.Parameter(torch.randn(module.num_v_heads_local_tp, dtype=dtype) * 0.5)
    module.dt_bias = nn.Parameter(torch.randn(module.num_v_heads_local_tp, dtype=dtype) * 0.2)
    module.out_norm = nn.RMSNorm(module.value_head_dim, eps=1e-6, dtype=dtype)
    module.gated_delta_rule = _reference_gdr
    return module


def _zigzag_local(natural, lengths, cp_size, rank):
    if cp_size == 1:
        return natural.contiguous()
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    parts = []
    for start, end in zip(starts[:-1], starts[1:], strict=True):
        chunk = (end - start) // (2 * cp_size)
        for owner in (rank, 2 * cp_size - rank - 1):
            parts.append(natural[start + owner * chunk : start + (owner + 1) * chunk])
    return torch.cat(parts).contiguous()


def _run_gdn(gdn, hidden, packed, group, local_gate, align_bytes):
    dtype = hidden.dtype
    module = _build_gdn(gdn, group, dtype)
    hidden = hidden.detach().clone().requires_grad_(True)
    with (
        _environment(RELAX_GDN_LOCAL_GATE=local_gate, RELAX_GDN_A2A_ALIGN_BYTES=align_bytes),
        _a2a_spy() as records,
    ):
        output, _ = module(hidden, attention_mask=None, packed_seq_params=packed)
        coefficient = torch.randn(
            output.shape, dtype=dtype, generator=torch.Generator().manual_seed(12345 + group.rank())
        )
        (output.float() * coefficient.float()).sum().backward()
    gradients = {name: parameter.grad.detach().clone() for name, parameter in module.named_parameters()}
    return output.detach(), hidden.grad.detach(), gradients, records


def _compare_gdn_runs(actual, expected, group, exact):
    rtol = 0 if exact else 2e-2
    atol = 0 if exact else 2e-2
    torch.testing.assert_close(actual[0], expected[0], rtol=rtol, atol=atol)
    torch.testing.assert_close(actual[1], expected[1], rtol=rtol, atol=atol)
    assert actual[2].keys() == expected[2].keys()
    for name in expected[2]:
        actual_grad = actual[2][name]
        expected_grad = expected[2][name]
        if name == "out_norm.weight" and not exact:
            actual_grad = actual_grad.float().clone()
            expected_grad = expected_grad.float().clone()
            dist.all_reduce(actual_grad, group=group)
            dist.all_reduce(expected_grad, group=group)
        torch.testing.assert_close(actual_grad.float(), expected_grad.float(), rtol=rtol, atol=atol)


def _padded_width_elems(row_bytes, width_elems):
    align_elems = 512 // math.gcd(row_bytes, 512)
    return (width_elems + align_elems - 1) // align_elems * align_elems


def test_cu_seqlens_cache_bypasses_inference_tensors():
    _, gdn, _ = _require_npu_megatron_patch()
    packed = SimpleNamespace()
    with torch.inference_mode():
        cu_q = torch.tensor([0, 4, 8], dtype=torch.int32)
        cu_kv = torch.tensor([0, 4, 8], dtype=torch.int32)
        assert gdn._packed_cu_seqlens_equal(packed, cu_q, cu_kv) is True
        assert not hasattr(packed, "_gdn_cu_seqlens_equal_cache")
        cu_kv[1] = 6
        assert gdn._packed_cu_seqlens_equal(packed, cu_q, cu_kv) is False

        cu_perm = torch.tensor([0, 4, 12], dtype=torch.int32)
        idx_a, _ = gdn._get_thd_cp_a2a_perm(packed, cu_perm, cp_size=2, t_global=12)
        assert not hasattr(packed, "_gdn_thd_cp_a2a_perm_cache")
        cu_perm[1] = 8
        idx_b, _ = gdn._get_thd_cp_a2a_perm(packed, cu_perm, cp_size=2, t_global=12)
        assert not torch.equal(idx_a, idx_b)


def _affine_free_out_norm_worker(rank, store):
    from megatron.core.ssm import gated_delta_net as gdn

    torch.set_num_threads(1)
    gdn.causal_conv1d = _reference_causal_conv1d
    gdn.l2norm = lambda x, *args, **kwargs: F.normalize(x.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        group = dist.group.WORLD
        module = _build_gdn(gdn, group, torch.bfloat16)
        module.out_norm = nn.RMSNorm(module.value_head_dim, eps=1e-6, elementwise_affine=False)
        assert hasattr(module.out_norm, "weight") and module.out_norm.weight is None
        hidden = torch.randn(20, 1, 16, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(7 + rank))
        with _environment(RELAX_GDN_LOCAL_GATE=1, RELAX_GDN_A2A_ALIGN_BYTES=512), _a2a_spy() as records:
            output, _ = module(hidden, attention_mask=None, packed_seq_params=None)
        assert output.shape == hidden.shape
        row_bytes = hidden.shape[0] * 2
        expected_full_elems = _padded_width_elems(row_bytes, 4120 // 2)
        assert records[0]["width"] == expected_full_elems
    finally:
        dist.destroy_process_group()


def test_gdn_affine_free_out_norm_falls_back_from_local_gate(tmp_path):
    _require_npu_megatron_patch()
    torch.multiprocessing.spawn(
        _affine_free_out_norm_worker,
        args=((tmp_path / "gloo_affine_free").as_uri(),),
        nprocs=2,
        join=True,
    )


def _local_gate_worker(rank, store, cp_size, packed):
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.ssm import gated_delta_net as gdn

    torch.set_num_threads(1)
    gdn.causal_conv1d = _reference_causal_conv1d
    gdn.l2norm = lambda x, *args, **kwargs: F.normalize(x.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=cp_size, timeout=timedelta(seconds=120))
    try:
        group = dist.group.WORLD
        lengths = [5, 11, 8] if cp_size == 1 and packed else [4 * cp_size, 10 * cp_size, 6 * cp_size]
        if not packed:
            lengths = [20 * cp_size]
        total = sum(lengths)
        generator = torch.Generator().manual_seed(4242)
        natural = torch.randn(total, 1, 16, dtype=torch.bfloat16, generator=generator)
        hidden = _zigzag_local(natural, lengths, cp_size, rank)
        if packed:
            cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
            packed_params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
        else:
            packed_params = None

        baseline = _run_gdn(gdn, hidden, packed_params, group, 0, 512)
        local = _run_gdn(gdn, hidden, packed_params, group, None, None)
        baseline_unpadded = _run_gdn(gdn, hidden, packed_params, group, 0, 0)
        local_unpadded = _run_gdn(gdn, hidden, packed_params, group, 1, 0)
        _compare_gdn_runs(baseline_unpadded, baseline, group, exact=True)
        _compare_gdn_runs(local_unpadded, local, group, exact=True)
        _compare_gdn_runs(local, baseline, group, exact=cp_size == 1)
        _compare_gdn_runs(local_unpadded, baseline, group, exact=cp_size == 1)

        if cp_size > 1:
            for records in (baseline[3], local[3]):
                assert len(records) == 4
                assert all(record["contiguous"] for record in records)
                assert all(record["bytes_per_peer"] % 512 == 0 for record in records)
            full_width_elems = 4120 // cp_size
            local_width_elems = 2584 // cp_size
            row_bytes = hidden.shape[0] * 2
            expected_full_elems = _padded_width_elems(row_bytes, full_width_elems)
            expected_local_elems = _padded_width_elems(row_bytes, local_width_elems)
            assert baseline[3][0]["width"] == baseline[3][-1]["width"] == expected_full_elems
            assert local[3][0]["width"] == local[3][-1]["width"] == expected_local_elems
            reduction = 1 - local[3][0]["bytes_per_peer"] / baseline[3][0]["bytes_per_peer"]
            assert 0.30 < reduction < 0.40
            assert baseline_unpadded[3][0]["bytes_per_peer"] % 512 != 0
            assert local_unpadded[3][0]["bytes_per_peer"] % 512 != 0
        else:
            assert baseline[3] == local[3] == []
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("packed", [False, True])
def test_gdn_local_gate_matches_full_exchange(cp_size, packed, tmp_path):
    _require_npu_megatron_patch()
    torch.multiprocessing.spawn(
        _local_gate_worker,
        args=((tmp_path / "gloo").as_uri(), cp_size, packed),
        nprocs=cp_size,
        join=True,
    )
