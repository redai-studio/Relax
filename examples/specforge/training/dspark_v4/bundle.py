# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bundle a trained drafter in the official DSpark-V4 layout (SpecForge
e8b4ea7)."""

from __future__ import annotations

import errno
import json
import os
import shutil
from typing import Dict

import torch

from examples.specforge.training.dspark_v4.official_weights import (
    FP4_GROUP,
    FP8_BLOCK,
    _read_safetensors_header,
    dequant_fp4_packed,
    dequant_fp8_block,
    iter_official_tensors,
)
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

FP4_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def quant_fp8_block(weight: torch.Tensor):
    """bf16 [out, in] -> (fp8 e4m3 weight, e8m0 scale [out/128, in/128])."""
    out_dim, in_dim = weight.shape
    assert out_dim % FP8_BLOCK == 0 and in_dim % FP8_BLOCK == 0, weight.shape
    w = weight.float().view(out_dim // FP8_BLOCK, FP8_BLOCK, in_dim // FP8_BLOCK, FP8_BLOCK)
    amax = w.abs().amax(dim=(1, 3)).clamp_min(1e-30)  # [bOut, bIn]
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (w / scale[:, None, :, None]).clamp(-448.0, 448.0)
    q = q.view(out_dim, in_dim).to(torch.float8_e4m3fn)
    return q, scale.to(torch.float8_e8m0fnu)


def quant_fp4_packed(weight: torch.Tensor):
    """bf16 [out, in] -> (packed int8 [out, in//2], e8m0 scale [out, in//32]).

    Values snap to the nearest e2m1 grid point; packing order matches the
    reference decode (low nibble = even element).
    """
    out_dim, in_dim = weight.shape
    assert in_dim % FP4_GROUP == 0, weight.shape
    w = weight.float().view(out_dim, in_dim // FP4_GROUP, FP4_GROUP)
    amax = w.abs().amax(dim=-1).clamp_min(6.0 * 2.0**-126)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 6.0)))
    q = (w / scale[:, :, None]).clamp(-6.0, 6.0).view(out_dim, in_dim)

    sign = q < 0
    mag = q.abs()
    # bucketize assigns ties to the lower code. Shift odd boundaries down
    # one float32 ULP so their exact ties go to the upper, even code.
    midpoints = (FP4_POS[:-1] + FP4_POS[1:]) / 2
    midpoints[1::2] = torch.nextafter(midpoints[1::2], torch.tensor(0.0))
    code = torch.bucketize(mag, midpoints)
    nibble = (code + torch.where(sign, 8, 0)).to(torch.uint8)

    nibble = nibble.view(out_dim, in_dim // 2, 2)
    packed = (nibble[..., 0] | (nibble[..., 1] << 4)).view(torch.int8)
    return packed, scale.to(torch.float8_e8m0fnu)


def _official_headers(snapshot: str) -> Dict[str, dict]:
    index = json.load(open(os.path.join(snapshot, "model.safetensors.index.json")))
    weight_map = index["weight_map"]
    shards = sorted({v for k, v in weight_map.items() if k.startswith("mtp.")})
    headers: Dict[str, dict] = {}
    for shard in shards:
        path = os.path.join(snapshot, shard)
        header = _read_safetensors_header(path)
        for key, meta in header.items():
            if key.startswith("mtp."):
                headers[key] = dict(meta, shard=shard)
    return headers


def quantize_state(state: Dict[str, torch.Tensor], headers: Dict[str, dict]) -> Dict[str, torch.Tensor]:
    """Quantize a bf16 mtp state dict to the official per-tensor dtypes."""
    out: Dict[str, torch.Tensor] = {}
    for key, meta in headers.items():
        if key.endswith(".scale"):
            continue
        dtype = meta["dtype"]
        base = key[: -len(".weight")] if key.endswith(".weight") else key
        tensor = state[key]
        if dtype == "F8_E4M3":
            q, s = quant_fp8_block(tensor)
            out[key], out[base + ".scale"] = q, s
        elif dtype == "I8":
            q, s = quant_fp4_packed(tensor)
            out[key], out[base + ".scale"] = q, s
        elif dtype == "F32":
            out[key] = tensor.float()
        elif dtype == "BF16":
            out[key] = tensor.to(torch.bfloat16)
        else:
            raise ValueError(f"unexpected official dtype {dtype} for {key}")
        assert tuple(out[key].shape) == tuple(meta["shape"]), (
            key,
            tuple(out[key].shape),
            meta["shape"],
        )
    return out


def verify_against_official(bundle: Dict[str, torch.Tensor], headers) -> None:
    dtype_names = {
        torch.float8_e4m3fn: "F8_E4M3",
        torch.float8_e8m0fnu: "F8_E8M0",
        torch.int8: "I8",
        torch.bfloat16: "BF16",
        torch.float32: "F32",
    }
    assert set(bundle) == set(headers), (
        sorted(set(headers) - set(bundle))[:5],
        sorted(set(bundle) - set(headers))[:5],
    )
    for key, meta in headers.items():
        got = bundle[key]
        assert dtype_names[got.dtype] == meta["dtype"], (key, got.dtype, meta["dtype"])
        assert tuple(got.shape) == tuple(meta["shape"]), (key, got.shape, meta["shape"])


def load_draft_state(source: str) -> Dict[str, torch.Tensor]:
    """mtp.* bf16 state from an HF export dir or a training checkpoint."""
    if os.path.isdir(source):
        candidates = [name for name in os.listdir(source) if name.endswith(".safetensors")]
        if candidates:
            from safetensors.torch import safe_open

            state = {}
            for name in candidates:
                with safe_open(os.path.join(source, name), framework="pt", device="cpu") as handle:
                    for key in handle.keys():
                        state[key] = handle.get_tensor(key)
            return {k: v for k, v in state.items() if k.startswith(("mtp.", "markov_head.", "confidence_head."))}
    from specforge.export.checkpoint_io import resolve_training_state

    state = resolve_training_state(source)
    return dict(state["draft_state_dict"])


def _normalize_head_keys(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Accept module-tree head naming (warm-start dirs) alongside official."""
    stages = {int(k.split(".")[1]) for k in state if k.startswith("mtp.")}
    last = max(stages)
    out = {}
    for key, value in state.items():
        if key.startswith(("markov_head.", "confidence_head.")):
            key = f"mtp.{last}.{key}"
        out[key] = value
    return out


def self_test(snapshot: str) -> None:
    logger.info("quantizer round-trip self-test on official weights ...")
    headers = _official_headers(snapshot)
    raw = dict(iter_official_tensors(snapshot))
    checked = 0
    for key, meta in headers.items():
        if key.endswith(".scale"):
            continue
        base = key[: -len(".weight")] if key.endswith(".weight") else key
        tensor = raw[key]
        if meta["dtype"] == "F8_E4M3":
            deq = dequant_fp8_block(tensor, raw[base + ".scale"])
            q, s = quant_fp8_block(deq)
            rt = dequant_fp8_block(q, s)
        elif meta["dtype"] == "I8":
            deq = dequant_fp4_packed(tensor, raw[base + ".scale"])
            q, s = quant_fp4_packed(deq)
            rt = dequant_fp4_packed(q, s)
        else:
            continue
        if not torch.equal(rt, deq):
            diff = (rt.float() - deq.float()).abs()
            raise AssertionError(f"{key}: round-trip mismatch, max abs diff {diff.max().item()}")
        checked += 1
    logger.info(f"self-test PASS: {checked} quantized tensors round-trip exactly")


_LINK_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
)


def bundle(draft_source: str, output_dir: str, snapshot: str) -> None:
    if os.path.realpath(output_dir) == os.path.realpath(snapshot):
        raise ValueError("bundle output directory must differ from the target snapshot")

    headers = _official_headers(snapshot)
    logger.info(f"loading trained drafter state from {draft_source} ...")
    state = _normalize_head_keys(load_draft_state(draft_source))
    expected_keys = {k for k in headers if not k.endswith(".scale")}
    missing = sorted(expected_keys - set(state))
    extra = sorted(set(state) - expected_keys)
    assert not missing, f"drafter state missing tensors: {missing[:8]}"
    assert not extra, f"drafter state has unexpected tensors: {extra[:8]}"

    logger.info("quantizing to official layout ...")
    quantized = quantize_state(state, headers)
    verify_against_official(quantized, headers)

    os.makedirs(output_dir, exist_ok=True)
    index = json.load(open(os.path.join(snapshot, "model.safetensors.index.json")))
    weight_map = index["weight_map"]
    mtp_shards = sorted({headers[k]["shard"] for k in headers})
    target_shards = sorted({v for k, v in weight_map.items() if k not in headers} - set(mtp_shards))
    # Shards that mix target and mtp tensors would need rewriting; the official
    # layout keeps them disjoint (46-48 are mtp-only), assert that holds.
    mixed = {weight_map[k] for k in weight_map if k not in headers} & set(mtp_shards)
    assert not mixed, f"target tensors share mtp shards: {sorted(mixed)}"

    def _link(src: str, dst: str) -> None:
        # HF snapshots are symlink farms into blobs/; link the real file so
        # the bundle stands alone (a linked relative symlink would dangle).
        source = os.path.realpath(src)
        if os.path.exists(dst) and os.path.samefile(source, dst):
            if os.path.islink(dst):
                raise ValueError(f"bundle symlink points to the source file: {dst}")
            return
        if os.path.lexists(dst):
            os.remove(dst)
        try:
            os.link(source, dst)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copy2(source, dst)

    for name in target_shards:
        _link(os.path.join(snapshot, name), os.path.join(output_dir, name))
    for name in _LINK_FILES:
        src = os.path.join(snapshot, name)
        if os.path.exists(src):
            _link(src, os.path.join(output_dir, name))
    enc_src = os.path.join(snapshot, "encoding")
    enc_dst = os.path.join(output_dir, "encoding")
    if os.path.isdir(enc_src) and not os.path.exists(enc_dst):
        shutil.copytree(enc_src, enc_dst)

    from safetensors.torch import save_file

    for shard in mtp_shards:
        tensors = {k: quantized[k].contiguous() for k in sorted(headers) if headers[k]["shard"] == shard}
        out_path = os.path.join(output_dir, shard)
        logger.info(f"writing {shard} ({len(tensors)} tensors) ...")
        save_file(tensors, out_path)

    # Final verification: identical key set + dtype/shape per tensor.
    got_headers = _official_headers(output_dir)
    for key, meta in headers.items():
        got = got_headers[key]
        assert got["dtype"] == meta["dtype"], (key, got["dtype"], meta["dtype"])
        assert got["shape"] == meta["shape"], (key, got["shape"], meta["shape"])
    import filecmp

    assert filecmp.cmp(
        os.path.join(output_dir, "config.json"),
        os.path.join(snapshot, "config.json"),
        shallow=False,
    ), "config.json differs from official"
    logger.info(f"bundle complete: {output_dir}")
