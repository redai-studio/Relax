# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Checkpoint names that SGLang must load in the same native invocation."""

from collections import defaultdict


# Name fragments that SGLang fuses pairwise inside a single load_weights() call,
# so both halves must land in the same sync chunk:
#   - MLA HF-style : q_a_proj + kv_a_proj_with_mqa -> fused_qkv_a_proj_with_mqa
#   - MLA DSv4-native: wq_a + wkv -> wqkv_a (deepseek_v4.py `fuse_wqa_wkv`)
#   - DSv4 compressor: wkv + wgate (deepseek_v4.py COMPRESSOR_PART)
# Each of those asserts its pending-pair cache is empty when the call ends.
#
# Matching replaces the fragment with a sentinel, so the REST of the name -- the
# `.weight` vs `.weight_scale_inv` tail included -- becomes the pairing key. That
# matters: quantize_params_fp8 emits weight and scale adjacently, so keying on a
# stripped suffix alone would pair wq_a.weight with wq_a.weight_scale_inv instead
# of with its wkv counterpart.
#
# Longest fragment wins, because ".wkv." is a substring of ".compressor.wkv.".
_FUSED_PAIR_FRAGMENTS = (
    (".q_a_proj.", ".kv_a_proj_with_mqa."),
    (".wq_a.", ".wkv."),
    (".compressor.wkv.", ".compressor.wgate."),
)
_PAIR_SENTINEL = "\x00"


def fused_pair_key(name: str) -> str | None:
    """Key that both halves of a fused pair map to, or None if `name` is not
    one.

    The sentinel carries the pair index, because two different families can
    leave identical text around their fragment: replacing ".wq_a." in
    `layers.N.attn.wq_a.weight` and ".compressor.wkv." in
    `layers.N.attn.compressor.wkv.weight` both yield `layers.N.attn<S>weight`,
    which would let a q_a half pair with a compressor half.
    """
    best = None  # (fragment, pair_index)
    for index, pair in enumerate(_FUSED_PAIR_FRAGMENTS):
        for fragment in pair:
            if fragment in name and (best is None or len(fragment) > len(best[0])):
                best = (fragment, index)
    if best is None:
        return None
    fragment, index = best
    return name.replace(fragment, f"{_PAIR_SENTINEL}{index}{_PAIR_SENTINEL}", 1)


_SPARSE_DTYPES = {"float16", "bfloat16", "float32", "float64"}
_SCALE_SUFFIXES = {"scale", "weight_scale_inv", "weight_scale"}


def encoded_member(name: str, dtype: str, shape: tuple | list) -> tuple[str, str] | None:
    """Use the native emitted representation.

    Ordinary floating weights stay sparse.
    """
    base, _, suffix = name.rpartition(".")
    if suffix in _SCALE_SUFFIXES:
        return base, "scale"
    if suffix == "weight_packed" or (suffix == "weight" and len(shape) >= 2 and dtype not in _SPARSE_DTYPES):
        return base, "weight"
    return None


def native_groups(entries):
    """Resolve packed + scale first, then fuse complete projections, including
    their scales."""
    modules = defaultdict(dict)
    groups = defaultdict(set)
    for name, dtype, shape in entries:
        member = encoded_member(name, dtype, shape)
        if member:
            base, role = member
            if role in modules[base]:
                raise ValueError(f"Duplicate encoded {role} for {base}")
            modules[base][role] = name
        else:
            key = fused_pair_key(name)
            if key is not None:
                groups[key].add(name)
    for base, members in modules.items():
        if members.keys() != {"weight", "scale"}:
            raise ValueError(f"Incomplete native weight and scale for {base}")
        key = fused_pair_key(base + ".weight") or base
        groups[key].update(members.values())
    return {key: names for key, names in groups.items() if len(names) > 1}


def native_weight_chunks(named_tensors, limit: int):
    """Stream indivisible native module inputs through bounded transfer
    buckets."""
    encoded = {}
    fused = {}
    bucket = []
    size = 0

    def units():
        for name, tensor in named_tensors:
            member = encoded_member(name, str(tensor.dtype).removeprefix("torch."), tensor.shape)
            unit = [(name, tensor)]
            if member:
                base, role = member
                other = encoded.pop(base, None)
                if other is None:
                    encoded[base] = (role, unit)
                    continue
                if other[0] == role:
                    raise ValueError(f"Duplicate encoded {role} for {base}")
                unit = other[1] + unit
                name = base + ".weight"
            key = fused_pair_key(name)
            if key is not None:
                other = fused.pop(key, None)
                if other is None:
                    fused[key] = unit
                    continue
                unit = other + unit
            yield unit
        if encoded:
            raise ValueError(f"Incomplete native packed inputs: {list(encoded)[:4]}")
        yield from fused.values()

    for unit in units():
        # Reserve alignment for dtype transitions in the wire format.
        amount = sum(value.nbytes + 7 for _, value in unit)
        if bucket and size + amount > limit:
            yield bucket
            bucket, size = [], 0
        bucket.extend(unit)
        size += amount
    if bucket:
        yield bucket
