# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Device-only metadata for the isolated recompute FC1 integration."""

import triton
import triton.language as tl


@triton.jit
def _global_decode(amax):
    encode = tl.minimum(tl.div_rn(2688.0, amax), 3.4028234663852886e38)
    encode = tl.where((amax == 0.0) | (encode == 0.0), 1.0, encode)
    return tl.div_rn(1.0, encode)


@triton.jit
def prepare_fc1_metadata(Addresses, Amax, Bptrs, SFptrs, Alpha, E: tl.constexpr):
    expert = tl.arange(0, E)
    # The existing Weights.addresses order is packed, block_scales, amax.
    packed = tl.load(Addresses + 3 * expert)
    scales = tl.load(Addresses + 3 * expert + 1)
    max_address = tl.load(Addresses + 3 * expert + 2)
    weight_max = tl.load(max_address.to(tl.pointer_type(tl.float32)))
    activation_max = tl.load(Amax + expert)
    tl.store(Bptrs + expert, packed)
    tl.store(SFptrs + expert, scales)
    tl.store(Alpha + expert, _global_decode(activation_max) * _global_decode(weight_max))
