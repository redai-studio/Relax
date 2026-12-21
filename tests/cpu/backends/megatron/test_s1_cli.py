# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import argparse

from relax.utils.arguments import get_slime_extra_args_provider


def test_switch():
    parser = get_slime_extra_args_provider()(argparse.ArgumentParser(allow_abbrev=False))
    assert parser.get_default("activation_gpu_pool_gib") == 10
    assert not parser.get_default("adaptive_activation_offload")
    args = parser.parse_args(["--adaptive-activation-offload", "--activation-gpu-pool-gib", "7"])
    assert args.activation_gpu_pool_gib == 7 and args.adaptive_activation_offload


def test_fractional_budget():
    parser = get_slime_extra_args_provider()(argparse.ArgumentParser(allow_abbrev=False))
    args = parser.parse_args(["--adaptive-activation-offload", "--activation-gpu-pool-gib", "1.75"])
    assert args.activation_gpu_pool_gib == 1.75
