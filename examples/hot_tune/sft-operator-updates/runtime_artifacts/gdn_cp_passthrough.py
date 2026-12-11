# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qualification artifact for the runtime GDN CP call site."""


def gdn_forward(original, layer, args, kwargs):
    return original(*args, **kwargs)
