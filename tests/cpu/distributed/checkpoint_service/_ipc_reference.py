# Copyright (c) 2026 Relax Authors. All Rights Reserved.


def rectangle_views(source, target, write):
    views = []
    for tensor, side in ((source, "src"), (target, "dst")):
        itemsize = tensor.element_size()
        views.append(
            tensor.as_strided(
                (write["rows"], write["row_bytes"] // itemsize),
                (write[f"{side}_stride"] // itemsize, 1),
                tensor.storage_offset() + write[f"{side}_offset"] // itemsize,
            )
        )
    return views
