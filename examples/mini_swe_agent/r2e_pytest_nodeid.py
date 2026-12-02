# Copyright (c) 2026 Relax Authors. All Rights Reserved.


def pytest_collection_modifyitems(items):
    for item in items:
        item.user_properties.append(("r2e_nodeid", item.nodeid))
