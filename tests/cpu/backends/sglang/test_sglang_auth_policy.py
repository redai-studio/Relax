# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SGLang admin-auth policy used by managed engine control requests."""

import pytest


auth = pytest.importorskip("sglang.srt.utils.auth")


@pytest.mark.parametrize(
    "admin_api_key,api_key,authorization_header,allowed",
    [
        (None, None, None, False),
        (None, "client-key", "Bearer client-key", False),
        ("admin-key", None, "Bearer admin-key", True),
        ("admin-key", None, None, False),
    ],
)
def test_admin_force_requires_admin_api_key(admin_api_key, api_key, authorization_header, allowed):
    decision = auth.decide_request_auth(
        method="POST",
        path="/begin_weight_update",
        authorization_header=authorization_header,
        api_key=api_key,
        admin_api_key=admin_api_key,
        auth_level=auth.AuthLevel.ADMIN_FORCE,
    )
    assert decision.allowed is allowed
