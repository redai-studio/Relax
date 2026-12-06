# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from typing import Any

import torch


def layout_of(tensor: torch.Tensor) -> dict:
    if not tensor.is_contiguous():
        raise NotImplementedError("P2P currently requires contiguous target parameters")
    return dict(
        shape=list(tensor.shape),
        stride=list(tensor.stride()),
        dtype=str(tensor.dtype),
        nbytes=tensor.numel() * tensor.element_size(),
        address=tensor.data_ptr(),
    )


def create_agent() -> Any:
    import uuid

    from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

    agent = nixl_agent(
        f"relax-p2p-{uuid.uuid4()}",
        nixl_agent_config(backends=["UCX"], sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT),
    )
    if "UCX" not in agent.get_plugin_list():
        raise RuntimeError("NIXL UCX plugin is required for P2P")
    return agent
