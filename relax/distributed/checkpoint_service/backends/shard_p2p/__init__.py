# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shard P2P: unified TMS-safe, bounded-staging weight sync backend."""

from .common import IPC_DTYPES, endpoint_identity_dict, host_boot_id, validate_worker_identity, worker_identity
from .layout import ExpertGeometry, MatrixShard, TensorRegion
from .schedule import (
    DEFAULT_SLOT_BYTES,
    PeerWriteOp,
    RectOp,
    SlotSchedule,
    SourceChunkSpec,
    SourceRegionSpec,
    TargetRegionSpec,
    TransferSlot,
    build_slot_schedule,
)
from .topology import (
    EndpointIdentity,
    HostAllGatherGroup,
    build_host_allgather_groups,
    build_replica_ring_relays,
    select_source_owner,
)


__all__ = [
    "DEFAULT_SLOT_BYTES",
    "EndpointIdentity",
    "ExpertGeometry",
    "HostAllGatherGroup",
    "IPC_DTYPES",
    "MatrixShard",
    "PeerWriteOp",
    "RectOp",
    "SlotSchedule",
    "SourceChunkSpec",
    "SourceRegionSpec",
    "TargetRegionSpec",
    "TensorRegion",
    "TransferSlot",
    "build_host_allgather_groups",
    "build_replica_ring_relays",
    "build_slot_schedule",
    "endpoint_identity_dict",
    "host_boot_id",
    "select_source_owner",
    "validate_worker_identity",
    "worker_identity",
]
