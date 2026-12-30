# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import socket
import time
import uuid
from typing import NamedTuple

import ray
import torch
from ray import ObjectRef

from relax.distributed.scale_weight_sync_precheck import launch_probe, transport_fingerprint
from relax.utils import device as device_utils
from relax.utils import scale_utils
from relax.utils.env import Envs
from relax.utils.http_utils import _wrap_ipv6
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


class MixedFull(NamedTuple):
    """The first shared_count receivers use IPC. The rest share one NCCL group."""

    shared_count: int
    group_name: str


def precheck_colocate_receiver(
    engines: list, local_gpu_count: int, timeout: float
) -> tuple[bool, bool, tuple[ObjectRef, ...]]:
    """Verify sender-to-candidate NCCL.

    Return any receiver probes still needing an exit ACK.
    """
    if timeout <= 5 or not engines:
        return False, True, ()
    deadline = time.monotonic() + timeout
    refs = []
    process = None
    success = False
    try:
        if device_utils.get_dist_backend() != "nccl":
            return False, True, ()
        device = torch.cuda.current_device()
        if torch.cuda.mem_get_info(device)[0] < Envs.RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MIN_FREE_BYTES:
            logger.warning("[Colocate FULL] Insufficient GPU memory on the NCCL probe sender")
            return False, True, ()
        address = _wrap_ipv6(ray._private.services.get_node_ip_address())
        with socket.socket() as sock:
            sock.bind(("", 0))
            port = str(sock.getsockname()[1])
        token = f"colocate-precheck-{uuid.uuid4().hex}"
        world_size = 1 + len(engines) * local_gpu_count
        probe_timeout = deadline - time.monotonic() - 4  # reserve time for child exit ACKs
        if probe_timeout <= 0:
            return False, True, ()
        expires_at = time.time() + probe_timeout
        process = launch_probe(address, port, 0, world_size, device, probe_timeout, token)
        for i, engine in enumerate(engines):
            refs.append(
                engine.run_scale_weight_sync_precheck.remote(
                    master_address=address,
                    ports=",".join([port] * local_gpu_count),
                    group_rank=1 + i * local_gpu_count,
                    run_token=token,
                    tp_size=local_gpu_count,
                    timeout_secs=probe_timeout,
                    world_size=world_size,
                    expires_at=expires_at,
                )
            )
        success = process.wait(timeout=max(0, deadline - time.monotonic() - 4)) == 0
    except Exception:
        logger.exception("[Colocate FULL] NCCL precheck failed")
    finally:
        sender_stopped = process is None
        if process is not None:
            try:
                scale_utils._terminate_probe_process(process, grace_secs=0.5)
                sender_stopped = process.poll() is not None
            except OSError:
                logger.exception("[Colocate FULL] Could not stop the sender probe")
    if refs:
        try:
            replies = ray.get(refs, timeout=max(0, deadline - time.monotonic()))
            if all(reply.get("stopped", True) for reply in replies):
                sender = {"fingerprint": transport_fingerprint()}
                for reply in replies:
                    if not reply.get("success") or not isinstance(reply.get("fingerprint"), dict):
                        failed_rank = next((rank for rank in reply.get("results", []) if not rank["success"]), {})
                        logger.warning(
                            "[Colocate FULL] Receiver probe %s failed: category=%s rank=%s exit=%s error=%s",
                            token,
                            reply.get("category"),
                            failed_rank.get("local_rank"),
                            failed_rank.get("returncode"),
                            (failed_rank.get("log_tail") or "")[-1000:],
                        )
                        return False, sender_stopped, ()
                    compatible, reason = scale_utils._scale_weight_sync_precheck_fingerprints_match(sender, reply)
                    if not compatible:
                        logger.warning("[Colocate FULL] Receiver probe %s transport mismatch: %s", token, reason)
                        return False, sender_stopped, ()
                return success and sender_stopped, sender_stopped, ()
        except Exception:
            logger.exception("[Colocate FULL] Could not collect receiver probe acknowledgments")
    return False, sender_stopped, tuple(refs)
