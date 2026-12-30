# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import time
from argparse import Namespace
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist

from relax.utils import device as device_utils
from relax.utils.logging_utils import get_logger
from relax.utils.memory_utils import available_memory, clear_memory, print_memory


logger = get_logger(__name__)

old_new_group_dict = {}
_wrap_low_level_call_enabled = False
# Megatron-FSDP captures the *raw* NCCL group (resolved by DeviceMesh, not the
# ReloadableProcessGroup wrapper) and reuses it every forward for param
# all-gather. Destroying/recreating groups mid-iteration aborts that raw comm and
# FSDP never sees the reloaded one -> "NCCL communicator was aborted". So under
# Megatron-FSDP we keep the groups alive (they are small NCCL comm buffers; FSDP
# already saves memory via sharding).
_skip_reload_for_fsdp = False


def monkey_patch_torch_dist(args: Namespace | None = None):
    global _wrap_low_level_call_enabled, _skip_reload_for_fsdp
    _wrap_low_level_call_enabled = args.enable_cuda_memory_check if args is not None else False
    _skip_reload_for_fsdp = getattr(args, "use_megatron_fsdp", False) if args is not None else False

    pid = os.getpid()
    if pid in old_new_group_dict:
        assert dist.old_new_group == old_new_group_dict[pid]
        return

    logger.info("Applying monkey patch to torch.distributed")

    old_new_group = dist.new_group
    old_new_group_dict[pid] = old_new_group
    dist.old_new_group = old_new_group
    use_reloadable_groups = True if args is None else args.offload_train

    def new_group(*args, **kwargs):
        group = old_new_group(*args, **kwargs)
        # Resident training never destroys/reloads groups. Keep the registered
        # native ProcessGroup metadata required by torch.compile collectives.
        if not use_reloadable_groups:
            return group
        # skip none nccl group.
        if len(args) >= 3 and args[2] == "gloo" or "backend" in kwargs and kwargs["backend"] == "gloo":
            return group

        # Get ranks from arguments
        if len(args) >= 1 and args[0] is not None:
            ranks = args[0]
        elif "ranks" in kwargs and kwargs["ranks"] is not None:
            ranks = kwargs["ranks"]
        else:
            # If no ranks specified, use all ranks in world
            ranks = list(range(dist.get_world_size()))

        if len(ranks) == 1:
            return group

        group = ReloadableProcessGroup(group, ranks)
        return group

    dist.new_group = new_group

    def get_new_query_function(func):
        """Wrap query functions (get_rank, get_world_size, etc.) without memory
        check."""

        def new_function(*args, **kwargs):
            args = tuple([arg.group if isinstance(arg, ReloadableProcessGroup) else arg for arg in args])
            kwargs = {k: (v.group if isinstance(v, ReloadableProcessGroup) else v) for k, v in kwargs.items()}
            return func(*args, **kwargs)

        return new_function

    def get_new_comm_function(func):
        """Wrap communication functions with memory check."""

        def new_function(*args, **kwargs):
            args = tuple([arg.group if isinstance(arg, ReloadableProcessGroup) else arg for arg in args])
            kwargs = {k: (v.group if isinstance(v, ReloadableProcessGroup) else v) for k, v in kwargs.items()}
            with _wrap_low_level_call():
                return func(*args, **kwargs)

        return new_function

    dist.get_rank = get_new_query_function(dist.get_rank)
    dist.get_world_size = get_new_query_function(dist.get_world_size)
    dist.get_backend = get_new_query_function(dist.get_backend)
    dist.get_global_rank = get_new_query_function(dist.get_global_rank)
    dist.get_group_rank = get_new_query_function(dist.get_group_rank)
    dist.get_process_group_ranks = get_new_query_function(dist.get_process_group_ranks)

    dist.all_reduce = get_new_comm_function(dist.all_reduce)
    dist.all_gather = get_new_comm_function(dist.all_gather)
    dist.all_gather_into_tensor = get_new_comm_function(dist.all_gather_into_tensor)
    for name in ("all_gather_single", "reduce_scatter_single"):
        if hasattr(dist, name):
            setattr(dist, name, get_new_comm_function(getattr(dist, name)))
    dist.all_gather_object = get_new_comm_function(dist.all_gather_object)
    dist.all_to_all = get_new_comm_function(dist.all_to_all)
    dist.all_to_all_single = get_new_comm_function(dist.all_to_all_single)
    dist.broadcast = get_new_comm_function(dist.broadcast)
    dist.reduce = get_new_comm_function(dist.reduce)
    dist.reduce_scatter = get_new_comm_function(dist.reduce_scatter)
    dist.reduce_scatter_tensor = get_new_comm_function(dist.reduce_scatter_tensor)
    dist.scatter = get_new_comm_function(dist.scatter)
    dist.gather = get_new_comm_function(dist.gather)
    dist.barrier = get_new_comm_function(dist.barrier)
    dist.send = get_new_comm_function(dist.send)
    dist.recv = get_new_comm_function(dist.recv)
    dist._coalescing_manager = get_new_comm_function(dist._coalescing_manager)
    dist.broadcast_object_list = get_new_comm_function(dist.broadcast_object_list)

    # p2p
    old_isend = dist.isend
    old_irecv = dist.irecv

    dist.isend = get_new_comm_function(dist.isend)
    dist.irecv = get_new_comm_function(dist.irecv)

    def get_new_p2pop_function(func):
        def new_function(*args, **kwargs):
            def convert(arg):
                if isinstance(arg, ReloadableProcessGroup):
                    return arg.group
                elif arg == dist.isend:
                    arg = old_isend
                elif arg == dist.irecv:
                    arg = old_irecv
                return arg

            args = (convert(arg) for arg in args)
            kwargs = {k: convert(v) for k, v in kwargs.items()}
            return func(*args, **kwargs)

        return new_function

    dist.P2POp.__new__ = get_new_p2pop_function(dist.P2POp.__new__)
    dist.P2POp.__init__ = get_new_p2pop_function(dist.P2POp.__init__)


class ReloadableProcessGroup(torch.distributed.ProcessGroup):
    GROUPS = {}
    _RELOAD_COOLDOWN_DEADLINE: dict[int, float] = {}

    def __init__(self, group, ranks):
        super().__init__(
            rank=dist.get_rank(group),
            size=dist.get_world_size(group),
        )
        self.group = group
        self.group_info = {
            "ranks": ranks,
        }
        pid = os.getpid()
        if pid not in ReloadableProcessGroup.GROUPS:
            ReloadableProcessGroup.GROUPS[pid] = []
        ReloadableProcessGroup.GROUPS[pid].append(self)

    def __getattr__(self, name):
        return getattr(self.group, name)

    @staticmethod
    def destroy_process_groups(post_destroy_delay: float = 2.0, *, force: bool = False, defer_delay: bool = False):
        pid = os.getpid()
        destroyed_count = 0
        for reloadable_group in ReloadableProcessGroup.GROUPS.get(pid, []):
            if not force and getattr(reloadable_group, "_keep_alive_for_weight_sync", False):
                continue
            if force:
                reloadable_group._keep_alive_for_weight_sync = False
            if reloadable_group.group is None:
                continue
            try:
                dist.destroy_process_group(reloadable_group.group)
                destroyed_count += 1
            except ValueError as e:
                logger.warning(
                    f"Process group already invalid/destroyed; skipping cleanup. Exception: {e}",
                    exc_info=True,
                )

            del reloadable_group.group
            reloadable_group.group = None

        if destroyed_count > 0 and post_destroy_delay > 0:
            if defer_delay:
                # Defer the TCP TIME_WAIT cooldown until a subsequent reload actually
                # recreates a destroyed communicator; rollout sync/generation naturally
                # spans far longer than 2s so the wait becomes 0s on steady steps.
                deadline = time.monotonic() + post_destroy_delay
                prev = ReloadableProcessGroup._RELOAD_COOLDOWN_DEADLINE.get(pid, 0.0)
                ReloadableProcessGroup._RELOAD_COOLDOWN_DEADLINE[pid] = max(prev, deadline)
                logger.info(
                    f"Destroyed {destroyed_count} process groups, deferring {post_destroy_delay}s "
                    "NCCL socket port release cooldown until next reload"
                )
            else:
                # Wait for OS to release NCCL socket ports (TCP TIME_WAIT),
                # preventing "Address already in use" on subsequent reload.
                logger.info(
                    f"Destroyed {destroyed_count} process groups, waiting {post_destroy_delay}s "
                    "for NCCL socket port release"
                )
                time.sleep(post_destroy_delay)

    @staticmethod
    def reload_process_groups(
        timeout_minutes: int = 30,
        max_retries: int = 3,
        retry_delay: float = 5.0,
        process_groups: Sequence["ReloadableProcessGroup"] | None = None,
    ):
        pid = os.getpid()
        reloadable_groups = ReloadableProcessGroup.GROUPS.get(pid, []) if process_groups is None else process_groups
        logger.info(f"Reloading {len(reloadable_groups)} process groups in pid {pid}")
        if any(rg.group is None for rg in reloadable_groups):
            deadline = ReloadableProcessGroup._RELOAD_COOLDOWN_DEADLINE.pop(pid, 0.0)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                logger.info(
                    f"Waiting remaining {remaining:.2f}s for NCCL socket port release before reloading process groups"
                )
                time.sleep(remaining)
        old_new_group = old_new_group_dict.get(pid)
        for idx, reloadable_group in enumerate(reloadable_groups):
            if reloadable_group.group is not None:
                continue
            last_error = None
            for attempt in range(1, max_retries + 1):
                try:
                    group = old_new_group(
                        ranks=reloadable_group.group_info["ranks"],
                        backend=device_utils.get_dist_backend(),
                        timeout=timedelta(minutes=timeout_minutes),
                    )
                    reloadable_group.group = group
                    if attempt > 1:
                        logger.info(f"Process group {idx} reloaded successfully on attempt {attempt}")
                    last_error = None
                    break
                except Exception as e:
                    last_error = e
                    logger.warning(
                        f"Failed to reload process group {idx} (attempt {attempt}/{max_retries}): {e}",
                        exc_info=(attempt == max_retries),
                    )
                    if attempt < max_retries:
                        sleep_time = retry_delay * attempt
                        logger.info(f"Retrying in {sleep_time}s...")
                        time.sleep(sleep_time)
            if last_error is not None:
                raise RuntimeError(
                    f"Failed to reload process group {idx} after {max_retries} attempts "
                    f"(ranks={reloadable_group.group_info['ranks']})"
                ) from last_error

    def rank(self) -> int:
        return self.group.rank()

    def size(self) -> int:
        return self.group.size()

    def name(self) -> str:
        return self.group.name()

    def shutdown(self) -> None:
        if self.group is not None:
            self.group.shutdown()

    def abort(self) -> None:
        if self.group is not None:
            self.group.abort()

    def _fwd(self, method, *args, **kwargs):
        inner = self.group
        if inner is None:
            raise RuntimeError("ReloadableProcessGroup: inner PG is None, call reload() first.")
        with _wrap_low_level_call():
            return getattr(inner, method)(*args, **kwargs)

    def _fwd_query(self, method, *args, **kwargs):
        """Forward non-communication calls without memory check."""
        inner = self.group
        if inner is None:
            raise RuntimeError("ReloadableProcessGroup: inner PG is None, call reload() first.")
        return getattr(inner, method)(*args, **kwargs)

    def barrier(self, *a, **kw):
        return self._fwd("barrier", *a, **kw)

    def broadcast(self, *a, **kw):
        return self._fwd("broadcast", *a, **kw)

    def allreduce(self, *a, **kw):
        return self._fwd("allreduce", *a, **kw)

    def allreduce_coalesced(self, *a, **kw):
        return self._fwd("allreduce_coalesced", *a, **kw)

    def reduce(self, *a, **kw):
        return self._fwd("reduce", *a, **kw)

    def allgather(self, *a, **kw):
        return self._fwd("allgather", *a, **kw)

    def _allgather_base(self, *a, **kw):
        return self._fwd("_allgather_base", *a, **kw)

    def allgather_coalesced(self, *a, **kw):
        return self._fwd("allgather_coalesced", *a, **kw)

    def allgather_into_tensor_coalesced(self, *a, **kw):
        return self._fwd("allgather_into_tensor_coalesced", *a, **kw)

    def gather(self, *a, **kw):
        return self._fwd("gather", *a, **kw)

    def scatter(self, *a, **kw):
        return self._fwd("scatter", *a, **kw)

    def reduce_scatter(self, *a, **kw):
        return self._fwd("reduce_scatter", *a, **kw)

    def _reduce_scatter_base(self, *a, **kw):
        return self._fwd("_reduce_scatter_base", *a, **kw)

    def reduce_scatter_tensor_coalesced(self, *a, **kw):
        return self._fwd("reduce_scatter_tensor_coalesced", *a, **kw)

    def alltoall_base(self, *a, **kw):
        return self._fwd("alltoall_base", *a, **kw)

    def alltoall(self, *a, **kw):
        return self._fwd("alltoall", *a, **kw)

    # torch>=2.13 renamed the single-tensor collectives on ProcessGroup and
    # ``distributed_c10d`` now calls the new names (``group.reduce_scatter_single(...)``
    # instead of ``group._reduce_scatter_base(...)`` etc.). Without these overrides
    # the call falls through to the C++ trampoline default, which returns a
    # ``PyWorkHolder`` whose ``wait()`` segfaults. Harmless on older torch (never called).
    def reduce_scatter_single(self, *a, **kw):
        return self._fwd("reduce_scatter_single", *a, **kw)

    def reduce_scatter_single_coalesced(self, *a, **kw):
        return self._fwd("reduce_scatter_single_coalesced", *a, **kw)

    def all_gather_single(self, *a, **kw):
        return self._fwd("all_gather_single", *a, **kw)

    def all_gather_single_coalesced(self, *a, **kw):
        return self._fwd("all_gather_single_coalesced", *a, **kw)

    def all_to_all_single(self, *a, **kw):
        return self._fwd("all_to_all_single", *a, **kw)

    def send(self, *a, **kw):
        return self._fwd("send", *a, **kw)

    def recv(self, *a, **kw):
        return self._fwd("recv", *a, **kw)

    def recv_anysource(self, *a, **kw):
        return self._fwd("recv_anysource", *a, **kw)

    def _start_coalescing(self, *a, **kw):
        return self._fwd_query("_start_coalescing", *a, **kw)

    def _end_coalescing(self, *a, **kw):
        return self._fwd("_end_coalescing", *a, **kw)

    def _get_backend_name(self):
        return self._fwd_query("_get_backend_name")

    def _get_backend(self, *a, **kw):
        return self._fwd_query("_get_backend", *a, **kw)

    def _set_default_backend(self, *a, **kw):
        return self._fwd_query("_set_default_backend", *a, **kw)

    @property
    def bound_device_id(self):
        return self.group.bound_device_id

    @bound_device_id.setter
    def bound_device_id(self, dev):
        self.group.bound_device_id = dev

    # ``group_name`` / ``group_desc`` are C++ properties defined on the base
    # ``ProcessGroup`` class, so normal attribute lookup resolves them on this
    # wrapper (which was built via ``super().__init__(rank, size)`` and never had
    # ``_set_group_name`` called) instead of falling through to ``__getattr__``.
    # Reading them then raises "ProcessGroup name not set", which breaks
    # ``DeviceMesh.from_group`` (used by Megatron-FSDP). Forward to the inner PG.
    @property
    def group_name(self):
        return self.group.group_name

    @property
    def group_desc(self):
        return self.group.group_desc


def _should_skip_reload_and_destroy() -> bool:
    """Whether destroy/reload of process groups should be skipped on this
    backend."""
    return device_utils.is_klx() or _skip_reload_for_fsdp


def destroy_process_groups(post_destroy_delay: float = 2.0, *, force: bool = False, defer_delay: bool = False):
    """Release offloaded groups; force also releases retained sync groups."""
    if _should_skip_reload_and_destroy():
        return
    if device_utils.is_npu_available:
        post_destroy_delay = 0.0
    ReloadableProcessGroup.destroy_process_groups(
        post_destroy_delay=post_destroy_delay, force=force, defer_delay=defer_delay
    )


def reload_process_groups(
    timeout_minutes: int = 30,
    max_retries: int = 3,
    retry_delay: float = 5.0,
    process_groups: Sequence[ReloadableProcessGroup] | None = None,
):
    """Reload all groups, or just the audited groups needed by this phase."""
    if _should_skip_reload_and_destroy():
        return
    ReloadableProcessGroup.reload_process_groups(
        timeout_minutes=timeout_minutes,
        max_retries=max_retries,
        retry_delay=retry_delay,
        process_groups=process_groups,
    )


def retire_process_groups(process_groups: Sequence[dist.ProcessGroup], *, metadata_group: dist.ProcessGroup) -> None:
    """Permanently retire a layout, including registrations on nonmember ranks."""
    registry = ReloadableProcessGroup.GROUPS.get(os.getpid(), [])
    # MCore lists only local memberships. Reload must issue new_group in the
    # same order everywhere, so retire the union of their registry positions.
    local = {id(group) for group in process_groups}
    indices = [i for i, group in enumerate(registry) if id(group) in local]
    plans = [None] * dist.get_world_size(group=metadata_group)
    dist.all_gather_object(plans, indices, group=metadata_group)
    for index in sorted({i for plan in plans for i in plan}, reverse=True):
        retired = registry.pop(index)
        group = retired.group
        if group is not None and group is not dist.group.WORLD and group in dist.distributed_c10d._world.pg_map:
            dist.destroy_process_group(group)
        retired.group = None


def retain_process_groups(
    process_groups: Sequence[dist.ProcessGroup], *, metadata_group: dist.ProcessGroup
) -> tuple[ReloadableProcessGroup, ...] | None:
    """Agree on a globally ordered subset before retaining any communicator.

    Singleton/native groups are already resident. Unknown proxy registries fall
    back to full reload; no rank may independently skip group creation. The
    caller must first use these groups outside its offload allocation pool.
    """
    registry = ReloadableProcessGroup.GROUPS.get(os.getpid(), [])
    indices = [index for index, group in enumerate(registry) if any(group is item for item in process_groups)]
    supported = all(isinstance(group, ReloadableProcessGroup) for group in process_groups)
    supported = supported and len(indices) == len({id(group) for group in process_groups})
    signature = [list(group.group_info["ranks"]) for group in registry]
    plans = [None] * dist.get_world_size(group=metadata_group)
    dist.all_gather_object(plans, (signature, indices, supported), group=metadata_group)
    if any(not ready or other != signature for other, _, ready in plans):
        return None
    selected = tuple(registry[index] for index in sorted({index for _, entries, _ in plans for index in entries}))
    for group in selected:
        group._keep_alive_for_weight_sync = True
    return selected


@contextmanager
def _wrap_low_level_call():
    if not _wrap_low_level_call_enabled:
        yield
        return
    try:
        mem_info = available_memory()
        if mem_info["free_GB"] < 5:
            clear_memory()
        yield
    except Exception as e:
        mem_info = print_memory("after torch distributed error")
        e.add_note(f"{mem_info=}")
        raise
