# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Install the score guard and observe host memory during optimizer offload."""

import json
import os
import threading
import time
from pathlib import Path

import qwen4_native_boundaries
import torch
import torch.distributed as dist


_started = False
_phase = "setup"
_folder = None
_lock = threading.Lock()
_cgroup = Path("/sys/fs/cgroup")
if Path("/proc/self/cgroup").is_file():
    for entry in Path("/proc/self/cgroup").read_text().splitlines():
        if entry.startswith("0::"):
            path = _cgroup / entry[3:].lstrip("/")
            if (path / "memory.current").is_file():
                _cgroup = path
            break


def _snapshot(tag: str, maps: bool = False) -> None:
    data = {"time": time.time(), "monotonic": time.monotonic(), "pid": os.getpid(), "tag": tag, "phase": _phase}
    if (_cgroup / "memory.current").is_file():
        for name in ("memory.current", "memory.max", "memory.events"):
            data[name] = (_cgroup / name).read_text().strip()
        data["stat"] = dict(line.split() for line in (_cgroup / "memory.stat").read_text().splitlines())
    if hasattr(torch.cuda.memory, "host_memory_stats"):
        data["host_allocator"] = torch.cuda.memory.host_memory_stats()
    if tag in ("before_backward", "hdo-0-before"):
        data["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        data["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    data["status"] = {
        line.split(":")[0]: line.split(":", 1)[1].strip()
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith(("VmRSS:", "VmSize:", "RssAnon:", "RssFile:", "RssShmem:", "NSpid:"))
    }
    if maps:
        name = ""
        regions = []
        for line in Path("/proc/self/smaps").read_text().splitlines():
            fields = line.split()
            if fields and "-" in fields[0] and len(fields) >= 5:
                name = line
            elif line.startswith("Rss:") and int(fields[1]) >= 262144:
                regions.append({"mapping": name, "rss_kib": int(fields[1])})
        data["large_maps"] = regions
    with _lock:
        with (_folder / f"rank{dist.get_rank(group=dist.group.WORLD)}.jsonl").open("a") as out:
            out.write(json.dumps(data) + "\n")


def _observe() -> None:
    try:
        counter = 0
        while True:
            _snapshot("periodic", maps=counter % 5 == 0)
            counter += 1
            time.sleep(2)
    except Exception as error:
        (_folder / f"observer-error-{os.getpid()}.txt").write_text(repr(error))


def _start(args) -> None:
    global _started, _folder
    if _started:
        return
    _started = True
    _folder = Path(args.save_debug_train_data).parent / "host-memory"
    _folder.mkdir(parents=True, exist_ok=True)
    _snapshot("start", maps=True)
    threading.Thread(target=_observe, daemon=True).start()


def _phase_hook(label: str, *, snapshot: bool = True):
    def mark(optimizer, args, kwargs) -> None:
        global _phase
        _phase = label
        if snapshot:
            _snapshot(label, maps=True)

    return mark


def before_log_prob(args, model, store_prefix: str) -> None:
    global _phase
    if store_prefix:
        raise ValueError("The Qwen4 observer requires the actor old-policy forward")
    _phase = "old_logprob"
    qwen4_native_boundaries.install_cp2_score_probe(args, model)
    _start(args)


def before_train_step(args, rollout_id: int, step_id: int, model, optimizer, opt_param_scheduler) -> None:
    global _phase
    _start(args)
    _phase = "before_train"
    qwen4_native_boundaries.before_train_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler)
    children = getattr(optimizer, "chained_optimizers", [optimizer])
    inventory = []
    for index, child in enumerate(children):
        hdo = child.optimizer
        inner = list(hdo.param_to_inner_param.values())
        inventory.append(
            {
                "child": index,
                "owned_elements": sum(p.numel() for p in inner),
                "owned_bytes": sum(p.numel() * p.element_size() for p in inner),
                "cpu_optimizers": len(hdo.cpu_optimizers),
            }
        )
        if getattr(hdo, "_qwen4_memory_hooks_registered", False):
            continue
        hdo._qwen4_memory_hooks_registered = True

        hdo.register_step_pre_hook(_phase_hook(f"hdo-{index}-before"))
        hdo.register_step_post_hook(_phase_hook(f"hdo-{index}-after"))
        for j, cpu in enumerate(hdo.cpu_optimizers):
            cpu.register_step_pre_hook(_phase_hook(f"hdo-{index}-cpu-{j}", snapshot=j == 0))
    (_folder / f"inventory-rank{dist.get_rank(group=dist.group.WORLD)}.json").write_text(
        json.dumps(inventory, indent=2)
    )
    _snapshot("before_backward", maps=True)
