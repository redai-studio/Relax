# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check process-group selection with real CPU groups and Dynamo."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("mode", ["resident", "offload", "unspecified"])
def test_reloadable_process_group_resident_compile_and_offload_compatibility(mode, tmp_path):
    # torch.distributed is patched globally, so each mode needs a fresh interpreter.
    result = subprocess.run(
        [sys.executable, "-m", __name__, str(tmp_path / "rendezvous"), mode],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_group(rendezvous, mode):
    from argparse import Namespace

    import torch
    import torch.distributed as dist

    from relax.utils.reloadable_process_group import ReloadableProcessGroup, monkey_patch_torch_dist

    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=0, world_size=1)
    try:
        native = dist.group.WORLD
        if mode == "offload":
            from relax.utils.reloadable_process_group import retire_process_groups

            # Retire a real subgroup without touching a live control group.
            subgroup = dist.new_group(ranks=[0], backend="gloo")
            retired = ReloadableProcessGroup(subgroup, [0])
            live = ReloadableProcessGroup(dist.new_group(ranks=[0], backend="gloo"), [0])
            retire_process_groups([retired], metadata_group=native)
            assert subgroup not in dist.distributed_c10d._world.pg_map
            ReloadableProcessGroup.reload_process_groups(max_retries=1)
            assert retired.group is None and live.group is not None
            dist.all_reduce(torch.ones(1), group=live.group)
            retire_process_groups([live], metadata_group=native)

        # Exercise the multi-rank NCCL selection branch using a real CPU group;
        # group creation itself is substituted because this is a CPU regression.
        dist.new_group = lambda *args, **kwargs: native
        args = (
            Namespace(offload_train=mode == "offload", enable_cuda_memory_check=False)
            if mode != "unspecified"
            else None
        )
        monkey_patch_torch_dist(args)
        group = dist.new_group(ranks=[0, 1], backend="nccl")
        if mode == "resident":
            assert group is native
            assert group.group_name == native.group_name

            def query(x, process_group):
                return x + process_group.rank()

            result = torch.compile(query, backend="eager")(torch.ones(1), group)
            torch.testing.assert_close(result, torch.ones(1))

            # Compile a collective through the retained communication wrapper.
            def reduce(x, process_group):
                dist.all_reduce(x, group=process_group)
                return x

            value = torch.compile(reduce, backend="eager")(torch.ones(1), group)
            torch.testing.assert_close(value, torch.ones(1))
        else:
            assert isinstance(group, ReloadableProcessGroup)
            assert group.group is native
            assert group.group_info["ranks"] == [0, 1]
            value = torch.ones(1)
            dist.all_reduce(value, group=group)
            torch.testing.assert_close(value, torch.ones(1))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _check_group(*sys.argv[1:])
