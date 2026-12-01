# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _receiver_agreement_worker(rank, rendezvous, fault):
    from relax.backends.megatron.weight_update import update_weight_from_tensor as module

    overlap = fault not in ("disabled", "serial") and not (fault == "switch" and rank == 1)
    os.environ["RELAX_COLOCATE_OVERLAP_WEIGHT_BACKUP"] = str(int(overlap))
    dist.init_process_group(
        "gloo", init_method="file://" + rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        module.get_gloo_group = lambda: dist.group.WORLD
        updater = object.__new__(module.UpdateWeightFromTensor)
        updater.actor_weight_retention_requested = fault != "disabled"
        updater.actor_weight_retention_fallback_reason = (
            "unsupported offloader" if fault == "requested" and rank == 1 else None
        )
        updater.actor_weight_retention_enabled = fault == "receiver" and rank == 0
        updater.quantization_config = None
        updater.lora_enabled = False
        updater._route_experts = False
        updater.args = SimpleNamespace(rollout_num_gpus_per_engine=2)
        queries, gathers = 0, 0
        original_gather = dist.all_gather_object

        def gather(output, local, **kwargs):
            nonlocal gathers
            gathers += 1
            return original_gather(output, local, **kwargs)

        module.dist.all_gather_object = gather

        from relax.backends.sglang.weight_loader import NATIVE_SYNC_FENCE_LOADER

        class NativeQueryReached(Exception):
            pass

        node_ref, layout_ref = object(), object()
        results = {
            node_ref: {"node_id": "local-node"},
            layout_ref: {
                "device": "cuda",
                "dtype": "bfloat16",
                "tp_size": 2,
                "custom_weight_loader": [NATIVE_SYNC_FENCE_LOADER] if fault == "serial" else [],
            },
        }

        def query_layout():
            nonlocal queries
            queries += 1
            return layout_ref

        module.ray.get = lambda refs: [results[ref] for ref in refs]
        module.ray.get_runtime_context = lambda: SimpleNamespace(get_node_id=lambda: "local-node")
        engine = SimpleNamespace(
            get_pid_and_node_id=SimpleNamespace(remote=lambda: node_ref),
            get_expert_weight_sync_layout=SimpleNamespace(remote=query_layout),
        )

        def qualified():
            assert updater.actor_weight_retention_enabled == (fault == "serial")
            if fault == "serial":
                assert not module.Envs.RELAX_COLOCATE_OVERLAP_WEIGHT_BACKUP
            raise NativeQueryReached

        updater._ipc_placement = None
        updater._configure_sync_process_groups = qualified
        error = None
        try:
            updater.connect_rollout_engines([engine], None)
        except NativeQueryReached:
            assert fault in ("requested", "disabled", "serial", "cold_reject")
        except RuntimeError as exception:
            error = str(exception)
        if fault in ("requested", "disabled", "serial", "cold_reject"):
            assert error is None and updater.actor_weight_retention_enabled == (fault == "serial")
        else:
            assert error is not None
            assert ("lost its capability" if fault == "receiver" else "disagree") in error
        checks_receivers = fault in ("receiver", "serial", "cold_reject")
        assert queries == int(checks_receivers and rank == 0)
        assert gathers == 1 + int(checks_receivers)
        if fault == "receiver":
            from relax.backends.megatron.weight_update.utils import run_with_distributed_error_check

            def finish():
                if rank == 0:
                    raise RuntimeError("D2H completion failed")

            with pytest.raises(RuntimeError, match="D2H completion failed"):
                run_with_distributed_error_check(finish, dist.group.WORLD)
            # A later submission failure must drain every earlier RPC, even if
            # those RPCs also failed, before both ranks leave the resume phase.
            import ray

            refs, drained = [object(), object()], []

            def get_failed_ref(ref):
                drained.append(ref)
                raise RuntimeError("secondary receiver failure")

            updater.rollout_engines = [
                SimpleNamespace(continue_generation=SimpleNamespace(remote=lambda ref=ref: ref)) for ref in refs
            ] + [SimpleNamespace()]  # Missing method fails inside the rank-0 guard.
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(ray, "get", get_failed_ref)
                with pytest.raises(RuntimeError, match="continue_generation"):
                    updater.resume_generation_after_sync()
            assert drained == (refs if rank == 0 else [])
        # Both ranks must remain able to enter the same collective after rejection.
        marker = torch.ones(1, dtype=torch.int32)
        dist.all_reduce(marker, group=dist.group.WORLD)
        assert marker.item() == 2 and not torch.cuda.is_initialized()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fault", ["disabled", "switch", "requested", "receiver", "serial", "cold_reject"])
def test_receiver_request_is_agreed_before_queries(tmp_path, fault):
    context = mp.spawn(_receiver_agreement_worker, args=(str(tmp_path / "rendezvous"), fault), nprocs=2, join=False)
    try:
        deadline = time.monotonic() + 45
        while not context.join(timeout=1):
            assert time.monotonic() < deadline, "Receiver qualification did not converge"
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
