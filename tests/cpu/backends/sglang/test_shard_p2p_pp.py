# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise SGLang PP request forwarding with Shard P2P over Gloo."""

import json
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _pp_worker(rank: int, rendezvous: str) -> None:
    from sglang.srt.managers import scheduler, scheduler_pp_mixin
    from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
    from sglang.srt.utils.common import MultiprocessingSerializer, point_to_point_pyobj

    from relax.backends.sglang import shard_p2p_loader as loader

    class StepComplete(Exception):
        pass

    # TP1 x PP2. Only the first stage receives the original control request.
    parallel = SimpleNamespace(
        pp_rank=rank,
        pp_size=2,
        tp_size=1,
        attn_tp_rank=0,
        attn_cp_rank=0,
        attn_dp_rank=0,
        attn_cp_size=1,
        attn_tp_size=1,
    )
    model = torch.nn.Linear(2, 2, bias=False)

    def receive(*, local_reqs):
        if rank == 1:
            return point_to_point_pyobj([], rank, dist.group.WORLD, src=0, dst=1)
        command = loader.encode_command("init_endpoint", {"slot_bytes": 4096, "allocate_rx": False})
        request = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[MultiprocessingSerializer.serialize(command)] * 2,
            load_format=loader.SHARD_P2P_LOADER,
        )
        return [request]

    def dispatch(req):
        assert req.load_format == loader.SHARD_P2P_LOADER
        loader.control(model, MultiprocessingSerializer.deserialize(req.serialized_named_tensors[rank]))
        return json.loads(model._relax_shard_p2p_reply)

    # A dispatch before the relay would leave stage 0 in all_gather_object
    # while stage 1 is still waiting in receive(). Bound that failure.
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        with pytest.MonkeyPatch.context() as patch:
            for module in (scheduler, scheduler_pp_mixin):
                patch.setattr(module, "get_parallel", lambda: parallel)
            patch.setattr(scheduler, "get_mm", lambda: SimpleNamespace(mm_feature_transport="cpu"))
            patch.setattr(scheduler, "get_disagg", lambda: SimpleNamespace(enable_pd_role_switch=False))
            patch.setattr(loader, "_get_worker_context", lambda: (0, rank, rank, dist.group.WORLD))

            stage = scheduler.Scheduler.__new__(scheduler.Scheduler)
            stage.init_pp_loop_state = Mock()
            stage.pp_loop_size = 1
            stage.running_mbs = [None]
            stage.last_mbs = [None]
            stage.pp_group = SimpleNamespace(is_last_rank=rank == 1, cpu_group=dist.group.WORLD)
            stage.world_group = SimpleNamespace(cpu_group=dist.group.WORLD)
            stage.pp_comm_stream_ctx = nullcontext()
            stage.send_req_work = []
            stage._poll_timeout_aborts = lambda: []
            stage.scheduler_stage_metrics = None
            stage.request_receiver = SimpleNamespace(recv_requests=receive)
            stage.metrics_reporter = Mock()
            stage.session_controller = Mock()
            stage.flush_wrapper = Mock()
            stage.external_corpus_manager = None
            stage._request_dispatcher = dispatch
            stage.rust_server = None
            stage.ipc_channels = Mock()
            stage.get_next_batch_to_run = Mock(side_effect=StepComplete)

            with pytest.raises(StepComplete):
                stage.event_loop_pp()
            stage._pp_commit_comm_work(stage.send_req_work)
            send = stage.ipc_channels.send_to_tokenizer.send_output
            send.assert_called_once()
            assert [reply["pp_rank"] for reply in send.call_args.args[0]["replies"]] == [0, 1]
    finally:
        if hasattr(model, "_relax_shard_p2p_state"):
            model._relax_shard_p2p_state.pool.close()
        dist.destroy_process_group()


def test_shard_p2p_forwards_request_before_pp_collective(tmp_path):
    pytest.importorskip("sglang")
    mp.spawn(_pp_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
