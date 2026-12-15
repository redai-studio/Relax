# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Test the pinned TransferQueue without physical storage."""

import asyncio
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def controller_factory(monkeypatch):
    module = pytest.importorskip("transfer_queue.controller")
    controller_type = module.TransferQueueController.__ray_metadata__.modified_class
    # Only isolate network setup: allocation, completion, clear and checkpoint
    # still execute the dependency's actual implementation.
    for method in ("_init_zmq_socket", "_start_process_handshake", "_start_process_request"):
        monkeypatch.setattr(controller_type, method, lambda _self: None)
    monkeypatch.setenv("TQ_PRE_ALLOC_SAMPLE_NUM", "1")
    return lambda: controller_type(polling_mode=True)


def _insert(controller, request_id, *, count=1, last=False):
    return controller.get_metadata(
        data_fields=["tokens"],
        batch_size=count,
        partition_id="train",
        mode="insert",
        is_last=last,
        insert_request_id=request_id,
    )


def test_insert_retry_returns_original_allocation(controller_factory):
    controller = controller_factory()
    first = _insert(controller, "lost-reply")
    retry = _insert(controller, "lost-reply")
    assert retry.global_indexes == first.global_indexes
    assert controller.partitions["train"].actual_sample_count == 1

    # A caller must not mutate the saved response used by subsequent retries.
    retry.global_indexes.append(123456)
    assert _insert(controller, "lost-reply").global_indexes == first.global_indexes
    with pytest.raises(RuntimeError, match="different arguments"):
        _insert(controller, "lost-reply", count=2)
    assert controller.partitions["train"].actual_sample_count == 1


def test_replay_create_retry_preserves_pending_and_committed_updates(controller_factory):
    import torch

    controller = controller_factory()
    partition = "__replay_body__:run"
    keys = ["layer-0", "layer-1"]
    first = controller.kv_retrieve_meta(keys, partition, create=True)
    update = {
        "partition_id": partition,
        "global_indexes": first.global_indexes,
        "replay_update_id": first.extra_info["replay_update_id"],
        "field_schema": {
            "replay_body": {"dtype": torch.uint8, "shape": (2,), "is_nested": False, "is_non_tensor": False}
        },
    }

    # A timed-out socket's create can arrive after the retry returned its ticket.
    controller.kv_retrieve_meta(keys, partition, create=True)
    assert controller._replay_update_status(update) == (True, False, True)
    # A lost ACK must still be recoverable after a late create, without a second mutation.
    retry = controller.kv_retrieve_meta(keys, partition, create=True)
    assert retry.extra_info["replay_update_id"] == update["replay_update_id"]
    assert controller._replay_update_status({**update, "replay_status_only": True}) == (True, False, False)
    assert controller._replay_update_status(update) == (True, False, False)

    controller.clear_meta(first.global_indexes, first.partition_ids)
    replacement = controller.kv_retrieve_meta(keys, partition, create=True)
    assert replacement.extra_info["replay_update_id"] != update["replay_update_id"]
    assert controller._replay_update_status(update) == (False, False, False)
    assert not controller.kv_retrieve_meta(keys, partition).is_ready


def test_replay_create_rejects_conflicts_before_allocating_or_replacing_tickets(controller_factory):
    from transfer_queue.controller import InsertReplayError

    controller = controller_factory()
    partition = "__replay_body__:run"
    keys = ["layer-0", "layer-1"]
    first = controller.kv_retrieve_meta(keys, partition, create=True)
    for conflict in (["new", "new"], ["new", "layer-1"], list(reversed(keys))):
        with pytest.raises(InsertReplayError):
            controller.kv_retrieve_meta(conflict, partition, create=True)
    assert controller.kv_retrieve_meta(["new"], partition).size == 0
    retry = controller.kv_retrieve_meta(keys, partition, create=True)
    assert retry.extra_info["replay_update_id"] == first.extra_info["replay_update_id"]


@pytest.mark.asyncio
async def test_mooncake_replay_recovers_lost_ack_without_rewriting_data(controller_factory, monkeypatch) -> None:
    import torch
    import zmq
    from tensordict import TensorDict
    from transfer_queue.client import AsyncTransferQueueClient
    from transfer_queue.storage.managers import base
    from transfer_queue.utils.enum_utils import Role
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQServerInfo

    controller = controller_factory()
    partition = "__replay_body__:mooncake"
    meta = controller.kv_retrieve_meta(["layer-0"], partition, create=True)
    data = TensorDict({"replay_body": torch.tensor([[1, 2]], dtype=torch.uint8)}, batch_size=[1])
    storage = Mock()
    storage.put.return_value = [{"offset": 17}]
    monkeypatch.setattr(base.StorageClientFactory, "create", lambda *_args: storage)
    monkeypatch.setattr(base.StorageManager, "_connect_to_controller", lambda _self: None)
    monkeypatch.setattr(base, "TQ_DATA_UPDATE_RESPONSE_TIMEOUT", 0.5)

    # Run the real notification and Controller request loops on an in-process socket.
    address = f"inproc://{controller.controller_id}"
    info = ZMQServerInfo(Role.CONTROLLER, controller.controller_id, ip="", ports={})
    monkeypatch.setattr(info, "to_addr", lambda _name: address)
    client = AsyncTransferQueueClient("writer", info)
    client.initialize_storage_manager("MooncakeStore", {})
    context = zmq.Context.shadow(client.storage_manager.zmq_context.underlying)
    acks = []

    def serve() -> None:
        with context.socket(zmq.ROUTER) as socket:
            socket.bind(address)

            def drop_first_ack(frames: list) -> None:
                acks.append(ZMQMessage.deserialize(frames[1:]).body)
                if len(acks) > 1:
                    socket.send_multipart(frames)

            controller.request_handle_socket = SimpleNamespace(
                recv_multipart=socket.recv_multipart, send_multipart=drop_first_ack
            )
            with suppress(zmq.ContextTerminated):
                controller._process_request()

    server = asyncio.get_running_loop().run_in_executor(None, serve)
    try:
        await asyncio.wait_for(client.async_put(data, metadata=meta, custom_meta=[{"chunk": 3}]), timeout=4)
    finally:
        client.close()  # Terminating the shared context also unblocks the Controller's recv.
        await asyncio.wait_for(server, timeout=2)

    storage.put.assert_called_once()
    assert len(acks) == 2
    assert all(ack["success"] and ack["replay_update_id"] == meta.extra_info["replay_update_id"] for ack in acks)
    current = controller.kv_retrieve_meta(["layer-0"], partition)
    assert current.is_ready
    assert current.get_all_custom_meta() == [{"chunk": 3}]
    assert controller.partitions[partition].get_field_custom_backend_meta(current.global_indexes, ["replay_body"]) == {
        current.global_indexes[0]: {"replay_body": {"offset": 17}}
    }


def test_completed_partition_retains_terminal_state_and_rejects_old_insert(controller_factory, tmp_path):
    import torch

    controller = controller_factory()
    metadata = _insert(controller, "completed-insert", last=True)
    assert controller.update_production_status(
        "train",
        metadata.global_indexes,
        {"tokens": {"dtype": torch.float32, "shape": (1,), "is_nested": False, "is_non_tensor": False}},
    )
    controller.get_metadata(["tokens"], batch_size=1, partition_id="train", mode="fetch", task_name="actor")
    assert controller.check_stream_drained("train", "actor")
    controller.clear_partition("train")
    assert controller.check_stream_drained("train", "actor")
    assert not controller.check_stream_drained("train", "unknown-task")
    assert not controller.check_stream_drained("future", "actor")

    checkpoint = str(tmp_path / "queue.pkl")
    controller.save_checkpoint(checkpoint)
    restored = controller_factory()
    restored.load_checkpoint(checkpoint)
    assert restored.check_stream_drained("train", "actor")
    restored.create_partition("train")
    assert not restored.check_stream_drained("train", "actor")
    with pytest.raises(RuntimeError, match="retired"):
        _insert(restored, "completed-insert", last=True)
    assert restored.partitions["train"].actual_sample_count == 0
    assert _insert(restored, "new-generation").size == 1


def test_partially_failed_insert_cannot_allocate_again(controller_factory, monkeypatch):
    controller = controller_factory()
    original = controller.generate_batch_meta

    def fail_after_allocation(*_args, **_kwargs):
        raise RuntimeError("injected metadata packaging failure")

    monkeypatch.setattr(controller, "generate_batch_meta", fail_after_allocation)
    with pytest.raises(RuntimeError):
        _insert(controller, "partial-failure")
    assert controller.partitions["train"].actual_sample_count == 1
    monkeypatch.setattr(controller, "generate_batch_meta", original)
    with pytest.raises(RuntimeError, match="retired"):
        _insert(controller, "partial-failure")
    assert controller.partitions["train"].actual_sample_count == 1
