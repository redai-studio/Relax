# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise real DeviceDirectBackend group/send/recv methods on CPU."""

import errno
import socket
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.distributed.checkpoint_service.backends import device_direct


class EmptyActorFwdRefGroupTest(unittest.TestCase):
    def setUp(self):
        self.new_group = Mock(side_effect=lambda **kwargs: object())
        self.wait = Mock()
        self.broadcast = Mock(return_value=SimpleNamespace(wait=self.wait))
        self.tensor = torch.tensor([1.25, -3.5], dtype=torch.float32)

    def backend(self, role="actor", pp_rank=0):
        be = object.__new__(device_direct.DeviceDirectBackend)
        be.role_info = SimpleNamespace(role_name=role)
        be.backend_type = "gloo"
        be._megatron = SimpleNamespace(
            mpu=SimpleNamespace(
                get_data_parallel_rank=lambda **kwargs: 0,
                get_tensor_model_parallel_rank=lambda: 0,
                get_pipeline_model_parallel_rank=lambda: pp_rank,
                model_parallel_is_initialized=lambda: False,
            )
        )
        be._model_update_groups_for_actor_fwd_ref = None
        be.param_filter = WeightSyncFilter(
            SimpleNamespace(train_backend="megatron", qwen_ple_skip_frozen_sync=False), []
        )
        be._raw_sync_world_size = 1
        be._skip_empty_actor_fwd_ref_sync = False
        be.coordinator_url = "http://coordinator"
        be.http_client = SimpleNamespace(post=Mock(return_value=SimpleNamespace(raise_for_status=Mock())))
        return be

    def topology(self, world_size, port=12345, global_rank=0, pp_size=1):
        return {
            "world_size": world_size,
            "global_rank": global_rank,
            "pp_groups": {f"update_actor_pp_{rank}": f"tcp://127.0.0.1:{port + rank}" for rank in range(pp_size)},
        }

    def initialize(self, be, topology):
        with patch.object(device_direct, "init_process_group", self.new_group):
            be.init_process_groups_for_actor_fwd_ref(topology)

    def send(self, be):
        with patch.object(device_direct.dist, "broadcast", self.broadcast):
            be._update_bucket_weights_from_distributed_for_actor_fwd_ref([("weight", self.tensor)])

    def test_empty_target_ignores_occupied_port_and_sends_nothing(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen(1)
            port = occupied.getsockname()[1]

            def create_store(**kwargs):
                with socket.socket() as store:
                    store.bind(("127.0.0.1", port))

            self.new_group.side_effect = create_store
            be = self.backend()
            self.initialize(be, self.topology(1, port))
            self.send(be)
            self.new_group.assert_not_called()
            be.http_client.post.assert_not_called()
            self.broadcast.assert_not_called()
            self.assertIsNone(be._model_update_groups_for_actor_fwd_ref)
            self.assertTrue(be._is_pp_src_rank)

    def test_every_pp_source_skips_an_empty_target(self):
        for rank in (0, 1):
            with self.subTest(pp_rank=rank):
                be = self.backend(pp_rank=rank)
                self.initialize(be, self.topology(1, pp_size=2))
                self.send(be)
                be.http_client.post.assert_not_called()
        self.new_group.assert_not_called()
        self.broadcast.assert_not_called()

    def test_reference_only_recipient_still_joins_and_receives_source_broadcast(self):
        actor = self.backend()
        reference = self.backend(role="reference")
        self.initialize(actor, self.topology(2))
        self.initialize(reference, self.topology(2, global_rank=1))
        self.assertEqual([call.kwargs["rank"] for call in self.new_group.call_args_list], [0, 1])
        self.assertEqual([call.kwargs["world_size"] for call in self.new_group.call_args_list], [2, 2])
        self.send(actor)
        actor.http_client.post.assert_called_once_with(
            "http://coordinator/send_weight_meta",
            json={"names": ["weight"], "dtypes": ["float32"], "shapes": [[2]], "group_name": "update_actor_pp_0"},
        )
        self.broadcast.assert_called_once()
        bcast_args, bcast_kwargs = self.broadcast.call_args
        torch.testing.assert_close(bcast_args[0], self.tensor.data, rtol=0, atol=0, check_dtype=False)
        self.assertEqual(bcast_args[1:], (0,))
        self.assertEqual(bcast_kwargs, {"group": actor._model_update_groups_for_actor_fwd_ref, "async_op": True})
        self.wait.assert_called_once()

    def test_nonempty_uninitialized_send_never_uses_default_process_group(self):
        be = self.backend()
        with self.assertRaisesRegex(RuntimeError, "not initialized"):
            self.send(be)
        be.http_client.post.assert_not_called()
        self.broadcast.assert_not_called()

    def test_nonempty_store_failure_is_not_hidden(self):
        be = self.backend()
        failure = OSError(errno.EADDRINUSE, "port in use")
        self.new_group.side_effect = failure
        with self.assertRaises(OSError) as raised:
            self.initialize(be, self.topology(2))
        self.assertIs(raised.exception, failure)
        with self.assertRaisesRegex(RuntimeError, "not initialized"):
            self.send(be)
        be.http_client.post.assert_not_called()
        self.broadcast.assert_not_called()

    def test_only_explicit_world_size_one_is_treated_as_empty(self):
        be = self.backend()
        topology = self.topology(2)
        del topology["world_size"]
        self.initialize(be, topology)
        self.new_group.assert_called_once()
        self.assertFalse(be._skip_empty_actor_fwd_ref_sync)

    def test_real_send_and_receive_metadata_flow_across_empty_reference_steps(self):
        metadata = []
        pending_tensors = []
        loaded = []

        def response(data=None):
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: data)

        def post(url, json):
            self.assertTrue(url.endswith("/send_weight_meta"))
            metadata.append(json)
            return response()

        def get(url, params=None, **kwargs):
            if url.endswith("/recv_weight_meta"):
                return response(list(metadata[params["index"] :]))
            self.assertTrue(url.endswith("/clear_weight_meta"))
            self.assertEqual(pending_tensors, [], "Receiver stopped before consuming all tensor broadcasts")
            metadata.clear()
            return response()

        def broadcast(tensor, *args, **kwargs):
            self.assertIsNotNone(kwargs["group"])
            if "src" in kwargs:  # Real recv_weight uses the src keyword.
                tensor.copy_(pending_tensors.pop(0))
            else:
                pending_tensors.append(tensor.detach().clone())
            return SimpleNamespace(wait=lambda: None)

        barrier = Mock()
        actor = self.backend()
        actor.http_client = SimpleNamespace(post=post)
        actor.args = SimpleNamespace(num_experts=0)
        actor.model = []
        actor.quantization_config = None
        actor._weights_getter = None
        actor.weight_version = 0
        actor._use_bridge = actor._lora_merge_mode = actor._lora_adapter_mode = False
        actor._managed_lora_publisher = None
        actor._group_name = "slime-pp_0"
        actor._megatron.named_params_and_buffers = lambda *args, **kwargs: [("weight", self.tensor)]
        actor._run_expert_pass = lambda **kwargs: None

        def collect(name, param, converted, origin, size, *flags, **kwargs):
            origin.append((name, param))  # Isolate GPU gather/conversion, not the metadata protocol.
            return size

        actor._update_weight_from_distributed = collect
        reference = self.backend(role="reference")
        reference.args = SimpleNamespace()
        reference.device = "cpu"
        reference.model = []
        reference.http_client = SimpleNamespace(get=get)
        reference._megatron.load_weight = lambda args, model, weights: loaded.append(
            [(name, value.tolist()) for name, value in weights]
        )

        with (
            patch.object(device_direct.dist, "broadcast", broadcast),
            patch.object(device_direct.dist, "barrier", barrier),
            patch.object(device_direct.dist, "get_rank", lambda *a, **kw: 0),
            patch.object(device_direct.dist, "is_initialized", lambda: False),
            patch.object(device_direct, "get_gloo_group", lambda: "training-gloo"),
            patch.object(device_direct.device_module, "empty_cache", lambda: None),
        ):
            for size in (1, 2, 1, 2):
                self.initialize(actor, self.topology(size))
                barrier.reset_mock()
                # Exercise the real DeviceDirectBackend entry point, including
                # _run_distributed_weight_passes -> _sync_pp_src_action -> final bucket flush.
                actor.update_weights_for_rollout(rollout_only=False, actor_fwd_only=True)
                if size == 1:
                    self.assertEqual(metadata, [], "Empty sync must emit neither tensor metadata nor stop")
                    self.assertEqual(pending_tensors, [])
                    barrier.assert_not_called()  # A raw-only update has no work without a receiver.
                else:
                    self.assertEqual([item["names"] for item in metadata], [["weight"], ["weight_updated_stop"]])
                    self.assertEqual(barrier.call_count, 3)
                    self.initialize(reference, self.topology(size, global_rank=1))
                    reference.recv_weight()
                    self.assertEqual(metadata, [])
                    self.assertEqual(pending_tensors, [])
        self.assertEqual(loaded, [[("weight", [1.25, -3.5])], [("weight", [1.25, -3.5])]])
        self.assertEqual(self.new_group.call_count, 2)  # One source and one receiver group, both reused.


if __name__ == "__main__":
    unittest.main()
