# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU-only regression for the fully async startup weight synchronization
gate."""

import ast
import asyncio
import copy
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from relax.core.optional_roles import is_draft_only
from relax.engine.rewards.async_eval import EvalJudgeError
from relax.engine.rollout.base_types import DatasetStateMismatchError
from relax.utils.fault_events.recovery import GlobalStartup


ROOT = Path(__file__).resolve().parents[3]


def restart_required_type():
    tree = ast.parse((ROOT / "relax/core/controller.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GlobalRestartRequired")
    namespace = {"Any": object}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "controller.py", "exec"), namespace)
    return namespace["GlobalRestartRequired"]


GlobalRestartRequired = restart_required_type()


def extract_method(relative_path, class_name, name, namespace):
    tree = ast.parse((ROOT / relative_path).read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(
        node for node in owner.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    )
    method = copy.deepcopy(method)
    method.decorator_list = []
    exec(compile(ast.Module(body=[method], type_ignores=[]), relative_path, "exec"), namespace)
    return namespace[name]


class FakeDeploymentResponse:
    """A second awaitable level, matching Ray Serve DeploymentResponse."""

    def __init__(self, completion):
        self.completion = completion
        self.await_count = 0

    def __await__(self):
        self.await_count += 1
        return self.completion().__await__()


class InitialWeightSyncTests(unittest.TestCase):
    def setUp(self):
        self.update = extract_method("relax/core/service.py", "Service", "update_weights_fully_async", {})
        self.receive = extract_method("relax/core/service.py", "Service", "recv_weight_fully_async", {})

    def _startup(self, fail_role=None, receivers=("actor_fwd", "reference"), **config):
        roles = SimpleNamespace(
            actor="actor", rollout="rollout", actor_fwd="actor_fwd", reference="reference", critic="critic"
        )
        started, completed, cancelled, responses = [], [], [], {}
        sender_started, receivers_started = asyncio.Event(), asyncio.Event()
        required_receivers = set(receivers)

        async def finish(role):
            if fail_role == role:
                raise RuntimeError(f"{role} weight synchronization failure")
            if fail_role is not None:
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    cancelled.append(role)
                    raise
            completed.append(role)

        async def sender():
            started.append("actor")
            sender_started.set()
            if required_receivers:
                await asyncio.wait_for(receivers_started.wait(), timeout=0.5)
            await finish("actor")

        async def receiver(role):
            started.append(role)
            if required_receivers.issubset(started):
                receivers_started.set()
            await asyncio.wait_for(sender_started.wait(), timeout=0.5)
            await asyncio.wait_for(receivers_started.wait(), timeout=0.5)
            await finish(role)

        services = {}
        for role in ["actor", "rollout", *sorted(required_receivers)]:
            service = SimpleNamespace(role=role, run=MagicMock(return_value=None), set_step=AsyncMock())
            if role == "actor":
                response = FakeDeploymentResponse(sender)
                service.handle = SimpleNamespace(
                    update_weights_fully_async=SimpleNamespace(remote=MagicMock(return_value=response))
                )
                service.update_weights_fully_async = lambda service=service, **kwargs: self.update(service, **kwargs)
                service.get_step = AsyncMock(return_value=0)
                responses[role] = response
            elif role in required_receivers:
                response = FakeDeploymentResponse(lambda role=role: receiver(role))
                service.handle = SimpleNamespace(
                    recv_weight_fully_async=SimpleNamespace(remote=lambda response=response, **_kwargs: response)
                )
                service.recv_weight_fully_async = lambda service=service, recovery_token=None: self.receive(
                    service, recovery_token=recovery_token
                )
                responses[role] = response
            services[role] = service

        async def run_bounded(coro):
            try:
                return await asyncio.wait_for(coro, timeout=2)
            finally:
                if fail_role is not None:
                    # Check before asyncio.run's shutdown cancels leftover tasks.
                    self.assertEqual(set(cancelled), {"actor", *required_receivers} - {fail_role})

        namespace = {
            "asyncio": asyncio,
            "GlobalStartup": GlobalStartup,
            "is_draft_only": is_draft_only,
            "GlobalRestartRequired": GlobalRestartRequired,
            "DatasetStateMismatchError": DatasetStateMismatchError,
            "EvalJudgeError": EvalJudgeError,
            "ROLES": roles,
            "GENRM_ROLE": "genrm",
            "logger": MagicMock(),
            "run": lambda coro: asyncio.run(run_bounded(coro)),
            "set_managed_opd_teacher_on_actor_service": AsyncMock(),
            "_needs_rollout_manager_setup": lambda _: False,
        }
        training_loop = extract_method("relax/core/controller.py", "Controller", "training_loop", namespace)
        controller = SimpleNamespace(
            config=SimpleNamespace(debug_train_only=False, debug_rollout_only=False, fully_async=True, hybrid=False),
            serve_dict=services,
            _teacher_manager=None,
            _fault_events=None,
            _fault_recovery=None,
            _restarting=False,
            _inference_recovery=None,
            _terminal_eval_error=None,
            _restart_lock=threading.RLock(),
            _training_wait_done=threading.Event(),
            _cleanup_s3_model_weights_after_init=MagicMock(),
            _report_error_to_metrics_service=MagicMock(),
            _pending_task_refs_lock=threading.Lock(),
            _pending_task_refs=[],
        )
        for key, value in config.items():
            setattr(controller.config, key, value)
        error = None
        try:
            training_loop(controller)
        except RuntimeError as exc:
            error = exc
        return controller, services, started, completed, responses, error

    def test_sender_and_all_receivers_start_concurrently_and_are_awaited(self):
        controller, services, started, completed, responses, error = self._startup()
        self.assertIsNone(error)
        self.assertEqual(set(started), {"actor", "actor_fwd", "reference"})
        self.assertEqual(set(completed), set(started))
        self.assertTrue(all(response.await_count == 1 for response in responses.values()))
        for service in services.values():
            service.set_step.assert_awaited_once_with(0)
            service.run.assert_called_once()
        controller._cleanup_s3_model_weights_after_init.assert_called_once()

    def test_any_startup_weight_failure_prevents_set_step_cleanup_and_run(self):
        for role in ("actor", "actor_fwd", "reference"):
            with self.subTest(role=role):
                controller, services, _, _, _, error = self._startup(fail_role=role)
                self.assertIsNotNone(error)
                services["actor"].get_step.assert_not_awaited()
                for service in services.values():
                    service.set_step.assert_not_awaited()
                    service.run.assert_not_called()
                controller._cleanup_s3_model_weights_after_init.assert_not_called()
                controller._report_error_to_metrics_service.assert_called_once()

    def test_on_policy_without_actor_fwd_or_reference_still_awaits_sender(self):
        _, services, _, completed, responses, error = self._startup(receivers=())
        self.assertIsNone(error)
        self.assertEqual(completed, ["actor"])
        self.assertEqual(responses["actor"].await_count, 1)
        services["rollout"].run.assert_called_once()
        services["actor"].handle.update_weights_fully_async.remote.assert_called_once_with(
            rollout_only=True, actor_fwd_only=False, recovery_token=None
        )

    def test_each_receiver_configuration_uses_full_sync(self):
        for receivers in (("actor_fwd",), ("reference",), ("actor_fwd", "reference")):
            with self.subTest(receivers=receivers):
                _, services, _, completed, _, error = self._startup(receivers=receivers)
                self.assertIsNone(error)
                self.assertEqual(set(completed), {"actor", *receivers})
                services["actor"].handle.update_weights_fully_async.remote.assert_called_once_with(
                    rollout_only=False, actor_fwd_only=False, recovery_token=None
                )

    def test_colocate_hybrid_and_debug_modes_skip_initial_async_sync(self):
        for config in (
            {"fully_async": False},
            {"hybrid": True},
            {"debug_train_only": True},
            {"debug_rollout_only": True},
        ):
            with self.subTest(config=config):
                _, services, started, _, responses, error = self._startup(**config)
                self.assertIsNone(error)
                self.assertEqual(started, [])
                self.assertTrue(all(response.await_count == 0 for response in responses.values()))
                for service in services.values():
                    service.run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
