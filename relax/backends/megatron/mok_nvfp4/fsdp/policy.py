# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Owner-scoped pending/active NVFP4 caches around the real native
optimizer."""

from __future__ import annotations

import functools
import inspect

from .layout import OwnerBucket


def source(function) -> str:
    return inspect.unwrap(function).__code__.co_filename


class NativeOwnerPolicy:
    def __init__(self, torch, dist, arm):
        self.torch, self.dist, self.arm = torch, dist, arm
        self.native, self.outer = arm.owner, arm.wrapped
        self.buffer, self.controller = self.native.param_and_grad_buffer, arm.controller

        self.modules = tuple(arm.modules)
        self.buckets = {
            index: OwnerBucket(torch, dist, arm, index, module)
            for index, module in sorted(self.controller.approved.items())
        }
        self.module_to_bucket = {bucket.mok: index for index, bucket in self.buckets.items()}
        if set(self.module_to_bucket) != set(self.modules) or len(self.modules) < 2:
            raise RuntimeError("Native optimizer qualification requires multiple actual MoK modules sharing one owner")
        signatures = [bucket.signature() for bucket in self.buckets.values()]
        votes = [None, None]
        dist.all_gather_object(votes, signatures, group=self.controller.gloo)
        if any(value != signatures for value in votes):
            raise RuntimeError("EDP peers disagree on the complete multi-bucket owner layout")
        self.state = "IDLE"
        self.certificates = {}
        self.owner_install_epoch = 0  # Counts real buffer.copy calls, not explicit owner.install calls.
        self.load_epoch = 0
        self.owner_ready = torch.cuda.current_stream().record_event()
        self.owner_ready_source = "native_MFSDP_initialization_return_stream"
        self.start_sync_depth = 0
        self.in_optimizer_step = False
        self.update_audit = None
        self.wire_active = False
        self.current_wire = None
        self.preparations, self.native_events = [], []
        self.completed_generation = None
        self.controller.owner_transport = self
        for module in self.modules:
            module._nvfp4_native_owner_policy = self
        first_name, first_parameter = next(iter(self.native.raw_param.items()))
        self.first_parameter_name = first_name
        self.first_raw_parameter = first_parameter
        self.first_parameter_bucket = self.buffer.param_to_param_group[first_parameter]
        if self.first_parameter_bucket in self.buckets:
            raise RuntimeError("This finite native-prefetch fixture must retain an ordinary first parameter")
        self._install_native_boundaries()
        if hasattr(arm.optimizer, "_nvfp4_native_owner_policy"):
            raise RuntimeError("An optimizer already has an owner policy installed")
        arm.optimizer._nvfp4_native_owner_policy = self

    def validate_before_step(self, modules):
        if (
            tuple(modules) != self.modules
            or self.arm.optimizer._nvfp4_native_owner_policy is not self
            or any(
                getattr(module, "_nvfp4_cached_gather", None) is not self.controller
                or getattr(module, "_nvfp4_native_owner_policy", None) is not self
                for module in self.modules
            )
        ):
            raise RuntimeError("The real before-step installer attempted to replace an existing owner policy")
        self.event("actual_before_step_policy_reused", actual_cache_wrapper="native_owner_policy")

    @property
    def wire_input_bytes(self):
        return self.current_wire["input_bytes"] if self.current_wire is not None else 0

    def event(self, kind, **fields):
        self.native_events.append(
            {
                "kind": kind,
                "sequence": len(self.native_events),
                "generation": self.controller.generation,
                "state": self.state,
                "native_owner_install_epoch": self.owner_install_epoch,
                "native_load_epoch": self.load_epoch,
                **fields,
            }
        )

    def _install_native_boundaries(self):
        torch = self.torch
        native_copy = self.buffer.copy_main_weights_to_model_weights
        native_start = self.outer.start_param_sync
        if getattr(native_start, "__self__", None) is not self.native:
            raise RuntimeError("Outer MFSDP parameter-sync alias does not point at its actual native owner")
        self.native_copy_source = source(native_copy)
        self.native_start_source = source(native_start)
        self.native_start = native_start

        @functools.wraps(native_copy)
        def copy_weights(*args, **kwargs):
            if self.state != "IDLE":
                raise RuntimeError("Native owner copy requires closing the active/pending NVFP4 cache")
            result = native_copy(*args, **kwargs)
            self.owner_install_epoch += 1
            self.owner_ready = torch.cuda.current_stream().record_event()
            self.owner_ready_source = "actual_buffer_copy_main_weights_to_model_weights_return_stream"
            self.event(
                "buffer_copy",
                inside_native_optimizer_step=self.in_optimizer_step,
                native_callable_source=self.native_copy_source,
            )
            return result

        self.buffer.copy_main_weights_to_model_weights = copy_weights

        @functools.wraps(native_start)
        def start_param_sync(*args, force_sync=False, force_dispatch=False):
            if force_sync:
                if self.state == "ACTIVE":
                    raise RuntimeError("force_sync requires closing the active NVFP4 cache window")
                if self.state == "PENDING":
                    self.cancel_pending("force_sync")
            elif self.in_optimizer_step:
                if self.state != "IDLE":
                    raise RuntimeError("Actual optimizer prefetch attempted to overwrite an existing generation")
                self._prepare_generation("PENDING", "actual_native_optimizer_postcopy_prefetch")
            self.event(
                "native_prefetch_enter",
                force_sync=bool(force_sync),
                force_dispatch=bool(force_dispatch),
                inside_native_optimizer_step=self.in_optimizer_step,
                first_parameter=self.first_parameter_name,
                first_bucket=self.first_parameter_bucket,
                native_callable_source=self.native_start_source,
            )
            self.start_sync_depth += 1
            try:
                return native_start(*args, force_sync=force_sync, force_dispatch=force_dispatch)
            finally:
                self.start_sync_depth -= 1
                self.event("native_prefetch_exit", force_sync=bool(force_sync))

        # Both are real runtime entry points. Updating only the inner attribute
        # would leave the outer adapter's constructor-time bound method stale.
        self.outer.start_param_sync = start_param_sync
        self.native.start_param_sync = start_param_sync
        callback = getattr(self.arm.config, "param_sync_func", None)
        if callback == native_start:
            self.arm.config.param_sync_func = start_param_sync
        elif isinstance(callback, (list, tuple)):
            updated = [start_param_sync if value == native_start else value for value in callback]
            self.arm.config.param_sync_func = type(callback)(updated)
        self.event(
            "actual_outer_alias_rebound",
            wrapper_source=start_param_sync.__code__.co_filename,
            delegated_native_source=self.native_start_source,
        )

        for target in (self.native, self.native.module):
            for name in ("state_dict", "load_state_dict"):
                native_state = getattr(target, name)

                @functools.wraps(native_state)
                def access_state(*args, _native=native_state, _load=name == "load_state_dict", **kwargs):
                    if self.state == "ACTIVE":
                        raise RuntimeError("Full state access requires closing the active NVFP4 cache window")
                    if self.state == "PENDING":
                        self.cancel_pending("load_state_dict" if _load else "state_dict")
                    result = _native(*args, **kwargs)
                    if _load:
                        self.load_epoch += 1
                        self.event("native_load_state_return", native_callable_source=source(_native))
                    return result

                setattr(target, name, access_state)
        native_step = self.arm.optimizer.step
        self.native_optimizer_step_source = source(native_step)

        @functools.wraps(native_step)
        def optimizer_step(*args, **kwargs):
            from .window import end_update

            # Snapshot this window before close. The optimizer can immediately
            # prepare the next generation in its post-copy prefetch.
            finish_audit = self.update_audit() if self.update_audit is not None else None
            if self.state != "ACTIVE":
                raise RuntimeError("Native optimizer step requires a completed active training window")
            end_update(self.modules)
            self.event("native_optimizer_step_enter", native_callable_source=self.native_optimizer_step_source)
            self.in_optimizer_step = True
            try:
                result = native_step(*args, **kwargs)
            finally:
                self.in_optimizer_step = False
            self.event("native_optimizer_step_exit", actual_success=bool(result[0]))
            if result[0] and self.state != "PENDING":
                raise AssertionError("Successful native optimizer did not execute its actual post-copy prefetch")
            if finish_audit is not None:
                finish_audit(result)
            return result

        self.arm.optimizer.step = optimizer_step

    def _prepare_generation(self, phase, trigger):
        from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import BucketStatus

        from .wire import prepare

        if self.state != "IDLE" or self.certificates or phase not in ("PENDING", "ACTIVE"):
            raise RuntimeError("A native owner generation can only be prepared from an idle cache")
        if not self.native.training or any(not module.training for module in self.modules):
            raise RuntimeError("Training owner preparation cannot run during evaluation")
        pipeline = self.native.all_gather_pipeline
        for bucket_id in self.buckets:
            for bwd in (False, True):
                key = pipeline.get_bucket_key(bucket_id, bwd)
                if pipeline.bucket_status[key] != BucketStatus.EMPTY or key in pipeline.param_gather_event_map:
                    raise RuntimeError(
                        "A pure expert bucket was prefetched in BF16 or not drained before owner preparation"
                    )
        # Ordinary embedding/head buckets may retain native prefetch/storage.
        # Do not reset their pipeline state or inhibit their original gathers.
        self.controller.generation += 1
        self.preparations.clear()
        self.controller.active = phase == "ACTIVE"
        self.controller.armed = False
        self.controller.ready = None
        self.controller.identities, self.controller.records, self.controller.placeholders = {}, [], set()
        self.controller.build_streams, self.controller.compute_stream = {}, None
        self.state = phase
        version = (self.controller.generation, self.owner_install_epoch, self.load_epoch, tuple(self.buckets))
        votes = [None, None]
        self.dist.all_gather_object(votes, version, group=self.controller.gloo)
        if any(value != version for value in votes):
            raise RuntimeError("EDP peers disagree on native owner generation/install/load versions")
        stream = self.torch.cuda.current_stream()
        stream.wait_event(self.owner_ready)
        for bucket_id, bucket in self.buckets.items():
            module = bucket.mok
            module._fsdp_nvfp4_cache_enabled = True
            module._routed_weight_view_cache = None
            module._fsdp_nvfp4_cache_builds = 0
            module._fsdp_nvfp4_cache_hits = 0
            module_index = self.modules.index(module)
            self.current_wire = {
                "bucket_id": bucket_id,
                "module_index": module_index,
                "generation": version[0],
                "native_owner_install_epoch": self.owner_install_epoch,
                "native_load_epoch": self.load_epoch,
                "phase": phase,
                "input_bytes": bucket.wire_input_bytes,
                "output_bytes": 2 * bucket.wire_input_bytes,
                "EDP_members": bucket.members,
            }
            self.wire_active = True
            try:
                prepared = prepare(self.torch, self.dist, bucket, self.arm.runtime)
            finally:
                self.wire_active = False
            ready = stream.record_event()
            self.certificates[bucket_id] = {
                "generation": version[0],
                "owner_install_epoch": self.owner_install_epoch,
                "load_epoch": self.load_epoch,
                "cache": prepared.weights,
                "ready": ready,
                "owner_pointer": bucket.wbuf.data.data_ptr(),
                "first_forward_completed": False,
            }
            self.preparations.append(
                {
                    **self.current_wire,
                    "trigger": trigger,
                    "owner_ready_source": self.owner_ready_source,
                    "waited_on_actual_owner_ready_event": True,
                    "EDP_preparation_version_agreed": list(version),
                    "collectives": prepared.collective_bytes,
                    "quantized_whole_owner_matrices": prepared.local_quantized_matrices,
                    "native_first_BF16_AG_retained": False,
                    "prepare_callable_source": source(self._prepare_generation),
                    "transport_callable_source": source(prepare),
                }
            )
        self.current_wire = None
        self.event("owner_generation_prepared", trigger=trigger, bucket_ids=list(self.buckets))

    def begin_window(self):
        if self.state == "ACTIVE":
            self.controller.end()  # Real no-optimizer/no-token previous window.
        if self.state == "PENDING":
            for bucket_id in self.buckets:
                self.validate_certificate(bucket_id)
            self.state = "ACTIVE"
            self.controller.active = True
            self.event("before_step_adopt_pending", reused_pending_generation=True)
            return
        self._prepare_generation("ACTIVE", "fresh_before_step_without_pending_native_prefetch")
        self.event("before_step_fresh", reused_pending_generation=False)

    def preserve_module_at_begin(self, module):
        if self.state != "ACTIVE":
            raise RuntimeError("Cache begin did not activate the native owner generation")
        self.validate_certificate(module)

    def has_prepared(self):
        return self.state in ("PENDING", "ACTIVE") and set(self.certificates) == set(self.buckets)

    def validate_certificate(self, key):
        bucket_id = key if isinstance(key, int) else self.module_to_bucket[key]
        bucket, cert = self.buckets[bucket_id], self.certificates.get(bucket_id)
        module = bucket.mok
        if (
            not self.has_prepared()
            or cert is None
            or not self.native.training
            or not module.training
            or cert["generation"] != self.controller.generation
            or cert["owner_install_epoch"] != self.owner_install_epoch
            or cert["load_epoch"] != self.load_epoch
            or cert["owner_pointer"] != bucket.wbuf.data.data_ptr()
            or module._routed_weight_view_cache is not cert["cache"]
            or not module._fsdp_nvfp4_cache_enabled
            or module._fsdp_nvfp4_cache_builds != 1
        ):
            raise RuntimeError("Prepared owner certificate does not cover this native bucket/cache generation")
        return cert

    def consume_pre_forward(self, module):
        if self.state != "ACTIVE":
            raise RuntimeError("Pending owner operands must be adopted by the actual before-step cache boundary")
        cert = self.validate_certificate(module)
        stream = self.torch.cuda.current_stream()
        stream.wait_event(cert["ready"])
        self.controller.build_streams[module] = stream.cuda_stream

    def note_after_forward(self):
        for bucket_id in self.buckets:
            self.validate_certificate(bucket_id)["first_forward_completed"] = True
        self.completed_generation = self.controller.generation
        self.event("actual_after_forward_certificate")

    def close_window(self):
        self.event("cache_end", completed_forward=self.controller.generation == self.completed_generation)
        self.certificates = {}
        self.state = "IDLE"
        for module in self.modules:
            module._fsdp_nvfp4_cache_enabled = False
            module._routed_weight_view_cache = None

    def cancel_pending(self, reason):
        if self.state != "PENDING":
            raise RuntimeError("Only an unconsumed pending generation may be cancelled here")
        self.native.synchronize_param_gather()
        self.controller.active, self.controller.armed = False, False
        self.controller.identities, self.controller.ready, self.controller.placeholders = {}, None, set()
        self.controller.build_streams, self.controller.compute_stream = {}, None
        self.event("pending_cancelled", reason=reason)
        self.close_window()

    def prepare_full_state(self):
        from .window import end_update

        if self.state == "ACTIVE":
            end_update(self.modules)
        elif self.state == "PENDING":
            self.cancel_pending("explicit_full_state_boundary")
        self.native.synchronize_param_gather()
        self.outer.start_param_sync(force_sync=True)
        self.torch.cuda.synchronize()
        self.event("actual_full_state_materialized")


def install(torch, dist, arm):
    return NativeOwnerPolicy(torch, dist, arm)
