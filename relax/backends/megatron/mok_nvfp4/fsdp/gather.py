# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Omit expert BF16 wire traffic inside a certified NVFP4 cache window.

FSDP still allocates/rebinds/recycles the ordinary parameter bucket. Only its
contents are unnecessary once the complete stage has built its NVFP4 operands.
Gradient allocation, reduction and optimizer ownership are left with MFSDP.
"""

import functools
import inspect


class CachedExpertGather:
    def __init__(self, owner, modules):
        import torch
        import torch.distributed as dist
        from megatron.core import parallel_state as ps

        self.owner, self.modules = owner, tuple(modules)
        self.pipeline = owner.all_gather_pipeline
        self.buffer = owner.param_and_grad_buffer
        self.owner_transport = None
        self.active, self.armed, self.depth, self.generation = False, False, 0, 0
        self.ready = None
        self.build_streams, self.compute_stream = {}, None
        self.records, self.identities, self.approved = [], {}, {}
        self.placeholders = set()
        self.gloo = ps.get_expert_data_parallel_group_gloo()
        if dist.get_backend(self.gloo) != "gloo":
            raise ValueError("Cache certificates require the existing CPU EDP group")
        ddp = self.buffer.ddp_config
        if ddp.data_parallel_sharding_strategy != "optim_grads_params" or ddp.outer_dp_sharding_strategy != "no_shard":
            raise ValueError("The cached gather experiment supports ordinary fully sharded MFSDP only")
        paths = {id(module): name for name, module in owner.module.named_modules()}
        originals = {name: param for param, name in self.buffer.param_to_name.items()}
        expected = {}
        for module in self.modules:
            if not module.fsdp_nvfp4_compute:
                raise ValueError("Only explicit BF16-storage / NVFP4-compute experts are eligible")
            names = [
                paths[id(fc)] + "." + name
                for fc in (module._fsdp_fc1(), module._fsdp_fc2())
                for name in module._fsdp_weight_names
            ]
            expected[module] = {id(originals[name]) for name in names}
        signature = []
        for bucket_id, group in enumerate(self.buffer.parameter_groups):
            members = {id(param) for param in group.params}
            matches = [module for module, ids in expected.items() if ids == members]
            if not matches:
                continue
            if len(matches) != 1 or not group.is_expert_param or group.fsdp_unit_id is None:
                raise ValueError("Ambiguous or non-unit expert parameter bucket")
            if group.dtype != torch.bfloat16 or group.transpose_weight_buffer is not None:
                raise ValueError("Cached gather requires BF16 model storage without a transpose bucket")
            wbuf = group.model_weight_buffer
            if not wbuf.is_data_distributed:
                raise ValueError("Expert model parameters must be sharded")
            if dist.get_process_group_ranks(wbuf.data_parallel_group) != dist.get_process_group_ranks(self.gloo):
                raise ValueError("Parameter gather and cache certificate must have identical EDP members")
            self.approved[bucket_id] = matches[0]
            signature.append(
                (
                    bucket_id,
                    group.fsdp_unit_id,
                    sorted((self.buffer.param_to_name[param], tuple(param.shape)) for param in group.params),
                )
            )
        if len(self.approved) != len(self.modules) or set(self.approved.values()) != set(self.modules):
            raise ValueError("Every routed layer must have exactly one pure FC1/FC2 expert bucket")
        signatures = [None] * dist.get_world_size(group=self.gloo)
        dist.all_gather_object(signatures, signature, group=self.gloo)
        if any(value != signature for value in signatures):
            raise RuntimeError("EDP ranks disagree about the eligible expert buckets")
        self.signature = signature
        self.native_gather = self.pipeline.async_bucket_gather
        native_all_gather = self.pipeline.all_gather_params
        gather_signature = inspect.signature(native_all_gather)
        native_wait_parameters = owner.all_gather_and_wait_parameters_ready
        wait_signature = inspect.signature(native_wait_parameters)
        if not callable(getattr(owner, "_unshard_for_compute", None)):
            raise RuntimeError("MoK NVFP4 requires the Blackwell MFSDP layer hook")

        @functools.wraps(native_wait_parameters)
        def compute_unshard(*args, **kwargs):
            self.depth += 1
            try:
                return native_wait_parameters(*args, **kwargs)
            finally:
                self.depth -= 1

        @functools.wraps(native_wait_parameters)
        def explicit_unshard(*args, **kwargs):
            prepared = self.has_owner_certificate()
            starting_owner = prepared and self.owner_transport.start_sync_depth > 0
            if (self.active or prepared) and (self.armed or prepared) and not starting_owner:
                # Chunked MTP CE reads the same persistent head as fused main CE.
                # Publish only that BF16 bucket, without resetting gradient state
                # or prefetching a neighbouring expert bucket.
                call = wait_signature.bind(*args, **kwargs)
                call.apply_defaults()
                options = call.arguments
                params = options["params"]
                if (
                    self.active
                    and isinstance(params, (list, tuple))
                    and len(params) == 1
                    and self.buffer.param_to_name.get(params[0], "").endswith("output_layer.weight")
                    and not options["prefetch"]
                    and options["wait_bucket_ready"]
                    and not options["bwd"]
                    and not options["recompute"]
                ):
                    from relax.backends.megatron.fused_linear_ce import _ensure_mfsdp_weight_ready

                    return _ensure_mfsdp_weight_ready(params[0], accumulate=False)
                raise RuntimeError("Full-parameter access requires start_param_sync(force_sync=True)")
            return native_wait_parameters(*args, **kwargs)

        @functools.wraps(native_all_gather)
        def scheduled_gather(*args, **kwargs):
            prepared = self.has_owner_certificate()
            if (self.active or prepared) and (self.armed or prepared) and self.depth == 0:
                # Fused CE publishes its persistent, ordinary BF16 head after
                # the stage forward. It must retain the real gather path while
                # expert buffers may contain placeholders. Never allow prefetch
                # here: that can expand an ordinary request to expert buckets.
                bound = gather_signature.bind(*args, **kwargs)
                bound.apply_defaults()
                requested = bound.arguments["params"]
                bucket_id = (
                    self.buffer.param_to_param_group.get(requested[0])
                    if isinstance(requested, (list, tuple)) and len(requested) == 1
                    else None
                )
                group = self.buffer.parameter_groups[bucket_id] if bucket_id is not None else None
                ordinary_head = (
                    group is not None
                    and bucket_id not in self.approved
                    and not group.is_expert_param
                    and group.fsdp_unit_id is None
                    and requested[0].dtype == torch.bfloat16
                    and not bound.arguments["prefetch"]
                    and not bound.arguments["bwd"]
                    and not bound.arguments["outer_fsdp_group_param_gather"]
                )
                starting_owner = (
                    prepared
                    and self.owner_transport.start_sync_depth > 0
                    and isinstance(requested, (list, tuple))
                    and len(requested) == 1
                    and requested[0] is self.owner_transport.first_raw_parameter
                    and bucket_id == self.owner_transport.first_parameter_bucket
                    and bound.arguments["prefetch"]
                    and not bound.arguments["bwd"]
                    and not bound.arguments["outer_fsdp_group_param_gather"]
                )
                if not ordinary_head and not starting_owner:
                    raise RuntimeError("Direct pipeline access cannot consume expert placeholders")
            return native_all_gather(*args, **kwargs)

        owner._unshard_for_compute = compute_unshard
        owner.all_gather_and_wait_parameters_ready = explicit_unshard
        self.pipeline.all_gather_params = scheduled_gather
        self.pipeline.async_bucket_gather = self.gather
        self.forward_handle = owner.register_forward_hook(self.after_stage_forward)
        native_install_weights = owner.install_optimized_model_weights

        def require_closed(*args, **kwargs):
            if self.active:
                raise RuntimeError("Full state access or mutation requires closing the NVFP4 cache window")
            if self.has_owner_certificate():
                self.owner_transport.cancel_pending("native_full_state_access")

        @functools.wraps(native_install_weights)
        def install_weights(*args, **kwargs):
            require_closed()
            return native_install_weights(*args, **kwargs)

        owner.install_optimized_model_weights = install_weights
        self.load_handle = owner.register_load_state_dict_pre_hook(require_closed)
        self.state_handle = owner.register_state_dict_pre_hook(require_closed)
        for name in ("state_dict", "state_dict_for_save_checkpoint", "load_state_dict", "_apply"):
            if not hasattr(owner, name):
                continue
            native = getattr(owner, name)

            @functools.wraps(native)
            def outside_window(*args, _native=native, **kwargs):
                require_closed()
                return _native(*args, **kwargs)

            setattr(owner, name, outside_window)
        for module in self.modules:
            module._nvfp4_cached_gather = self

    def has_owner_certificate(self):
        return self.owner_transport is not None and self.owner_transport.has_prepared()

    def begin(self):
        if self.owner_transport is not None:
            return self.owner_transport.begin_window()
        if self.active:
            # A no-token update may have skipped optimizer.step; the same drain
            # checks still apply before discarding that unused certificate.
            self.end()
        self.generation += 1
        self.active, self.armed = True, False
        self.ready, self.identities, self.records, self.placeholders = None, {}, [], set()
        self.build_streams, self.compute_stream = {}, None

    def after_stage_forward(self, owner, inputs, output):
        import torch
        import torch.distributed as dist
        from transformer_engine.pytorch.distributed import in_fp8_activation_recompute_phase

        if not self.active or self.armed:
            return
        if not owner.training or in_fp8_activation_recompute_phase():
            raise RuntimeError("Cache certificate must follow the first complete original training forward")
        built = tuple(module._fsdp_nvfp4_cache_builds for module in self.modules)
        stream = torch.cuda.current_stream()
        valid = all(
            module._fsdp_nvfp4_cache_enabled
            and module._routed_weight_view_cache is not None
            and self.build_streams.get(module) == stream.cuda_stream
            for module in self.modules
        ) and built == (1,) * len(self.modules)
        certificate = (self.generation, tuple(self.approved), built, valid)
        votes = [None] * dist.get_world_size(group=self.gloo)
        # One host-only agreement per update, never per bucket and never a tensor readback.
        dist.all_gather_object(votes, certificate, group=self.gloo)
        if not valid or any(value != certificate for value in votes):
            raise RuntimeError(f"EDP cache generation disagreement: {votes}")
        self.identities = {module: module._routed_weight_view_cache for module in self.modules}
        self.compute_stream = stream.cuda_stream
        self.ready = stream.record_event()
        self.armed = True
        if self.has_owner_certificate():
            self.owner_transport.note_after_forward()

    def consume(self, module):
        import torch

        if not self.active:
            if self.has_owner_certificate():
                raise RuntimeError("Pending owner operands require the before-step cache boundary before compute")
            return
        stream = torch.cuda.current_stream()
        if not self.armed:
            if self.has_owner_certificate():
                self.owner_transport.consume_pre_forward(module)
                return
            if module._routed_weight_view_cache is None:
                self.build_streams[module] = stream.cuda_stream
            return
        if (
            not self.owner.training
            or not module._fsdp_nvfp4_cache_enabled
            or module._routed_weight_view_cache is not self.identities[module]
        ):
            raise RuntimeError("NVFP4 operands were invalidated within a certified gather generation")
        if stream.cuda_stream != self.compute_stream:
            raise RuntimeError("Cached-gather experiment requires one compute stream for operand lifetime")
        if self.has_owner_certificate():
            self.owner_transport.validate_certificate(module)

    def gather(self, bucket_id, bwd):
        import torch
        from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import BucketStatus

        pipeline = self.pipeline
        key = pipeline.get_bucket_key(bucket_id, bwd)
        available = pipeline.bucket_status[key] in (BucketStatus.COMMUNICATING, BucketStatus.READY_TO_USE)
        prepared = self.has_owner_certificate()
        pre_forward_scope = prepared and (self.depth > 0 or self.owner_transport.start_sync_depth > 0)
        skip = (
            (self.active or prepared)
            and bucket_id in self.approved
            and ((self.armed and self.depth > 0) or pre_forward_scope)
        )
        if (self.active or prepared) and not available:
            self.records.append((bucket_id, bool(bwd), bool(skip)))
        if not skip:
            if prepared and bucket_id in self.approved:
                raise RuntimeError("Direct expert gather cannot bypass the prepared-owner certificate")
            if self.active and self.armed and available and key in self.placeholders:
                raise RuntimeError("Direct gather must drain the existing expert placeholder first")
            if not available:
                self.placeholders.discard(key)
            return self.native_gather(bucket_id, bwd)
        module = self.approved[bucket_id]
        if prepared:
            certificate = self.owner_transport.validate_certificate(bucket_id)
            torch.cuda.current_stream().wait_event(certificate["ready"])
            expected_cache = certificate["cache"]
        else:
            expected_cache = self.identities[module]
        if not module._fsdp_nvfp4_cache_enabled or module._routed_weight_view_cache is not expected_cache:
            # A local fallback here could mismatch the peer's collective sequence.
            raise RuntimeError("Certified expert cache unexpectedly changed; refusing divergent all-gather")
        pipeline.bucket_can_be_released[key] = False
        if available:
            return
        pipeline.bucket_status[key] = BucketStatus.COMMUNICATING
        wbuf = pipeline.get_fsdp_buffer(bucket_id, bwd)
        pipeline.recycle_unused_buckets()
        with torch.no_grad():
            wbuf.fetch_bucket(set_param_data=True)
        event = torch.cuda.current_stream().record_event()
        self.placeholders.add(key)

        def mark_ready():
            # all_gather_params replaces the work handle with its coalescing work.
            # An empty coalescing group must still respect local AG-stream writes.
            torch.cuda.current_stream().wait_event(event)
            pipeline.bucket_status[key] = BucketStatus.READY_TO_USE

        pipeline.param_gather_event_map[key] = (event, mark_ready)

    def end(self):
        from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import BucketStatus

        if not self.active:
            if self.has_owner_certificate():
                self.owner_transport.cancel_pending("end_update_without_consuming_pending")
            return
        for bucket_id in self.approved:
            key = self.pipeline.get_bucket_key(bucket_id, False)
            if self.pipeline.bucket_status[key] != BucketStatus.EMPTY or key in self.pipeline.param_gather_event_map:
                raise RuntimeError("Expert placeholder bucket survived gradient synchronization")
        self.active, self.armed = False, False
        self.identities, self.ready, self.placeholders = {}, None, set()
        self.build_streams, self.compute_stream = {}, None
        if self.owner_transport is not None:
            self.owner_transport.close_window()

    def report(self):
        return dict(
            generation=self.generation,
            approved_buckets=list(self.approved),
            scope="candidate owner PENDING post-copy prefetch and ACTIVE F/R/B window; ordinary BF16 gathers retained",
            skipped=sum(skip for _, _, skip in self.records),
            true_expert_gathers=sum(bucket in self.approved and not skip for bucket, _, skip in self.records),
            other_gathers=sum(bucket not in self.approved for bucket, _, _ in self.records),
            sequence=self.records,
            closed=not self.active,
        )


def install(chunks, modules):
    """Attach only to the actual MFSDP objects owned by this training
    invocation."""
    from megatron.core.distributed.fsdp.src.megatron_fsdp.megatron_fsdp import MegatronFSDP

    controllers = []
    for chunk in chunks:
        owners = [module for module in chunk.modules() if isinstance(module, MegatronFSDP)]
        if len(owners) != 1:
            raise RuntimeError("Expected one actual MFSDP owner per model chunk")
        owner = owners[0]
        children = set(owner.module.modules())
        selected = [module for module in modules if module in children]
        controllers.append(CachedExpertGather(owner, selected))
    return tuple(controllers)
