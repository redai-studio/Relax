# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Shard transfer sessions, cold delivery negotiation and receiver
completion."""

import json
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from uuid import uuid4

import torch
import torch.distributed as dist

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger

from .common import worker_identity
from .ipc import export_tensor
from .plan import TransferPlan, coalesce_writes, fingerprint, validate_coverage


logger = get_logger(__name__)


@dataclass
class _PendingUpdate:
    """One version's live storage and submitted readers; never cached."""

    version: int
    sources: Mapping[str, torch.Tensor] | None
    refs: list = field(default_factory=list)
    error: str | None = None
    applied: bool = False


class ShardP2PSynchronizer:
    """Own session identity, completed version and failure isolation.

    prepare() negotiates an address-free CPU plan and receiver identity.
    start()/finish() bind one fresh snapshot, dispatch, await ACKs and release
    its storage. C00 independently waits for the CPU backup before releasing
    its own reference; disabling backup overlap never disables reader safety.
    """

    def __init__(
        self,
        source,
        *,
        process_group,
        engines,
        serialize,
        control_loader: str,
        update_loader: str,
        validate_devices,
        agent_future: Future | None = None,
        persistent_targets: bool = False,
        staging_bytes: int = 64 << 20,
    ) -> None:
        self.source, self.group, self.engines = source, process_group, engines
        self.serialize, self.control_loader, self.update_loader = serialize, control_loader, update_loader
        self.validate_devices = validate_devices
        self._agent_future = agent_future
        if type(staging_bytes) is not int or staging_bytes <= 0:
            raise ValueError("Shard staging capacity must be a positive byte count")
        self.persistent_targets = persistent_targets
        self.staging_bytes = staging_bytes
        self.rank = dist.get_rank(self.group)
        self.needs_seed, self.failed = True, False
        self.disabled = False
        self.completed_version = None
        self._has_remote = False
        self._has_ipc = True
        self._replica_enabled = False
        self._pending = None
        self.geometry = self._phase(source.describe)
        self.context_parallel_size, self.expert_tensor_parallel_size = source.parallel_sizes
        self._agree_parallel_sizes()
        self._phase(source.validate_axes)
        session = [uuid4().hex if self.rank == 0 else None]
        dist.broadcast_object_list(session, src=0, group=self.group)
        self.session = session[0]

    @property
    def retained_sources(self) -> Mapping[str, torch.Tensor] | None:
        return self._pending.sources if self._pending is not None else None

    def _wait_for_receivers(self, refs: list, *, error: str | None = None) -> list:
        import ray

        try:
            results = ray.get(refs) if refs else []
            for result in results:
                if isinstance(result, Mapping) and result.get("success") is False:
                    raise RuntimeError(f"SGLang rejected weights: {result}")
        except Exception as exc:
            error = str(exc)
            self._drain_receivers(refs)
        failed = torch.tensor([int(error is not None)], dtype=torch.int32, device="cpu")
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=self.group)
        if failed.item():
            errors = [None] * dist.get_world_size(self.group)
            dist.all_gather_object(errors, error, group=self.group)
            raise RuntimeError(f"Shard P2P weight load failed: {errors}")
        return results

    @staticmethod
    def _drain_receivers(refs: list) -> None:
        import ray

        for ref in refs:
            try:
                ray.get(ref)
            except Exception:
                pass  # A prior error is reported only after all submitted readers drain.

    def _audit_expert_replicas(self, weights: Mapping[str, torch.Tensor]) -> None:
        records = self._gather(self._phase(lambda: self.source.replica_record(weights)))
        self._phase(lambda: self.source.validate_replicas(records) if self.rank == 0 else None)

    @property
    def tp_size(self) -> int:
        return self.geometry["tp_size"]

    @property
    def engine_count(self) -> int:
        return len(self.engines)

    def _agree_parallel_sizes(self) -> None:
        """Agree once before branching into CP or ETP audit collectives."""
        sizes = self._gather((self.context_parallel_size, self.expert_tensor_parallel_size))

        def check():
            if self.rank == 0 and (
                any(type(size) is not int or size < 1 for pair in sizes for size in pair) or len(set(sizes)) != 1
            ):
                raise ValueError("Actor context/expert tensor-parallel sizes disagree")

        self._phase(check)

    def _phase(self, operation):
        value, error = None, None
        try:
            if self.failed:
                raise RuntimeError("Expert IPC session failed; source storage remains retained")
            value = operation()
        except Exception as exc:
            error = str(exc)
        try:
            self._wait_for_receivers([], error=error)
        except Exception:
            self.failed = True
            raise
        return value

    def _gather(self, value):
        output = [None] * self.geometry["source_world_size"] if self.rank == 0 else None
        dist.gather_object(value, output, dst=0, group=self.group)
        return output

    def _dispatch(self, commands, *, engines=None) -> tuple[list, str | None]:
        from relax.backends.sglang.weight_loader import COLOCATE_NIXL_LOADER

        refs, error = [], None
        if self.rank == 0:
            try:
                for engine, pair in zip(self.engines if engines is None else engines, commands, strict=True):
                    serialized = [
                        self.serialize([(json.dumps(command, separators=(",", ":")), torch.empty(0))], output_str=True)
                        for command in pair
                    ]
                    refs.append(
                        engine.update_weights_from_tensor.remote(
                            serialized_named_tensors=serialized,
                            load_format=(
                                COLOCATE_NIXL_LOADER
                                if pair[0]["op"] in ("bind_epoch", "retire", "replica_bootstrap", "replica_configure")
                                or "epoch_generation" in pair[0]
                                else self.control_loader
                                if pair[0]["op"] in ("describe_tp", "prepare", "seed")
                                else self.update_loader
                            ),
                            flush_cache=False,
                        )
                    )
            except Exception as exc:
                error = str(exc)
        return refs, error

    def _fanout(self, commands, *, engines=None) -> list:
        refs, error = self._dispatch(commands, engines=engines)
        try:
            return self._wait_for_receivers(refs, error=error)
        except Exception:
            self.failed = True
            raise

    def invalidate_receivers(self, engines=None) -> None:
        if self.failed or self._pending is not None:
            raise RuntimeError("Cannot reconnect an incomplete expert IPC transfer")
        if engines is not None:
            self.engines = engines
        self.needs_seed = True

    def _decode_tp_replies(self, requests, responses) -> list[dict] | None:
        if self.rank != 0:
            return None
        replies = []
        identity = ("session", "engine", "version", "nonce", "description_hash", "tp_rank")
        for pair, response in zip(requests, responses, strict=True):
            if not isinstance(response, dict) or response.get("success") is not True:
                raise ValueError("Missing ordinary TP layout response")
            values = json.loads(response["message"])["shard_p2p_tp_targets"]
            if len(values) != self.tp_size:
                raise ValueError("Incomplete ordinary TP target inventory")
            for command, reply in zip(pair, values, strict=True):
                if any(reply.get(key) != command[key] for key in identity):
                    raise ValueError("Misrouted ordinary TP layout reply")
            replies.append(values)

        def payload(values):
            return [{key: value for key, value in reply.items() if key not in identity} for reply in values]

        if any(payload(pair) != payload(replies[0]) for pair in replies[1:]):
            raise ValueError("Inference engines disagree on ordinary TP geometry")
        return replies[0]

    def _prepare_targets(self, weights: Mapping[str, torch.Tensor], version: int) -> None:
        """Negotiate ordinary TP layouts before building the shared IPC
        plan."""
        source = self.source
        records = self._gather(self._phase(lambda: source.target_catalogue(weights)))
        description = self._phase(lambda: source.target_description(records))

        def commands():
            if self.rank != 0:
                return None
            digest = fingerprint(description)
            return [
                [
                    dict(
                        op="describe_tp",
                        session=self.session,
                        engine=engine,
                        tp_rank=tp,
                        version=version,
                        nonce=uuid4().hex,
                        geometry=self.geometry,
                        description=description,
                        description_hash=digest,
                    )
                    for tp in range(self.tp_size)
                ]
                for engine in range(self.engine_count)
            ]

        requests = self._phase(commands)
        responses = self._fanout(requests)
        replies = self._phase(lambda: self._decode_tp_replies(requests, responses))
        selection = [self._phase(lambda: source.select_targets(description, replies, engine_count=self.engine_count))]
        dist.broadcast_object_list(selection, src=0, group=self.group)
        self._phase(lambda: source.apply_targets(selection[0], weights))

    def prepare(self, weights: Mapping[str, torch.Tensor], *, version: int, audit_native: bool) -> None:
        """Build the first direct plan inside an active weight update."""
        active = self.completed_version is not None and not self.disabled
        self._audit_expert_replicas(weights)
        self.source.reset()
        if getattr(self.source, "has_ordinary", False):
            self._prepare_targets(weights, version)
        self.disabled = bool(getattr(self.source, "empty", False))
        if self.disabled:
            self.needs_seed = False
            return
        sources, plans = self._phase(lambda: self.source.local_plan(weights))
        raw = [None] * self.geometry["source_world_size"]
        local_raw = self.source.raw_recipe_available
        dist.all_gather_object(raw, local_raw, group=self.group)
        if not all(raw):
            self.source.select_raw_recipe(False)
            if self.rank == 0:
                logger.info("ShardP2P source recipe=canonical; raw mapping unsupported on an owner")

        def endpoint():
            self._source_schema = {
                name: (tuple(value.shape), tuple(value.stride()), str(value.dtype)) for name, value in sources.items()
            }
            if not sources:
                self._source_device = None
                return None
            devices = {value.device for value in sources.values()}
            if len(devices) != 1:
                raise ValueError("Expert source endpoint requires one actual source device")
            self._source_device = next(iter(devices))
            return worker_identity(self.session, self._source_device)

        endpoints = self._gather(self._phase(endpoint))
        sources = None
        # Write coalescing never crosses owners. Validate the final union once.
        plans = self._phase(lambda: [coalesce_writes(plan) for plan in plans])
        gathered = self._gather(plans)
        layers = [
            self._phase(lambda: self.source.complete_geometry(gathered, self.geometry) if self.rank == 0 else None)
        ]
        # Reject an invalid logical inventory collectively before probing
        # devices. EDP non-owners still participate in physical reuse checks;
        # the expert-only source catalog omits their device identities.
        self._actor_endpoints = self._gather(self._phase(lambda: self._actor_endpoint(weights)))
        dist.broadcast_object_list(layers, src=0, group=self.group)
        self.geometry = layers[0]
        geometries = (
            self.source.geometries(self.geometry)
            if hasattr(self.source, "geometries")
            else [self.geometry] * self.tp_size
        )

        def collect():
            if self.rank != 0:
                return None
            result = []
            for tp_rank in range(self.tp_size):
                layouts = self.source.target_layouts(geometries[tp_rank])
                writes = []
                for rank, owner in enumerate(gathered):
                    if any(
                        write["source_rank"] != rank or write["target"] != f"tp-{tp_rank}" for write in owner[tp_rank]
                    ):
                        raise ValueError("Expert plan has a misrouted source or target")
                    writes.extend(owner[tp_rank])
                if validate_coverage(writes, layouts, source_world_size=self.geometry["source_world_size"]) != set(
                    layouts
                ):
                    raise ValueError("Expert plan must cover every native parameter")
                result.append(writes)
            return result

        prepared_writes = self._phase(collect)
        delivery_builders = None

        def prepare():
            nonlocal delivery_builders
            if self.rank != 0:
                return None
            self._plan_hashes = [
                fingerprint(dict(geometry=geometry, writes=plan))
                for geometry, plan in zip(geometries, prepared_writes, strict=True)
            ]
            source_endpoints = {rank: endpoint for rank, endpoint in enumerate(endpoints) if endpoint is not None}
            delivery_builders = [
                TransferPlan(f"tp-{tp_rank}", self.geometry["source_world_size"], tuple(plan)).bind_sources(
                    source_endpoints
                )
                for tp_rank, plan in enumerate(prepared_writes)
            ]
            commands = [
                [
                    dict(
                        op="seed",
                        session=self.session,
                        engine=engine,
                        tp_rank=tp_rank,
                        version=version,
                        previous_version=self.completed_version,
                        nonce=uuid4().hex,
                        geometry=geometries[tp_rank],
                        writes=prepared_writes[tp_rank],
                        plan_hash=self._plan_hashes[tp_rank],
                        audit_native=audit_native,
                        **({"persistent_targets": True} if self.persistent_targets else {}),
                    )
                    for tp_rank in range(self.tp_size)
                ]
                for engine in range(self.engine_count)
            ]
            return commands

        commands = self._phase(prepare)
        self._negotiate_delivery(commands, endpoints, delivery_builders)
        if not self.persistent_targets and self._has_remote and not self._remote_senders_available():
            if active:
                raise RuntimeError("Active Colocate Shard P2P lost NIXL sender capability")
            self.disabled = True
        if not self.disabled:
            self._fanout(commands)
            if self._replica_enabled:
                self._initialize_replica_groups(version)
        self.needs_seed = False

    def _remote_senders_available(self) -> bool:
        error = None
        if self._remote_local_plans:
            try:
                if self._agent_future is None:
                    from .remote.common import create_agent

                    agent = create_agent()
                    self._agent_future = Future()
                    self._agent_future.set_result(agent)
                else:
                    self._agent_future.result()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

        errors = [None] * dist.get_world_size(self.group)
        dist.all_gather_object(errors, error, group=self.group)
        if any(errors):
            if self.rank == 0:
                logger.warning("Colocate Shard P2P senders could not initialize NIXL: %s", errors)
            return False
        return True

    def _actor_endpoint(self, weights: Mapping[str, torch.Tensor]) -> dict:
        device = torch.device("cuda", torch.cuda.current_device())
        if any(value.is_cuda and value.device != device for value in weights.values()):
            raise ValueError("Actor weights differ from their current CUDA device")
        return worker_identity(self.session, device)

    def _negotiate_delivery(self, commands, endpoints, delivery_builders) -> None:
        """Negotiate actual worker locality through the loader RPC response."""

        def prepare():
            if self.rank != 0:
                return None
            sources = [dict(rank=rank, endpoint=value) for rank, value in enumerate(endpoints) if value is not None]
            return [
                [
                    dict(
                        {key: value for key, value in command.items() if key != "tp"},
                        op="prepare",
                        sources=sources,
                    )
                    for command in pair
                ]
                for pair in commands
            ]

        probes = self._phase(prepare)
        responses = self._fanout(probes)

        def read():
            from .remote.plan import ReceiptValidator, packed_target_regions

            if self.rank != 0:
                return None
            bindings, capabilities = [], []
            needed = [[] for _ in range(self.geometry["source_world_size"])]
            remote_by_owner = [{} for _ in needed]
            remote_plans = {}
            remote_layouts = {}
            self._remote_validators = {}
            self._packed_manifests = {}
            ordinary_shapes = [command["geometry"].get("ordinary_targets", {}) for command in commands[0]]
            for pair, response in zip(commands, responses, strict=True):
                if not isinstance(response, Mapping) or response.get("success") is not True:
                    raise ValueError("Missing successful expert prepare response")
                replies = json.loads(response["message"])["shard_p2p_receivers"]
                for command, reply in zip(pair, replies, strict=True):
                    tp_rank = command["tp_rank"]
                    result = dict(
                        logical_plan_hash=self._plan_hashes[tp_rank],
                        delivery=delivery_builders[tp_rank](reply["receiver"]),
                    )
                    binding = dict(result, plan_hash=fingerprint(result))
                    identity = {key: command[key] for key in ("session", "engine", "tp_rank", "version", "nonce")}
                    replica_parameters = reply.get("replica_parameters")
                    if reply != dict(
                        identity=identity,
                        receiver=binding["delivery"]["receiver"],
                        logical_plan_hash=binding["logical_plan_hash"],
                        plan_hash=binding["plan_hash"],
                        **({"replica_parameters": replica_parameters} if self.persistent_targets else {}),
                    ):
                        raise ValueError("Expert receiver feedback differs from the actual source delivery")
                    command["delivery_hash"] = binding["plan_hash"]
                    bindings.append(binding)
                    capabilities.append(replica_parameters)
                    local = set(binding["delivery"]["routes"]["cuda_ipc"])
                    remote = set(binding["delivery"]["routes"]["nixl"])
                    if remote:
                        target = f"{command['engine']}-{tp_rank}"
                        remote_writes = [write for write in command["writes"] if write["id"] in remote]
                        remote_plans[target] = dict(writes=remote_writes)
                        shapes = self.source.target_layouts(command["geometry"])
                        remote_layouts[target] = {write["param"]: shapes[write["param"]] for write in remote_writes}
                    by_source = [set() for _ in needed]
                    for write in command.pop("writes"):
                        if write["id"] in local:
                            by_source[write["source_rank"]].add(write["source"])
                    del command["geometry"]
                    for slots, keys in zip(needed, by_source, strict=True):
                        slots.append(frozenset(keys))
            width = len(commands[0])
            self.validate_devices(
                self._actor_endpoints,
                [
                    [binding["delivery"]["receiver"] for binding in bindings[start : start + width]]
                    for start in range(0, len(bindings), width)
                ],
            )
            self._replica_configs = {}
            if self.persistent_targets:
                from .replicas import partition_writes, replica_configurations, wire_writes

                self._replica_configs = replica_configurations(
                    bindings,
                    capabilities,
                    remote_layouts,
                    self.tp_size,
                    ordinary_shapes=ordinary_shapes,
                    plans=remote_plans,
                    staging_bytes=self.staging_bytes,
                )
                for target, config in self._replica_configs.items():
                    writes = remote_plans[target]["writes"]
                    remote_plans[target]["writes"] = partition_writes(
                        wire_writes(writes, config["transpose_shapes"]),
                        config["layouts"],
                        config["parameters"],
                        int(target.split("-")[0]),
                        self.engine_count,
                    )
            for target, plan in remote_plans.items():
                validator = self._remote_validators[target] = ReceiptValidator(plan)
                packed = None
                if not self.persistent_targets and Envs.RELAX_COLOCATE_PINNED_NIXL_TARGET:
                    packed = packed_target_regions(
                        plan["writes"], {name: value["nbytes"] for name, value in remote_layouts[target].items()}
                    )
                    wire_sizes = {
                        name: sum(region["rows"] * region["row_bytes"] for region in regions.values())
                        for name, regions in packed.items()
                    }
                    self._packed_manifests[target] = fingerprint(packed), wire_sizes
                for write in plan["writes"]:
                    owner = remote_by_owner[write["source_rank"]].setdefault(
                        target, dict(writes=[], plan_hash=validator.plan_hash)
                    )
                    owner["writes"].append(write)
                    if packed is not None:
                        name, identity = write["param"], write["id"]
                        owner.setdefault("packed_regions", {}).setdefault(name, {})[identity] = packed[name][identity]
            self._receiver_plan_hashes = tuple(binding["plan_hash"] for binding in bindings)
            self._remote_expected_by_owner = tuple(frozenset(owner) for owner in remote_by_owner)
            return needed, remote_by_owner, remote_plans, remote_layouts

        details = self._phase(read)
        config = [(details[0], bool(details[2]), bool(self._replica_configs)) if self.rank == 0 else None]
        dist.broadcast_object_list(config, src=0, group=self.group)
        needed, self._has_remote, self._replica_enabled = config[0]
        self._has_ipc = not self.persistent_targets or any(keys for owner in needed for keys in owner)
        self._needed_keys_by_slot = tuple(needed[self.rank])
        if self._has_remote:
            slots = [None]
            dist.scatter_object_list(slots, details[1] if self.rank == 0 else None, src=0, group=self.group)
            self._remote_local_plans = slots[0]
            self._remote_plans = details[2] if self.rank == 0 else None
            self._remote_layouts = details[3] if self.rank == 0 else None

    def _replica_commands(
        self, operation: str, version: int, *, manifests: dict | None = None, receipts: dict | None = None
    ) -> list | None:
        if self.rank != 0:
            return None
        commands = []
        for engine in range(self.engine_count):
            pair = []
            for tp in range(self.tp_size):
                target = f"{engine}-{tp}"
                command = dict(
                    op=operation, session=self.session, engine=engine, tp_rank=tp, version=version, nonce=uuid4().hex
                )
                if manifests is None:
                    command["config"] = self._replica_configs[target]
                else:
                    command.update(
                        epoch_generation=manifests[target]["generation"],
                        delivery_hash=self._receiver_plan_hashes[engine * self.tp_size + tp],
                        source_receipts=receipts[target],
                    )
                pair.append(command)
            commands.append(pair)
        return commands

    def _initialize_replica_groups(self, version: int) -> None:
        commands = self._phase(lambda: self._replica_commands("replica_bootstrap", version))
        responses = self._fanout(commands)

        def configure():
            if self.rank != 0:
                return None
            bootstraps = json.loads(responses[0]["message"])["shard_p2p_replica_bootstrap"]
            commands = self._replica_commands("replica_configure", version)
            for pair in commands:
                for tp, command in enumerate(pair):
                    command["bootstrap"] = bootstraps[tp]["bootstrap"]
            return commands

        self._fanout(self._phase(configure))

    def _gather_replicas(self, manifests: dict, receipts: dict | None, version: int) -> None:
        commands = self._phase(
            lambda: self._replica_commands("replica_ready", version, manifests=manifests, receipts=receipts)
        )
        responses = self._fanout(commands)

        def gather():
            if self.rank != 0:
                return None
            ready = [json.loads(response["message"])["shard_p2p_replica_ready"] for response in responses]
            commands = self._replica_commands("replica_gather", version, manifests=manifests, receipts=receipts)
            for engine, pair in enumerate(ready):
                if len(pair) != self.tp_size:
                    raise RuntimeError("Replica preflight omitted a TP worker")
                for tp, value in enumerate(pair):
                    target = f"{engine}-{tp}"
                    if value != dict(
                        target=target,
                        session=self.session,
                        version=version,
                        generation=manifests[target]["generation"],
                        config_hash=fingerprint(self._replica_configs[target]),
                        receipt_hash=fingerprint(receipts[target]),
                    ):
                        raise RuntimeError("Replica preflight changed a participant or completion receipt")
            for pair in commands:
                for tp, command in enumerate(pair):
                    command["ready"] = [values[tp] for values in ready]
            return commands

        self._fanout(self._phase(gather))

    def _send_remote(self, sources: Mapping[str, torch.Tensor], version: int) -> tuple[dict, dict | None]:
        """Bind fresh receiver addresses, then collect actual owner DONE
        receipts."""
        from .remote.plan import PACKED_TARGET_ENCODING
        from .remote.rpc_receipts import index_receipts

        def commands():
            if self.rank != 0:
                return None
            return [
                [
                    dict(
                        op="bind_epoch",
                        session=self.session,
                        engine=engine,
                        tp_rank=tp,
                        version=version,
                        nonce=uuid4().hex,
                        delivery_hash=self._receiver_plan_hashes[engine * self.tp_size + tp],
                    )
                    for tp in range(self.tp_size)
                ]
                for engine in range(self.engine_count)
            ]

        responses = self._fanout(self._phase(commands))

        def read_manifests():
            if self.rank != 0:
                return None
            manifests = {}
            for engine, response in enumerate(responses):
                if not isinstance(response, Mapping) or response.get("success") is not True:
                    raise RuntimeError("Missing colocate NIXL epoch response")
                replies = json.loads(response["message"])["shard_p2p_epochs"]
                if len(replies) != self.tp_size:
                    raise RuntimeError("Incomplete colocate NIXL TP epoch response")
                for tp, manifest in enumerate(replies):
                    key = f"{engine}-{tp}"
                    layout = self._remote_layouts.get(key, {})
                    expected = layout.keys()
                    packed_hash, wire_sizes = self._packed_manifests.get(key, (None, {}))
                    encoding = PACKED_TARGET_ENCODING if packed_hash is not None else None
                    memory_type = manifest["target_memory_type"]
                    device_id = manifest["target_device_id"]
                    if (
                        manifest["tp_rank"] != tp
                        or manifest["version"] != version
                        or not isinstance(manifest.get("generation"), str)
                        or not manifest["generation"]
                        or type(manifest.get("gpu_id")) is not int
                        or manifest["gpu_id"] < 0
                        or memory_type not in ("VRAM", "DRAM")
                        or (
                            memory_type == "DRAM"
                            and (
                                type(manifest.get("persistent_registration_key")) is not str
                                or len(manifest["persistent_registration_key"]) != 32
                            )
                        )
                        or (
                            memory_type == "VRAM"
                            and manifest.get("persistent_registration_key") is not None
                            and not (
                                self.persistent_targets
                                and type(manifest["persistent_registration_key"]) is str
                                and len(manifest["persistent_registration_key"]) == 32
                            )
                        )
                        or (self.persistent_targets and memory_type != "VRAM")
                        or type(device_id) is not int
                        or device_id != (0 if memory_type == "DRAM" else manifest["gpu_id"])
                        or manifest.get("target_encoding") != encoding
                        or manifest.get("packed_regions_hash") != packed_hash
                        or "packed_regions" in manifest
                        or set(manifest["params"]) != expected
                        or bool(manifest["agent_metadata"]) != bool(expected)
                        or any(
                            manifest["params"][name].get("nbytes") != layout[name]["nbytes"]
                            or manifest["params"][name].get("wire_nbytes") != wire_sizes.get(name)
                            or manifest["params"][name].get("dtype") != layout[name].get("dtype", str(torch.bfloat16))
                            or type(manifest["params"][name].get("address")) is not int
                            or manifest["params"][name]["address"] <= 0
                            for name in expected
                        )
                    ):
                        raise RuntimeError("Colocate NIXL epoch differs from the negotiated plan")
                    manifests[key] = manifest
            return manifests

        manifests = [self._phase(read_manifests)]
        dist.broadcast_object_list(manifests, src=0, group=self.group)

        def send():
            from .colocate_remote import send_remote_shards

            local_manifests = {
                target: dict(manifests[0][target], packed_regions=plan["packed_regions"])
                if "packed_regions" in plan
                else manifests[0][target]
                for target, plan in self._remote_local_plans.items()
            }
            receipts, self._writer = send_remote_shards(
                sources,
                self._remote_local_plans,
                local_manifests,
                rank=self.rank,
                version=version,
                writer=getattr(self, "_writer", None),
                agent_future=self._agent_future,
                buffer_bytes=self.staging_bytes,
            )
            return receipts

        receipts = self._gather(self._phase(send))

        def route():
            if self.rank != 0:
                return None
            routed = {key: [] for key in self._remote_plans}
            for rank, owner in enumerate(receipts):
                expected = self._remote_expected_by_owner[rank]
                if set(owner) != expected:
                    raise RuntimeError("Colocate NIXL owner omitted or misrouted a receipt")
                for key, receipt in owner.items():
                    routed[key].append(receipt)
            for key in self._remote_plans:
                self._remote_validators[key].validate(
                    index_receipts(routed[key]), manifests[0][key]["generation"], version
                )
            return routed

        receipts = self._phase(route)
        if self._replica_enabled:
            self._gather_replicas(manifests[0], receipts, version)
        return manifests[0], receipts

    def update(self, weights: Mapping[str, torch.Tensor], *, version: int) -> None:
        if getattr(self, "disabled", False):

            def complete_native():
                if self.needs_seed or self._pending is not None:
                    raise RuntimeError("Native fallback requires a complete seed")
                if self.completed_version is not None and version != self.completed_version + 1:
                    raise ValueError("Native fallback version did not advance once")
                self.completed_version = version

            self._phase(complete_native)
            return
        try:
            self.start(weights, version=version)
            self.finish(version=version)
        except Exception:
            self.abort()
            raise

    def start(self, weights: Mapping[str, torch.Tensor], *, version: int) -> None:
        def preflight():
            if self._pending is not None:
                raise RuntimeError("Expert IPC update is already in flight")
            if self.needs_seed:
                raise RuntimeError("Expert IPC requires a fresh native seed")

        def bind():
            preflight()
            sources, plans = self.source.local_plan(weights, sources_only=True)
            if (
                self._has_remote
                and {
                    name: (tuple(value.shape), tuple(value.stride()), str(value.dtype))
                    for name, value in sources.items()
                }
                != self._source_schema
            ):
                raise ValueError("Remote shard source schema changed; native reseeding is required")
            if {value.device for value in sources.values()} != (
                set() if self._source_device is None else {self._source_device}
            ):
                raise ValueError("Expert source device changed; native reseeding is required")
            self._pending = _PendingUpdate(version, sources)
            exports = {
                engine * self.tp_size + tp: {
                    key: export_tensor(value)
                    for key, value in sources.items()
                    if key in self._needed_keys_by_slot[engine * self.tp_size + tp]
                }
                for engine in range(self.engine_count)
                for tp in range(self.tp_size)
            }

            return exports

        exports = self._phase(bind)
        gathered = self._gather(exports)
        remote_manifests, remote_receipts = (
            self._send_remote(self._pending.sources, version) if self._has_remote else (None, None)
        )

        def prepare():
            if self.rank != 0:
                return None
            commands = [
                [
                    dict(
                        op="apply",
                        session=self.session,
                        engine=engine,
                        tp_rank=tp_rank,
                        version=version,
                        nonce=uuid4().hex,
                        plan_hash=self._plan_hashes[tp_rank],
                        delivery_hash=self._receiver_plan_hashes[engine * self.tp_size + tp_rank],
                        bindings=[
                            dict(source_rank=rank, source=key, payload=payload)
                            for rank, owner in enumerate(gathered)
                            for key, payload in owner[engine * self.tp_size + tp_rank].items()
                        ],
                        **(
                            dict(
                                epoch_generation=remote_manifests[f"{engine}-{tp_rank}"]["generation"],
                                source_receipts=remote_receipts.get(f"{engine}-{tp_rank}", []),
                            )
                            if self._has_remote
                            else {}
                        ),
                    )
                    for tp_rank in range(self.tp_size)
                ]
                for engine in range(self.engine_count)
            ]

            return commands

        commands = self._phase(prepare)
        self._pending.refs, self._pending.error = self._dispatch(commands)

    def _drain_pending(self) -> None:
        # This is intentionally local: a converter failure can leave peer
        # Actors inside a different collective, so abort must not rendezvous.
        pending = self._pending
        if pending is not None:
            self._drain_receivers(pending.refs)
            pending.refs.clear()

    def abort(self) -> None:
        """Drain local readers and fail closed; retain source storage for
        teardown."""
        self.failed = True
        self._drain_pending()

    def wait_for_apply(self, *, version: int) -> None:
        pending = self._pending
        error = None
        if self.failed:
            error = "Expert IPC session failed; source storage remains retained"
        elif pending is None or pending.version != version:
            error = "Expert IPC finish has no matching pending version"
        elif pending.applied:
            return
        else:
            error = pending.error
        try:
            # Validate and wait in one shared phase. The ordinary synchronous
            # path retains its original number of error-agreement collectives.
            self._wait_for_receivers(pending.refs if pending is not None else [], error=error)
        except Exception:
            self.abort()
            raise
        pending.applied = True
        pending.refs.clear()

    def finish(self, *, version: int) -> None:
        self.wait_for_apply(version=version)
        if self._has_remote and not self.persistent_targets:
            writer = getattr(self, "_writer", None)
            self._phase(lambda: writer.release_buffers() if writer is not None else None)
        pending = self._pending
        pending.sources = None
        if self._has_ipc:
            self._phase(torch.cuda.ipc_collect)
        self.completed_version = pending.version
        self._pending = None
