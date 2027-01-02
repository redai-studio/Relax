# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Cross-node one-sided RDMA/HCCS transports for Relax Shard P2P (NIXL + HIXL)."""

from __future__ import annotations

import base64
import ipaddress
import json
import logging
import os
import random
import socket
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


logger = logging.getLogger(__name__)
_QUARANTINED_RESOURCES: list[tuple[Any, tuple[torch.Tensor, ...]]] = []


def resolve_transport_kind(device: torch.device, override: str | None = None) -> str:
    raw = str(override if override is not None else "auto").strip().lower()
    if raw not in ("auto", "nixl", "hixl"):
        raise ValueError(f"Unsupported transport_kind={raw!r}; expected 'auto', 'nixl', or 'hixl'")
    return ("hixl" if device.type == "npu" else "nixl") if raw == "auto" else raw


def hixl_fabric_mem_disabled() -> bool:
    """Opt out on hosts that expose FabricMem but cannot import its device handles."""
    return os.getenv("RELAX_SHARD_P2P_HIXL_FABRIC_MEM") == "0"


def resolve_hixl_fabric_mem(
    device: torch.device, override: bool | None = None, *, hixl_mod: Any | None = None
) -> bool:
    if override is not None:
        return bool(override)
    if device.type != "npu" or hixl_fabric_mem_disabled():
        return False
    if hixl_mod is None:
        try:
            import hixl as hixl_mod
        except Exception:
            return False
    npu = getattr(torch, "npu", None)
    return bool(
        getattr(hixl_mod, "OPTION_ENABLE_USE_FABRIC_MEM", None) is not None
        and npu is not None
        and all(hasattr(npu, a) for a in ("MemPool", "use_mem_pool"))
        and hasattr(getattr(npu, "memory", None), "_set_allocator_settings")
    )


class _BaseTransport:
    kind: str = ""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._poisoned = False
        self._finalized = False
        self._peer_names: dict[int, str] = {}
        self._peer_rx_ptrs: dict[int, tuple[int, int]] = {}

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    @property
    def use_fabric_mem(self) -> bool:
        return False

    def _assert_usable(self, op: str = "") -> None:
        if self._poisoned or self._finalized:
            raise RuntimeError(f"{type(self).__name__}({self.agent_name}) unusable{' for ' + op if op else ''}")

    def peer_name_lookup(self) -> dict[Any, int]:
        out: dict[Any, int] = {}
        for r, name in self._peer_names.items():
            out[name] = r
            out[name.encode("utf-8") if isinstance(name, str) else name.decode("utf-8", errors="ignore")] = r
        return out

    def sync_peers(
        self,
        peer_endpoints: Mapping[int, Mapping[str, Any]],
        *,
        peer_order: Sequence[int] | None = None,
        quarantine_buffers: Sequence[torch.Tensor] = (),
        **_kw: Any,
    ) -> None:
        self._assert_usable("sync_peers")
        desired = {int(r) for r in peer_endpoints}
        stale = sorted(set(self._peer_names) - desired)
        changed = sorted(r for r in desired if r in self._peer_names and self._peer_changed(r, peer_endpoints[r]))
        for r in stale + changed:
            if not self.disconnect_peer(r, quarantine_buffers=quarantine_buffers):
                raise RuntimeError(f"Failed to disconnect {self.kind} peer rank={r}")
        ordered = [int(r) for r in (peer_order or sorted(desired)) if int(r) in desired]
        ordered.extend(sorted(desired - set(ordered)))
        for r in ordered:
            self.connect_peer(r, peer_endpoints[r], quarantine_buffers=quarantine_buffers)

    def poison(self, reason: str, *, quarantine_buffers: Sequence[torch.Tensor] = ()) -> None:
        self._poisoned = True
        if quarantine_buffers or self.kind == "hixl":
            _QUARANTINED_RESOURCES.append((self, tuple(quarantine_buffers)))
        logger.error("%s(%s) poisoned: %s", type(self).__name__, self.agent_name, reason)


class NixlUcxTransport(_BaseTransport):
    kind = "nixl"

    def __init__(
        self,
        device: torch.device,
        *,
        agent_prefix: str = "sp2p",
        agent: Any | None = None,
        agent_factory: Callable[[str, torch.device], Any] | None = None,
    ) -> None:
        super().__init__(device)
        if agent is None:
            if agent_factory is None:
                from .staging import create_nixl_agent

                agent = create_nixl_agent(agent_prefix, device=device)
            else:
                agent = agent_factory(agent_prefix, device)
        self.agent = agent
        self._registrations: list[Any] = []
        self._peer_meta: dict[int, tuple[str, tuple[int, int] | None, int]] = {}
        self._unreleased_handles: set[Any] = set()

    @property
    def agent_name(self) -> str:
        return str(getattr(self.agent, "name", ""))

    def local_metadata_b64(self) -> str:
        return base64.b64encode(self.agent.get_agent_metadata()).decode("ascii")

    def register_buffer(self, tensor: torch.Tensor) -> Any:
        self._assert_usable("register_buffer")
        reg = self.agent.register_memory(tensor)
        self._registrations.append(reg)
        return reg

    def deregister_buffer(self, reg: Any, *, quarantine_buffers: Sequence[torch.Tensor] = ()) -> bool:
        try:
            self.agent.deregister_memory(reg)
        except Exception as exc:
            self.poison(f"deregister_memory failed: {exc}", quarantine_buffers=quarantine_buffers)
            return False
        if reg in self._registrations:
            self._registrations.remove(reg)
        return True

    @staticmethod
    def _peer_key(ep: Mapping[str, Any]) -> tuple[str, tuple[int, int] | None, int]:
        rx = ep.get("rx_ptrs")
        return (
            str(ep.get("agent_metadata") or ep.get("agent_meta_b64") or ""),
            ((int(rx[0]), int(rx[1])) if rx and len(rx) >= 2 else None),
            int(ep.get("device_index", ep.get("rx_dev", 0))),
        )

    def _peer_changed(self, peer_rank: int, ep: Mapping[str, Any]) -> bool:
        return self._peer_meta.get(peer_rank) != self._peer_key(ep)

    def connect_peer(self, peer_rank: int, endpoint: Mapping[str, Any], **_kw: Any) -> None:
        self._assert_usable("connect_peer")
        key = self._peer_key(endpoint)
        meta, new_rx, _ = key
        if not meta or self.agent is None or self._peer_meta.get(peer_rank) == key:
            return
        if peer_rank in self._peer_names and not self.disconnect_peer(peer_rank):
            raise RuntimeError(f"Failed to disconnect replaced NIXL peer rank={peer_rank}")
        self._peer_names[peer_rank] = self.agent.add_remote_agent(base64.b64decode(meta))
        self._peer_meta[peer_rank] = key
        if new_rx is not None:
            self._peer_rx_ptrs[peer_rank] = new_rx

    def disconnect_peer(self, peer_rank: int, **_kw: Any) -> bool:
        pname = self._peer_names.get(peer_rank)
        if pname is not None and self.agent is not None:
            try:
                self.agent.remove_remote_agent(pname)
            except Exception as exc:
                self.poison(f"remove_remote_agent({pname}) failed: {exc}")
                return False
        for tbl in (self._peer_names, self._peer_meta, self._peer_rx_ptrs):
            tbl.pop(peer_rank, None)
        return True

    def _release_hdl(
        self, hdl: Any, *, quarantine_buffers: Sequence[torch.Tensor] = (), suppress: bool = False
    ) -> None:
        if hdl is None or self.agent is None:
            self._unreleased_handles.discard(hdl)
            return
        try:
            self.agent.release_xfer_handle(hdl)
            self._unreleased_handles.discard(hdl)
        except Exception as exc:
            self.poison(f"release_xfer_handle failed: {exc}", quarantine_buffers=quarantine_buffers)
            if not suppress:
                raise

    def post_write(
        self,
        dst_rank: int,
        ping: int,
        src_base_ptr: int,
        tx_offset: int,
        rx_offset: int,
        nbytes: int,
        notif_bytes: bytes,
    ) -> tuple[Any | None, bool]:
        self._assert_usable("post_write")
        rx_dev = self._peer_meta[dst_rank][2] if dst_rank in self._peer_meta else 0
        sdesc = self.agent.get_xfer_descs([(src_base_ptr + tx_offset, nbytes, self.device.index)], "VRAM")
        ddesc = self.agent.get_xfer_descs([(self._peer_rx_ptrs[dst_rank][ping] + rx_offset, nbytes, rx_dev)], "VRAM")
        hdl = self.agent.initialize_xfer("WRITE", sdesc, ddesc, self._peer_names[dst_rank], notif_msg=notif_bytes)
        self._unreleased_handles.add(hdl)
        try:
            st = self.agent.transfer(hdl)
        except Exception:
            self._release_hdl(hdl, suppress=True)
            raise
        if st not in ("DONE", "PROC"):
            self._release_hdl(hdl, suppress=True)
            raise RuntimeError(f"NIXL transfer failed with state={st}")
        if st == "DONE":
            self._release_hdl(hdl)
            return None, False
        return hdl, True

    def check_xfer_state(self, hdl: Any, *, remaining_ms: int | None = None) -> str:
        return str(self.agent.check_xfer_state(hdl))

    def release_xfer_handle(self, hdl: Any) -> None:
        self._release_hdl(hdl)

    def abort_inflight(
        self, handles: Sequence[tuple[Any, bool]], *, quarantine_buffers: Sequence[torch.Tensor] = ()
    ) -> None:
        seen: set[int] = set()
        for h in [x for x, own in handles if own and x is not None] + list(self._unreleased_handles):
            if id(h) not in seen:
                seen.add(id(h))
                self._release_hdl(h, quarantine_buffers=quarantine_buffers, suppress=True)

    def send_notif(self, dst_rank: int, notif_bytes: bytes, *, remaining_ms: int | None = None) -> None:
        self.agent.send_notif(self._peer_names[dst_rank], notif_bytes)

    def get_new_notifs(self) -> dict[Any, list[bytes]]:
        return self.agent.get_new_notifs()

    def close(self, *, quarantine_buffers: Sequence[torch.Tensor] = ()) -> None:
        if self._unreleased_handles:
            self._poisoned = True
        disconnect_ok = all(self.disconnect_peer(r) for r in list(self._peer_names))
        if not disconnect_ok:
            self._poisoned = True
        if self._poisoned:
            if quarantine_buffers:
                _QUARANTINED_RESOURCES.append((self, tuple(quarantine_buffers)))
            return
        for reg in list(self._registrations):
            try:
                self.agent.deregister_memory(reg)
            except Exception as exc:
                self.poison(f"deregister_memory failed: {exc}", quarantine_buffers=quarantine_buffers)
                raise
        self._registrations.clear()


def _resolve_hixl_host_ip(override: str | None = None) -> str:
    cands = [override.strip()] if override else []
    cands.extend(os.environ[k].strip() for k in ("POD_IP", "HOST_IP", "NODE_IP") if os.environ.get(k, "").strip())
    try:
        cands.append(socket.gethostbyname(socket.gethostname()))
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 1))
            cands.append(s.getsockname()[0])
    except OSError:
        pass
    loopback: str | None = None
    for c in cands:
        try:
            addr = ipaddress.ip_address(c)
        except ValueError:
            continue
        if addr.version == 4:
            if not addr.is_loopback:
                return c
            loopback = loopback or c
    return loopback or "127.0.0.1"


def _pick_free_tcp_port(host_ip: str) -> int:
    try:
        family = socket.AF_INET6 if ipaddress.ip_address(host_ip).version == 6 else socket.AF_INET
    except ValueError:
        family = socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host_ip, 0))
        return int(s.getsockname()[1])


@dataclass(eq=False)
class _HixlXferHandle:
    req_id: int
    peer_name: str
    notif_bytes: bytes
    dma_quiesced: bool = False
    dma_succeeded: bool = False
    notif_sent: bool = False
    terminal_err: str | None = None


class HixlTransport(_BaseTransport):
    kind = "hixl"

    def __init__(
        self,
        device: torch.device,
        *,
        hixl_mod: Any | None = None,
        host_ip: str | None = None,
        use_fabric_mem: bool | None = None,
    ) -> None:
        super().__init__(device)
        if hixl_mod is None:
            import hixl as hixl_mod
        self._hixl = hixl_mod
        self._use_fabric_mem = resolve_hixl_fabric_mem(device, use_fabric_mem, hixl_mod=self._hixl)
        if device.type == "npu":
            torch.npu.set_device(device)
        bind_ip = _resolve_hixl_host_ip(host_ip)
        opts = {"EnableUseFabricMem": "1"} if self._use_fabric_mem else {}
        resources = {}
        if channels := os.getenv("RELAX_SHARD_P2P_HIXL_MAX_ACTIVE_CHANNELS"):
            resources["comm_resource_config.max_active_channels"] = int(channels)
        # HIXL uses its own device rank table, independent of HCCL_NPU_SOCKET_PORT_RANGE.
        if port := os.getenv("RELAX_SHARD_P2P_HIXL_LISTEN_PORT"):
            resources["comm_resource_config.listen_port"] = int(port)
        if resources:
            opts["GlobalResourceConfig"] = json.dumps(resources)
        engine, engine_name, last_st = None, "", None
        for _ in range(16):
            cand_name, cand_eng = f"{bind_ip}:{_pick_free_tcp_port(bind_ip)}", self._hixl.Hixl()
            last_st = cand_eng.initialize(cand_name, opts)
            if last_st == self._hixl.SUCCESS:
                engine, engine_name = cand_eng, cand_name
                break
            try:
                cand_eng.finalize()
            except Exception:
                pass
        if engine is None:
            raise RuntimeError(f"Hixl.initialize failed on {bind_ip}: status={last_st}")
        self._engine, self._engine_name = engine, engine_name
        self._registrations: list[int] = []
        self._connected_peers: set[str] = set()
        self._active_handles: set[_HixlXferHandle] = set()
        self.needs_rebind = False

    @property
    def use_fabric_mem(self) -> bool:
        return self._use_fabric_mem

    @property
    def agent_name(self) -> str:
        return self._engine_name

    def _check(self, st: Any, op: str) -> None:
        if st != self._hixl.SUCCESS:
            raise RuntimeError(f"Hixl.{op}({self._engine_name}) failed: status={st}")

    def _st_set(self, *names: str, extra: Sequence[Any] = ()) -> set[Any]:
        return {self._hixl.SUCCESS, *extra, *(getattr(self._hixl, n) for n in names if hasattr(self._hixl, n))}

    def local_metadata_b64(self) -> str:
        return base64.b64encode(self._engine_name.encode("ascii")).decode("ascii")

    def register_buffer(self, tensor: torch.Tensor) -> int:
        self._assert_usable("register_buffer")
        nbytes = int(tensor.numel() * tensor.element_size())
        if not tensor.is_contiguous() or nbytes <= 0:
            raise ValueError("HixlTransport.register_buffer requires a non-empty contiguous tensor")
        st, mem_h = self._engine.register_mem(
            self._hixl.MemDesc(int(tensor.data_ptr()), nbytes), self._hixl.MEM_DEVICE
        )
        self._check(st, "register_mem")
        self._registrations.append(mem_h)
        return mem_h

    def deregister_buffer(self, mem_h: Any, *, quarantine_buffers: Sequence[torch.Tensor] = ()) -> bool:
        try:
            st = self._engine.deregister_mem(mem_h)
        except Exception as exc:
            self.poison(f"deregister_mem failed: {exc}", quarantine_buffers=quarantine_buffers)
            return False
        if st != self._hixl.SUCCESS:
            self.poison(f"deregister_mem failed: status={st}", quarantine_buffers=quarantine_buffers)
            return False
        if mem_h in self._registrations:
            self._registrations.remove(mem_h)
        return True

    @staticmethod
    def _decode_peer_name(ep: Mapping[str, Any]) -> str:
        raw = ep.get("agent_name")
        return (
            raw
            if isinstance(raw, str) and raw
            else base64.b64decode(str(ep.get("agent_metadata") or ep.get("agent_meta_b64") or "")).decode("ascii")
        )

    def _peer_changed(self, peer_rank: int, ep: Mapping[str, Any]) -> bool:
        return self._peer_names.get(peer_rank) != self._decode_peer_name(ep)

    def connect_peer(
        self,
        peer_rank: int,
        endpoint: Mapping[str, Any],
        *,
        quarantine_buffers: Sequence[torch.Tensor] = (),
        **_kw: Any,
    ) -> None:
        self._assert_usable("connect_peer")
        pname = self._decode_peer_name(endpoint)
        if peer_rank in self._peer_names and self._peer_names[peer_rank] != pname:
            if not self.disconnect_peer(peer_rank, quarantine_buffers=quarantine_buffers):
                raise RuntimeError(f"Failed to disconnect replaced HIXL peer rank={peer_rank}")
        self._peer_names[peer_rank] = pname
        rx = endpoint.get("rx_ptrs")
        if rx is not None and len(rx) >= 2:
            self._peer_rx_ptrs[peer_rank] = (int(rx[0]), int(rx[1]))
        if pname in self._connected_peers:
            return
        ok_st = self._st_set("ALREADY_CONNECTED", "ALREADY_CONNECT")
        retry_st = self._st_set("FAILED", "TIMEOUT", extra=(503900, 103901)) - {self._hixl.SUCCESS}
        st: Any = None
        for attempt in range(1, 5):
            st = self._engine.connect(pname, 10_000)
            if st in ok_st:
                self._connected_peers.add(pname)
                self.needs_rebind = False
                return
            if st not in retry_st or attempt >= 4:
                break
            time.sleep(0.04 * attempt + random.uniform(0.02, 0.08))
        self._peer_names.pop(peer_rank, None)
        self._peer_rx_ptrs.pop(peer_rank, None)
        self._check(st, f"connect -> {pname}")

    def _disconnect_name(self, peer_name: str, *, timeout_ms: int = 5_000) -> bool:
        try:
            st = self._engine.disconnect(peer_name, timeout_ms)
        except Exception:
            return False
        if st not in self._st_set("NOT_CONNECTED", "NOT_CONNECT"):
            return False
        self._connected_peers.discard(peer_name)
        for rk in [r for r, pn in self._peer_names.items() if pn == peer_name]:
            self._peer_names.pop(rk, None)
            self._peer_rx_ptrs.pop(rk, None)
        for h in list(self._active_handles):
            if h.peer_name == peer_name:
                h.dma_quiesced, h.terminal_err = True, h.terminal_err or f"peer {peer_name} disconnected"
                self._active_handles.discard(h)
        return True

    def disconnect_peer(
        self, peer_rank: int, *, quarantine_buffers: Sequence[torch.Tensor] = (), timeout_ms: int = 5_000
    ) -> bool:
        pname = self._peer_names.get(peer_rank)
        if pname is not None and (
            pname in self._connected_peers or any(h.peer_name == pname for h in self._active_handles)
        ):
            if not self._disconnect_name(pname, timeout_ms=timeout_ms):
                self.poison(f"disconnect_peer({pname}) failed", quarantine_buffers=quarantine_buffers)
                return False
        self._peer_names.pop(peer_rank, None)
        self._peer_rx_ptrs.pop(peer_rank, None)
        return True

    def _send_notify_raw(self, peer_name: str, payload: bytes, remaining_ms: int | None) -> bool:
        if remaining_ms is not None and remaining_ms <= 0:
            raise TimeoutError(f"HIXL send_notify deadline exhausted for {peer_name}")
        # CANN 9.3 uses the same number as microseconds for the control write
        # and milliseconds for the ACK. Capping a live slot at 10_000 gives
        # its write only 10 ms. Pass the remaining slot budget without retries.
        t_ms = 10_000 if remaining_ms is None else min(2**31 - 1, int(remaining_ms))
        return (
            self._engine.send_notify(peer_name, self._hixl.NotifyDesc(self._engine_name, bytes(payload).hex()), t_ms)
            == self._hixl.SUCCESS
        )

    def post_write(
        self,
        dst_rank: int,
        ping: int,
        src_base_ptr: int,
        tx_offset: int,
        rx_offset: int,
        nbytes: int,
        notif_bytes: bytes,
    ) -> tuple[_HixlXferHandle, bool]:
        self._assert_usable("post_write")
        if dst_rank not in self._peer_names or dst_rank not in self._peer_rx_ptrs:
            raise RuntimeError(f"HixlTransport peer rank={dst_rank} is disconnected; rebind required")
        pname = self._peer_names[dst_rank]
        desc = self._hixl.TransferOpDesc(
            int(src_base_ptr + tx_offset), int(self._peer_rx_ptrs[dst_rank][ping] + rx_offset), int(nbytes)
        )
        st, req_id = self._engine.transfer_async(pname, self._hixl.WRITE, [desc])
        self._check(st, f"transfer_async -> {pname}")
        hdl = _HixlXferHandle(req_id, pname, bytes(notif_bytes))
        self._active_handles.add(hdl)
        return hdl, True

    def check_xfer_state(self, hdl: _HixlXferHandle, *, remaining_ms: int | None = None) -> str:
        if hdl.dma_succeeded and hdl.notif_sent:
            return "DONE"
        if hdl.terminal_err is not None:
            return "ERR"
        self._assert_usable("check_xfer_state")
        if not hdl.dma_quiesced:
            try:
                st, ts = self._engine.get_transfer_status(hdl.req_id)
            except Exception as exc:
                hdl.terminal_err = str(exc)
                return "ERR"
            tstat = self._hixl.TransferStatus
            if st != self._hixl.SUCCESS or ts in (tstat.FAILED, getattr(tstat, "TIMEOUT", None)):
                if st == self._hixl.SUCCESS and ts == tstat.FAILED:
                    hdl.dma_quiesced = True
                    self._active_handles.discard(hdl)
                hdl.terminal_err = f"transfer status={st}/{ts}"
                return "ERR"
            if ts != tstat.COMPLETED:
                return "PROC"
            hdl.dma_quiesced = hdl.dma_succeeded = True
            self._active_handles.discard(hdl)
        if not self._send_notify_raw(hdl.peer_name, hdl.notif_bytes, remaining_ms):
            hdl.terminal_err = "send_notify failed"
            return "ERR"
        hdl.notif_sent = True
        return "DONE"

    def release_xfer_handle(self, hdl: Any) -> None:
        del hdl

    def abort_inflight(
        self, handles: Sequence[tuple[Any, bool]], *, quarantine_buffers: Sequence[torch.Tensor] = ()
    ) -> None:
        non_q = set(self._active_handles) | {
            h for h, _ in handles if isinstance(h, _HixlXferHandle) and not h.dma_quiesced
        }
        if not non_q:
            return
        self.needs_rebind = True
        failed = [p for p in sorted({h.peer_name for h in non_q}) if not self._disconnect_name(p)]
        if failed or self._active_handles:
            reason = f"abort_inflight failed peers={failed} remaining={len(self._active_handles)}"
            self.poison(reason, quarantine_buffers=quarantine_buffers)
            raise RuntimeError(f"HixlTransport({self._engine_name}) {reason}")

    def send_notif(self, dst_rank: int, notif_bytes: bytes, *, remaining_ms: int | None = None) -> None:
        self._assert_usable("send_notif")
        if not self._send_notify_raw(self._peer_names[dst_rank], notif_bytes, remaining_ms):
            raise RuntimeError(f"Hixl.send_notify({self._engine_name} -> {self._peer_names[dst_rank]}) failed")

    def get_new_notifs(self) -> dict[str, list[bytes]]:
        self._assert_usable("get_new_notifs")
        st, raw = self._engine.get_notifies()
        self._check(st, "get_notifies")
        out: dict[str, list[bytes]] = {}
        for item in raw or ():
            try:
                out.setdefault(str(item.name), []).append(bytes.fromhex(str(item.notify_msg)))
            except ValueError:
                pass
        return out

    def close(self, *, quarantine_buffers: Sequence[torch.Tensor] = ()) -> None:
        if self._finalized:
            return
        peers = sorted(set(self._connected_peers) | {h.peer_name for h in self._active_handles})
        failed = [] if self._poisoned else [p for p in peers if not self._disconnect_name(p)]
        self._peer_names.clear()
        self._peer_rx_ptrs.clear()
        if self._poisoned or failed or self._active_handles:
            self.poison(f"close disconnect failed peers={failed}", quarantine_buffers=quarantine_buffers)
            return
        for mh in list(self._registrations):
            if not self.deregister_buffer(mh, quarantine_buffers=quarantine_buffers):
                raise RuntimeError("Hixl.deregister_mem failed")
        self._registrations.clear()
        try:
            st = self._engine.finalize()
        except Exception as exc:
            self.poison(f"finalize failed: {exc}", quarantine_buffers=quarantine_buffers)
            raise
        if st is not None and st != self._hixl.SUCCESS:
            self.poison(f"finalize failed status={st}", quarantine_buffers=quarantine_buffers)
            raise RuntimeError(f"Hixl.finalize failed: status={st}")
        self._finalized = True
