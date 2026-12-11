#!/usr/bin/env python3
"""
SuperPOD Cross-Node In-Memory DRAM KV Pool + SGLang HiCacheStorage Dynamic Backend (v4)
Iteration 4 & 5 Upgrades:
  - OP_PREPUBLISH_NOACK (10): fire-and-forget asynchronous pipelined pre-publish on a
    dedicated client daemon thread (<5 us on Decode scheduler critical path, zero ACK stall).
  - Zero-copy vectored scatter-gather TCP I/O (socket.sendmsg) for OP_BATCH_SET & OP_BATCH_GET.
  - Constrained-DRAM capacity management (--max-pages) with two eviction policies:
      * lru: standard local LRU (evicts oldest page regardless of prefix-tree children).
      * ancestor_heat: Cross-Node Prefix-Chain Ancestor-Heat Promotion + Leaf-First Eviction
        (promotes ancestor chain on every hit/append and strictly evicts coldest leaf first,
        preventing cross-node prefix-chain breakage / cache avalanche).
  - Real-time broken-chain orphan telemetry (broken_chain_misses, broken_chain_orphan_pages).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import logging
import queue
import socket
import socketserver
import struct
import threading
import time
from typing import Any, List, Optional

try:
    import torch
except ImportError:
    torch = None

try:
    from sglang.srt.mem_cache.hicache_storage import (
        HiCacheStorage,
        HiCacheStorageConfig,
        HiCacheStorageExtraInfo,
    )
except ImportError:
    HiCacheStorage = object
    HiCacheStorageConfig = Any
    HiCacheStorageExtraInfo = Any

logger = logging.getLogger(__name__)

HDR_STRUCT = struct.Struct("!BII")  # op (1B), meta_len (4B), payload_len (4B)
OP_PREPUBLISH = 1
OP_SET = 2
OP_BATCH_EXISTS_READY_ONLY = 3
OP_BATCH_EXISTS_PREPUBLISH = 4
OP_GET = 5
OP_CLEAR = 6
OP_STATS = 7
OP_BATCH_SET = 8
OP_BATCH_GET = 9
OP_PREPUBLISH_NOACK = 10


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if r == 0:
            raise ConnectionError("Socket closed while reading")
        got += r
    return bytes(buf)


def _recv_into_view(sock: socket.socket, mv: memoryview, n: int) -> None:
    got = 0
    while got < n:
        r = sock.recv_into(mv[got : got + (n - got)], n - got)
        if r == 0:
            raise ConnectionError("Socket closed while reading tensor payload")
        got += r


def _sendmsg_all(sock: socket.socket, buffers: list[bytes | memoryview]) -> None:
    """Zero-copy vectored write over TCP socket using POSIX sendmsg (writev semantics)."""
    idx = 0
    off = 0
    n_bufs = len(buffers)
    while idx < n_bufs:
        chunk = []
        first = buffers[idx]
        chunk.append(first[off:] if off else first)
        end_idx = min(n_bufs, idx + 256)
        for j in range(idx + 1, end_idx):
            chunk.append(buffers[j])
        sent = sock.sendmsg(chunk)
        if sent <= 0:
            raise ConnectionError("Socket sendmsg returned 0")
        rem = sent
        while rem > 0 and idx < n_bufs:
            cur_len = len(buffers[idx]) - off
            if rem >= cur_len:
                rem -= cur_len
                idx += 1
                off = 0
            else:
                off += rem
                rem = 0


class DramKVPoolState:
    def __init__(
        self,
        async_event_lag_ms: float = 120.0,
        max_pages: int = 0,
        eviction_policy: str = "ancestor_heat",
    ):
        self.lock = threading.RLock()
        self.store: OrderedDict[str, bytes] = OrderedDict()
        self.putend_visible_at: dict[str, float] = {}
        self.flushing: dict[str, threading.Event] = {}
        self.async_event_lag_s = max(0.0, async_event_lag_ms / 1000.0)
        self.max_pages = max(0, int(max_pages))
        self.eviction_policy = eviction_policy  # "lru" | "ancestor_heat"

        # Lightweight prefix-chain topology for ancestor-heat & leaf-first eviction
        self.parent: dict[str, str] = {}
        self.known_children: dict[str, set[str]] = {}
        self.live_children: dict[str, set[str]] = {}

        self.stats = {
            "eviction_policy": self.eviction_policy,
            "max_pages": self.max_pages,
            "set_calls": 0,
            "set_pages": 0,
            "set_bytes": 0,
            "get_rpc_calls": 0,
            "batch_get_rpc_calls": 0,
            "get_pages": 0,
            "get_bytes": 0,
            "get_misses": 0,
            "get_server_total_ms": 0.0,
            "exists_calls": 0,
            "prepublish_pages": 0,
            "prepublish_noack_calls": 0,
            "prepublish_rescued_exists": 0,
            "prepublish_barrier_waits": 0,
            "putend_lag_misses": 0,
            "evictions": 0,
            "ancestor_promotions": 0,
            "leaf_first_skips": 0,
            "broken_chain_misses": 0,
            "broken_chain_orphan_pages": 0,
        }

    def _link_chain_locked(self, keys: list[str], parent_key: Optional[str] = None) -> None:
        prev = parent_key if parent_key else None
        for k in keys:
            if not k:
                continue
            if prev is not None and prev != k:
                old_p = self.parent.get(k)
                if old_p is None:
                    self.parent[k] = prev
                    self.known_children.setdefault(prev, set()).add(k)
                    if prev in self.store and k in self.store:
                        self.live_children.setdefault(prev, set()).add(k)
            prev = k

    def _promote_ancestors_locked(self, tip_key: str) -> None:
        """Promote tip and all live ancestors upward so root is hottest and leaves are coldest."""
        if self.max_pages <= 0 or self.eviction_policy != "ancestor_heat":
            return
        cur: Optional[str] = tip_key
        visited = 0
        while cur is not None and visited < 1024:
            if cur in self.store:
                self.store.move_to_end(cur, last=True)
                if visited > 0:
                    self.stats["ancestor_promotions"] += 1
            nxt = self.parent.get(cur)
            if nxt == cur:
                break
            cur = nxt
            visited += 1

    def _evict_if_needed_locked(self) -> None:
        if self.max_pages <= 0:
            return
        while len(self.store) > self.max_pages:
            victim: Optional[str] = None
            if self.eviction_policy == "ancestor_heat":
                # O(1) amortized Leaf-First Eviction: ancestor promotion keeps leaves at OrderedDict head
                for cand in self.store.keys():
                    if not self.live_children.get(cand):
                        victim = cand
                        break
                    self.stats["leaf_first_skips"] += 1
                if victim is None:
                    victim = next(iter(self.store.keys()))
                del self.store[victim]
            else:
                victim, _ = self.store.popitem(last=False)

            self.stats["evictions"] += 1
            self.putend_visible_at.pop(victim, None)
            self.live_children.pop(victim, None)
            p = self.parent.get(victim)
            if p is not None:
                lc = self.live_children.get(p)
                if lc is not None:
                    lc.discard(victim)

    def prepublish(
        self, keys: list[str], parent_key: Optional[str] = None, is_noack: bool = False
    ) -> None:
        with self.lock:
            if is_noack:
                self.stats["prepublish_noack_calls"] += 1
            self._link_chain_locked(keys, parent_key=parent_key)
            for k in keys:
                if k and k not in self.store and k not in self.flushing:
                    self.flushing[k] = threading.Event()
                    self.stats["prepublish_pages"] += 1
            if parent_key and self.eviction_policy == "ancestor_heat":
                self._promote_ancestors_locked(parent_key)

    def put_batch(self, items: list[tuple[str, bytes]]) -> None:
        vis_ts = time.monotonic() + self.async_event_lag_s
        with self.lock:
            self.stats["set_calls"] += 1
            keys_only = [k for k, _ in items]
            self._link_chain_locked(keys_only)
            for key, data in items:
                self.store[key] = data
                self.store.move_to_end(key, last=True)
                self.putend_visible_at[key] = vis_ts
                self.stats["set_pages"] += 1
                self.stats["set_bytes"] += len(data)
                p = self.parent.get(key)
                if p is not None and p in self.store:
                    self.live_children.setdefault(p, set()).add(key)
                kc = self.known_children.get(key)
                if kc:
                    lc = self.live_children.setdefault(key, set())
                    for ch in kc:
                        if ch in self.store:
                            lc.add(ch)
                ev = self.flushing.pop(key, None)
                if ev is not None:
                    ev.set()

            if keys_only and self.eviction_policy == "ancestor_heat":
                self._promote_ancestors_locked(keys_only[-1])
            self._evict_if_needed_locked()

    def batch_exists(self, keys: list[str], allow_flushing: bool) -> int:
        now = time.monotonic()
        with self.lock:
            self.stats["exists_calls"] += 1
            self._link_chain_locked(keys)
            hits = 0
            last_hit_key: Optional[str] = None
            for idx, k in enumerate(keys):
                if k in self.store:
                    if allow_flushing:
                        if now < self.putend_visible_at.get(k, 0.0):
                            self.stats["prepublish_rescued_exists"] += 1
                        hits += 1
                        last_hit_key = k
                    else:
                        if now >= self.putend_visible_at.get(k, 0.0):
                            hits += 1
                            last_hit_key = k
                        else:
                            self.stats["putend_lag_misses"] += 1
                            break
                elif allow_flushing and k in self.flushing:
                    hits += 1
                    last_hit_key = k
                    self.stats["prepublish_rescued_exists"] += 1
                else:
                    # Check if missing prefix node broke a live descendant chain in DRAM
                    if idx + 1 < len(keys):
                        orphans = sum(1 for later_k in keys[idx + 1 :] if later_k in self.store)
                        if orphans > 0:
                            self.stats["broken_chain_misses"] += 1
                            self.stats["broken_chain_orphan_pages"] += orphans
                    break

            if last_hit_key is not None and self.eviction_policy == "ancestor_heat":
                self._promote_ancestors_locked(last_hit_key)
            return hits

    def _get_one_unlocked_wait(self, key: str, wait_timeout: float = 3.0) -> Optional[bytes]:
        ev = None
        with self.lock:
            data = self.store.get(key)
            if data is not None:
                self.store.move_to_end(key, last=True)
                self.stats["get_pages"] += 1
                self.stats["get_bytes"] += len(data)
                return data
            ev = self.flushing.get(key)
        if ev is not None:
            with self.lock:
                self.stats["prepublish_barrier_waits"] += 1
            ev.wait(timeout=wait_timeout)
            with self.lock:
                data = self.store.get(key)
                if data is not None:
                    self.store.move_to_end(key, last=True)
                    self.stats["get_pages"] += 1
                    self.stats["get_bytes"] += len(data)
                    return data
        with self.lock:
            self.stats["get_misses"] += 1
        return None

    def get(self, key: str, wait_timeout: float = 3.0) -> Optional[bytes]:
        t0 = time.perf_counter()
        with self.lock:
            self.stats["get_rpc_calls"] += 1
        data = self._get_one_unlocked_wait(key, wait_timeout=wait_timeout)
        with self.lock:
            if data is not None and self.eviction_policy == "ancestor_heat":
                self._promote_ancestors_locked(key)
            self.stats["get_server_total_ms"] += (time.perf_counter() - t0) * 1000.0
        return data

    def batch_get(self, keys: list[str], wait_timeout: float = 3.0) -> list[Optional[bytes]]:
        t0 = time.perf_counter()
        with self.lock:
            self.stats["batch_get_rpc_calls"] += 1
            self._link_chain_locked(keys)
        out = [self._get_one_unlocked_wait(k, wait_timeout=wait_timeout) for k in keys]
        with self.lock:
            if keys and self.eviction_policy == "ancestor_heat":
                for k, d in zip(reversed(keys), reversed(out)):
                    if d is not None:
                        self._promote_ancestors_locked(k)
                        break
            self.stats["get_server_total_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    def clear(self) -> None:
        with self.lock:
            for ev in self.flushing.values():
                ev.set()
            self.flushing.clear()
            self.store.clear()
            self.putend_visible_at.clear()
            self.parent.clear()
            self.known_children.clear()
            self.live_children.clear()
            for k in self.stats:
                if k in ("eviction_policy", "max_pages"):
                    continue
                self.stats[k] = 0.0 if isinstance(self.stats[k], float) else 0


class DramPoolTCPHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            self.request.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 * 1024 * 1024)
            self.request.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
        except OSError:
            pass

        state: DramKVPoolState = self.server.pool_state
        try:
            while True:
                hdr = _recv_exact(self.request, HDR_STRUCT.size)
                op, klen, vlen = HDR_STRUCT.unpack(hdr)
                key_bytes = _recv_exact(self.request, klen) if klen > 0 else b""

                if op == OP_PREPUBLISH:
                    parts = key_bytes.decode("utf-8").split("\n") if key_bytes else []
                    state.prepublish(parts, is_noack=False)
                    self.request.sendall(b"\x01")

                elif op == OP_PREPUBLISH_NOACK:
                    # Wire format: "<parent_key_or_empty>\n<key0>\n<key1>..."
                    parts = key_bytes.decode("utf-8").split("\n") if key_bytes else []
                    parent_key = parts[0] if parts else ""
                    keys = parts[1:] if len(parts) > 1 else []
                    state.prepublish(keys, parent_key=parent_key or None, is_noack=True)

                elif op == OP_SET:
                    val_bytes = _recv_exact(self.request, vlen)
                    state.put_batch([(key_bytes.decode("utf-8"), val_bytes)])
                    self.request.sendall(b"\x01")

                elif op == OP_BATCH_SET:
                    meta = json.loads(key_bytes.decode("utf-8"))
                    payload = _recv_exact(self.request, vlen)
                    items = []
                    off = 0
                    for k, sz in meta:
                        items.append((k, payload[off : off + sz]))
                        off += sz
                    state.put_batch(items)
                    self.request.sendall(b"\x01")

                elif op in (OP_BATCH_EXISTS_READY_ONLY, OP_BATCH_EXISTS_PREPUBLISH):
                    keys = key_bytes.decode("utf-8").split("\n") if key_bytes else []
                    cnt = state.batch_exists(keys, allow_flushing=(op == OP_BATCH_EXISTS_PREPUBLISH))
                    self.request.sendall(struct.pack("!I", cnt))

                elif op == OP_GET:
                    data = state.get(key_bytes.decode("utf-8"))
                    if data is None:
                        self.request.sendall(struct.pack("!B I", 0, 0))
                    else:
                        _sendmsg_all(self.request, [struct.pack("!B I", 1, len(data)), data])

                elif op == OP_BATCH_GET:
                    keys = key_bytes.decode("utf-8").split("\n") if key_bytes else []
                    vals = state.batch_get(keys)
                    hdr_parts = [struct.pack("!I", len(vals))]
                    iovecs: list[bytes | memoryview] = []
                    for d in vals:
                        if d is None:
                            hdr_parts.append(struct.pack("!B I", 0, 0))
                        else:
                            hdr_parts.append(struct.pack("!B I", 1, len(d)))
                            iovecs.append(d)
                    _sendmsg_all(self.request, [b"".join(hdr_parts), *iovecs])

                elif op == OP_CLEAR:
                    state.clear()
                    self.request.sendall(b"\x01")

                elif op == OP_STATS:
                    with state.lock:
                        snap = dict(state.stats)
                        snap["stored_keys"] = len(state.store)
                        snap["flushing_keys"] = len(state.flushing)
                    raw = json.dumps(snap).encode("utf-8")
                    self.request.sendall(struct.pack("!I", len(raw)) + raw)
                else:
                    break
        except (ConnectionError, OSError):
            return


class ThreadedDramServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


class SuperPodDramStore(HiCacheStorage):
    """SGLang HiCacheStorage backed by Cross-Node In-Memory DRAM Pool (v4 async prepublish + sendmsg)."""

    def __init__(self, storage_config: HiCacheStorageConfig, kwargs: Optional[dict] = None):
        extra = storage_config.extra_config or {}
        self.server_host = extra.get("server_host", "127.0.0.1")
        self.server_port = int(extra.get("server_port", 25880))
        self.enable_prepublish = bool(extra.get("enable_prepublish", False))
        self.enable_async_prepublish = bool(extra.get("enable_async_prepublish", True))
        self.enable_batch_get = bool(extra.get("enable_batch_get", True))

        model_name = "-".join(storage_config.model_name.split("/")) if storage_config.model_name else "model"
        self.config_suffix = f"_{model_name}"
        if not storage_config.is_mla_model:
            self.config_suffix += f"_{storage_config.tp_rank}_{storage_config.tp_size}"
        if storage_config.pp_size > 1:
            self.config_suffix += f"_{storage_config.pp_size}_{storage_config.pp_rank}"

        self._tls = threading.local()
        self._prepub_queue: Optional[queue.SimpleQueue] = None
        if self.enable_prepublish and self.enable_async_prepublish:
            self._prepub_queue = queue.SimpleQueue()
            t = threading.Thread(target=self._prepub_worker_loop, daemon=True)
            t.start()

        logger.info(
            f"[SuperPodDramStore v4] target={self.server_host}:{self.server_port}, "
            f"suffix={self.config_suffix}, prepublish={self.enable_prepublish} "
            f"(async={self.enable_async_prepublish}), batch_get={self.enable_batch_get}"
        )

    def _suffixed(self, key: str) -> str:
        return key + self.config_suffix

    def _open_tcp(self) -> socket.socket:
        sock = socket.create_connection((self.server_host, self.server_port), timeout=15.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 * 1024 * 1024)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
        except OSError:
            pass
        return sock

    def _get_sock(self) -> socket.socket:
        sock = getattr(self._tls, "sock", None)
        if sock is None:
            sock = self._open_tcp()
            self._tls.sock = sock
        return sock

    def _reset_sock(self):
        sock = getattr(self._tls, "sock", None)
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
            self._tls.sock = None

    def _prepub_worker_loop(self) -> None:
        sock: Optional[socket.socket] = None
        assert self._prepub_queue is not None
        while True:
            payload = self._prepub_queue.get()
            if payload is None:
                break
            hdr = HDR_STRUCT.pack(OP_PREPUBLISH_NOACK, len(payload), 0)
            for _ in range(2):
                try:
                    if sock is None:
                        sock = self._open_tcp()
                    _sendmsg_all(sock, [hdr, payload])
                    break
                except OSError:
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
                        sock = None

    def prepublish(self, keys: List[str], parent_key: Optional[str] = None) -> bool:
        if not self.enable_prepublish or not keys:
            return False
        if self._prepub_queue is not None:
            p_str = self._suffixed(parent_key) if parent_key else ""
            payload = (p_str + "\n" + "\n".join(self._suffixed(k) for k in keys)).encode("utf-8")
            self._prepub_queue.put_nowait(payload)
            return True

        payload = "\n".join(self._suffixed(k) for k in keys).encode("utf-8")
        for _ in range(2):
            try:
                sock = self._get_sock()
                _sendmsg_all(sock, [HDR_STRUCT.pack(OP_PREPUBLISH, len(payload), 0), payload])
                _ = _recv_exact(sock, 1)
                return True
            except OSError:
                self._reset_sock()
        return False

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        if value is None:
            return False
        return self.batch_set([key], [value])

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        if not keys or values is None:
            return True
        meta = []
        views: list[bytes | memoryview] = []
        keepalive = []
        total_len = 0
        for k, v in zip(keys, values):
            t_u8 = v.contiguous().view(dtype=torch.uint8)
            keepalive.append(t_u8)
            mv = memoryview(t_u8.numpy()).cast("B")
            meta.append([self._suffixed(k), mv.nbytes])
            views.append(mv)
            total_len += mv.nbytes
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        hdr = HDR_STRUCT.pack(OP_BATCH_SET, len(meta_bytes), total_len)
        for _ in range(2):
            try:
                sock = self._get_sock()
                _sendmsg_all(sock, [hdr, meta_bytes, *views])
                _ = _recv_exact(sock, 1)
                return True
            except OSError:
                self._reset_sock()
        return False

    def _recv_tensor_from_sock(self, sock: socket.socket, dlen: int, target_location: torch.Tensor) -> torch.Tensor | None:
        expected = target_location.numel() * target_location.element_size()
        if dlen != expected:
            _ = _recv_exact(sock, dlen)
            logger.error(f"Size mismatch: got {dlen}, expected {expected}")
            return None
        if target_location.is_contiguous():
            mv = memoryview(target_location.view(torch.uint8).numpy()).cast("B")
            _recv_into_view(sock, mv, dlen)
            return target_location
        flat_u8 = torch.empty(dlen, dtype=torch.uint8)
        _recv_into_view(sock, memoryview(flat_u8.numpy()).cast("B"), dlen)
        target_location.copy_(flat_u8.view(target_location.dtype).reshape(target_location.shape))
        return target_location

    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        if target_location is None:
            return None
        kbytes = self._suffixed(key).encode("utf-8")
        for _ in range(2):
            try:
                sock = self._get_sock()
                _sendmsg_all(sock, [HDR_STRUCT.pack(OP_GET, len(kbytes), 0), kbytes])
                found, dlen = struct.unpack("!B I", _recv_exact(sock, 5))
                if not found:
                    return None
                return self._recv_tensor_from_sock(sock, dlen, target_location)
            except OSError:
                self._reset_sock()
        return None

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None]:
        if not keys:
            return []
        locs = target_locations or [None] * len(keys)
        if not self.enable_batch_get or len(keys) == 1:
            return [self.get(k, loc) for k, loc in zip(keys, locs)]

        kpayload = "\n".join(self._suffixed(k) for k in keys).encode("utf-8")
        for _ in range(2):
            try:
                sock = self._get_sock()
                _sendmsg_all(sock, [HDR_STRUCT.pack(OP_BATCH_GET, len(kpayload), 0), kpayload])
                cnt = struct.unpack("!I", _recv_exact(sock, 4))[0]
                meta_raw = _recv_exact(sock, cnt * 5)
                entries = [struct.unpack_from("!B I", meta_raw, i * 5) for i in range(cnt)]
                results: List[torch.Tensor | None] = []
                for (found, dlen), loc in zip(entries, locs):
                    if not found:
                        results.append(None)
                    elif loc is None:
                        _ = _recv_exact(sock, dlen)
                        results.append(None)
                    else:
                        results.append(self._recv_tensor_from_sock(sock, dlen, loc))
                return results
            except OSError:
                self._reset_sock()
        return [None] * len(keys)

    def exists(self, key: str) -> bool:
        return self.batch_exists([key]) == 1

    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        if not keys:
            return 0
        payload = "\n".join(self._suffixed(k) for k in keys).encode("utf-8")
        op = OP_BATCH_EXISTS_PREPUBLISH if self.enable_prepublish else OP_BATCH_EXISTS_READY_ONLY
        for _ in range(2):
            try:
                sock = self._get_sock()
                _sendmsg_all(sock, [HDR_STRUCT.pack(op, len(payload), 0), payload])
                raw = _recv_exact(sock, 4)
                return struct.unpack("!I", raw)[0]
            except OSError:
                self._reset_sock()
        return 0

    def clear(self) -> None:
        try:
            sock = self._get_sock()
            sock.sendall(HDR_STRUCT.pack(OP_CLEAR, 0, 0))
            _ = _recv_exact(sock, 1)
        except OSError:
            self._reset_sock()


def admin_cmd(host: str, port: int, cmd: str) -> dict:
    with socket.create_connection((host, port), timeout=5.0) as s:
        if cmd == "clear":
            s.sendall(HDR_STRUCT.pack(OP_CLEAR, 0, 0))
            _recv_exact(s, 1)
            return {"cleared": True}
        elif cmd == "stats":
            s.sendall(HDR_STRUCT.pack(OP_STATS, 0, 0))
            n = struct.unpack("!I", _recv_exact(s, 4))[0]
            return json.loads(_recv_exact(s, n).decode("utf-8"))
        raise ValueError(cmd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=25880)
    ap.add_argument("--async-lag-ms", type=float, default=120.0)
    ap.add_argument("--max-pages", type=int, default=0)
    ap.add_argument(
        "--eviction-policy", type=str, default="ancestor_heat", choices=["lru", "ancestor_heat"]
    )
    ap.add_argument("--admin", type=str, choices=["clear", "stats"], default="")
    args = ap.parse_args()

    if args.admin:
        print(json.dumps(admin_cmd(args.host, args.port, args.admin), indent=2))
    elif args.serve:
        srv = ThreadedDramServer((args.host, args.port), DramPoolTCPHandler)
        srv.pool_state = DramKVPoolState(
            async_event_lag_ms=args.async_lag_ms,
            max_pages=args.max_pages,
            eviction_policy=args.eviction_policy,
        )
        print(
            f"[SuperPodDramServer v4] Listening on {args.host}:{args.port} "
            f"(lag={args.async_lag_ms}ms, max_pages={args.max_pages}, policy={args.eviction_policy})",
            flush=True,
        )
        srv.serve_forever()
