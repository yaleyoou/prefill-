#!/usr/bin/env python3
"""
SuperPOD Cross-Node In-Memory DRAM KV Pool + SGLang HiCacheStorage Dynamic Backend (v5)

Iteration 6 Upgrade (Native Ascend 910C SuperPOD MemFabric BigMemory UB/HCCS SDMA Data Plane):
  - Splits Metadata Control Plane (TCP :25880 — lightweight RPCs only, zero KV payload bytes)
    from High-Speed Data Plane (Ascend `memfabric_hybrid.bm` BigMemory over UB/HCCS SDMA :24727).
  - Supports SGLang zero-copy `interface_v1` (`register_mem_pool_host`, `batch_get_v1`, `batch_set_v1`):
      * Zero Cross-Node Write Traffic: both Decode and Prefill write strictly into their OWN
        node's local BigMemory Host DRAM segment via H2D -> L2G bounce (~24-27 GB/s per die,
        48-54 GB/s TP=2) or direct H2G (~3.1 GB/s per die).
      * One-Sided Multi-Source Cross-Node UB/HCCS Read: Prefill pulls directly from any remote
        Decode/Prefill node's BigMemory Host DRAM via hardware SDMA G2L (43-99 GB/s per die,
        86-197 GB/s TP=2) -> contiguous D2H bounce into SGLang's pinned Host KV pool
        (14-28 GB/s per die, 28-56 GB/s TP=2 — up to 40x faster than bond4 TCP 0.71 GB/s).
  - Retains full v4 TCP transport (`transport="tcp"`) for controlled A/B comparison, plus:
      * OP_PREPUBLISH_NOACK (10): fire-and-forget pipelined two-phase pre-publish (<15 us).
      * O(1) Cross-Node Ancestor-Heat Promotion + Leaf-First Eviction (`--eviction-policy`).
      * Real-time broken-chain orphan telemetry & MemFabric data-plane bandwidth telemetry.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque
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
# v5 MemFabric BigMemory control-plane opcodes (zero KV bytes over TCP)
OP_BM_STORE_READY = 11
OP_BM_RANK_READY = 12
OP_ALLOC_BM_SLOTS = 13
OP_COMMIT_BM_BATCH = 14
OP_LOOKUP_BM_BATCH = 15
OP_REPORT_BM_TELEMETRY = 16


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


def _coalesce_page_runs(page_ids: list[int]) -> list[tuple[int, int, int]]:
    """Group list of page_ids into maximal contiguous runs: [(buf_start, page_start, length), ...]."""
    if not page_ids:
        return []
    runs: list[tuple[int, int, int]] = []
    buf_start = 0
    p_start = page_ids[0]
    run_len = 1
    for i in range(1, len(page_ids)):
        if page_ids[i] == p_start + run_len:
            run_len += 1
        else:
            runs.append((buf_start, p_start, run_len))
            buf_start = i
            p_start = page_ids[i]
            run_len = 1
    runs.append((buf_start, p_start, run_len))
    return runs


class DramKVPoolState:
    def __init__(
        self,
        async_event_lag_ms: float = 120.0,
        max_pages: int = 0,
        eviction_policy: str = "ancestor_heat",
    ):
        self.lock = threading.RLock()
        # In TCP mode: value is `bytes`.
        # In MemFabric BM mode: value is tuple `(owner_rank: int, off: int, size: int)`.
        self.store: OrderedDict[str, Any] = OrderedDict()
        self.putend_visible_at: dict[str, float] = {}
        self.flushing: dict[str, threading.Event] = {}
        self.async_event_lag_s = max(0.0, async_event_lag_ms / 1000.0)
        self.max_pages = max(0, int(max_pages))
        self.eviction_policy = eviction_policy  # "lru" | "ancestor_heat"

        # Lightweight prefix-chain topology for ancestor-heat & leaf-first eviction
        self.parent: dict[str, str] = {}
        self.known_children: dict[str, set[str]] = {}
        self.live_children: dict[str, set[str]] = {}

        # v5 MemFabric BigMemory cluster coordination & per-rank slab allocator
        self.bm_store_ready: bool = False
        self.bm_rank_capacities: dict[int, int] = {}
        self.bm_rank_next_off: dict[int, int] = {}
        self.bm_rank_free_offs: dict[int, deque[int]] = {}
        self.bm_rank_slot_stride: dict[int, int] = {}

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
            # v5 MemFabric data-plane telemetry
            "bm_alloc_calls": 0,
            "bm_alloc_skips": 0,
            "bm_commit_pages": 0,
            "bm_lookup_calls": 0,
            "bm_remote_get_pages": 0,
            "bm_local_get_pages": 0,
            "bm_get_bytes": 0,
            "bm_get_data_ms": 0.0,
            "bm_get_g2l_ms": 0.0,
            "bm_get_d2h_ms": 0.0,
            "bm_set_bytes": 0,
            "bm_set_data_ms": 0.0,
            "bm_set_h2d_ms": 0.0,
            "bm_set_l2g_ms": 0.0,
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

    def _reclaim_victim_locked(self, victim: str, val: Any) -> None:
        self.stats["evictions"] += 1
        self.putend_visible_at.pop(victim, None)
        self.live_children.pop(victim, None)
        p = self.parent.get(victim)
        if p is not None:
            lc = self.live_children.get(p)
            if lc is not None:
                lc.discard(victim)
        if isinstance(val, tuple) and len(val) == 3:
            owner_rank, off, _ = val
            self.bm_rank_free_offs.setdefault(owner_rank, deque()).append(off)

    def _evict_one_locked(self, target_rank: Optional[int] = None) -> bool:
        victim: Optional[str] = None
        if self.eviction_policy == "ancestor_heat":
            # O(1) amortized Leaf-First Eviction: ancestor promotion keeps leaves at OrderedDict head
            for cand, val in self.store.items():
                if target_rank is not None:
                    if not (isinstance(val, tuple) and val[0] == target_rank):
                        continue
                if not self.live_children.get(cand):
                    victim = cand
                    break
                self.stats["leaf_first_skips"] += 1
            if victim is None:
                for cand, val in self.store.items():
                    if target_rank is None or (isinstance(val, tuple) and val[0] == target_rank):
                        victim = cand
                        break
        else:
            for cand, val in self.store.items():
                if target_rank is None or (isinstance(val, tuple) and val[0] == target_rank):
                    victim = cand
                    break
        if victim is None:
            return False
        val = self.store.pop(victim)
        self._reclaim_victim_locked(victim, val)
        return True

    def _evict_if_needed_locked(self) -> None:
        if self.max_pages <= 0:
            return
        while len(self.store) > self.max_pages:
            if not self._evict_one_locked(target_rank=None):
                break

    def set_bm_store_ready(self, set_flag: bool) -> bool:
        with self.lock:
            if set_flag:
                self.bm_store_ready = True
            return self.bm_store_ready

    def register_bm_rank(self, rank: int, capacity_bytes: int) -> None:
        with self.lock:
            self.bm_rank_capacities[rank] = capacity_bytes
            self.bm_rank_next_off.setdefault(rank, 0)
            self.bm_rank_free_offs.setdefault(rank, deque())

    def alloc_bm_slots(self, owner_rank: int, keys: list[str], slot_stride: int) -> list[int]:
        """Allocate local BigMemory DRAM offsets for keys not yet stored (-1 = already stored)."""
        with self.lock:
            self.stats["bm_alloc_calls"] += 1
            cap = self.bm_rank_capacities.get(owner_rank, 2 * (1024 ** 3))
            free_q = self.bm_rank_free_offs.setdefault(owner_rank, deque())
            next_off = self.bm_rank_next_off.get(owner_rank, 0)
            prev_stride = self.bm_rank_slot_stride.get(owner_rank)
            if prev_stride is not None and prev_stride != slot_stride:
                # Reset allocator if page size changed across experiments without server restart
                free_q.clear()
                next_off = 0
            self.bm_rank_slot_stride[owner_rank] = slot_stride

            offs: list[int] = []
            seen_batch: set[str] = set()
            for k in keys:
                if k in self.store or k in seen_batch:
                    self.stats["bm_alloc_skips"] += 1
                    offs.append(-1)
                    continue
                seen_batch.add(k)
                if free_q:
                    offs.append(free_q.popleft())
                elif next_off + slot_stride <= cap:
                    offs.append(next_off)
                    next_off += slot_stride
                else:
                    # Physical slab full for this rank -> reclaim coldest leaf of this rank
                    if self._evict_one_locked(target_rank=owner_rank) and free_q:
                        offs.append(free_q.popleft())
                    else:
                        offs.append(-2)  # OOM
            self.bm_rank_next_off[owner_rank] = next_off
            return offs

    def commit_bm_batch(
        self, owner_rank: int, items: list[tuple[str, int, int]]
    ) -> None:
        """Commit (key, off, size) after local H2D->L2G / H2G transfer into owner_rank's DRAM."""
        vis_ts = time.monotonic() + self.async_event_lag_s
        with self.lock:
            self.stats["set_calls"] += 1
            keys_only = [k for k, _, _ in items]
            self._link_chain_locked(keys_only)
            for key, off, size in items:
                if key in self.store:
                    # Duplicate race: return newly allocated slot immediately
                    self.bm_rank_free_offs.setdefault(owner_rank, deque()).append(off)
                else:
                    self.store[key] = (owner_rank, off, size)
                    self.store.move_to_end(key, last=True)
                    self.putend_visible_at[key] = vis_ts
                    self.stats["set_pages"] += 1
                    self.stats["bm_commit_pages"] += 1
                    self.stats["set_bytes"] += size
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

    def lookup_bm_batch(
        self, keys: list[str], reader_rank: int = -1, wait_timeout: float = 5.0
    ) -> list[list[int]]:
        """Lookup remote/local BigMemory locations with FLUSHING barrier wait."""
        t0 = time.perf_counter()
        with self.lock:
            self.stats["batch_get_rpc_calls"] += 1
            self.stats["bm_lookup_calls"] += 1
            self._link_chain_locked(keys)

        results: list[list[int]] = []
        last_hit_key: Optional[str] = None
        for k in keys:
            val = self._get_one_unlocked_wait(k, wait_timeout=wait_timeout)
            if isinstance(val, tuple) and len(val) == 3:
                owner_rank, off, size = val
                results.append([1, owner_rank, off, size])
                last_hit_key = k
                if reader_rank >= 0:
                    with self.lock:
                        if owner_rank == reader_rank:
                            self.stats["bm_local_get_pages"] += 1
                        else:
                            self.stats["bm_remote_get_pages"] += 1
            else:
                results.append([0, -1, 0, 0])

        with self.lock:
            if last_hit_key is not None and self.eviction_policy == "ancestor_heat":
                self._promote_ancestors_locked(last_hit_key)
            self.stats["get_server_total_ms"] += (time.perf_counter() - t0) * 1000.0
        return results

    def report_bm_telemetry(self, delta: dict) -> None:
        with self.lock:
            for k in (
                "bm_get_bytes",
                "bm_get_data_ms",
                "bm_get_g2l_ms",
                "bm_get_d2h_ms",
                "bm_set_bytes",
                "bm_set_data_ms",
                "bm_set_h2d_ms",
                "bm_set_l2g_ms",
            ):
                if k in delta:
                    self.stats[k] += delta[k]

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
                    if idx + 1 < len(keys):
                        orphans = sum(1 for later_k in keys[idx + 1 :] if later_k in self.store)
                        if orphans > 0:
                            self.stats["broken_chain_misses"] += 1
                            self.stats["broken_chain_orphan_pages"] += orphans
                    break

            if last_hit_key is not None and self.eviction_policy == "ancestor_heat":
                self._promote_ancestors_locked(last_hit_key)
            return hits

    def _entry_byte_len(self, val: Any) -> int:
        if isinstance(val, tuple) and len(val) == 3:
            return int(val[2])
        return len(val)

    def _get_one_unlocked_wait(self, key: str, wait_timeout: float = 3.0) -> Optional[Any]:
        ev = None
        with self.lock:
            data = self.store.get(key)
            if data is not None:
                self.store.move_to_end(key, last=True)
                self.stats["get_pages"] += 1
                self.stats["get_bytes"] += self._entry_byte_len(data)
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
                    self.stats["get_bytes"] += self._entry_byte_len(data)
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
        return data if isinstance(data, (bytes, bytearray)) else None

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
        return [d if isinstance(d, (bytes, bytearray)) else None for d in out]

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
            # Reset slab allocators cleanly while preserving live joined BM ranks!
            for r in list(self.bm_rank_capacities.keys()):
                self.bm_rank_next_off[r] = 0
                self.bm_rank_free_offs[r] = deque()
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

                elif op == OP_BM_STORE_READY:
                    set_flag = bool(key_bytes and key_bytes[0] == 1)
                    ready = state.set_bm_store_ready(set_flag)
                    self.request.sendall(b"\x01" if ready else b"\x00")

                elif op == OP_BM_RANK_READY:
                    req = json.loads(key_bytes.decode("utf-8"))
                    state.register_bm_rank(int(req["rank"]), int(req["capacity_bytes"]))
                    self.request.sendall(b"\x01")

                elif op == OP_ALLOC_BM_SLOTS:
                    req = json.loads(key_bytes.decode("utf-8"))
                    offs = state.alloc_bm_slots(
                        int(req["rank"]), req["keys"], int(req["slot_stride"])
                    )
                    raw = json.dumps(offs, separators=(",", ":")).encode("utf-8")
                    self.request.sendall(struct.pack("!I", len(raw)) + raw)

                elif op == OP_COMMIT_BM_BATCH:
                    req = json.loads(key_bytes.decode("utf-8"))
                    items = [(str(k), int(off), int(sz)) for k, off, sz in req["items"]]
                    state.commit_bm_batch(int(req["rank"]), items)
                    self.request.sendall(b"\x01")

                elif op == OP_LOOKUP_BM_BATCH:
                    req = json.loads(key_bytes.decode("utf-8"))
                    res = state.lookup_bm_batch(
                        req["keys"], reader_rank=int(req.get("reader_rank", -1))
                    )
                    raw = json.dumps(res, separators=(",", ":")).encode("utf-8")
                    self.request.sendall(struct.pack("!I", len(raw)) + raw)

                elif op == OP_REPORT_BM_TELEMETRY:
                    delta = json.loads(key_bytes.decode("utf-8"))
                    state.report_bm_telemetry(delta)

                elif op == OP_CLEAR:
                    state.clear()
                    self.request.sendall(b"\x01")

                elif op == OP_STATS:
                    with state.lock:
                        snap = dict(state.stats)
                        snap["stored_keys"] = len(state.store)
                        snap["flushing_keys"] = len(state.flushing)
                        snap["bm_store_ready"] = state.bm_store_ready
                        snap["bm_ranks_ready"] = len(state.bm_rank_capacities)
                        if snap["bm_get_data_ms"] > 0:
                            snap["bm_get_effective_gbps"] = round(
                                (snap["bm_get_bytes"] / 1e9) / (snap["bm_get_data_ms"] / 1000.0),
                                2,
                            )
                        if snap["bm_get_g2l_ms"] > 0:
                            snap["bm_get_g2l_gbps"] = round(
                                (snap["bm_get_bytes"] / 1e9) / (snap["bm_get_g2l_ms"] / 1000.0),
                                2,
                            )
                        if snap["bm_set_data_ms"] > 0:
                            snap["bm_set_effective_gbps"] = round(
                                (snap["bm_set_bytes"] / 1e9) / (snap["bm_set_data_ms"] / 1000.0),
                                2,
                            )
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
    """
    SGLang HiCacheStorage backed by SuperPOD Cross-Node DRAM Pool (v5).
    Supports:
      - transport="memfabric_bm": Ascend MemFabric BigMemory UB/HCCS SDMA data plane
        with SGLang zero-copy interface_v1 (`batch_get_v1` / `batch_set_v1`).
      - transport="tcp": v4 bond4 TCP sendmsg baseline for A/B ablations.
    """

    def __init__(self, storage_config: HiCacheStorageConfig, kwargs: Optional[dict] = None):
        extra = storage_config.extra_config or {}
        self.server_host = extra.get("server_host", "127.0.0.1")
        self.server_port = int(extra.get("server_port", 25880))
        self.enable_prepublish = bool(extra.get("enable_prepublish", False))
        self.enable_async_prepublish = bool(extra.get("enable_async_prepublish", True))
        self.enable_batch_get = bool(extra.get("enable_batch_get", True))

        # v5 MemFabric BigMemory data-plane settings
        self.transport = str(extra.get("transport", "tcp"))  # "tcp" | "memfabric_bm"
        self.bm_store_url = str(extra.get("bm_store_url", ""))
        self.bm_world_size = int(extra.get("bm_world_size", 4))
        self.role = str(extra.get("role", ""))
        self.is_mla_model = bool(getattr(storage_config, "is_mla_model", False))
        self.tp_rank = int(getattr(storage_config, "tp_rank", 0))
        self.bm_decode_mla_tp0_only = bool(extra.get("bm_decode_mla_tp0_only", False))
        self._bm_disabled_rank = (
            self.transport == "memfabric_bm"
            and self.bm_decode_mla_tp0_only
            and self.is_mla_model
            and self.role == "decode"
            and self.tp_rank != 0
        )
        self.bm_rank = int(extra.get("bm_rank_base", 0)) + self.tp_rank
        writer_dram_gib = int(extra.get("bm_local_dram_gib", 2))
        reader_dram_gib = int(extra.get("bm_reader_dram_gib", writer_dram_gib))
        # All ranks MUST share identical max_dram_size so HYBM GVA slot stride matches!
        self.bm_max_dram_gib = max(writer_dram_gib, reader_dram_gib)
        # In MLA mode only tp_rank==0 writes; other Prefill ranks only read via G2L
        self.bm_local_dram_gib = (
            reader_dram_gib
            if (self.is_mla_model and self.tp_rank != 0)
            else writer_dram_gib
        )
        self.bm_read_mode = str(extra.get("bm_read_mode", "g2l_bounce"))  # "g2l_bounce" | "g2h"
        self.bm_write_mode = str(extra.get("bm_write_mode", "h2d_l2g_bounce"))  # "h2d_l2g_bounce" | "h2g"
        self.bm_bounce_max_pages = int(extra.get("bm_bounce_max_pages", 64))
        self.bm_bounce_max_bytes = int(extra.get("bm_bounce_max_bytes", 128 * 1024 * 1024))
        self.bm_init_delay_s = float(extra.get("bm_init_delay_s", 2.5))

        try:
            if torch is not None and hasattr(torch, "npu") and torch.npu.is_available():
                self.device_id = int(torch.npu.current_device())
            else:
                self.device_id = int(storage_config.tp_rank)
        except Exception:
            self.device_id = int(storage_config.tp_rank)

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

        # MemFabric runtime state (initialized asynchronously in register_mem_pool_host)
        self.mem_pool_host = None
        self._bm_ready = threading.Event()
        self._bm_error: Optional[str] = None
        self._bm_mem = None
        self._bm_mod = None
        self._peer_gvas: list[int] = []
        self._bm_io_lock = threading.Lock()
        # Pure C++ Ascend ACL DMA resources (bypasses torch_npu TASK_QUEUE_ENABLE=1 completely)
        self._acl_mod = None
        self._acl_bounce_ptr: int = 0
        self._acl_bounce_bytes: int = 0
        self._acl_stream = None
        self._kv_n_comp: int = 0
        self._kv_comp_sizes: list[int] = []
        self._kv_comp_bases: list[int] = []
        self._kv_comp_slot_offs: list[int] = []
        self._kv_comp_bounce_offs: list[int] = []
        self._kv_page_bytes: int = 0
        self._eff_bounce_pages: int = 0
        self._bm_init_started = False

        logger.info(
            f"[SuperPodDramStore v5] transport={self.transport}, ctrl={self.server_host}:{self.server_port}, "
            f"suffix={self.config_suffix}, bm_rank={self.bm_rank}/{self.bm_world_size}, dev={self.device_id}, "
            f"read_mode={self.bm_read_mode}, write_mode={self.bm_write_mode}, "
            f"prepublish={self.enable_prepublish} (async={self.enable_async_prepublish})"
        )

    def register_mem_pool_host(self, mem_pool_host):
        super().register_mem_pool_host(mem_pool_host)
        self.mem_pool_host = mem_pool_host
        if self._bm_disabled_rank:
            logger.info(
                f"[SuperPodDramStore v5] MLA decode non-tp0 (tp_rank={self.tp_rank}): skipping BM join"
            )
            return
        if self.transport == "memfabric_bm" and not self._bm_init_started:
            self._bm_init_started = True
            t = threading.Thread(
                target=self._bm_init_worker, name=f"bm-init-r{self.bm_rank}", daemon=True
            )
            t.start()

    def _bm_init_worker(self) -> None:
        """Non-blocking background BigMemory initializer so scheduler.__init__ reaches init_disaggregation()."""
        try:
            import acl
            import memfabric_hybrid as mf
            from memfabric_hybrid import bm

            self._acl_mod = acl
            acl.rt.set_device(self.device_id)

            if self.bm_rank == 0:
                # Let SGLang finish scheduler.init_disaggregation() (TransferEngine) cleanly first
                if self.bm_init_delay_s > 0:
                    time.sleep(self.bm_init_delay_s)
            else:
                # Wait for rank 0 to start the BigMemory config store (zero bogus AccLink probes)
                t0 = time.time()
                while time.time() - t0 < 240.0:
                    try:
                        s = self._open_tcp()
                        try:
                            s.sendall(HDR_STRUCT.pack(OP_BM_STORE_READY, 1, 0) + b"\x00")
                            resp = _recv_exact(s, 1)
                        finally:
                            s.close()
                        if resp == b"\x01":
                            break
                    except OSError:
                        pass
                    time.sleep(0.25)
                else:
                    raise TimeoutError("Timed out waiting for BM rank 0 config store")

            rc_mf = mf.initialize()
            cfg = bm.BmConfig()
            cfg.rank_id = self.bm_rank
            cfg.auto_ranking = False
            cfg.start_store = (self.bm_rank == 0)
            cfg.flags = 0

            rc_bm = bm.initialize(
                store_url=self.bm_store_url,
                world_size=self.bm_world_size,
                device_id=self.device_id,
                config=cfg,
            )
            if rc_bm != 0:
                raise RuntimeError(
                    f"bm.initialize failed rank={self.bm_rank} dev={self.device_id} "
                    f"rc={rc_bm} err={mf.get_last_err_msg()}"
                )

            if self.bm_rank == 0:
                s = self._open_tcp()
                try:
                    s.sendall(HDR_STRUCT.pack(OP_BM_STORE_READY, 1, 0) + b"\x01")
                    _ = _recv_exact(s, 1)
                finally:
                    s.close()

            local_dram_bytes = self.bm_local_dram_gib * (1024 ** 3)
            max_dram_bytes = self.bm_max_dram_gib * (1024 ** 3)
            mem = bm.create2(
                id=0,
                local_dram_size=local_dram_bytes,
                max_dram_size=max_dram_bytes,
                local_hbm_size=0,
                max_hbm_size=0,
                data_op_type=bm.BmDataOpType.SDMA,
                flags=0,
            )
            rc_join = mem.join()
            if rc_join != 0:
                raise RuntimeError(f"mem.join failed rank={self.bm_rank} rc={rc_join}")

            # Only register host kv_buffer with HYBM when direct G2H/H2G is requested
            if (self.bm_read_mode == "g2h" or self.bm_write_mode == "h2g") and self.mem_pool_host is not None:
                kv_buf = self.mem_pool_host.kv_buffer
                rc_reg = mem.register(kv_buf.data_ptr(), kv_buf.numel() * kv_buf.element_size())
                if rc_reg != 0:
                    logger.warning(f"[BM rank={self.bm_rank}] mem.register(kv_buffer) rc={rc_reg}")

            peer_gvas = [mem.peer_rank_ptr(r, bm.BmMemType.HOST) for r in range(self.bm_world_size)]
            self._bm_mod = bm
            self._bm_mem = mem
            self._peer_gvas = peer_gvas

            # Notify control plane that this BM rank is joined and ready
            meta = json.dumps(
                {"rank": self.bm_rank, "capacity_bytes": local_dram_bytes},
                separators=(",", ":"),
            ).encode("utf-8")
            s = self._open_tcp()
            try:
                _sendmsg_all(s, [HDR_STRUCT.pack(OP_BM_RANK_READY, len(meta), 0), meta])
                _ = _recv_exact(s, 1)
            finally:
                s.close()

            self._bm_ready.set()
            logger.info(
                f"[SuperPodDramStore v5 BM READY] rank={self.bm_rank}/{self.bm_world_size}, "
                f"dev={self.device_id}, rc_mf={rc_mf}, dram={self.bm_local_dram_gib}GiB, "
                f"peer_gvas={[hex(x) for x in peer_gvas]}"
            )
        except Exception as exc:
            self._bm_error = repr(exc)
            logger.exception(f"[SuperPodDramStore v5 BM INIT FAILED] rank={self.bm_rank}: {exc}")
            self._bm_ready.set()

    def _ensure_bm_ready(self) -> bool:
        if not self._bm_ready.is_set():
            self._bm_ready.wait(timeout=240.0)
        if self._bm_error is not None or self._bm_mem is None:
            logger.error(f"[SuperPodDramStore v5] BM not ready: {self._bm_error}")
            return False
        return True

    def _ensure_acl_thread_context(self) -> None:
        if not getattr(self._tls, "acl_bound", False):
            if self._acl_mod is None:
                import acl
                self._acl_mod = acl
            self._acl_mod.rt.set_device(self.device_id)
            self._tls.acl_bound = True

    def _ensure_kv_layout_and_bounce(
        self, host_indices: torch.Tensor, need_bounce: bool
    ) -> tuple[list[int], list[int], list[int], list[int], int, int]:
        """Lazily resolve host KV component base ptrs & sizes (supports MHA n_comp=2,
        MLA n_comp=1/2, and GLM-5.2 DSA page_first_kv_split n_comp=3/4 with heterogeneous
        component sizes) and allocate pure C++ ACL bounce memory + stream."""
        pool = self.mem_pool_host
        if self._kv_n_comp == 0:
            ptrs, sizes = pool.get_page_buffer_meta(host_indices[: pool.page_size])
            n_comp = len(ptrs)
            assert n_comp >= 1 and len(sizes) == n_comp, (
                f"Invalid get_page_buffer_meta: ptrs={len(ptrs)}, sizes={len(sizes)}"
            )
            comp_sizes = [int(s) for s in sizes]
            pid0 = int(host_indices[0].item()) // pool.page_size
            comp_bases = [int(ptrs[c]) - pid0 * comp_sizes[c] for c in range(n_comp)]
            if len(host_indices) >= 2 * pool.page_size:
                ptrs1, _ = pool.get_page_buffer_meta(
                    host_indices[pool.page_size : 2 * pool.page_size]
                )
                pid1 = int(host_indices[pool.page_size].item()) // pool.page_size
                for c in range(n_comp):
                    assert comp_bases[c] + pid1 * comp_sizes[c] == int(ptrs1[c]), (
                        f"Component {c} stride mismatch: base={hex(comp_bases[c])}, pid1={pid1}"
                    )
            page_bytes = sum(comp_sizes)
            slot_offs: list[int] = []
            acc = 0
            for sz in comp_sizes:
                slot_offs.append(acc)
                acc += sz
            eff_max_c = max(
                4, min(self.bm_bounce_max_pages, self.bm_bounce_max_bytes // max(1, page_bytes))
            )
            bounce_offs = [off * eff_max_c for off in slot_offs]

            self._kv_n_comp = n_comp
            self._kv_comp_sizes = comp_sizes
            self._kv_comp_bases = comp_bases
            self._kv_comp_slot_offs = slot_offs
            self._kv_comp_bounce_offs = bounce_offs
            self._kv_page_bytes = page_bytes
            self._eff_bounce_pages = eff_max_c
            logger.info(
                f"[SuperPodDramStore v5] Verified zero-copy KV layout (pure ACL DMA): "
                f"n_comp={n_comp}, comp_sizes={comp_sizes}, page_bytes={page_bytes}, "
                f"bounce_pages={eff_max_c}"
            )

        if need_bounce and self._acl_bounce_ptr == 0:
            acl = self._acl_mod
            if acl is None:
                import acl as _acl
                acl = _acl
                self._acl_mod = acl
            need_bytes = self._eff_bounce_pages * self._kv_page_bytes
            dev_ptr, rc = acl.rt.malloc(need_bytes, 0)
            if rc != 0 or dev_ptr == 0:
                raise RuntimeError(f"acl.rt.malloc({need_bytes}) failed rc={rc}")
            stream, rc_s = acl.rt.create_stream()
            if rc_s != 0:
                acl.rt.free(dev_ptr)
                raise RuntimeError(f"acl.rt.create_stream() failed rc={rc_s}")
            self._acl_bounce_ptr = int(dev_ptr)
            self._acl_bounce_bytes = need_bytes
            self._acl_stream = stream
            logger.info(
                f"[SuperPodDramStore v5] Allocated pure ACL bounce buffer: "
                f"{need_bytes / (1024 * 1024):.1f} MiB on dev={self.device_id}"
            )
        return (
            self._kv_comp_bases,
            self._kv_comp_sizes,
            self._kv_comp_slot_offs,
            self._kv_comp_bounce_offs,
            self._kv_page_bytes,
            self._eff_bounce_pages,
        )

    def _report_telemetry(self, delta: dict) -> None:
        try:
            payload = json.dumps(delta, separators=(",", ":")).encode("utf-8")
            sock = self._get_sock()
            _sendmsg_all(sock, [HDR_STRUCT.pack(OP_REPORT_BM_TELEMETRY, len(payload), 0), payload])
        except OSError:
            self._reset_sock()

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

    # ------------------------------------------------------------------
    # v5 Zero-Copy MemFabric BigMemory Data Plane (`interface_v1 = 1`)
    # ------------------------------------------------------------------

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if not keys:
            return []
        if not self._ensure_bm_ready():
            return [False] * len(keys)

        pool = self.mem_pool_host
        page_size = pool.page_size
        indices_list = host_indices.tolist()
        n_pages = len(keys)
        page_ids = [int(indices_list[i * page_size]) // page_size for i in range(n_pages)]
        skeys = [self._suffixed(k) for k in keys]

        need_bounce = (self.bm_write_mode == "h2d_l2g_bounce")
        with self._bm_io_lock:
            self._ensure_acl_thread_context()
            (
                comp_bases,
                comp_sizes,
                comp_slot_offs,
                comp_bounce_offs,
                page_bytes,
                max_c,
            ) = self._ensure_kv_layout_and_bounce(host_indices, need_bounce=need_bounce)
            n_comp = len(comp_sizes)
            slot_stride = (page_bytes + 4095) & ~4095

            # 1. Allocate local slab slots on OWN bm_rank (skip keys already present in pool)
            alloc_req = json.dumps(
                {"rank": self.bm_rank, "keys": skeys, "slot_stride": slot_stride},
                separators=(",", ":"),
            ).encode("utf-8")
            offs = None
            for _ in range(2):
                try:
                    sock = self._get_sock()
                    _sendmsg_all(sock, [HDR_STRUCT.pack(OP_ALLOC_BM_SLOTS, len(alloc_req), 0), alloc_req])
                    rlen = struct.unpack("!I", _recv_exact(sock, 4))[0]
                    offs = json.loads(_recv_exact(sock, rlen).decode("utf-8"))
                    break
                except OSError:
                    self._reset_sock()
            if offs is None:
                return [False] * n_pages

            to_write: list[tuple[int, str, int, int]] = []  # (orig_idx, skey, off, page_id)
            for idx, (sk, off, pid) in enumerate(zip(skeys, offs, page_ids)):
                if off >= 0:
                    to_write.append((idx, sk, off, pid))
                elif off == -2:
                    logger.warning(f"[BM rank={self.bm_rank}] local BigMemory slab full")
                    return [False] * n_pages

            if not to_write:
                return [True] * n_pages

            # 2. Local data transfer into OWN node's BigMemory DRAM (ZERO cross-node write traffic)
            my_gva = self._peer_gvas[self.bm_rank]
            bm_mod = self._bm_mod
            mem = self._bm_mem
            t_data0 = time.perf_counter()
            h2d_ms = 0.0
            l2g_ms = 0.0

            if need_bounce:
                acl = self._acl_mod
                stream = self._acl_stream
                b_base = self._acl_bounce_ptr
                for cs in range(0, len(to_write), max_c):
                    chunk = to_write[cs : cs + max_c]
                    c_pids = [x[3] for x in chunk]
                    runs = _coalesce_page_runs(c_pids)

                    th0 = time.perf_counter()
                    for b0, p0, rlen in runs:
                        for c in range(n_comp):
                            csz = comp_sizes[c]
                            sz = rlen * csz
                            dst_b = b_base + comp_bounce_offs[c] + b0 * csz
                            src_h = comp_bases[c] + p0 * csz
                            rc_m = acl.rt.memcpy_async(dst_b, sz, src_h, sz, 1, stream)
                            if rc_m != 0:
                                logger.error(f"[BM rank={self.bm_rank}] ACL H2D memcpy_async rc={rc_m}")
                                return [False] * n_pages
                    rc_sync = acl.rt.synchronize_stream(stream)
                    if rc_sync != 0:
                        logger.error(f"[BM rank={self.bm_rank}] ACL H2D sync rc={rc_sync}")
                        return [False] * n_pages
                    h2d_ms += (time.perf_counter() - th0) * 1000.0

                    srcs, dsts, sizes = [], [], []
                    for bi, (_, _, off, _) in enumerate(chunk):
                        slot = my_gva + off
                        for c in range(n_comp):
                            csz = comp_sizes[c]
                            srcs.append(b_base + comp_bounce_offs[c] + bi * csz)
                            dsts.append(slot + comp_slot_offs[c])
                            sizes.append(csz)
                    tl0 = time.perf_counter()
                    rc = mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm_mod.BmCopyType.L2G, 0)
                    l2g_ms += (time.perf_counter() - tl0) * 1000.0
                    if rc != 0:
                        logger.error(f"[BM rank={self.bm_rank}] L2G copy_data_batch failed rc={rc}")
                        return [False] * n_pages
            else:
                srcs, dsts, sizes = [], [], []
                for _, _, off, pid in to_write:
                    slot = my_gva + off
                    for c in range(n_comp):
                        csz = comp_sizes[c]
                        srcs.append(comp_bases[c] + pid * csz)
                        dsts.append(slot + comp_slot_offs[c])
                        sizes.append(csz)
                rc = mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm_mod.BmCopyType.H2G, 0)
                if rc != 0:
                    logger.error(f"[BM rank={self.bm_rank}] H2G copy_data_batch failed rc={rc}")
                    return [False] * n_pages

            total_data_ms = (time.perf_counter() - t_data0) * 1000.0
            written_bytes = len(to_write) * page_bytes

            # 3. Commit metadata to control plane (wakes any FLUSHING barrier waiters immediately)
            commit_req = json.dumps(
                {
                    "rank": self.bm_rank,
                    "items": [[sk, off, page_bytes] for _, sk, off, _ in to_write],
                },
                separators=(",", ":"),
            ).encode("utf-8")
            for _ in range(2):
                try:
                    sock = self._get_sock()
                    _sendmsg_all(sock, [HDR_STRUCT.pack(OP_COMMIT_BM_BATCH, len(commit_req), 0), commit_req])
                    _ = _recv_exact(sock, 1)
                    break
                except OSError:
                    self._reset_sock()

            self._report_telemetry(
                {
                    "bm_set_bytes": written_bytes,
                    "bm_set_data_ms": total_data_ms,
                    "bm_set_h2d_ms": h2d_ms,
                    "bm_set_l2g_ms": l2g_ms,
                }
            )
            return [True] * n_pages

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if not keys:
            return []
        if not self._ensure_bm_ready():
            return [False] * len(keys)

        pool = self.mem_pool_host
        page_size = pool.page_size
        indices_list = host_indices.tolist()
        n_pages = len(keys)
        page_ids = [int(indices_list[i * page_size]) // page_size for i in range(n_pages)]
        skeys = [self._suffixed(k) for k in keys]

        # 1. Lookup locations on control plane (handles FLUSHING -> READY barrier wait)
        lookup_req = json.dumps(
            {"keys": skeys, "reader_rank": self.bm_rank}, separators=(",", ":")
        ).encode("utf-8")
        entries = None
        for _ in range(2):
            try:
                sock = self._get_sock()
                _sendmsg_all(sock, [HDR_STRUCT.pack(OP_LOOKUP_BM_BATCH, len(lookup_req), 0), lookup_req])
                rlen = struct.unpack("!I", _recv_exact(sock, 4))[0]
                entries = json.loads(_recv_exact(sock, rlen).decode("utf-8"))
                break
            except OSError:
                self._reset_sock()
        if entries is None:
            return [False] * n_pages

        hits: list[tuple[int, int, int, int, int]] = []  # (orig_idx, owner, off, size, pid)
        ok_flags = [False] * n_pages
        for idx, (ent, pid) in enumerate(zip(entries, page_ids)):
            found, owner_rank, off, sz = ent
            if found:
                hits.append((idx, owner_rank, off, sz, pid))

        if not hits:
            return ok_flags

        # 2. One-sided UB/HCCS SDMA pull directly from owner rank(s)' BigMemory DRAM
        need_bounce = (self.bm_read_mode == "g2l_bounce")
        with self._bm_io_lock:
            self._ensure_acl_thread_context()
            (
                comp_bases,
                comp_sizes,
                comp_slot_offs,
                comp_bounce_offs,
                page_bytes,
                max_c,
            ) = self._ensure_kv_layout_and_bounce(host_indices, need_bounce=need_bounce)
            n_comp = len(comp_sizes)
            bm_mod = self._bm_mod
            mem = self._bm_mem
            peer_gvas = self._peer_gvas

            t_data0 = time.perf_counter()
            g2l_ms = 0.0
            d2h_ms = 0.0

            if need_bounce:
                acl = self._acl_mod
                stream = self._acl_stream
                b_base = self._acl_bounce_ptr
                for cs in range(0, len(hits), max_c):
                    chunk = hits[cs : cs + max_c]
                    srcs, dsts, sizes = [], [], []
                    for bi, (_, owner_rank, off, sz, _) in enumerate(chunk):
                        if sz != page_bytes:
                            logger.error(f"BM page size mismatch: got {sz}, expected {page_bytes}")
                            return [False] * n_pages
                        slot = peer_gvas[owner_rank] + off
                        for c in range(n_comp):
                            csz = comp_sizes[c]
                            srcs.append(slot + comp_slot_offs[c])
                            dsts.append(b_base + comp_bounce_offs[c] + bi * csz)
                            sizes.append(csz)

                    tg0 = time.perf_counter()
                    rc = mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm_mod.BmCopyType.G2L, 0)
                    g2l_ms += (time.perf_counter() - tg0) * 1000.0
                    if rc != 0:
                        logger.error(f"[BM rank={self.bm_rank}] G2L copy_data_batch failed rc={rc}")
                        return [False] * n_pages

                    c_pids = [x[4] for x in chunk]
                    runs = _coalesce_page_runs(c_pids)
                    td0 = time.perf_counter()
                    for b0, p0, rlen in runs:
                        for c in range(n_comp):
                            csz = comp_sizes[c]
                            sz = rlen * csz
                            dst_h = comp_bases[c] + p0 * csz
                            src_b = b_base + comp_bounce_offs[c] + b0 * csz
                            rc_m = acl.rt.memcpy_async(dst_h, sz, src_b, sz, 2, stream)
                            if rc_m != 0:
                                logger.error(f"[BM rank={self.bm_rank}] ACL D2H memcpy_async rc={rc_m}")
                                return [False] * n_pages
                    rc_sync = acl.rt.synchronize_stream(stream)
                    if rc_sync != 0:
                        logger.error(f"[BM rank={self.bm_rank}] ACL D2H sync rc={rc_sync}")
                        return [False] * n_pages
                    d2h_ms += (time.perf_counter() - td0) * 1000.0
            else:
                srcs, dsts, sizes = [], [], []
                for _, owner_rank, off, sz, pid in hits:
                    if sz != page_bytes:
                        logger.error(f"BM page size mismatch: got {sz}, expected {page_bytes}")
                        return [False] * n_pages
                    slot = peer_gvas[owner_rank] + off
                    for c in range(n_comp):
                        csz = comp_sizes[c]
                        srcs.append(slot + comp_slot_offs[c])
                        dsts.append(comp_bases[c] + pid * csz)
                        sizes.append(csz)
                rc = mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm_mod.BmCopyType.G2H, 0)
                if rc != 0:
                    logger.error(f"[BM rank={self.bm_rank}] G2H copy_data_batch failed rc={rc}")
                    return [False] * n_pages

            total_data_ms = (time.perf_counter() - t_data0) * 1000.0
            for orig_idx, *_ in hits:
                ok_flags[orig_idx] = True

            self._report_telemetry(
                {
                    "bm_get_bytes": len(hits) * page_bytes,
                    "bm_get_data_ms": total_data_ms,
                    "bm_get_g2l_ms": g2l_ms,
                    "bm_get_d2h_ms": d2h_ms,
                }
            )
            return ok_flags

    # ------------------------------------------------------------------
    # v4 Generic TCP Data Plane (preserved for A/B ablations)
    # ------------------------------------------------------------------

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

    def close(self) -> None:
        if self._acl_mod is not None:
            if self._acl_stream is not None:
                try:
                    self._acl_mod.rt.destroy_stream(self._acl_stream)
                except Exception:
                    pass
                self._acl_stream = None
            if self._acl_bounce_ptr:
                try:
                    self._acl_mod.rt.free(self._acl_bounce_ptr)
                except Exception:
                    pass
                self._acl_bounce_ptr = 0
        if self._bm_mem is not None:
            try:
                self._bm_mem.leave()
                self._bm_mem.destroy()
            except Exception:
                pass
            self._bm_mem = None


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
            f"[SuperPodDramServer v5] Listening on {args.host}:{args.port} "
            f"(lag={args.async_lag_ms}ms, max_pages={args.max_pages}, policy={args.eviction_policy})",
            flush=True,
        )
        srv.serve_forever()
