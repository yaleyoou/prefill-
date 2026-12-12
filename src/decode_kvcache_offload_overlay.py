from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary as WeakKeyDict

import torch

from sglang.srt.disaggregation.kv_events import OffloadedState
from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    build_kv_host_pool,
)
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    MLATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.utils import storage_namespace_seed
from sglang.srt.runtime_context import (
    get_memory,
    get_schedule,
    get_serving,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)


class DecodeKVCacheOffloadManager:
    """
    Proposed SuperPOD Decode KV Prefix Reuse Manager (v4):
      1. Dual-Granularity Micro-Flush: macro-stride (default 128-tok) during active decoding,
         fine sub-page tail flush (page_size = 16/32) on req.finished(), seamlessly coalescing
         [Prefill unaligned tail + Decode output].
      2. Two-Phase Asynchronous Pre-Publish (FLUSHING -> READY): pre-computes deterministic
         chain hashes at commit watermark and enqueues fire-and-forget OP_PREPUBLISH_NOACK
         (<5 us on Decode critical path) with parent-chain metadata for prefix-tree tracking.
      3. Zero-Stall Asynchronous Reaping + Lockstep Fast-Path Skip:
         - Replaces upstream's blocking `ack.finish_event.synchronize()` on in-flight D2H
           transfers with non-blocking `ack.finish_event.query()` readiness counting.
         - Skips unconditional per-step TP `all_reduce` when no offload/backup is in flight
           (mathematically lockstep across TP ranks under symmetric host pools).
      4. Lightweight telemetry for EOS HBM hold latency and hot-path overhead.
    """

    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        tp_group: torch.distributed.ProcessGroup,
        tree_cache: BasePrefixCache,
    ) -> None:
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.page_size = get_schedule().page_size
        self.request_counter = 0
        self.tree_cache = tree_cache

        env_stride = envs.SGLANG_HICACHE_DECODE_OFFLOAD_STRIDE.get()
        if env_stride is None or env_stride <= 0:
            self.offload_stride = max(self.page_size, (128 // self.page_size) * self.page_size)
        else:
            self.offload_stride = max(
                self.page_size, (env_stride // self.page_size) * self.page_size
            )

        kv_cache = self.token_to_kv_pool_allocator.get_kvcache()
        if not isinstance(kv_cache, (MHATokenToKVPool, MLATokenToKVPool)):
            raise ValueError("Unsupported KV cache type for decode offload")
        self.is_mla_model = isinstance(kv_cache, MLATokenToKVPool)
        self.decode_host_mem_pool = build_kv_host_pool(
            kv_pool=kv_cache,
            page_size=self.page_size,
            use_mla=self.is_mla_model,
        )

        self.tp_group = tp_group
        self.tp_world_size = torch.distributed.get_world_size(group=self.tp_group)
        self.tp_rank = torch.distributed.get_rank(group=self.tp_group)

        hicache_storage_backend_extra_config = {}
        if get_memory().hicache_storage_backend_extra_config:
            try:
                hicache_storage_backend_extra_config = json.loads(
                    get_memory().hicache_storage_backend_extra_config
                )
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid hicache storage backend extra config JSON: {e}"
                )

        self.enable_subpage_tail = bool(
            hicache_storage_backend_extra_config.get("enable_subpage_tail", True)
        )
        self.enable_prepublish = bool(
            hicache_storage_backend_extra_config.get("enable_prepublish", True)
        )
        self.enable_nonblocking_reap = bool(
            hicache_storage_backend_extra_config.get("enable_nonblocking_reap", True)
        )
        self.enable_fastpath_skip = bool(
            hicache_storage_backend_extra_config.get("enable_fastpath_skip", True)
        )
        self.stats_path = hicache_storage_backend_extra_config.get(
            "decode_stats_path", "/exp/logs/decode_offload_stats_tp0.json"
        )

        self.cache_controller = HiCacheController(
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            mem_pool_host=self.decode_host_mem_pool,
            page_size=self.page_size,
            tp_group=tp_group,
            io_backend=get_memory().hicache_io_backend,
            load_cache_event=threading.Event(),
            storage_backend=get_memory().hicache_storage_backend,
            model_name=get_serving().served_model_name,
            storage_backend_extra_config=hicache_storage_backend_extra_config,
        )

        self.ongoing_offload = {}
        self.ongoing_backup = {}
        self.offloaded_state: WeakKeyDict[Req, OffloadedState] = WeakKeyDict()
        self.offload_inflight: WeakKeyDict[Req, int] = WeakKeyDict()
        self._eos_finish_ts: WeakKeyDict[Req, float] = WeakKeyDict()
        self._host_oom_seen = False

        # Reusable 2-int CPU tensor to avoid per-step tensor allocation
        self._qsizes_buf = torch.zeros(2, dtype=torch.int32)

        # Lightweight counters (updated on scheduler thread, periodically flushed off-thread)
        self._stats = {
            "page_size": self.page_size,
            "macro_stride": self.offload_stride,
            "check_calls": 0,
            "fast_path_skips": 0,
            "all_reduce_calls": 0,
            "check_total_ms": 0.0,
            "offload_triggers": 0,
            "eos_tail_triggers": 0,
            "offload_tokens_total": 0,
            "prepublish_calls": 0,
            "prepublish_total_ms": 0.0,
            "d2h_reap_count": 0,
            "d2h_reap_sync_total_ms": 0.0,
            "d2h_e2e_ms_sum": 0.0,
            "eos_hbm_hold_count": 0,
            "eos_hbm_hold_ms_sum": 0.0,
            "eos_hbm_hold_ms_max": 0.0,
            "eos_hbm_hold_samples": [],
        }
        self._stop_stats = threading.Event()
        if self.tp_rank == 0 and self.stats_path:
            t = threading.Thread(target=self._stats_flusher_loop, daemon=True)
            t.start()

        logger.info(
            f"[ProposedDecodeOffload v4] page_size={self.page_size}, macro_stride={self.offload_stride}, "
            f"subpage_tail={self.enable_subpage_tail}, prepublish={self.enable_prepublish}, "
            f"nonblocking_reap={self.enable_nonblocking_reap}, fastpath_skip={self.enable_fastpath_skip}"
        )

    def _stats_flusher_loop(self) -> None:
        while not self._stop_stats.is_set():
            time.sleep(1.0)
            try:
                snap = dict(self._stats)
                samples = list(snap.get("eos_hbm_hold_samples", []))
                snap["eos_hbm_hold_samples_count"] = len(samples)
                if samples:
                    s_sorted = sorted(samples)
                    snap["eos_hbm_hold_ms_mean"] = round(sum(s_sorted) / len(s_sorted), 3)
                    snap["eos_hbm_hold_ms_p50"] = round(s_sorted[len(s_sorted) // 2], 3)
                    snap["eos_hbm_hold_ms_p95"] = round(
                        s_sorted[min(len(s_sorted) - 1, int(0.95 * len(s_sorted)))], 3
                    )
                snap.pop("eos_hbm_hold_samples", None)
                snap["fast_path_skip_pct"] = round(
                    100.0 * snap["fast_path_skips"] / max(1, snap["check_calls"]), 2
                )
                snap["prepublish_mean_us"] = round(
                    1000.0 * snap["prepublish_total_ms"] / max(1, snap["prepublish_calls"]), 2
                )
                snap["d2h_reap_sync_mean_us"] = round(
                    1000.0 * snap["d2h_reap_sync_total_ms"] / max(1, snap["d2h_reap_count"]), 2
                )
                tmp = self.stats_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(snap, f, indent=2)
                os.replace(tmp, self.stats_path)
            except Exception:
                pass

    def release_host_resources(self) -> None:
        self._stop_stats.set()
        self.decode_host_mem_pool.destroy()

    def _mark_offload_started(self, req: Req):
        self.offload_inflight[req] = self.offload_inflight.get(req, 0) + 1

    def _mark_offload_finished(self, req: Req):
        count = self.offload_inflight.get(req, 0)
        if count <= 1:
            self.offload_inflight.pop(req, None)
        else:
            self.offload_inflight[req] = count - 1

    def _has_inflight_offload(self, req: Req):
        return self.offload_inflight.get(req, 0) > 0

    def _prefill_offloaded_len(self, req: Req) -> int:
        return len(req.origin_input_ids) // self.page_size * self.page_size

    def _count_ready_acks(self, ack_queue) -> int:
        if not self.enable_nonblocking_reap:
            return len(ack_queue)
        ready = 0
        for ack in ack_queue:
            if not ack.finish_event.query():
                break
            ready += 1
        return ready

    def offload_kv_cache(self, req) -> bool:
        """Offload incremental KV cache with macro-stride in-decode and sub-page tail at EOS."""
        if self.cache_controller is None or self.decode_host_mem_pool is None:
            return False

        if req.kv.req_pool_idx is None or req.kv.req_pool_idx == -1 or len(req.output_ids) == 0:
            return False

        token_indices = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        if token_indices.dim() == 0 or token_indices.numel() == 0:
            return False

        # Monotonic Commit Watermark Fence: only verified tokens with materialized KV
        all_tokens = req.origin_input_ids + req.output_ids[:-1]
        prefill_offloaded_len = self._prefill_offloaded_len(req)
        state = self.offloaded_state.get(req)
        if state is None:
            prefill_hashes = self._compute_prefix_hash(
                req, req.origin_input_ids[:prefill_offloaded_len]
            )
            last_prefill_hash = (
                prefill_hashes[-1] if prefill_offloaded_len > 0 else None
            )
            state = OffloadedState(last_hash=last_prefill_hash)
            self.offloaded_state[req] = state

        incremental_total = len(all_tokens) - prefill_offloaded_len
        incremental_new = incremental_total - state.inc_len

        is_finished = req.finished()
        active_stride = (
            self.page_size
            if (is_finished and self.enable_subpage_tail)
            else self.offload_stride
        )
        incremental_aligned_len = (incremental_new // active_stride) * active_stride

        if incremental_aligned_len <= 0:
            return False

        start = prefill_offloaded_len + state.inc_len
        end = start + incremental_aligned_len
        incremental_tokens = all_tokens[start:end]
        incremental_indices = token_indices[start:end]

        self.request_counter += 1
        ack_id = self.request_counter
        host_indices = self.cache_controller.write(
            device_indices=incremental_indices.long(),
            node_id=ack_id,
        )
        if host_indices is None:
            self._host_oom_seen = True
            logger.error(f"Not enough host memory for request {req.rid}")
            return False

        parent_hash = state.last_hash
        page_hashes = self._compute_prefix_hash(
            req, incremental_tokens, parent_hash
        )
        if len(page_hashes) > 0:
            state.last_hash = page_hashes[-1]
            if (
                self.enable_prepublish
                and (self.tp_rank == 0 or not self.is_mla_model)
                and hasattr(self.cache_controller.storage_backend, "prepublish")
            ):
                tp0 = time.perf_counter()
                try:
                    self.cache_controller.storage_backend.prepublish(
                        page_hashes, parent_key=parent_hash
                    )
                except TypeError:
                    self.cache_controller.storage_backend.prepublish(page_hashes)
                self._stats["prepublish_calls"] += 1
                self._stats["prepublish_total_ms"] += (time.perf_counter() - tp0) * 1000.0

        now_t = time.perf_counter()
        if is_finished:
            self._eos_finish_ts[req] = now_t
            self._stats["eos_tail_triggers"] += 1
        self._stats["offload_triggers"] += 1
        self._stats["offload_tokens_total"] += incremental_aligned_len

        self._mark_offload_started(req)
        self.ongoing_offload[ack_id] = (
            req,
            host_indices,
            incremental_tokens,
            page_hashes,
            parent_hash,
            now_t,
        )
        state.inc_len += incremental_aligned_len
        return True

    def check_offload_progress(self):
        t0 = time.perf_counter()
        self._stats["check_calls"] += 1

        # Lockstep Fast-Path Skip: avoid per-step TP all_reduce when zero offload/backup ops are active
        if (
            self.enable_fastpath_skip
            and not self._host_oom_seen
            and not self.ongoing_offload
            and not self.ongoing_backup
        ):
            self._stats["fast_path_skips"] += 1
            self._stats["check_total_ms"] += (time.perf_counter() - t0) * 1000.0
            return

        cc = self.cache_controller
        self._qsizes_buf[0] = self._count_ready_acks(cc.ack_write_queue)
        self._qsizes_buf[1] = cc.ack_backup_queue.qsize()
        if self.tp_world_size > 1:
            self._stats["all_reduce_calls"] += 1
            torch.distributed.all_reduce(
                self._qsizes_buf, op=torch.distributed.ReduceOp.MIN, group=self.tp_group
            )

        n_write = int(self._qsizes_buf[0].item())
        n_backup = int(self._qsizes_buf[1].item())
        if n_write > 0:
            self._check_offload_progress(n_write)
        if n_backup > 0:
            self._check_backup_progress(n_backup)
        self._stats["check_total_ms"] += (time.perf_counter() - t0) * 1000.0

    def _check_offload_progress(self, finish_count):
        while finish_count > 0:
            ack = self.cache_controller.ack_write_queue.pop(0)
            ts0 = time.perf_counter()
            if not self.enable_nonblocking_reap:
                ack.finish_event.synchronize()
            else:
                # Already verified ready via query(); synchronize is a no-op fence
                ack.finish_event.synchronize()
            sync_ms = (time.perf_counter() - ts0) * 1000.0
            self._stats["d2h_reap_count"] += 1
            self._stats["d2h_reap_sync_total_ms"] += sync_ms

            now_t = time.perf_counter()
            for ack_id in ack.node_ids:
                (
                    req,
                    host_indices,
                    incremental_tokens,
                    page_hashes,
                    parent_hash,
                    start_time,
                ) = self.ongoing_offload.pop(ack_id)
                self._stats["d2h_e2e_ms_sum"] += (now_t - start_time) * 1000.0

                self._mark_offload_finished(req)
                self._trigger_backup_precomputed(
                    req, host_indices, incremental_tokens, page_hashes, start_time
                )

                if req.finished() and not self._has_inflight_offload(req):
                    eos_t0 = self._eos_finish_ts.pop(req, None)
                    if eos_t0 is not None:
                        hold_ms = (now_t - eos_t0) * 1000.0
                        self._stats["eos_hbm_hold_count"] += 1
                        self._stats["eos_hbm_hold_ms_sum"] += hold_ms
                        if hold_ms > self._stats["eos_hbm_hold_ms_max"]:
                            self._stats["eos_hbm_hold_ms_max"] = hold_ms
                        if len(self._stats["eos_hbm_hold_samples"]) < 2000:
                            self._stats["eos_hbm_hold_samples"].append(round(hold_ms, 3))
                    self._release_finished_req(req)
            finish_count -= 1

    def _release_finished_req(self, req: Req):
        if req.kv.req_pool_idx is None or req.kv.req_pool_idx == -1:
            return
        self.tree_cache.free_kv_row(req.kv, [(0, req.kv.kv_allocated_len)])
        self.req_to_token_pool.free(req)
        req.kv.mark_kv_released()
        self.tree_cache.protected_size_ -= len(req.prefix_indices)
        self.offloaded_state.pop(req, None)

    def _check_backup_progress(self, finish_count):
        for _ in range(finish_count):
            storage_operation = self.cache_controller.ack_backup_queue.get()
            ack_id = storage_operation.id
            req_id, host_indices, start_time = self.ongoing_backup.pop(ack_id)
            self.decode_host_mem_pool.free(host_indices)

    def _trigger_backup_precomputed(
        self, req, host_indices, incremental_tokens, page_hashes, start_time
    ):
        ack_id = self.cache_controller.write_storage(
            host_indices,
            incremental_tokens,
            hash_value=page_hashes,
        )
        self.ongoing_backup[ack_id] = (req.rid, host_indices, start_time)

    def _compute_prefix_hash(self, req: Req, tokens, prior_hash=""):
        page_hashes = []
        last_hash = prior_hash or storage_namespace_seed(req.extra_key, req.cache_salt)
        for offset in range(0, len(tokens), self.page_size):
            page_tokens = tokens[offset : offset + self.page_size]
            last_hash = self.cache_controller.get_hash_str(page_tokens, last_hash)
            page_hashes.append(last_hash)
        return page_hashes

    def finalize_release_on_finish(self, req: Req):
        if self._has_inflight_offload(req):
            return
        self._release_finished_req(req)
