from __future__ import annotations

import json
import logging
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
    Proposed SuperPOD Decode KV Prefix Reuse Manager:
      1. Dual-Granularity Micro-Flush: 128-token macro-stride during active decoding,
         16-token sub-page tail flush upon request completion (req.finished()),
         seamlessly coalescing [Prefill unaligned tail + Decode output].
      2. Two-Phase Optimistic Pre-Publish (FLUSHING -> READY): pre-computes exact
         chain hashes at commit watermark and immediately pre-publishes FLUSHING keys
         before EOS reaches client, eliminating 0ms inter-turn visibility misses.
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
            # Default macro-flush stride = 128 tokens during active decoding
            self.offload_stride = max(self.page_size, (128 // self.page_size) * self.page_size)
        else:
            self.offload_stride = max(
                self.page_size, (env_stride // self.page_size) * self.page_size
            )

        kv_cache = self.token_to_kv_pool_allocator.get_kvcache()
        if not isinstance(kv_cache, (MHATokenToKVPool, MLATokenToKVPool)):
            raise ValueError("Unsupported KV cache type for decode offload")
        self.decode_host_mem_pool = build_kv_host_pool(
            kv_pool=kv_cache,
            page_size=self.page_size,
            use_mla=isinstance(kv_cache, MLATokenToKVPool),
        )

        self.tp_group = tp_group
        self.tp_world_size = torch.distributed.get_world_size(group=self.tp_group)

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
        logger.info(
            f"[ProposedDecodeOffload] page_size={self.page_size}, macro_stride={self.offload_stride}, "
            f"subpage_tail={self.enable_subpage_tail}, prepublish={self.enable_prepublish}"
        )

    def release_host_resources(self) -> None:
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

    def offload_kv_cache(self, req) -> bool:
        """Offload incremental KV cache with macro-stride in-decode and 16-tok sub-page tail at EOS."""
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

        # Dual-Granularity: 128-tok macro-stride mid-decode; 16-tok sub-page stride on finish
        active_stride = (
            self.page_size
            if (req.finished() and self.enable_subpage_tail)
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
            logger.error(f"Not enough host memory for request {req.rid}")
            return False

        # Compute deterministic chain hashes sequentially at commit time & Pre-Publish FLUSHING!
        page_hashes = self._compute_prefix_hash(
            req, incremental_tokens, state.last_hash
        )
        if len(page_hashes) > 0:
            state.last_hash = page_hashes[-1]
            if self.enable_prepublish and hasattr(
                self.cache_controller.storage_backend, "prepublish"
            ):
                self.cache_controller.storage_backend.prepublish(page_hashes)

        self._mark_offload_started(req)
        self.ongoing_offload[ack_id] = (
            req,
            host_indices,
            incremental_tokens,
            page_hashes,
            time.time(),
        )
        state.inc_len += incremental_aligned_len
        return True

    def check_offload_progress(self):
        cc = self.cache_controller
        qsizes = torch.tensor(
            [
                len(cc.ack_write_queue),
                cc.ack_backup_queue.qsize(),
            ],
            dtype=torch.int,
        )
        if self.tp_world_size > 1:
            torch.distributed.all_reduce(
                qsizes, op=torch.distributed.ReduceOp.MIN, group=self.tp_group
            )

        n_write, n_backup = map(int, qsizes.tolist())
        self._check_offload_progress(n_write)
        self._check_backup_progress(n_backup)

    def _check_offload_progress(self, finish_count):
        while finish_count > 0:
            ack = self.cache_controller.ack_write_queue.pop(0)
            ack.finish_event.synchronize()
            for ack_id in ack.node_ids:
                (
                    req,
                    host_indices,
                    incremental_tokens,
                    page_hashes,
                    start_time,
                ) = self.ongoing_offload.pop(ack_id)

                self._mark_offload_finished(req)
                self._trigger_backup_precomputed(
                    req, host_indices, incremental_tokens, page_hashes, start_time
                )

                if req.finished() and not self._has_inflight_offload(req):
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
