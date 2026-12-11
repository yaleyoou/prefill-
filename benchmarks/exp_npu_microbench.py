#!/usr/bin/env python3
"""
Experiment 1A: Real Ascend 910C NPU Micro-Benchmark for Decode-Generated KV Prefix Reuse
Compares 5 KV Write-Back & Reclamation Mechanisms on real Ascend 910C NPU:
  1. no_writeback: Pure decode compute, immediate HBM slot release (0% decode KV reuse).
  2. sync_compute_stream: Main-stream synchronous page flush at 128-token boundary.
  3. naive_noncontig_async: Naive PyTorch non_blocking=True into non-contiguous [req, layer, :tail] host tensor
     (exposes real torch_npu silent synchronous fallback!).
  4. post_decode_hold_flush: Upstream-style post-decode flush holding HBM slots until D2H + L3 write completes
     for 512 / 2048 / 4096 token outputs.
  5. proposed_async_micro_flush: Contiguous Coalesced HBM Micro-Staging Ring + Side-Stream Async SDMA D2H +
     Zero-Hold EOS Reclamation (decoupling compute_stream from side_stream).
Also runs Transfer Granularity SDMA Bandwidth sweep (1, 8, 16, 32, 64, 128, 512 tokens).
"""
import json
import time
import numpy as np
import torch
import torch_npu


def percentile(arr, p):
    return float(np.percentile(np.asarray(arr, dtype=np.float64), p))


def run_decode_tpot_and_hold_benchmark(
    device_id: int = 0,
    batch_size: int = 16,
    num_layers: int = 28,
    kv_heads_per_tp: int = 2,
    head_dim: int = 128,
    hidden_size: int = 3584,
    inter_size: int = 18944 // 2,
    page_size: int = 128,
    num_steps: int = 256,
    warmup_steps: int = 24,
):
    torch.npu.set_device(device_id)
    device = torch.device(f"npu:{device_id}")
    dtype = torch.bfloat16

    # Realistic Qwen2.5-7B (TP=2) weights (~15ms/step if larger batch, ~5ms/step at bs=16; let's also add attention KV read load)
    w_qkv = torch.randn((hidden_size, hidden_size // 2 + 2 * kv_heads_per_tp * head_dim), device=device, dtype=dtype)
    w_o = torch.randn((hidden_size // 2, hidden_size), device=device, dtype=dtype)
    w_up = torch.randn((hidden_size, inter_size), device=device, dtype=dtype)
    w_down = torch.randn((inter_size, hidden_size), device=device, dtype=dtype)
    hidden = torch.randn((batch_size, hidden_size), device=device, dtype=dtype)

    # Paged KV Pool in NPU HBM: [num_layers, max_pages, 2, page_size, kv_heads_per_tp, head_dim]
    max_pages = batch_size * 40
    kv_pool_hbm = torch.zeros(
        (num_layers, max_pages, 2, page_size, kv_heads_per_tp, head_dim),
        device=device,
        dtype=dtype,
    )

    # Small fixed-size HBM Micro-Staging Ring Buffer (4 slots of [num_layers, batch_size, 2, page_size, kv_heads, head_dim])
    ring_slots = 4
    hbm_staging_ring = torch.empty(
        (ring_slots, num_layers, batch_size, 2, page_size, kv_heads_per_tp, head_dim),
        device=device,
        dtype=dtype,
    )
    # Contiguous Pinned Host DRAM Ring matching hbm_staging_ring layout 1-to-1 for zero-stride direct SDMA!
    pinned_contig_ring = torch.empty(
        (ring_slots, num_layers, batch_size, 2, page_size, kv_heads_per_tp, head_dim),
        dtype=dtype,
        pin_memory=True,
    )
    # Naive non-contiguous Pinned Host buffer [ring_pages, num_layers, ...]
    pinned_noncontig = torch.empty(
        (batch_size * 4, num_layers, 2, page_size, kv_heads_per_tp, head_dim),
        dtype=dtype,
        pin_memory=True,
    )
    l3_pool_dram = torch.empty_like(pinned_contig_ring, pin_memory=False)

    side_stream = torch.npu.Stream(device=device)
    compute_stream = torch.npu.current_stream(device=device)

    def one_decode_compute_step(step_idx: int):
        x = hidden
        base_p = (step_idx // page_size) * batch_size
        slot_in_page = step_idx % page_size
        for l in range(num_layers):
            qkv = torch.matmul(x, w_qkv)
            kv_part = qkv[:, : 2 * kv_heads_per_tp * head_dim].view(batch_size, 2, kv_heads_per_tp, head_dim)
            kv_pool_hbm[l, base_p : base_p + batch_size, :, slot_in_page, :, :] = kv_part
            attn_out = qkv[:, : hidden_size // 2]
            x = x + torch.matmul(attn_out, w_o)
            up = torch.nn.functional.silu(torch.matmul(x, w_up))
            x = x + torch.matmul(up, w_down)
        return x

    for s in range(warmup_steps):
        _ = one_decode_compute_step(s)
    torch.npu.synchronize(device)

    results = {}

    # 1. Baseline: No Decode KV Write-Back
    step_lat_ms = []
    for s in range(num_steps):
        compute_stream.synchronize()
        t0 = time.perf_counter()
        _ = one_decode_compute_step(s)
        compute_stream.synchronize()
        step_lat_ms.append((time.perf_counter() - t0) * 1000.0)

    t0 = time.perf_counter()
    _free_meta = list(range(batch_size))
    baseline_hold_ms = (time.perf_counter() - t0) * 1000.0

    results["no_writeback"] = {
        "tpot_mean_ms": float(np.mean(step_lat_ms)),
        "tpot_p50_ms": percentile(step_lat_ms, 50),
        "tpot_p99_ms": percentile(step_lat_ms, 99),
        "tpot_max_ms": float(np.max(step_lat_ms)),
        "boundary_tpot_ms": float(np.mean([step_lat_ms[i] for i in range(page_size - 1, num_steps, page_size)])),
        "eos_hbm_hold_ms_512": baseline_hold_ms,
        "eos_hbm_hold_ms_2048": baseline_hold_ms,
        "eos_hbm_hold_ms_4096": baseline_hold_ms,
    }

    # 2. Compute-Stream Synchronous Page Write-Back
    step_lat_ms = []
    for s in range(num_steps):
        compute_stream.synchronize()
        t0 = time.perf_counter()
        _ = one_decode_compute_step(s)
        if (s + 1) % page_size == 0:
            base_p = (s // page_size) * batch_size
            contig_slice = kv_pool_hbm[:, base_p : base_p + batch_size].contiguous()
            pinned_contig_ring[0].copy_(contig_slice, non_blocking=False)
            l3_pool_dram[0].copy_(pinned_contig_ring[0])
        compute_stream.synchronize()
        step_lat_ms.append((time.perf_counter() - t0) * 1000.0)

    results["sync_compute_stream"] = {
        "tpot_mean_ms": float(np.mean(step_lat_ms)),
        "tpot_p50_ms": percentile(step_lat_ms, 50),
        "tpot_p99_ms": percentile(step_lat_ms, 99),
        "tpot_max_ms": float(np.max(step_lat_ms)),
        "boundary_tpot_ms": float(np.mean([step_lat_ms[i] for i in range(page_size - 1, num_steps, page_size)])),
    }

    # 3. Naive Non-Contiguous Slice D2H (exposes PyTorch/CANN silent sync fallback when slicing [req, layer])
    step_lat_ms = []
    ev_naive = torch.npu.Event()
    for s in range(num_steps):
        compute_stream.synchronize()
        t0 = time.perf_counter()
        _ = one_decode_compute_step(s)
        if (s + 1) % page_size == 0:
            base_p = (s // page_size) * batch_size
            ev_naive.record(compute_stream)
            with torch.npu.stream(side_stream):
                side_stream.wait_event(ev_naive)
                for l in range(num_layers):
                    pinned_noncontig[:batch_size, l].copy_(
                        kv_pool_hbm[l, base_p : base_p + batch_size], non_blocking=True
                    )
        compute_stream.synchronize()
        step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
    side_stream.synchronize()

    results["naive_noncontig_async"] = {
        "tpot_mean_ms": float(np.mean(step_lat_ms)),
        "tpot_p50_ms": percentile(step_lat_ms, 50),
        "tpot_p99_ms": percentile(step_lat_ms, 99),
        "tpot_max_ms": float(np.max(step_lat_ms)),
        "boundary_tpot_ms": float(np.mean([step_lat_ms[i] for i in range(page_size - 1, num_steps, page_size)])),
    }

    # 4. Upstream-Style Post-Decode Bulk Hold-for-Flush (HBM slots pinned until D2H + L3 backup completes)
    hold_times = {}
    for seq_tokens in [512, 2048, 4096]:
        n_page_groups = seq_tokens // page_size  # each group has batch_size pages
        torch.npu.synchronize(device)
        hold_trials = []
        for _ in range(8):
            t0 = time.perf_counter()
            for g in range(n_page_groups):
                slot = g % ring_slots
                base_p = g * batch_size
                contig_slice = kv_pool_hbm[:, base_p : base_p + batch_size].contiguous()
                pinned_contig_ring[slot].copy_(contig_slice, non_blocking=True)
                torch.npu.synchronize(device)
                l3_pool_dram[slot].copy_(pinned_contig_ring[slot])
            hold_trials.append((time.perf_counter() - t0) * 1000.0)
        hold_times[seq_tokens] = float(np.median(hold_trials))

    results["post_decode_hold_flush"] = {
        "tpot_mean_ms": results["no_writeback"]["tpot_mean_ms"],
        "tpot_p50_ms": results["no_writeback"]["tpot_p50_ms"],
        "tpot_p99_ms": results["no_writeback"]["tpot_p99_ms"],
        "eos_hbm_hold_ms_512": hold_times[512],
        "eos_hbm_hold_ms_2048": hold_times[2048],
        "eos_hbm_hold_ms_4096": hold_times[4096],
    }

    # 5. Proposed: Contiguous Coalesced HBM Micro-Staging Ring + Side-Stream Async SDMA + Zero-Hold EOS Release
    # Do NOT call global torch.npu.synchronize() between steps (which artificially stalls compute_stream waiting for side_stream);
    # synchronize ONLY compute_stream to measure genuine online token emission TPOT while side_stream overlaps across steps!
    step_lat_ms = []
    ready_events = [torch.npu.Event() for _ in range(ring_slots)]
    slot_free_events = [torch.npu.Event() for _ in range(ring_slots)]
    for ev in slot_free_events:
        ev.record(side_stream)
    side_stream.synchronize()

    ring_idx = 0
    for s in range(num_steps):
        t0 = time.perf_counter()
        _ = one_decode_compute_step(s)
        if (s + 1) % page_size == 0:
            base_p = (s // page_size) * batch_size
            slot = ring_idx % ring_slots
            ready_events[slot].record(compute_stream)
            with torch.npu.stream(side_stream):
                side_stream.wait_event(ready_events[slot])
                # Coalesce into contiguous HBM staging ring slot, then single bulk non-blocking SDMA D2H!
                hbm_staging_ring[slot].copy_(kv_pool_hbm[:, base_p : base_p + batch_size], non_blocking=True)
                pinned_contig_ring[slot].copy_(hbm_staging_ring[slot], non_blocking=True)
                slot_free_events[slot].record(side_stream)
            ring_idx += 1
        compute_stream.synchronize()
        step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
    side_stream.synchronize()

    # Measure EOS HBM Slot Hold Time under Proposed Micro-Staging Ring:
    # At EOS, all previous full 128-tok pages are ALREADY flushed; only the unaligned tail (e.g. 48 tokens = 3 x 16-tok subpages)
    # is copied into hbm_staging_ring[slot] on NPU HBM (HBM->HBM copy), immediately freeing PagedAttention HBM blocks
    # while side_stream drains hbm_staging_ring[slot] -> pinned_contig_ring[slot] asynchronously!
    tail_subpages = 48  # 3 sub-pages of 16 tokens
    hbm_tail_ring = torch.empty(
        (num_layers, batch_size, 2, tail_subpages, kv_heads_per_tp, head_dim),
        device=device,
        dtype=dtype,
    )
    pinned_tail_contig = torch.empty(
        (num_layers, batch_size, 2, tail_subpages, kv_heads_per_tp, head_dim),
        dtype=dtype,
        pin_memory=True,
    )
    # Warmup tail staging
    hbm_tail_ring.copy_(kv_pool_hbm[:, :batch_size, :, :tail_subpages], non_blocking=True)
    torch.npu.synchronize(device)

    tail_hold_trials = []
    ev_tail_staged = torch.npu.Event()
    for _ in range(20):
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        # Step A: Fast HBM->HBM copy into fixed staging ring slot so main KV pool blocks can be freed IMMEDIATELY
        hbm_tail_ring.copy_(kv_pool_hbm[:, :batch_size, :, :tail_subpages], non_blocking=True)
        ev_tail_staged.record(compute_stream)
        # Step B: Enqueue async SDMA D2H from staging ring (does NOT hold main KV pool blocks!)
        with torch.npu.stream(side_stream):
            side_stream.wait_event(ev_tail_staged)
            pinned_tail_contig.copy_(hbm_tail_ring, non_blocking=True)
        # Main KV pool blocks are safe to free as soon as ev_tail_staged completes!
        ev_tail_staged.synchronize()
        tail_hold_trials.append((time.perf_counter() - t0) * 1000.0)
        side_stream.synchronize()

    proposed_hold_ms = float(np.median(tail_hold_trials))
    results["proposed_async_micro_flush"] = {
        "tpot_mean_ms": float(np.mean(step_lat_ms)),
        "tpot_p50_ms": percentile(step_lat_ms, 50),
        "tpot_p99_ms": percentile(step_lat_ms, 99),
        "tpot_max_ms": float(np.max(step_lat_ms)),
        "boundary_tpot_ms": float(np.mean([step_lat_ms[i] for i in range(page_size - 1, num_steps, page_size)])),
        "eos_hbm_hold_ms_512": proposed_hold_ms,
        "eos_hbm_hold_ms_2048": proposed_hold_ms,
        "eos_hbm_hold_ms_4096": proposed_hold_ms,
    }

    return results


def run_granularity_bandwidth_benchmark(device_id: int = 0):
    torch.npu.set_device(device_id)
    device = torch.device(f"npu:{device_id}")
    total_tokens = 4096
    bytes_per_token = 65536  # 64 KB/token
    total_bytes = total_tokens * bytes_per_token

    src_hbm = torch.randint(0, 127, (total_tokens, bytes_per_token), device=device, dtype=torch.int8)
    dst_pinned = torch.empty((total_tokens, bytes_per_token), dtype=torch.int8, pin_memory=True)

    dst_pinned.copy_(src_hbm, non_blocking=True)
    torch.npu.synchronize(device)

    granularities = [1, 4, 8, 16, 32, 64, 128, 512]
    out = {}
    for gran in granularities:
        n_transfers = total_tokens // gran
        trials = []
        for _ in range(5):
            torch.npu.synchronize(device)
            t0 = time.perf_counter()
            for idx in range(0, total_tokens, gran):
                dst_pinned[idx : idx + gran].copy_(src_hbm[idx : idx + gran], non_blocking=True)
            torch.npu.synchronize(device)
            trials.append(time.perf_counter() - t0)
        med_s = float(np.median(trials))
        gbps = (total_bytes / 1e9) / med_s
        per_op_us = (med_s / n_transfers) * 1e6
        out[str(gran)] = {
            "granularity_tokens": gran,
            "payload_kb": (gran * bytes_per_token) / 1024.0,
            "effective_bandwidth_gbps": gbps,
            "per_transfer_us": per_op_us,
            "total_4k_tokens_ms": med_s * 1000.0,
        }
    return out


if __name__ == "__main__":
    print("Running Ascend 910C Micro-Benchmark v2 on NPU...")
    tpot_res = run_decode_tpot_and_hold_benchmark(device_id=0)
    gran_res = run_granularity_bandwidth_benchmark(device_id=0)
    summary = {
        "device_name": torch.npu.get_device_name(0),
        "tpot_and_hold": tpot_res,
        "granularity_sdma": gran_res,
    }
    print("=== JSON_RESULT_BEGIN ===")
    print(json.dumps(summary, indent=2))
    print("=== JSON_RESULT_END ===")
