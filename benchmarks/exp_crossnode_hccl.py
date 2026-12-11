#!/usr/bin/env python3
"""
Experiment 1B: Real 2-Node Cross-Node KV Transfer & Bidirectional Contention Benchmark
Nodes: Rank 0 = npu1-23 (10.120.72.23, Prefill role), Rank 1 = npu1-32 (10.120.72.32, Decode role)
Backend: Ascend HCCL P2P over SuperPOD interconnect + Local SDMA Host DRAM Micro-Flush.
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch_npu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--master-addr", type=str, default="10.120.72.23")
    parser.add_argument("--master-port", type=int, default=29588)
    args = parser.parse_args()

    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)
    torch.npu.set_device(0)
    device = torch.device("npu:0")

    dist.init_process_group(backend="hccl", rank=args.rank, world_size=args.world_size)

    results = {"rank": args.rank, "hostname": os.uname().nodename}

    # Test 1: Cross-Node P -> D KV Transfer Bandwidth vs Payload Size (Page Granularity)
    # 64 KB/token reference: 1 tok=64KB, 16 tok=1MB, 64 tok=4MB, 128 tok=8MB, 1024 tok=64MB, 4096 tok=256MB
    payload_sizes_mb = [0.0625, 1.0, 4.0, 8.0, 64.0, 256.0]
    p2d_scaling = {}

    for mb in payload_sizes_mb:
        n_bytes = int(mb * 1024 * 1024)
        buf = torch.randint(0, 127, (n_bytes,), device=device, dtype=torch.int8)
        # Warmup
        for _ in range(4):
            if args.rank == 0:
                dist.send(buf, dst=1)
            else:
                dist.recv(buf, src=0)
        torch.npu.synchronize(device)
        dist.barrier()

        iters = 20 if mb <= 8.0 else 10
        lat_ms = []
        for _ in range(iters):
            dist.barrier()
            torch.npu.synchronize(device)
            t0 = time.perf_counter()
            if args.rank == 0:
                dist.send(buf, dst=1)
            else:
                dist.recv(buf, src=0)
            torch.npu.synchronize(device)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

        med_ms = float(np.median(lat_ms))
        gbps = (n_bytes / 1e9) / (med_ms / 1000.0)
        p2d_scaling[f"{mb}MB"] = {
            "payload_mb": mb,
            "median_ms": med_ms,
            "bandwidth_gbps": gbps,
        }

    # Test 2: Unidirectional P->D (D-Local Micro-Flush) vs Bidirectional Contention (P->D + D->P Cross-Node Write-Back)
    # Simulate 256 MB active Prompt KV handoff (P->D) while D simultaneously flushes 256 MB finished Decode KV:
    n_bytes = 256 * 1024 * 1024
    send_buf = torch.randint(0, 127, (n_bytes,), device=device, dtype=torch.int8)
    recv_buf = torch.empty((n_bytes,), device=device, dtype=torch.int8)
    pinned_local = torch.empty((n_bytes,), dtype=torch.int8, pin_memory=True)
    side_stream = torch.npu.Stream(device=device)

    # Warmup bidirectional
    ops = [
        dist.P2POp(dist.isend, send_buf, 1 - args.rank),
        dist.P2POp(dist.irecv, recv_buf, 1 - args.rank),
    ]
    reqs = dist.batch_isend_irecv(ops)
    for r in reqs:
        r.wait()
    torch.npu.synchronize(device)
    dist.barrier()

    # Case A: Unidirectional P->D only (No write-back)
    uni_trials = []
    for _ in range(10):
        dist.barrier()
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        if args.rank == 0:
            dist.send(send_buf, dst=1)
        else:
            dist.recv(recv_buf, src=0)
        torch.npu.synchronize(device)
        uni_trials.append((time.perf_counter() - t0) * 1000.0)

    # Case B: Bidirectional P->D Prompt Handoff + D->P Cross-Node Write-Back Contention
    bi_trials = []
    for _ in range(10):
        dist.barrier()
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        ops = [
            dist.P2POp(dist.isend, send_buf, 1 - args.rank),
            dist.P2POp(dist.irecv, recv_buf, 1 - args.rank),
        ]
        reqs = dist.batch_isend_irecv(ops)
        for r in reqs:
            r.wait()
        torch.npu.synchronize(device)
        bi_trials.append((time.perf_counter() - t0) * 1000.0)

    # Case C: Proposed P->D Prompt Handoff + D-Local Side-Stream SDMA Micro-Flush to D's Host DRAM (0 D->P network traffic)
    ours_trials = []
    for _ in range(10):
        dist.barrier()
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        if args.rank == 0:
            dist.send(send_buf, dst=1)
        else:
            # While receiving P->D prompt KV on HCCL stream, side_stream asynchronously stages 1 page (8 MB) to local DRAM
            with torch.npu.stream(side_stream):
                pinned_local[: 8 * 1024 * 1024].copy_(send_buf[: 8 * 1024 * 1024], non_blocking=True)
            dist.recv(recv_buf, src=0)
            side_stream.synchronize()
        torch.npu.synchronize(device)
        ours_trials.append((time.perf_counter() - t0) * 1000.0)

    results["p2d_scaling"] = p2d_scaling
    results["contention_256mb"] = {
        "unidirectional_p2d_ms": float(np.median(uni_trials)),
        "bidirectional_p2d_plus_d2p_ms": float(np.median(bi_trials)),
        "proposed_p2d_plus_d_local_microflush_ms": float(np.median(ours_trials)),
    }

    if args.rank == 0:
        print("=== EXP1B_JSON_BEGIN ===")
        print(json.dumps(results, indent=2))
        print("=== EXP1B_JSON_END ===")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
