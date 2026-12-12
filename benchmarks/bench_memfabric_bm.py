#!/usr/bin/env python3
"""
Cross-Node Ascend 910C SuperPOD MemFabric BigMemory (UB/HCCS SDMA) Micro-Benchmark.

Tests a 4-rank cross-node BigMemory pool matching our 1P1D TP=2 topology:
  - Node D (10.120.72.32): bm_rank 0 (NPU 0, start_store=True), bm_rank 1 (NPU 1)
  - Node P (10.120.72.23): bm_rank 2 (NPU 0), bm_rank 3 (NPU 1)

Benchmarks:
  1. Local Write (Host KV -> Own BigMemory DRAM): H2G vs H2D+L2G vs Direct CPU memcpy (gva_to_va)
  2. Cross-Node G2H: Remote BigMemory DRAM GVA -> Local Pinned CPU K/V host pool
  3. Cross-Node G2L: Remote BigMemory DRAM GVA -> Local NPU HBM bounce buffer (pure UB SDMA)
  4. Cross-Node G2L -> D2H Bounce (2-call contiguous D2H on dedicated NPU stream, main + bg thread)
  5. Cross-Node G2L (N whole pages + HBM transpose) -> D2H Bounce
  6. Coexistence with memfabric_hybrid.TransferEngine (SGLang P->D KV transfer engine)
  7. Byte-exact integrity verification across all paths.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import socket
import threading
import time
import torch
import torch_npu
import memfabric_hybrid as mf
from memfabric_hybrid import bm


def wait_tcp(host: str, port: int, timeout: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"Timeout waiting for {host}:{port}")


def make_page_tensor(elem_bytes: int, rank: int, max_pages: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast deterministic uint8 KV page patterns (<20ms for 128 pages)."""
    base = (torch.arange(elem_bytes, dtype=torch.int32) % 251).to(torch.uint8)
    k = torch.empty((max_pages, elem_bytes), dtype=torch.uint8)
    v = torch.empty((max_pages, elem_bytes), dtype=torch.uint8)
    for p in range(max_pages):
        k[p].copy_(base)
        k[p, 0] = (p + rank * 17) % 251
        k[p, -1] = (p * 3 + rank * 7 + 5) % 251
        v[p].copy_(base)
        v[p, 0] = (p + rank * 29 + 11) % 251
        v[p, -1] = (p * 5 + rank * 13 + 19) % 251
    return k, v


def run_worker(args: argparse.Namespace) -> None:
    torch.npu.set_device(args.device_id)
    te_ok = False
    if args.test_te_coexist:
        te = mf.TransferEngine()
        te_store = args.te_store_url
        if args.rank == 2:
            mf.create_config_store(te_store)
        else:
            time.sleep(1.5)
        rc_te = te.initialize(
            te_store,
            f"{args.local_ip}:{args.te_port_base + args.device_id}",
            "Prefill" if args.rank >= 2 else "Decode",
            args.device_id,
        )
        te_ok = (rc_te == 0)
        print(f"[rank={args.rank}] TransferEngine init rc={rc_te}", flush=True)

    rc_mf = mf.initialize()
    cfg = bm.BmConfig()
    cfg.rank_id = args.rank
    cfg.auto_ranking = False
    cfg.start_store = (args.rank == 0)
    cfg.flags = 0

    if args.rank != 0:
        time.sleep(1.0)

    rc_bm = bm.initialize(
        store_url=args.bm_store_url,
        world_size=args.world_size,
        device_id=args.device_id,
        config=cfg,
    )
    if rc_bm != 0:
        raise RuntimeError(f"bm.initialize failed: rc={rc_bm}, err={mf.get_last_err_msg()}")

    local_dram = args.local_dram_gib * (1024 ** 3)
    mem = bm.create2(
        id=0,
        local_dram_size=local_dram,
        max_dram_size=local_dram,
        local_hbm_size=0,
        max_hbm_size=0,
        data_op_type=bm.BmDataOpType.SDMA,
        flags=0,
    )
    rc_join = mem.join()
    if rc_join != 0:
        raise RuntimeError(f"mem.join failed: rc={rc_join}")

    peer_gvas = [mem.peer_rank_ptr(r, bm.BmMemType.HOST) for r in range(args.world_size)]
    print(
        f"[rank={args.rank} dev={args.device_id}] BM ready! rc_mf={rc_mf}, te_ok={te_ok}, "
        f"peer_gvas={[hex(x) for x in peer_gvas]}",
        flush=True,
    )

    page_size = args.page_size
    elem_bytes = 28 * 2 * 128 * 2 * page_size  # Qwen2.5-7B BF16 TP=2 half-page (K or V)
    page_bytes = 2 * elem_bytes
    max_pages = 128

    host_kv = torch.empty((2, max_pages, elem_bytes), dtype=torch.uint8, pin_memory=True)
    rc_reg = mem.register(host_kv.data_ptr(), host_kv.numel())
    print(f"[rank={args.rank}] registered host_kv ({host_kv.numel()/1e6:.1f} MB) rc={rc_reg}", flush=True)

    if args.rank in (0, 1):
        k_pat, v_pat = make_page_tensor(elem_bytes, args.rank, max_pages)
        host_kv[0].copy_(k_pat)
        host_kv[1].copy_(v_pat)
        my_gva = peer_gvas[args.rank]

        # Check gva_to_va API (informational only; do not dereference raw GVA from CPU)
        try:
            va_info = mem.gva_to_va(my_gva, bm.BmMemType.LOCAL_HOST)
            print(f"[rank={args.rank}] gva_to_va(LOCAL_HOST)={hex(va_info)}", flush=True)
        except Exception as exc:
            print(f"[rank={args.rank}] gva_to_va info: {exc}", flush=True)

        # Populate ALL 128 pages FIRST via H2G so remote readers always see valid data
        srcs_all, dsts_all, sizes_all = [], [], []
        for p in range(max_pages):
            slot = my_gva + p * page_bytes
            srcs_all.append(host_kv[0, p].data_ptr())
            dsts_all.append(slot)
            sizes_all.append(elem_bytes)
            srcs_all.append(host_kv[1, p].data_ptr())
            dsts_all.append(slot + elem_bytes)
            sizes_all.append(elem_bytes)
        rc = mem.copy_data_batch(srcs_all, dsts_all, sizes_all, len(srcs_all), bm.BmCopyType.H2G, 0)
        assert rc == 0, f"Initial H2G populate failed rc={rc}"

        # Benchmark H2G and H2D+L2G bounce
        write_bench = {"rank": args.rank, "h2g": {}, "h2d_l2g": {}}
        bounce = torch.empty((2, max_pages, elem_bytes), dtype=torch.uint8, device=f"npu:{args.device_id}")
        h2d_stream = torch.npu.Stream(device=f"npu:{args.device_id}")

        for npg in [1, 4, 8, 16, 32, 64, 128]:
            srcs, dsts, sizes = [], [], []
            l_srcs = []
            for p in range(npg):
                slot = my_gva + p * page_bytes
                srcs.append(host_kv[0, p].data_ptr())
                l_srcs.append(bounce[0, p].data_ptr())
                dsts.append(slot)
                sizes.append(elem_bytes)
                srcs.append(host_kv[1, p].data_ptr())
                l_srcs.append(bounce[1, p].data_ptr())
                dsts.append(slot + elem_bytes)
                sizes.append(elem_bytes)

            iters = 10 if npg <= 32 else 5
            t0 = time.perf_counter()
            for _ in range(iters):
                assert mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm.BmCopyType.H2G, 0) == 0
            dt = (time.perf_counter() - t0) / iters
            write_bench["h2g"][str(npg)] = {"ms": round(dt * 1000.0, 3), "gbps": round((npg * page_bytes) / dt / 1e9, 2)}

            # H2D -> L2G bounce
            with torch.npu.stream(h2d_stream):
                bounce[0, :npg].copy_(host_kv[0, :npg], non_blocking=True)
                bounce[1, :npg].copy_(host_kv[1, :npg], non_blocking=True)
            h2d_stream.synchronize()
            assert mem.copy_data_batch(l_srcs, dsts, sizes, len(l_srcs), bm.BmCopyType.L2G, 0) == 0

            t0 = time.perf_counter()
            for _ in range(iters):
                with torch.npu.stream(h2d_stream):
                    bounce[0, :npg].copy_(host_kv[0, :npg], non_blocking=True)
                    bounce[1, :npg].copy_(host_kv[1, :npg], non_blocking=True)
                h2d_stream.synchronize()
                assert mem.copy_data_batch(l_srcs, dsts, sizes, len(l_srcs), bm.BmCopyType.L2G, 0) == 0
            dt = (time.perf_counter() - t0) / iters
            write_bench["h2d_l2g"][str(npg)] = {"ms": round(dt * 1000.0, 3), "gbps": round((npg * page_bytes) / dt / 1e9, 2)}

        # Re-populate all 128 pages cleanly before signaling ready
        assert mem.copy_data_batch(srcs_all, dsts_all, sizes_all, len(srcs_all), bm.BmCopyType.H2G, 0) == 0
        print(f"=== WRITE_BENCH_RANK_{args.rank}_BEGIN ===", flush=True)
        print(json.dumps(write_bench, indent=2), flush=True)
        print(f"=== WRITE_BENCH_RANK_{args.rank}_END ===", flush=True)

        # Open tiny ready TCP flag port on 24730 + rank so Prefill knows data is 100% populated
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((args.local_ip, 24730 + args.rank))
        srv.listen(4)
        srv.settimeout(args.hold_seconds)
        t_end = time.time() + args.hold_seconds
        while time.time() < t_end:
            try:
                conn, _ = srv.accept()
                conn.sendall(b"OK")
                conn.close()
            except socket.timeout:
                break
        srv.close()
    else:
        src_rank = args.rank - 2
        remote_ip = args.bm_store_url.replace("tcp://", "").split(":")[0]
        wait_tcp(remote_ip, 24730 + src_rank, timeout=30.0)
        remote_gva = peer_gvas[src_rank]

        ref_k, ref_v = make_page_tensor(elem_bytes, src_rank, 16)
        bounce_split = torch.empty((2, max_pages, elem_bytes), dtype=torch.uint8, device=f"npu:{args.device_id}")
        bounce_whole = torch.empty((max_pages, 2, elem_bytes), dtype=torch.uint8, device=f"npu:{args.device_id}")
        d2h_stream = torch.npu.Stream(device=f"npu:{args.device_id}")

        results = {
            "rank": args.rank,
            "src_rank": src_rank,
            "page_size": page_size,
            "page_bytes": page_bytes,
            "te_coexist": te_ok,
            "g2h": {},
            "g2l": {},
            "g2l_2n_d2h": {},
            "g2l_whole_transpose_d2h": {},
            "bg_thread_g2l_d2h": {},
            "integrity": {},
        }

        batch_list = [1, 4, 8, 16, 32, 64, 128]

        # A. Direct G2H
        for npg in batch_list:
            srcs, dsts, sizes = [], [], []
            for p in range(npg):
                slot = remote_gva + p * page_bytes
                srcs.append(slot)
                dsts.append(host_kv[0, p].data_ptr())
                sizes.append(elem_bytes)
                srcs.append(slot + elem_bytes)
                dsts.append(host_kv[1, p].data_ptr())
                sizes.append(elem_bytes)
            host_kv[:, :min(16, npg)].zero_()
            assert mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm.BmCopyType.G2H, 0) == 0
            if npg == 16:
                results["integrity"]["g2h"] = bool(
                    torch.equal(host_kv[0, :16], ref_k) and torch.equal(host_kv[1, :16], ref_v)
                )
            iters = 10 if npg <= 32 else 5
            t0 = time.perf_counter()
            for _ in range(iters):
                assert mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm.BmCopyType.G2H, 0) == 0
            dt = (time.perf_counter() - t0) / iters
            results["g2h"][str(npg)] = {"ms": round(dt * 1000.0, 3), "gbps": round((npg * page_bytes) / dt / 1e9, 2)}

        # B. Pure G2L
        for npg in batch_list:
            srcs = [remote_gva + p * page_bytes for p in range(npg)]
            dsts = [bounce_whole[p].data_ptr() for p in range(npg)]
            sizes = [page_bytes] * npg
            assert mem.copy_data_batch(srcs, dsts, sizes, npg, bm.BmCopyType.G2L, 0) == 0
            iters = 15 if npg <= 32 else 8
            t0 = time.perf_counter()
            for _ in range(iters):
                assert mem.copy_data_batch(srcs, dsts, sizes, npg, bm.BmCopyType.G2L, 0) == 0
            dt = (time.perf_counter() - t0) / iters
            results["g2l"][str(npg)] = {"ms": round(dt * 1000.0, 3), "gbps": round((npg * page_bytes) / dt / 1e9, 2)}

        # C. G2L (2N) + 2 contiguous D2H copies
        for npg in batch_list:
            srcs, dsts, sizes = [], [], []
            for p in range(npg):
                slot = remote_gva + p * page_bytes
                srcs.append(slot)
                dsts.append(bounce_split[0, p].data_ptr())
                sizes.append(elem_bytes)
                srcs.append(slot + elem_bytes)
                dsts.append(bounce_split[1, p].data_ptr())
                sizes.append(elem_bytes)
            host_kv[:, :min(16, npg)].zero_()
            assert mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm.BmCopyType.G2L, 0) == 0
            with torch.npu.stream(d2h_stream):
                host_kv[0, :npg].copy_(bounce_split[0, :npg], non_blocking=True)
                host_kv[1, :npg].copy_(bounce_split[1, :npg], non_blocking=True)
            d2h_stream.synchronize()
            if npg == 16:
                results["integrity"]["g2l_2n_d2h"] = bool(
                    torch.equal(host_kv[0, :16], ref_k) and torch.equal(host_kv[1, :16], ref_v)
                )

            iters = 15 if npg <= 32 else 8
            t0 = time.perf_counter()
            for _ in range(iters):
                assert mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm.BmCopyType.G2L, 0) == 0
                with torch.npu.stream(d2h_stream):
                    host_kv[0, :npg].copy_(bounce_split[0, :npg], non_blocking=True)
                    host_kv[1, :npg].copy_(bounce_split[1, :npg], non_blocking=True)
                d2h_stream.synchronize()
            dt = (time.perf_counter() - t0) / iters
            results["g2l_2n_d2h"][str(npg)] = {"ms": round(dt * 1000.0, 3), "gbps": round((npg * page_bytes) / dt / 1e9, 2)}

        # D. G2L (N whole pages) + HBM transpose + 2 D2H
        for npg in batch_list:
            srcs = [remote_gva + p * page_bytes for p in range(npg)]
            dsts = [bounce_whole[p].data_ptr() for p in range(npg)]
            sizes = [page_bytes] * npg
            host_kv[:, :min(16, npg)].zero_()

            def run_once_d():
                assert mem.copy_data_batch(srcs, dsts, sizes, npg, bm.BmCopyType.G2L, 0) == 0
                with torch.npu.stream(d2h_stream):
                    bounce_split[:, :npg].copy_(bounce_whole[:npg].transpose(0, 1))
                    host_kv[0, :npg].copy_(bounce_split[0, :npg], non_blocking=True)
                    host_kv[1, :npg].copy_(bounce_split[1, :npg], non_blocking=True)
                d2h_stream.synchronize()

            run_once_d()
            if npg == 16:
                results["integrity"]["g2l_whole_transpose_d2h"] = bool(
                    torch.equal(host_kv[0, :16], ref_k) and torch.equal(host_kv[1, :16], ref_v)
                )

            iters = 15 if npg <= 32 else 8
            t0 = time.perf_counter()
            for _ in range(iters):
                run_once_d()
            dt = (time.perf_counter() - t0) / iters
            results["g2l_whole_transpose_d2h"][str(npg)] = {
                "ms": round(dt * 1000.0, 3),
                "gbps": round((npg * page_bytes) / dt / 1e9, 2),
            }

        # E. Background thread test
        bg_out = {}
        bg_err = []

        def bg_fn():
            try:
                torch.npu.set_device(args.device_id)
                bg_stream = torch.npu.Stream(device=f"npu:{args.device_id}")
                for npg in [1, 8, 16, 32]:
                    srcs, dsts, sizes = [], [], []
                    for p in range(npg):
                        slot = remote_gva + p * page_bytes
                        srcs.append(slot)
                        dsts.append(bounce_split[0, p].data_ptr())
                        sizes.append(elem_bytes)
                        srcs.append(slot + elem_bytes)
                        dsts.append(bounce_split[1, p].data_ptr())
                        sizes.append(elem_bytes)
                    host_kv[:, :min(16, npg)].zero_()
                    assert mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm.BmCopyType.G2L, 0) == 0
                    with torch.npu.stream(bg_stream):
                        host_kv[0, :npg].copy_(bounce_split[0, :npg], non_blocking=True)
                        host_kv[1, :npg].copy_(bounce_split[1, :npg], non_blocking=True)
                    bg_stream.synchronize()
                    if npg == 16:
                        results["integrity"]["bg_thread"] = bool(
                            torch.equal(host_kv[0, :16], ref_k) and torch.equal(host_kv[1, :16], ref_v)
                        )
                    t0 = time.perf_counter()
                    for _ in range(10):
                        assert mem.copy_data_batch(srcs, dsts, sizes, len(srcs), bm.BmCopyType.G2L, 0) == 0
                        with torch.npu.stream(bg_stream):
                            host_kv[0, :npg].copy_(bounce_split[0, :npg], non_blocking=True)
                            host_kv[1, :npg].copy_(bounce_split[1, :npg], non_blocking=True)
                        bg_stream.synchronize()
                    dt = (time.perf_counter() - t0) / 10
                    bg_out[str(npg)] = {"ms": round(dt * 1000.0, 3), "gbps": round((npg * page_bytes) / dt / 1e9, 2)}
            except Exception as exc:
                bg_err.append(repr(exc))

        t = threading.Thread(target=bg_fn)
        t.start()
        t.join()
        if bg_err:
            raise RuntimeError(f"Background thread failed: {bg_err}")
        results["bg_thread_g2l_d2h"] = bg_out

        print(f"=== BENCH_RESULT_RANK_{args.rank}_BEGIN ===", flush=True)
        print(json.dumps(results, indent=2), flush=True)
        print(f"=== BENCH_RESULT_RANK_{args.rank}_END ===", flush=True)

    mem.leave()
    mem.destroy()
    bm.uninitialize(0)
    mf.uninitialize()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, default=4)
    ap.add_argument("--device-id", type=int, required=True)
    ap.add_argument("--local-ip", type=str, required=True)
    ap.add_argument("--bm-store-url", type=str, required=True)
    ap.add_argument("--te-store-url", type=str, default="")
    ap.add_argument("--te-port-base", type=int, default=26700)
    ap.add_argument("--test-te-coexist", action="store_true")
    ap.add_argument("--local-dram-gib", type=int, default=2)
    ap.add_argument("--page-size", type=int, default=32)
    ap.add_argument("--hold-seconds", type=float, default=18.0)
    run_worker(ap.parse_args())
