# SuperPOD PD-Disaggregated Decode-KV Prefix Reuse (`prefill-`)

Research prototype & quantitative evaluation suite for **reusing Decode-generated KVCache as cross-phase Prefix Cache under standard Prefill-Decode (PD) disaggregation** on Ascend 910C SuperPOD nodes (`npu1-23` Prefill ↔ `npu1-32` Decode), benchmarked end-to-end on real multi-turn software-engineering agent trajectories (**`nvidia/Open-SWE-Traces` v2.0**).

## Core Architecture & Research Contributions

Under standard PD disaggregation in closed-loop multi-turn agentic workloads, Decode nodes discard newly generated KVCache upon request completion, forcing Prefill nodes to repeatedly recompute prior turns' reasoning and tool-call outputs. Our system resolves all four bottlenecks without modifying the core PD separation paradigm:

1. **Zero-Stall Asynchronous Decode Offload Hot Path (`src/decode_kvcache_offload_overlay.py` v4)**:
   - Replaces upstream SGLang's blocking `ack.finish_event.synchronize()` on in-flight D2H transfers with non-blocking `ack.finish_event.query()` reaping (`5.2–6.1 us` sync overhead, `≤ 1` decode step EOS HBM hold).
   - Eliminates `98.8%–99.7%` of unconditional per-step TP `all_reduce` barriers via a mathematically lockstep fast-path skip.
2. **Dual-Granularity Micro-Flush (`128`-tok Macro-Stride + `16`/`32`-tok EOS Sub-Page Tail)**:
   - Captures the **45.0%** of Open-SWE v2.0 turns shorter than `128` tokens (tool calls) and seamlessly coalesces unaligned `[Prefill Tail + Decode Head]` seams while profiling the Ascend 910C `block_table` `page_size` Pareto frontier (`p16 / p32 / p64 / p128`).
3. **Two-Phase Fire-and-Forget Async Pre-Publish (`FLUSHING → READY`) + Native MemFabric BigMemory UB/HCCS SDMA Data Plane (`src/superpod_dram_store.py` v5)**:
   - Offloads `OP_PREPUBLISH_NOACK` to a dedicated background thread (`12.25–14.9 us` on Decode critical path), eliminating `100%` of tight-loop `0 ms` inter-turn `PutEnd` visibility misses (`0` misses, `382–1,052` rescued queries).
   - Decouples lightweight TCP metadata (`:25880`) from native Ascend 910C SuperPOD **MemFabric BigMemory (`BmDataOpType.SDMA`)** zero-copy (`interface_v1`) data plane with **pure C++ CANN ACL async DMA** (`acl.rt.memcpy_async`, `40.2 GB/s`, zero `torch_npu` TaskQueue contention): zero cross-node write traffic (local `H2D→L2G` up to `54.5 GB/s` TP=2), one-sided cross-node `G2L` up to **`197.0 GB/s` TP=2** (`22.0–39.5 GB/s` TP=2 end-to-end pull, `31×–56×` faster than `0.71 GB/s` TCP).
4. **Cross-Node `O(1)` Prefix-Chain Ancestor-Heat Promotion + Leaf-First Eviction (`ancestor_heat`)**:
   - Prevents cross-node prefix-chain avalanche under constrained multi-tenant DRAM budgets, cutting stranded orphan pages by **`-83.3%` (`6.0×`)**, boosting historical reuse **`+13.32 pp`** over Naive Local LRU (`+7.61 pp` above bounded `G1`), and slashing median follow-up TTFT by **`-42.5%` vs TCP / `-37.8%` below bounded `G1`** (`251.5 → 156.4 ms`) over MemFabric UB/HCCS SDMA.

---

## End-to-End Experimental Progression (Iterations 0 → 7)

### 1. Frontier 744B MoE Validation (`GLM-5.2 W4A8`, 32 Ascend 910C Dies, Real Open-SWE v2.0)

![GLM-5.2 W4A8 744B 32-Die Open-SWE v2.0 Validation](reports/glm52_w4a8_openswe_iter07.png)

Full 32-die (`npu1-23` Prefill `TP=16/EP=16` ↔ `npu1-32` Decode `TP=16/EP=16`, MLA+DSA `k+v+index_k` three-tensor zero-copy `interface_v1`, NPU Graph Decode) controlled evaluation on real `nvidia/Open-SWE-Traces` v2.0 (`6` trajectories × `8` turns = `48` turns, `concurrency=6`, `inter_turn_ms=0.0`, `async_lag_ms=120.0`, shape-exact `--two-pass-steady`):
- **`Proposed v5 BM (p128)`**: **`97.16%`** historical reuse (`98.27%` long), **`-70.1%`** redundant tokens (`10,224 → 3,056`), **`0` `PutEnd` lag misses** (`32` rescued vs `32` misses in Upstream `G2b`), follow-up TTFT Mean **`619.3 ms` (`-14.9%` vs G1)** / P50 **`459.9 ms` (`-12.1%`)** / P99 **`1,830.3 ms` (`-29.4%`)**, all-turns TTFT Mean **`1,174.0 ms`** (beats both G1 `1,239.9` and G2b `1,485.3`), Decode TPOT **`41.82 ms` (`+0.48%` vs G1, faster than G2b `42.04 ms`)**, Wall **`83.36 s` (`114.03 tok/s`, `-2.34 s` faster than G2b)**, **`114.9 GB/s` TP=16 MemFabric UB pull (`159.0 GB/s` pure G2L)**, `99.61%` TP=16 `all_reduce` skip.
- **`Proposed v5 BM (p64)`**: **`98.59%`** historical reuse (`99.01%` long / `97.82%` short `<128`), **`-85.1%`** redundant tokens (`10,224 → 1,520`, `-54.1%` vs G2b), **`0` lag misses (`336` rescued)**, lowest steady-state P50 TTFT on both long (`455.0 ms`) and short (`631.1 ms`, `-21.2%` vs G1) turns, **`116.0 GB/s` TP=16 pull (`161.9 GB/s` pure G2L)**, `43.1 ms` (`1.0` step) EOS HBM hold, TPOT `+1.87%`.

### 2. Full Scale-Up, UB/HCCS Data Plane & Constrained-DRAM Progression (`Qwen2.5-7B-Instruct`, Iter 1–6)

![Open-SWE v2.0 Iterations 1-6 Progression](reports/open_swe_v2_iterations.png)

All Qwen2.5-7B evaluations run on dual Ascend 910C nodes (`npu1-23` Prefill TP=2 + SGLang PD Router ↔ `npu1-32` Decode TP=2 + D-Local Host DRAM KV Pool), BF16, and real **`nvidia/Open-SWE-Traces` (`config=v2.0`: `claudecode`, `openhands`, `sweagent`)**.

### Summary Across Iterations

| Iteration / Key Run | Scale & Mode | Historical Reuse (%) | Redundant Recompute | Decode TPOT / Key Highlight | Report |
| --- | --- | ---: | ---: | --- | --- |
| Iter 0 · HW Micro-Bench | 910C SDMA + Cross-Node HCCS | — | — | `16-tok` SDMA `41.6 GB/s`; HCCS `111.0 GB/s`; EOS hold `0.086 ms` | [iter00](results/iter00_hw_microbench.json) |
| Iter 1 · G1 No-Reuse vs G2 Default | 6 traj × 8 turns, 3-conc Eager | `90.20%` → `95.52%` | `10,436 → 4,762` | Exposed hidden `prefetch_threshold=256` & 0% gain on `<128` turns | [iter01](reports/iter01_baseline_and_bottleneck.md) |
| Iter 2 · G4b Dual-Gran + `OP_BATCH_GET` | 6 traj × 8 turns, 3-conc Eager | **`99.65%`** | **`370` (`-96.5%`)** | `11.4×` fewer pull RPCs (`956 → 84`), Mean TTFT `-24.0%` | [iter02](reports/iter02_dual_granularity_prepublish.md) |
| Iter 3 · G4 Proposed v3 (vs G1 / G3) | 6 traj × 8 turns, 6-conc Graph | **`99.65%`** | **`372` (`-96.4%`)** | `0` lag misses (vs 52 in G3), P90 TTFT `-34.4%`, `263.1 tok/s` | [iter03](reports/iter03_final_validation.md) |
| Iter 4 · v4 Hot-Path & Page Pareto | 6 traj × 8 turns, 6-conc Graph | **`99.29%` (p32) / `99.66%` (p16)** | **`760` / `366`** | `99.6%` `all_reduce` skip, `15 us` async prepub, `p64` `-0.5%` / `p32` `+1.8%` TPOT | [iter04](reports/iter04_tpot_and_ttft_optimization.md) |
| **Iter 5A · Full 12-Conc Scale-Up** | **12 traj × 10 turns (120t), 12-conc** | **`99.41%` (p32) / `99.73%` (p16)** | **`1,933` (`-93.3%`) / `877` (`-96.9%`)** | **`98.8%` skip, `14.2 us` prepub, `0` lag misses, `p32` `+2.2%` TPOT** | **[iter05](reports/iter05_scaleup_and_eviction.md)** |
| **Iter 5B · Constrained DRAM Eviction** | **120t, 16K P-HBM + 2.3GB DRAM** | **`57.00%` vs `45.84%` (LRU)** | **`-36,520` (`-20.6%` vs LRU)** | **`-80.5%` orphan pages (`1,731 → 337`), `-29.2%` P99 TTFT** | **[iter05](reports/iter05_scaleup_and_eviction.md)** |
| **Iter 6A · MemFabric UB + Pure ACL** | **120t, 12-conc, Zero-Copy `v1`** | **`99.47%` (p32) / `99.72%` (p16)** | **`1,751` (`-93.9%`) / `903` (`-96.9%`)** | **`22.0 GB/s` TP2 pull (`0.52 ms`, `31×` TCP); TTFT Mean `-37.1%`, P99 `-89.0%`** | **[iter06](reports/iter06_memfabric_ub_dataplane.md)** |
| **Iter 6B · Constrained DRAM over UB** | **120t, 16K P-HBM + 2.3GB DRAM** | **`59.16%` (`+13.32 pp` vs LRU)** | **`133,783` (`-24.7%` vs LRU)** | **`39.5 GB/s` TP2 (`94.8` G2L); P50 TTFT `156.4 ms` (`-37.8%` vs G1, `-42.5%` vs TCP)** | **[iter06](reports/iter06_memfabric_ub_dataplane.md)** |
| **Iter 7 · 744B GLM-5.2 W4A8 (32 Dies)** | **48t, 6-conc, TP=16 MLA+DSA** | **`97.16%` (p128) / `98.59%` (p64)** | **`3,056` (`-70.1%`) / `1,520` (`-85.1%`)** | **`115–162 GB/s` TP16 UB pull; `p128` TTFT `-14.9%`, TPOT `+0.48%`, `0` lag misses** | **[iter07](reports/iter07_glm52_w4a8_openswe.md)** |

---

## Repository Structure
- `datasets/`: Open-SWE v2.0 fetcher (`fetch_open_swe_v2.py`) and 12-trajectory / 120-turn benchmark (`open_swe_v2_benchmark.json`).
- `src/`: Cross-node DRAM KV pool (`superpod_dram_store.py` v5: MemFabric BigMemory UB/HCCS SDMA + pure C++ ACL async DMA, arbitrary multi-component `interface_v1` zero-copy MHA/MLA/DSA support, `OP_PREPUBLISH_NOACK`, `O(1)` `ancestor_heat` eviction) and Decode offload manager overlay (`decode_kvcache_offload_overlay.py` v4: non-blocking reap, lockstep `all_reduce` skip, MLA TP0 prepublish deduplication, telemetry).
- `benchmarks/`: Hardware micro-benchmarks (`exp_npu_microbench.py`, `exp_crossnode_hccl.py`, `bench_memfabric_bm.py`) and closed-loop Open-SWE v2.0 PD replay evaluator (`open_swe_replay.py` with tokenizer-agnostic exact integer salt IDs).
- `scripts/`: Remote bastion executor (`bhs_exec.py`, env-var credentials only), automated 2-node `1P1D` runners (`run_1p1d_eval.py` for Qwen2.5-7B and `run_glm52_1p1d_eval.py` for 744B GLM-5.2 W4A8 across 32 dies), and figure generators (`plot_iterations.py`, `plot_glm52_iter07.py`).
- `results/`: Raw JSON outputs for Iterations 0–7 (`iter00_*` through `iter07_*`).
- `reports/`: Per-iteration quantitative analysis reports (`iter01`–`iter07`) and rendered 300-DPI validation figures.

## Environment Variables for Cluster Execution
Never hardcode credentials. Export locally before running `scripts/run_1p1d_eval.py`:
```bash
export BHS_HOST="<bastion-ip-or-host>"
export BHS_USER="<username>"
export BHS_PASS="<password>"
export NODE_P_IP="10.120.72.23"
export NODE_D_IP="10.120.72.32"
export REMOTE_D_DIR="/tgm_rent_data/data/<username>/decode_prefix_exp"
```
