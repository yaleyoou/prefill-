# SuperPOD PD-Disaggregated Decode-KV Prefix Reuse (`prefill-`)

Research & experimental prototype for **reusing Decode-generated KVCache as cross-phase Prefix Cache under standard Prefill-Decode (PD) disaggregation** on Ascend 910C SuperPOD clusters (`npu1-23` Prefill ↔ `npu1-32` Decode).

## Research Motivation & Targets
Under standard PD disaggregation in multi-turn closed-loop agentic workloads (e.g., **Open-SWE-Traces v2.0**), Decode nodes generate new context tokens in HBM and discard them on request completion, forcing Prefill nodes to recompute every previous turn's output on Turn $t+1$. Even when naive decode-side offloading is enabled, existing frameworks suffer from:
1. **TPOT Boundary Spikes & EOS HBM Hold-for-Flush**: Synchronous copies or uncoalesced D2H slices stall decoding, while bulk post-EOS flush locks D-side HBM slots.
2. **Cross-Phase Alignment Seams & Short-Output Evaporation**: In Open-SWE v2.0, **45.0%** of agent turns output `< 128` tokens (tool calls), causing coarse `128`-token page offload to lose both unaligned `[Prompt Tail + Decode Head]` seams and short outputs.
3. **Tight-Loop Visibility Blind Spot (`PutEnd` Lag)**: Back-to-back agent turns arriving within `0–50 ms` miss newly offloaded decode pages awaiting async directory `PutEnd` propagation.
4. **Cross-Node Pull Serialization Overhead**: Pulling fine-grained sub-pages sequentially inflates cross-node TTFT.

### Quantitative Experimental Goals
- **Online Decode Zero-Degradation**: Mean & P99 TPOT fluctuation `< 2%` vs. no-writeback baseline; EOS HBM slot hold latency `< 0.5 ms`.
- **High Historical Prefix Reuse on Open-SWE v2.0**: Reusable historical token reuse rate `> 95%`, cutting Prefill recomputation by `60%–85%+` across mixed short tool-call and long reasoning turns.
- **Zero Tight-Loop Visibility Loss**: `0` `PutEnd` lag misses at `0 ms` inter-turn interval via two-phase optimistic pre-publish (`FLUSHING → READY`).
- **Low End-to-End Multi-Turn TTFT**: Eliminate sub-page cross-node pull serialization overhead via batched pipelined transfer (`OP_BATCH_GET`).

## Experimental Iterations & Key Results (Open-SWE v2.0 on Ascend 910C 1P1D)

![Open-SWE v2.0 Iterative Progression](reports/open_swe_v2_iterations.png)

All experiments run on real 2-node Ascend 910C (`npu1-23` Prefill TP=2 + PD Router ↔ `npu1-32` Decode TP=2 + D-Local Host DRAM KV Pool) using `Qwen2.5-7B-Instruct` (BF16) and genuine `nvidia/Open-SWE-Traces` (`config=v2.0`: `claudecode`, `openhands`, `sweagent`, 45% short turns `<128` tok).

| Iteration / Config | Historical Reuse (%) | Redundant Recompute (tok) | P90 TTFT (ms) | Output Tput (tok/s) | Report |
| --- | --- | --- | --- | --- | --- |
| Iter 1 · G1 No-Decode-Reuse (Eager) | `90.20` | `10,436` | `1,736.9` | `81.8` | [iter01](reports/iter01_baseline_and_bottleneck.md) |
| Iter 1 · G2 Upstream Default (thresh=256) | `95.52` | `4,762` (`-54.4%`) | `1,770.5` | `81.4` | [iter01](reports/iter01_baseline_and_bottleneck.md) |
| Iter 2 · G4b Dual-Granularity + `OP_BATCH_GET` | `99.65` | `370` (`-96.5%`) | `1,766.1` | `81.7` | [iter02](reports/iter02_dual_granularity_prepublish.md) |
| Iter 3 · G1 No-Reuse (NPU Graph, 6-conc) | `90.16` | `10,478` | `3,191.9` | `253.7` | [iter03](reports/iter03_final_validation.md) |
| Iter 3 · G3 No-PrePublish (6-conc, 0.05ms) | `97.84` | `2,306` (52 lag misses) | `4,361.3` | `236.9` | [iter03](reports/iter03_final_validation.md) |
| **Iter 3 · G4 Proposed v3 (Full System)** | **`99.65`** | **`372` (`-96.4%`)** | **`2,093.9` (`-34.4%`)** | **`263.1` (`+3.7%`)** | **[iter03](reports/iter03_final_validation.md)** |

## Repository Structure
- `datasets/`: Open-SWE v2.0 fetcher (`fetch_open_swe_v2.py`) and curated 12-trajectory / 120-turn benchmark (`open_swe_v2_benchmark.json`).
- `src/`: Cross-node in-memory DRAM KV pool (`superpod_dram_store.py`) and Decode-side micro-flush + dual-granularity + pre-publish overlay (`decode_kvcache_offload_overlay.py`).
- `benchmarks/`: Hardware micro-benchmarks (`exp_npu_microbench.py`, `exp_crossnode_hccl.py`) and closed-loop Open-SWE v2.0 PD replay evaluator (`open_swe_replay.py`).
- `scripts/`: Remote cluster execution helper (`bhs_exec.py`, credentials via env vars only) and automated 2-node `1P1D` runner (`run_1p1d_eval.py`).
- `results/`: Raw JSON benchmark outputs for each iteration.
- `reports/`: Per-iteration quantitative analysis reports documenting findings, bottlenecks, and architectural improvements.

## Environment Variables for Cluster Execution
Never hardcode credentials. Export locally before running `scripts/run_1p1d_eval.py`:
```bash
export BHS_HOST="bhs.hkust-gz.edu.cn"
export BHS_USER="<username>"
export BHS_PASS="<password>"
export NODE_P_IP="10.120.72.23"
export NODE_D_IP="10.120.72.32"
```
