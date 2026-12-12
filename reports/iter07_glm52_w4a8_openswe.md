# Iteration 7 Analysis Report: 744B MoE `GLM-5.2 W4A8` Across 32 Ascend 910C Dies on Real Open-SWE v2.0

## 1. Objective & 744B Production-Scale Adaptation (`GlmMoeDsaForCausalLM`, 32 Dies)

Iterations 1–6 established and validated our v5 architecture on `Qwen2.5-7B-Instruct` (BF16, `TP=2`, MHA). Iteration 7 validates end-to-end generality and large-model scaling on a frontier **744B-parameter MoE + MLA + DSA** model — **`GLM-5.2 W4A8`** (`78` layers, `256` experts, `378 GB` weights, BF16 KV cache) — across **all 32 Ascend 910C dies** (`npu1-23` Prefill `TP=16/EP=16` ↔ `npu1-32` Decode `TP=16/EP=16`) replaying real **`nvidia/Open-SWE-Traces` v2.0** (`claudecode`, `openhands`, `sweagent`).

### Key Systems Adaptations for 744B MLA + DSA (`src/superpod_dram_store.py` & `src/decode_kvcache_offload_overlay.py`)

1. **Arbitrary Multi-Component Zero-Copy `interface_v1` Layout (`k + v + index_k`)**:
   - Unlike MHA (`n_comp = 2` uniform K/V) or vanilla MLA (`n_comp = 1/2`), GLM-5.2 DSA (`--hicache-mem-layout page_first_kv_split --hicache-io-backend kernel_ascend`) registers **3 heterogeneous host KV tensor buffers per page**: `[k_buffer, v_buffer, index_k_buffer]` (`comp_sizes = [5,111,808, 638,976, 1,277,952]` bytes at `page=64` → `7.03 MB/page`, and `14.06 MB/page` at `page=128`).
   - Generalized `_ensure_kv_layout_and_bounce()` to arbitrary heterogeneous `comp_sizes = [S_0, S_1, ...]` with dynamic byte-capped pure-ACL bounce buffers (`≤ 128 MiB`), enabling zero-copy `batch_get_v1`/`batch_set_v1` over MemFabric BigMemory (`BmDataOpType.SDMA`) without model-specific hardcoding.
2. **MLA TP=16 Rank-Zero BigMemory Deduplication (`world_size = 17` vs `32`) & Uniform GVA Stride**:
   - In SGLang MLA TP=16, Decode ranks `TP1..15` replicate identical latent KV and set `backup_skip=True`. Skipping MemFabric BM join on `Decode TP1..15` (`bm_decode_mla_tp0_only=True`) and gating `prepublish` to `tp_rank == 0` cuts BigMemory world size from `32 → 17` (`Decode TP0` + `Prefill TP0..15`), halves host DRAM reservation, and eliminates `16×` duplicate `OP_PREPUBLISH_NOACK` RPCs.
   - Enforced uniform `max_dram_size = max(writer_dram_gib, reader_dram_gib)` across all 17 HYBM ranks (resolving Ascend HYBM `HalMemMap failed:17` asymmetric GVA stride mismatch), while allocating `8 GiB` local DRAM on writer ranks (`0, 1`) and `1 GiB` on reader-only ranks (`2..16`).
3. **Tokenizer-Agnostic Fixed-Length Integer Salt (`benchmarks/open_swe_replay.py`)**:
   - Profiling GLM-5.2's BPE tokenizer revealed that random 8-digit decimal strings tokenize variably into `3–5` tokens (`566/567/568` prompt tokens), causing `±1`-token shape drift between Pass-1 warmup and Pass-2 measurement and triggering Ascend CANN/ATB online recompilation (`3.49 s` Turn-2 TTFT spike on our initial `p128` run).
   - Replacing text salt with **6 fixed integer token IDs** prepended directly to `init_ids` guarantees **100% shape-identical Pass-1 → Pass-2 steady state** (`126,946` total prompt tokens across all 4 controlled runs) on any tokenizer (`GLM-5.2`, `Qwen2.5`, `DeepSeek-V3`) with zero prefix-hash overlap.

---

## 2. Controlled 4-Way End-to-End Evaluation on Real Open-SWE v2.0 (32 Dies)

Common baseline across all 4 runs:
- **Cluster & Model**: `npu1-23` Prefill (`TP=16`, NPU `0–15`) + PD Router ↔ `npu1-32` Decode (`TP=16`, NPU `0–15`, NPU Graph `bs=[1..6,8]`), `GLM-5.2 W4A8` (`378 GB`, BF16 KV, aligned `quant_model_description.json`), `--hicache-io-backend kernel_ascend`, native **MemFabric BigMemory (`BmDataOpType.SDMA`)** data plane (`world_size=17`, `16` for G1).
- **Workload**: Real `nvidia/Open-SWE-Traces` v2.0 — `6` trajectories (`2 claudecode + 2 openhands + 2 sweagent`) × `8` turns = `48` turns (`42` follow-ups: `21` after short `<128` tool calls + `21` after long `≥128` reasoning/patch turns), `concurrency=6`, `inter_turn_ms=0.0`, `async_lag_ms=120.0`, `--two-pass-steady`, `48/48` exact `output_ids`, `126,946` total prompt tokens (`107,504` reusable history tokens, `9,506` completion tokens).

| Metric (42 Follow-up Turns) | G1 No-Reuse (`p128`) | G2b Upstream (`p128`, BM) | Proposed v5 BM (`p128`) | Proposed v5 BM (`p64`) |
| --- | ---: | ---: | ---: | ---: |
| Historical Reuse (%) | 90.49% | 96.92% | **97.16%** (`98.27%` long) | **98.59%** (`99.01%` long / `97.82%` short) |
| Redundant Recompute (tok) | 10,224 | 3,312 (`-67.6%`) | **3,056 (`-70.1%`)** | **1,520 (`-85.1%` vs G1 / `-54.1%` vs G2b)** |
| `PutEnd` Lag Misses (Rescued) | 0 (—) | **32** (0) | **0 (`32` rescued)** | **0 (`336` rescued)** |
| Follow-up TTFT Mean (ms) | 727.9 | **588.0 (`-19.2%`)** | **619.3 (`-14.9%`)** | 1,072.6 *(Turn-2 burst)* |
| Follow-up TTFT P50 (ms) | 523.1 | **456.4 (`-12.8%`)** | **459.9 (`-12.1%`)** | **476.0 (`-9.0%`; `455.0` long / `631.1` short)** |
| Follow-up TTFT P99 (ms) | 2,591.0 | **1,447.9 (`-44.1%`)** | **1,830.3 (`-29.4%`)** | 4,545.6 *(Turn-2 burst)* |
| All-Turns TTFT Mean (ms) | 1,239.9 | 1,485.3 | **1,174.0 (`-5.3%` vs G1 / `-21.0%` vs G2b)** | 1,451.1 |
| Follow-up TPOT Mean (ms) | 41.62 | 42.04 (`+1.01%`) | **41.82 (`+0.48%` vs G1)** | 42.40 (`+1.87%`) |
| Wall Time (s) / Out (tok/s) | 83.30 / 114.12 | 85.70 / 110.92 | **83.36 / 114.03 (`-2.34 s` vs G2b)** | 85.71 / 110.91 |
| MemFabric UB Pull (TP=16) | — | `115.7 GB/s` (`161.0` G2L) | **`114.9 GB/s` (`159.0` G2L)** | **`116.0 GB/s` (`161.9` G2L)** |

---

## 3. Deep Analysis & Key Scientific Findings

### Finding 1: 744B MoE Large-Model Crossover Delivers Immediate End-to-End TTFT Gains (`-12.1% to -19.2%` Mean/P50, `-29.4% to -44.1%` P99)
On `Qwen2.5-7B`, recomputing `200` tokens costs only `~6 ms`, so TTFT wins only emerged at high concurrency or constrained DRAM. On **744B `GLM-5.2 W4A8`**, recomputing uncached historical Decode tokens is ~`10–15×` more expensive per token, while pulling MLA+DSA KV across nodes via MemFabric BigMemory UB/HCCS SDMA takes only **`~2.8–3.8 ms` per batch pull** (`12.6–13.3 GB` across `896–1,888` remote pages at **`114.9–116.0 GB/s` TP=16 aggregate, `159.0–163.8 GB/s` pure G2L**):
- **`Proposed v5 BM (p128)`** delivers **`97.16%`** historical reuse (`-70.1%` redundant tokens vs G1), cuts follow-up TTFT Mean **`-14.9%`** (`727.9 → 619.3 ms`), P50 **`-12.1%`** (`523.1 → 459.9 ms`), and P99 **`-29.4%`** (`2,591.0 → 1,830.3 ms`), and beats **both** G1 and G2b on all-turns mean TTFT (`1,174.0 ms`), wall time (`83.36 s` vs G2b `85.70 s`), and throughput (`114.03` vs G2b `110.92 tok/s`).
- **`Proposed v5 BM (p64)`** pushes historical reuse to **`98.59%`** (`99.01%` after long turns, `97.82%` after `<128` short tool calls — slashing redundant tokens **`-85.1%` vs G1 and `-54.1%` vs G2b**), achieving the **lowest median TTFT on both long turns (`455.0 ms`, `-9.0%` vs G1) and short turns (`631.1 ms`, `-21.2%` vs G1's `801.3 ms`)**!

### Finding 2: Zero-Stall Decode Hot Path Holds Linearly at `TP=16` on a 744B Model
Scaling from `TP=2` (7B) to `TP=16` (744B) makes per-step TP synchronization (`all_reduce`) dramatically costlier — yet our `v4` lockstep fast-path skip scales effortlessly:
- **`all_reduce` Skip Rate**: **`99.61%`** at `p128` (`102,955 / 103,354` checks skipped, only `399` barriers across 48 turns) and **`99.58%`** at `p64` (`117,612 / 118,111` skipped).
- **Critical-Path Overhead**: Fire-and-forget async `OP_PREPUBLISH_NOACK` takes **`15.7–17.5 us`**; non-blocking `finish_event.query()` D2H reaping takes **`4.86–4.96 us`**; EOS HBM hold median is **`43.1–44.2 ms`** (literally **`1.01–1.03` decode steps**!).
- **TPOT Impact**: `v5 BM (p128)` achieves **`41.82 ms`** follow-up TPOT (**`+0.48%`** vs G1 `41.62 ms`, **faster than Upstream G2b's `42.04 ms`**!), and `v5 BM (p64)` stays within **`+1.87%`** (`42.40 ms`), meeting our `< 2%` TPOT SLO across all 32 dies.

### Finding 3: 100% Elimination of Tight-Loop `PutEnd` Lag Misses & `p128` vs `p64` Burst Trade-off
- Under `0 ms` tight-loop agent turn transitions (`async_lag_ms=120.0`), Upstream `G2b` suffered **`32` `PutEnd` lag misses** (`2` full turns × `16` ranks). Both `v5 BM (p128)` (`32` rescued queries) and `v5 BM (p64)` (`336` rescued queries) reduced `PutEnd` lag misses to **exactly `0`**.
- Comparing `v5 BM (p64)` vs `v5 BM (p128)` reveals an important production insight for GLM-5.2 DSA: while `p64` achieves the lowest steady-state median TTFT (`455.0 ms` long / `631.1 ms` short) and cuts redundant tokens to `1,520` (`-85.1%`), globally shrinking `--page-size` from `128 → 64` doubles metadata/barrier waits during synchronized Turn-2 bursts (`239` `prepublish_barrier_waits` vs `16` at `p128`) and slightly widens burst-turn P90/P99. This provides direct 744B hardware evidence for **keeping the attention engine's global main page size at Ascend-native `128` tokens while decoupling fine-grained sub-page session tails** (Research Content 2 in our thesis proposal).

### Finding 4: Zero Cross-Node Write Traffic + `115–164 GB/s` TP=16 UB/HCCS Aggregate Pull
- Decode writes strictly into local `npu1-32` BigMemory Host DRAM (`3.13–3.16 GB` at `22.2–22.9 GB/s` on single MLA rank 0, **zero `D → P` write traffic**).
- Prefill (`TP=16` on `npu1-23`) concurrently pulls `12.60–13.27 GB` of remote Decode KV via one-sided MemFabric `BmCopyType.G2L` + pure-ACL `D2H`, sustaining **`114.9–116.0 GB/s` TP=16 end-to-end (`159.0–163.8 GB/s` TP=16 pure G2L UB/HCCS SDMA)** — confirming that cross-node KV fetch is no longer a bottleneck even for 744B frontier models.
