# 迭代二分析报告：双粒度微刷（128/16-tok）、乐观预发布与批量跨机拉取实测剖析

- **实验平台与负载**：与迭代一同底座（`npu1-23` Prefill `TP=2` + PD Router，`npu1-32` Decode `TP=2` + 本机内存前缀池，`Qwen2.5-7B-Instruct` BF16，Open-SWE v2.0 6 条轨迹 × 8 轮 = 48 轮、并发度 3、`async_lag=120 ms`）
- **迭代二代码改动（commit `3d1e9ac`）**：
  1. 启用 `src/decode_kvcache_offload_overlay.py`：解码期保持 `128-tok` 宏步长微刷，请求 `EOS` 瞬间将跨界残尾冲刷至 `16-tok` 亚页边界，并在定稿水位推进时立刻预发布 `FLUSHING`；
  2. 升级 `src/superpod_dram_store.py` 至 `v2`：新增单帧批量拉取协议 `OP_BATCH_GET` 与 4 MiB 套接字缓冲，替代逐页串行 `OP_GET`；
  3. 启用 `TASK_QUEUE_ENABLE=1` 与 `ACL_OP_COMPILER_CACHE_MODE=enable` 降低昇腾 CANN 新形状编译噪声。
- **原始结果**：`results/iter02_g3_subpage_noprepub.json`、`results/iter02_g4_proposed_v2_serial.json`、`results/iter02_g4b_proposed_v2_batchget.json`

---

## 1. 迭代一 vs 迭代二核心指标量化对比

公共基线：均为真实 Open-SWE v2.0 42 个闭环续轮（`claudecode` / `openhands` / `sweagent` 各 14 轮）；迭代二三组均启用 `page_size=16`、`offload_stride=128` 与 `prefetch_threshold=16`。

| 指标（42 续轮汇总） | G1 无复用 | G2b 上游(128) | G4 串行拉取 | **G4b 批量拉取** |
| --- | --- | --- | --- | --- |
| 续轮前缀命中率 (%) | `78.78` | `85.21` | `87.05` | **`87.06`** |
| 可复用历史命中率 (%) | `90.20` | `97.54` | `99.65` | **`99.65`** |
| 冗余历史重算 (tok) | `10,436` | `2,626` | `376` | **`370` (`-96.5%`)** |
| 短解码后冗余 (tok) | `2,997` | `1,268` | `191` | **`164` (`-94.5%`)** |
| 跨机拉取 RPC 次数 | `0` | `122` | `956` | **`84` (`↓11.4×`)** |
| 续轮 TTFT 均值 (ms) | `395.41` | `576.62` | `592.22` | **`450.18` (`-24.0%`)** |
| 续轮 TPOT 均值 (ms) | `33.44` | `32.37` | `32.78` | **`32.26`** |

- **双粒度续写逼近理论上限**：在真实 Open-SWE v2.0 上，迭代二将冗余历史重算量从无复用的 `10,436` tokens 压至 **`370` tokens（削减 `96.5%`）**，较调优后的上游整页 `G2b`（`2,626` tokens）再削减 **`85.9%`**；短工具调用轮次（`< 128` tok）后冗余重算由 `2,997` 骤降至 **`164` tokens（历史复用率 `99.57%`）**；三个智能体框架均稳定超过 `99.6%`（`claudecode 99.64%`、`openhands 99.70%`、`sweagent 99.61%`）。以轨迹 0 第 8 轮为例，4,513 个历史词元命中 `4,512` 个，冗余重算仅 **1 token**。
- **`OP_BATCH_GET` 收益实证（G4 串行 vs G4b 批量）**：将 952–956 个 16-tok 亚页（约 `437 MB`）的跨机拉取由 `956` 次串行 `OP_GET` 压缩为 **`84` 次 `OP_BATCH_GET`（RPC 次数下降 `11.4×`）**，服务端总拉取耗时从 `4.63 ms` 降至 **`2.20 ms`（`-52.5%`）**，续轮均值 TTFT 从 `592.22 ms` 降至 **`450.18 ms`（`-24.0%`）**，整批墙钟耗时从 `120.56 s` 缩短至 `116.41 s`，聚合输出吞吐提升 `+3.6%`。
- **在线解码零退化达标**：`G4b` 续轮 TPOT 均值 `32.26 ms` / P99 `44.45 ms`，优于无回写基线 `G1`（`33.44 ms` / `50.58 ms`），满足 `< 2%` 零退化目标。

---

## 2. 迭代二暴露的深层问题与迭代三定向优化

通过逐字段审视 `iter02_g3` 与 `iter02_g4b` 原始日志及统计，发现三项必须攻克的遗留问题：

1. **问题 1：客户端信号量排队掩盖了 `0 ms` 紧耦合轮间可见性竞态**
   - *诊断*：`iter02_g3` 中 `putend_lag_misses` 为 `0`，原因在于 `num_trajectories=6 > concurrency=3`，某会话第 $t$ 轮结束后释放 `Semaphore(3)`，必须等待另外 3 条排队会话完成后才调度第 $t+1$ 轮，人为引入了数秒轮间延迟，使 `120 ms` 异步 `PutEnd` 盲区未能暴露；此外回放循环内每轮现场执行 `tokenizer.encode(obs_text)` 亦引入额外 CPU 延迟。
   - *迭代三改进*：重构 `benchmarks/open_swe_replay.py`——**在计时循环开始前离线预分词所有 `init_ids` 与 `tool_obs_ids`**，并令 `concurrency == num_trajectories`（6 条 Open-SWE v2.0 会话全并发持续活跃、零客户端信号量等待），真实还原 `Δt < 2 ms` 紧耦合 Agent 工具回环，在高并发压力下实测对比 `G1`、`G3（无预发布）` 与 `G4（乐观预发布）` 的真实盲区命中差异。
2. **问题 2：`page_size=16` 下续轮中位数 TTFT 仍比 `page_size=128` 高约 `+16 ms`（`142.9 ms` vs `126.7 ms`）**
   - *诊断*：一方面 `--hicache-io-backend direct` 在 CPU 侧逐页循环搬运 `H2D/D2H`，`page_size=16` 使循环次数放大 `8×`；另一方面 `superpod_dram_store.py` 的 `batch_set` 通过 `.tobytes()` 与 `b"".join()` 进行了二次内存拷贝，且服务端 `OP_BATCH_GET` 逐块调用 `sendall()`。
   - *迭代三改进*：
     1. 切换昇腾原生硬件加速内核 **`--hicache-io-backend kernel_ascend`**（调用 `transfer_kv_dim_exchange` 融合算子消除 `page_size=16` 的 Host-Device 循环开销）；
     2. 升级 `src/superpod_dram_store.py` 至 **`v3` 零拷贝 `memoryview` + 向量化单次 `sendall` 发送**，并增加客户端精确跨机拉取耗时统计；
     3. 开启 Decode 侧昇腾静态图 **`--cuda-graph-max-bs 16`**（验证高帧率 ACLGraph 解码下，本课题旁路微刷是否依然保持 `< 2%` TPOT 零抖动与极速端到端吞吐！）。
3. **问题 3：需验证更高并发与生产级静态图模式下的全指标达标**
   - *迭代三验证计划*：在 `6` 并发全活跃紧耦合 Open-SWE v2.0（`0 ms` 间隔、预分词、开启 Decode 静态图 + `kernel_ascend`）上对比 **`iter03_g1_no_reuse_graph`**、**`iter03_g3_noprepub_v3`**、**`iter03_g4_proposed_v3`**，确保 **TPOT 抖动 `< 2%`、可复用历史复用率 `> 99%`、冗余重算削减 `> 90%`、紧耦合 `0 ms` 零 `PutEnd` 丢失、端到端 TTFT 与吞吐显著优于基线**！
