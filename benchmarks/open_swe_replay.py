#!/usr/bin/env python3
"""
Closed-Loop Open-SWE-Traces v2.0 Multi-Turn PD Disaggregation Replay Benchmark.

Replays real software-engineering agent trajectories (claudecode, openhands, sweagent)
through a 2-node 1P1D SGLang PD Router (P on Node A, D on Node B) and computes:
  - Follow-up Prefix Cache Hit Rate (%)
  - Reusable Historical Context Reuse Rate (%)  [excludes brand-new tool_obs tokens]
  - Incremental Previous-Turn Decode KV Reuse Rate (%)
  - Breakdown by previous turn length: Short Tool-Call (<128 tok) vs Long Reasoning/Patch (>=128 tok)
  - Streaming TTFT (Mean / P50 / P90 / P99), TPOT (Mean / P50 / P99), Session E2E & Throughput
"""
import argparse
import asyncio
import json
import time
import uuid
import aiohttp
import numpy as np


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=np.float64), p))


async def send_streaming_generate(
    session: aiohttp.ClientSession,
    router_url: str,
    input_ids: list[int],
    max_new_tokens: int,
    extra_key: str,
) -> dict:
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": True,
        },
        "return_logprob": False,
        "stream": True,
        "rid": f"swe-{uuid.uuid4().hex[:12]}",
    }
    if extra_key:
        payload["extra_key"] = extra_key

    t_start = time.perf_counter()
    t_first = None
    last_obj = None
    delta_output_ids = []

    async with session.post(f"{router_url}/generate", json=payload) as resp:
        resp.raise_for_status()
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            now = time.perf_counter()
            obj = json.loads(data_str)
            last_obj = obj
            if "output_ids" in obj and isinstance(obj["output_ids"], list):
                delta_output_ids.append(obj["output_ids"])
            meta = obj.get("meta_info", {})
            if t_first is None and int(meta.get("completion_tokens", 0)) >= 1:
                t_first = now

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    meta = (last_obj or {}).get("meta_info", {})
    prompt_tokens = int(meta.get("prompt_tokens", len(input_ids)))
    cached_tokens = int(meta.get("cached_tokens", 0))
    completion_tokens = int(meta.get("completion_tokens", max_new_tokens))

    output_ids = None
    if isinstance((last_obj or {}).get("output_ids"), list) and len(last_obj["output_ids"]) == completion_tokens:
        output_ids = [int(x) for x in last_obj["output_ids"]]
    elif isinstance(meta.get("output_ids"), list) and len(meta["output_ids"]) == completion_tokens:
        output_ids = [int(x) for x in meta["output_ids"]]
    elif "output_token_logprobs" in meta and len(meta["output_token_logprobs"]) == completion_tokens:
        output_ids = [int(item[1]) for item in meta["output_token_logprobs"]]
    elif delta_output_ids:
        if len(delta_output_ids[-1]) == completion_tokens:
            output_ids = [int(x) for x in delta_output_ids[-1]]
        else:
            flat_ids = [int(x) for sub in delta_output_ids for x in sub]
            if len(flat_ids) == completion_tokens:
                output_ids = flat_ids

    ttft_ms = (t_first - t_start) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    tpot_ms = (
        ((t_end - t_first) * 1000.0) / max(1, completion_tokens - 1)
        if completion_tokens > 1
        else 0.0
    )

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "recomputed_tokens": max(0, prompt_tokens - cached_tokens),
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "output_ids": output_ids,
        "exact_output_ids": output_ids is not None,
        "text": (last_obj or {}).get("text", ""),
    }


async def replay_trajectory(
    session: aiohttp.ClientSession,
    router_url: str,
    tokenizer,
    run_uid: str,
    session_salt8: str,
    traj_idx: int,
    traj: dict,
    max_turns: int,
    inter_turn_sleep_s: float,
    sem: asyncio.Semaphore | None,
    max_init_tokens: int = 1536,
    max_obs_tokens: int = 480,
) -> dict:
    # Pre-tokenize init prompt and ALL tool observations before timed loop so tight-loop
    # inter-turn dispatch achieves true <1 ms gap (no tokenizer CPU jitter between turns!).
    # Prepend 6 exact integer token IDs directly onto init_ids (bypassing multi-digit BPE
    # merging variability across tokenizers such as GLM-5.2 vs Qwen2.5) so Pass-1 and Pass-2
    # always have 100% identical prompt shapes while keeping prefix hashes completely disjoint.
    base_init_ids = tokenizer.encode(
        f"[session:{traj_idx:02d}]\n" + traj["init_prompt_text"],
        add_special_tokens=False,
    )
    salt_int = int(session_salt8)
    salt_prefix_ids = [
        2000 + ((salt_int + traj_idx * 97) % 10000),
        12000 + (((salt_int // 10) + traj_idx * 131) % 10000),
        22000 + (((salt_int // 100) + traj_idx * 193) % 10000),
        32000 + (((salt_int // 1000) + traj_idx * 257) % 10000),
        42000 + (((salt_int // 10000) + traj_idx * 313) % 10000),
        52000 + (((salt_int // 100000) + traj_idx * 389) % 10000),
    ]
    init_ids = salt_prefix_ids + base_init_ids
    if len(init_ids) > max_init_tokens:
        init_ids = init_ids[:max_init_tokens]

    turns = traj["turns"][:max_turns]
    pretok_obs: list[list[int]] = []
    for t_cfg in turns:
        obs_text = t_cfg.get("tool_obs_text") or ""
        obs_ids = tokenizer.encode("\n" + obs_text + "\n", add_special_tokens=False) if obs_text else []
        if len(obs_ids) > max_obs_tokens:
            obs_ids = obs_ids[:max_obs_tokens]
        pretok_obs.append(obs_ids)

    extra_key = f"{run_uid}-traj-{traj_idx}"
    history_ids = list(init_ids)
    records = []
    prev_decode_len = 0
    prev_prompt_len = 0
    new_obs_len = 0
    prev_end_ts = None

    for t_i, t_cfg in enumerate(turns):
        target_dec = int(t_cfg["target_decode_tokens"])
        inter_turn_gap_ms = 0.0
        if sem is not None:
            async with sem:
                if prev_end_ts is not None:
                    inter_turn_gap_ms = (time.perf_counter() - prev_end_ts) * 1000.0
                res = await send_streaming_generate(
                    session, router_url, history_ids, target_dec, extra_key
                )
        else:
            if prev_end_ts is not None:
                inter_turn_gap_ms = (time.perf_counter() - prev_end_ts) * 1000.0
            res = await send_streaming_generate(
                session, router_url, history_ids, target_dec, extra_key
            )
        prev_end_ts = time.perf_counter()

        out_ids = res["output_ids"]
        if out_ids is None:
            out_ids = tokenizer.encode(res["text"], add_special_tokens=False)
            if len(out_ids) > target_dec:
                out_ids = out_ids[:target_dec]
            elif len(out_ids) < target_dec:
                out_ids = out_ids + [1500 + ((t_i * 31 + k) % 10000) for k in range(target_dec - len(out_ids))]

        reusable_history_tokens = prev_prompt_len + prev_decode_len if t_i > 0 else 0
        rec = {
            "traj_idx": traj_idx,
            "split": traj["split"],
            "repo": traj["repo"],
            "turn": t_i + 1,
            "actual_inter_turn_ms": round(inter_turn_gap_ms, 2),
            "prompt_tokens": res["prompt_tokens"],
            "reusable_history_tokens": reusable_history_tokens,
            "new_tool_obs_tokens": new_obs_len,
            "prev_decode_tokens": prev_decode_len,
            "cached_tokens": res["cached_tokens"],
            "recomputed_tokens": res["recomputed_tokens"],
            "redundant_recomputed_tokens": max(0, reusable_history_tokens - res["cached_tokens"]) if t_i > 0 else 0,
            "completion_tokens": res["completion_tokens"],
            "ttft_ms": res["ttft_ms"],
            "tpot_ms": res["tpot_ms"],
            "e2e_ms": res["e2e_ms"],
            "exact_output_ids": res["exact_output_ids"],
        }
        records.append(rec)

        prev_prompt_len = len(history_ids)
        prev_decode_len = len(out_ids)

        if t_i + 1 < len(turns):
            obs_ids = pretok_obs[t_i]
            new_obs_len = len(obs_ids)
            history_ids = history_ids + list(out_ids) + obs_ids
            if inter_turn_sleep_s > 0:
                await asyncio.sleep(inter_turn_sleep_s)

    return {
        "traj_idx": traj_idx,
        "split": traj["split"],
        "repo": traj["repo"],
        "session_e2e_s": sum(r["e2e_ms"] for r in records) / 1000.0,
        "turns": records,
    }


def aggregate_turns(turns: list[dict]) -> dict:
    if not turns:
        return {}
    tot_prompt = sum(t["prompt_tokens"] for t in turns)
    tot_reusable = sum(t["reusable_history_tokens"] for t in turns)
    tot_cached = sum(t["cached_tokens"] for t in turns)
    tot_recomp = sum(t["recomputed_tokens"] for t in turns)
    tot_redundant = sum(t["redundant_recomputed_tokens"] for t in turns)
    tot_comp = sum(t["completion_tokens"] for t in turns)
    ttfts = [t["ttft_ms"] for t in turns]
    tpots = [t["tpot_ms"] for t in turns if t["tpot_ms"] > 0]

    return {
        "num_turns": len(turns),
        "total_prompt_tokens": tot_prompt,
        "total_reusable_history_tokens": tot_reusable,
        "total_cached_tokens": tot_cached,
        "total_recomputed_tokens": tot_recomp,
        "total_redundant_recomputed_tokens": tot_redundant,
        "total_completion_tokens": tot_comp,
        "prefix_hit_rate_pct": round(100.0 * tot_cached / max(1, tot_prompt), 2),
        "reusable_history_hit_rate_pct": round(100.0 * min(tot_cached, tot_reusable) / max(1, tot_reusable), 2) if tot_reusable > 0 else 0.0,
        "ttft_mean_ms": round(float(np.mean(ttfts)), 2),
        "ttft_p50_ms": round(pct(ttfts, 50), 2),
        "ttft_p90_ms": round(pct(ttfts, 90), 2),
        "ttft_p99_ms": round(pct(ttfts, 99), 2),
        "tpot_mean_ms": round(float(np.mean(tpots)), 2) if tpots else 0.0,
        "tpot_p50_ms": round(pct(tpots, 50), 2) if tpots else 0.0,
        "tpot_p99_ms": round(pct(tpots, 99), 2) if tpots else 0.0,
    }


async def main_async(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    bench = json.loads(open(args.dataset_path, encoding="utf-8").read())
    all_trajs = bench["trajectories"]
    # Round-robin across splits (claudecode, openhands, sweagent) so any subset is balanced
    by_sp = {}
    for tr in all_trajs:
        by_sp.setdefault(tr["split"], []).append(tr)
    ordered = []
    max_len = max((len(v) for v in by_sp.values()), default=0)
    for k in range(max_len):
        for sp in sorted(by_sp.keys()):
            if k < len(by_sp[sp]):
                ordered.append(by_sp[sp][k])
    trajs = ordered[: args.num_trajectories]
    run_uid = f"{args.label}-{uuid.uuid4().hex[:6]}"
    session_salt8 = f"{uuid.uuid4().int % 100000000:08d}"

    timeout = aiohttp.ClientTimeout(total=900)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Warmup Ascend CANN/ATB kernels across representative sequence lengths & multi-turn extend shapes.
        # Uses disjoint synthetic token IDs and distinct warmup extra_keys so zero prefix cache leaks into timed runs.
        if args.skip_warmup:
            pass
        elif args.steady_state_warmup:
            async def _warm_stream(w_idx: int):
                w_key = f"sswarm-{run_uid}-{w_idx}"
                base = [1000 + ((w_idx * 131 + k) % 15000) for k in range(512 + (w_idx % 4) * 256)]
                hist = list(base)
                for step_out, step_obs in [(80, 480), (140, 440), (64, 380), (200, 120)]:
                    r = await send_streaming_generate(session, args.router_url, hist, step_out, w_key)
                    oids = r["output_ids"] or [3000 + k for k in range(step_out)]
                    obs = [18000 + ((w_idx * 97 + step_obs + k) % 12000) for k in range(step_obs)]
                    hist = hist + list(oids) + obs

            n_warm = min(max(4, args.concurrency), 8)
            await asyncio.gather(*[_warm_stream(i) for i in range(n_warm)])
            await asyncio.sleep(0.4)
            if args.dram_clear_host:
                import socket as _sock, struct as _struct
                try:
                    with _sock.create_connection((args.dram_clear_host, args.dram_clear_port), timeout=5.0) as cs:
                        cs.sendall(_struct.Struct("!BII").pack(6, 0, 0))
                        _ = cs.recv(1)
                except OSError:
                    pass
            await asyncio.sleep(0.2)
        else:
            for w_idx, (w_in, w_out) in enumerate([(256, 140), (768, 32), (1536, 32)]):
                w_tokens = [2000 + ((w_idx * 997 + k) % 20000) for k in range(w_in)]
                _ = await send_streaming_generate(
                    session, args.router_url, w_tokens, w_out, f"warmup-{run_uid}-{w_idx}"
                )
            await asyncio.sleep(0.3)

        sem = None if args.concurrency >= len(trajs) else asyncio.Semaphore(args.concurrency)
        t0 = time.perf_counter()
        sessions_out = await asyncio.gather(
            *[
                replay_trajectory(
                    session,
                    args.router_url,
                    tokenizer,
                    run_uid,
                    session_salt8,
                    i,
                    tr,
                    max_turns=args.max_turns,
                    inter_turn_sleep_s=args.inter_turn_ms / 1000.0,
                    sem=sem,
                    max_init_tokens=args.max_init_tokens,
                    max_obs_tokens=args.max_obs_tokens,
                )
                for i, tr in enumerate(trajs)
            ]
        )
        wall_s = time.perf_counter() - t0

    all_turns = [t for s in sessions_out for t in s["turns"]]
    followup_turns = [t for t in all_turns if t["turn"] >= 2]
    after_short = [t for t in followup_turns if t["prev_decode_tokens"] < 128]
    after_long = [t for t in followup_turns if t["prev_decode_tokens"] >= 128]

    by_split = {}
    for sp in sorted({s["split"] for s in sessions_out}):
        sp_turns = [t for t in followup_turns if t["split"] == sp]
        by_split[sp] = aggregate_turns(sp_turns)

    total_output_tokens = sum(t["completion_tokens"] for t in all_turns)
    total_prompt_tokens = sum(t["prompt_tokens"] for t in all_turns)

    summary = {
        "label": args.label,
        "dataset": "nvidia/Open-SWE-Traces (v2.0)",
        "num_trajectories": len(sessions_out),
        "max_turns": args.max_turns,
        "concurrency": args.concurrency,
        "inter_turn_ms": args.inter_turn_ms,
        "exact_output_ids_turns": sum(1 for t in all_turns if t.get("exact_output_ids")),
        "wall_time_s": round(wall_s, 2),
        "mean_session_e2e_s": round(float(np.mean([s["session_e2e_s"] for s in sessions_out])), 2),
        "aggregate_output_tok_s": round(total_output_tokens / max(0.001, wall_s), 2),
        "aggregate_total_tok_s": round((total_output_tokens + total_prompt_tokens) / max(0.001, wall_s), 2),
        "all_turns": aggregate_turns(all_turns),
        "followup_turns": aggregate_turns(followup_turns),
        "after_short_decode_lt128": aggregate_turns(after_short),
        "after_long_decode_ge128": aggregate_turns(after_long),
        "by_split": by_split,
        "sample_trajectory_0": sessions_out[0]["turns"] if sessions_out else [],
    }

    print("=== OPEN_SWE_JSON_BEGIN ===")
    print(json.dumps(summary, indent=2))
    print("=== OPEN_SWE_JSON_END ===")
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--router-url", type=str, default="http://10.120.72.23:16688")
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--dataset-path", type=str, required=True)
    ap.add_argument("--num-trajectories", type=int, default=6)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--inter-turn-ms", type=float, default=0.0)
    ap.add_argument("--max-init-tokens", type=int, default=1536)
    ap.add_argument("--max-obs-tokens", type=int, default=480)
    ap.add_argument("--skip-warmup", action="store_true")
    ap.add_argument("--steady-state-warmup", action="store_true")
    ap.add_argument("--dram-clear-host", type=str, default="")
    ap.add_argument("--dram-clear-port", type=int, default=25880)
    ap.add_argument("--output-json", type=str, default="")
    asyncio.run(main_async(ap.parse_args()))
