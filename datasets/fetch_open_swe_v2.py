#!/usr/bin/env python3
"""
Fetches genuine multi-turn software-engineering agent trajectories from
HuggingFace `nvidia/Open-SWE-Traces` (config=v2.0: claudecode, openhands, sweagent)
and converts them into a reproducible multi-turn closed-loop replay benchmark.

Each trajectory preserves the authentic Open-SWE v2.0 message sequence:
  - System + initial user issue prompt
  - For each agent turn t:
      * target_output_tokens: authentic length of assistant reasoning + tool_call / patch
      * tool_observation_text: authentic tool output appended before turn t+1
      * think_time_ms: realistic agent tool execution latency (e.g. 0-30ms for fast file/grep ops)
"""
import argparse
import json
import os
import urllib.request
from pathlib import Path


def fetch_split_rows(split: str, offset: int = 0, length: int = 6) -> list[dict]:
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset=nvidia/Open-SWE-Traces&config=v2.0&split={split}&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "prefill-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [r["row"] for r in payload.get("rows", [])]


def format_assistant_msg(msg: dict) -> str:
    parts = []
    rc = msg.get("reasoning_content") or ""
    if rc:
        parts.append(f"<think>\n{rc}\n</think>")
    content = msg.get("content") or ""
    if content:
        parts.append(str(content))
    tcs = msg.get("tool_calls") or []
    for tc in tcs:
        if isinstance(tc, dict):
            fn = tc.get("function") or {}
            name = fn.get("name") or tc.get("name") or "tool"
            args = fn.get("arguments") or tc.get("arguments") or ""
            parts.append(f"<tool_call>{name}({args})</tool_call>")
        else:
            parts.append(f"<tool_call>{tc}</tool_call>")
    return "\n".join(parts).strip()


def approx_tokens(text: str) -> int:
    # Conservative BPE char-to-token estimate (~3.6 chars/token for code+English);
    # exact tokenization is performed by Qwen2.5-7B-Instruct AutoTokenizer on the cluster.
    return max(1, int(round(len(text) / 3.6)))


def extract_trajectory(row: dict, split: str, max_turns: int = 10, max_tool_chars: int = 1800, max_init_chars: int = 4500) -> dict | None:
    msgs = row.get("messages") or []
    init_parts = []
    turns = []

    i = 0
    while i < len(msgs) and msgs[i].get("role") in ("system", "user"):
        role = msgs[i]["role"]
        txt = str(msgs[i].get("content") or "")
        init_parts.append(f"[{role}]\n{txt}")
        i += 1

    init_prompt = "\n\n".join(init_parts)
    if len(init_prompt) > max_init_chars:
        init_prompt = init_prompt[:max_init_chars]

    while i < len(msgs) and len(turns) < max_turns:
        if msgs[i].get("role") != "assistant":
            i += 1
            continue
        asst_text = format_assistant_msg(msgs[i])
        i += 1
        tool_obs_parts = []
        while i < len(msgs) and msgs[i].get("role") in ("tool", "user"):
            t_txt = str(msgs[i].get("content") or "")
            tool_obs_parts.append(f"[{msgs[i]['role']}]\n{t_txt}")
            i += 1
        tool_obs = "\n".join(tool_obs_parts)
        if len(tool_obs) > max_tool_chars:
            tool_obs = tool_obs[:max_tool_chars]

        asst_tok = approx_tokens(asst_text)
        # Keep realistic decode length bounds within single-node 8K context budget while preserving
        # authentic short tool-calls (<128 tok) AND long reasoning/patch turns (128..512 tok).
        capped_decode_tok = max(16, min(384, asst_tok))
        turns.append(
            {
                "turn_idx": len(turns) + 1,
                "orig_assistant_chars": len(asst_text),
                "orig_assistant_approx_tokens": asst_tok,
                "target_decode_tokens": capped_decode_tok,
                "assistant_preview": asst_text[:120],
                "tool_obs_text": tool_obs,
                "tool_obs_approx_tokens": approx_tokens(tool_obs) if tool_obs else 0,
            }
        )

    if len(turns) < 5:
        return None

    return {
        "source_dataset": "nvidia/Open-SWE-Traces",
        "config": "v2.0",
        "split": split,
        "instance_id": row.get("instance_id", ""),
        "repo": row.get("repo", ""),
        "language": row.get("language", ""),
        "trajectory_id": row.get("trajectory_id", ""),
        "init_prompt_text": init_prompt,
        "init_prompt_approx_tokens": approx_tokens(init_prompt),
        "num_turns": len(turns),
        "turns": turns,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "open_swe_v2_benchmark.json"))
    ap.add_argument("--per-split", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=10)
    args = ap.parse_args()

    trajectories = []
    for split in ["claudecode", "openhands", "sweagent"]:
        rows = fetch_split_rows(split, offset=0, length=args.per_split + 2)
        kept = 0
        for r in rows:
            traj = extract_trajectory(r, split=split, max_turns=args.max_turns)
            if traj is not None:
                trajectories.append(traj)
                kept += 1
                if kept >= args.per_split:
                    break
        print(f"Split {split}: extracted {kept} multi-turn trajectories")

    all_decode_lens = [t["target_decode_tokens"] for tr in trajectories for t in tr["turns"]]
    all_orig_lens = [t["orig_assistant_approx_tokens"] for tr in trajectories for t in tr["turns"]]
    short_lt64 = sum(1 for x in all_decode_lens if x < 64)
    short_lt128 = sum(1 for x in all_decode_lens if x < 128)
    long_ge128 = sum(1 for x in all_decode_lens if x >= 128)

    stats = {
        "num_trajectories": len(trajectories),
        "total_turns": len(all_decode_lens),
        "short_turns_lt64": short_lt64,
        "short_turns_lt128": short_lt128,
        "short_turns_lt128_pct": round(100.0 * short_lt128 / max(1, len(all_decode_lens)), 2),
        "long_turns_ge128": long_ge128,
        "mean_orig_decode_tokens": round(sum(all_orig_lens) / max(1, len(all_orig_lens)), 1),
        "mean_capped_decode_tokens": round(sum(all_decode_lens) / max(1, len(all_decode_lens)), 1),
        "min_decode_tokens": min(all_decode_lens) if all_decode_lens else 0,
        "max_decode_tokens": max(all_decode_lens) if all_decode_lens else 0,
    }
    print("Dataset Summary:", json.dumps(stats, indent=2))

    out_obj = {"stats": stats, "trajectories": trajectories}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
