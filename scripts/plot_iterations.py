#!/usr/bin/env python3
"""
Generates a 300-DPI 4-panel Chinese progression & final validation figure
(reports/open_swe_v2_iterations.png) covering Iterations 1 -> 5 on real
nvidia/Open-SWE-Traces (v2.0) across dual Ascend 910C nodes (npu1-23 & npu1-32).
"""
import json
import subprocess
from pathlib import Path
import fitz
from PIL import Image, ImageChops

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"
REP = REPO / "reports"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def load(name: str) -> dict:
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


i4_g1 = load("iter04_ss_g1_no_reuse")
i4_p16 = load("iter04_ss_g4_v4_p16")
i4_p32 = load("iter04_ss_g4_v4_p32")
i4_p64 = load("iter04_ss_g4_v4_p64")

i5_g1 = load("iter05_12c_g1_no_reuse")
i5_g2b = load("iter05_12c_g2b_upstream128")
i5_p32 = load("iter05_12c_g4_v4_p32")
i5_p16 = load("iter05_12c_g4_v4_p16")

i5b_g1 = load("iter05_5b_g1_bounded")
i5b_lru = load("iter05_5b_evict_lru")
i5b_anc = load("iter05_5b_evict_ancestor_heat")

i6_p32 = load("iter06_12c_g4_v5_acl_p32")
i6_p16 = load("iter06_12c_g4_v5_acl_p16")
i6_5b = load("iter06_5b_bm_evict_ancestor_heat")
i6_mb = load("iter06_memfabric_microbench")


def panel_a_12c_redundant_stacked():
    """Panel (a): Full 12-concurrency (120 turns / 108 follow-ups) redundant recomputed tokens stacked by Short vs Long."""
    w, h = 500, 240
    ml, mr, mt, mb = 60, 20, 34, 48
    pw, ph = w - ml - mr, h - mt - mb

    items = [
        ("G1 无复用\n(page=128)", i5_g1, "#94a3b8", "#64748b"),
        ("G2b 上游调优\n(page=128,18漏中)", i5_g2b, "#fb923c", "#ea580c"),
        ("本课题 v5 UB\n(page=32 推荐)", i6_p32, "#2dd4bf", "#0d9488"),
        ("本课题 v5 UB\n(page=16 极值)", i6_p16, "#14b8a6", "#0f766e"),
    ]
    ymax = 32000.0
    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    for yv in [0, 8000, 16000, 24000, 32000]:
        yy = mt + ph * (1.0 - yv / ymax)
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-7}" y="{yy+4:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{yv//1000}K</text>')

    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<text x="15" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" fill="#1e293b" transform="rotate(-90 15 {mt+ph/2:.1f})">冗余历史重算 (Tokens)</text>')

    # Legend
    lines.append(f'<rect x="{ml+4}" y="9" width="10" height="10" rx="2" fill="#0d9488"/>')
    lines.append(f'<text x="{ml+18}" y="18" font-size="9.2" font-weight="600" fill="#334155">长推理/补丁后 (≥128 tok)</text>')
    lines.append(f'<rect x="{ml+168}" y="9" width="10" height="10" rx="2" fill="#94a3b8"/>')
    lines.append(f'<text x="{ml+182}" y="18" font-size="9.2" font-weight="600" fill="#334155">短工具调用后 (&lt;128 tok) · 顶部标复用率</text>')

    bw = 54
    step = pw / len(items)
    for idx, (lbl, dobj, c_short, c_long) in enumerate(items):
        cx = ml + (idx + 0.5) * step
        v_short = dobj["after_short_decode_lt128"]["total_redundant_recomputed_tokens"]
        v_long = dobj["after_long_decode_ge128"]["total_redundant_recomputed_tokens"]
        tot = dobj["followup_turns"]["total_redundant_recomputed_tokens"]
        reuse = dobj["followup_turns"]["reusable_history_hit_rate_pct"]

        h_long = max(2.0, (v_long / ymax) * ph)
        h_short = max(2.0, (v_short / ymax) * ph)
        y_long = mt + ph - h_long
        y_short = y_long - h_short

        lines.append(f'<rect x="{cx-bw/2:.1f}" y="{y_long:.1f}" width="{bw}" height="{h_long:.1f}" fill="{c_long}"/>')
        lines.append(f'<rect x="{cx-bw/2:.1f}" y="{y_short:.1f}" width="{bw}" height="{h_short:.1f}" rx="3" fill="{c_short}"/>')

        fw = "700" if idx >= 2 else "600"
        tcol = "#0f766e" if idx >= 2 else "#334155"
        lines.append(f'<text x="{cx:.1f}" y="{y_short-14:.1f}" text-anchor="middle" font-size="9.6" font-weight="{fw}" fill="{tcol}">{tot:,}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y_short-4:.1f}" text-anchor="middle" font-size="8.6" font-weight="{fw}" fill="{tcol}">({reuse:.2f}%)</text>')

        p0, p1 = lbl.split("\n")
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+15}" text-anchor="middle" font-size="9.2" font-weight="{fw}" fill="{tcol}">{p0}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+28}" text-anchor="middle" font-size="8.4" fill="#475569">{p1}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def panel_b_memfabric_ub_speedup():
    """Panel (b): Iter 6 Native MemFabric BigMemory UB/HCCS SDMA Bandwidth & TTFT Speedup vs v4 TCP."""
    w, h = 500, 240
    ml, mr, mt, mb = 152, 100, 28, 22
    pw = w - ml - mr

    g2l_tp2 = round(i6_mb["read_ranks"]["2"]["g2l"]["128"]["gbps"] + i6_mb["read_ranks"]["3"]["g2l"]["128"]["gbps"], 1)
    bnc_tp2 = round(i6_mb["read_ranks"]["2"]["g2l_whole_transpose_d2h"]["128"]["gbps"] + i6_mb["read_ranks"]["3"]["g2l_whole_transpose_d2h"]["128"]["gbps"], 1)
    e2e_6b = round(2.0 * i6_5b["dram_pool_stats"]["bm_get_effective_gbps"], 1)
    e2e_6a = round(2.0 * i6_p32["dram_pool_stats"]["bm_get_effective_gbps"], 1)

    rows = [
        ("v4 bond4 TCP (基线)", 0.71, "0.71 GB/s (11.3 ms/次)", "#94a3b8"),
        ("v5 12并发实测 (p32)", e2e_6a, f"{e2e_6a:.1f} GB/s (0.52 ms · 31×)", "#0284c7"),
        ("v5 受限内存实测 (TP2)", e2e_6b, f"{e2e_6b:.1f} GB/s (55.7× TCP)", "#0d9488"),
        ("BM G2L→D2H 峰值", bnc_tp2, f"{bnc_tp2:.1f} GB/s (78× TCP)", "#0f766e"),
        ("BM 纯 G2L UB 峰值", g2l_tp2, f"{g2l_tp2:.1f} GB/s (277× TCP)", "#115e59"),
    ]
    # Log-like visual scaling (sqrt) so 0.71 -> 197 GB/s all remain readable
    import math
    max_s = math.sqrt(210.0)
    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    lines.append(f'<text x="12" y="15" font-size="9.5" font-weight="700" fill="#475569">双机 Ascend 910C 跨节点 KV 拉取带宽（TP=2 聚合，平方根刻度）</text>')
    y = mt + 4
    for idx, (lbl, val, tag, col) in enumerate(rows):
        bw = max(5.0, (math.sqrt(val) / max_s) * pw)
        is_hl = idx >= 1
        fw = "700" if is_hl else "500"
        lcol = "#0f766e" if is_hl else "#475569"
        lines.append(f'<text x="{ml-8}" y="{y+13}" text-anchor="end" font-size="9.4" font-weight="{fw}" fill="{lcol}">{lbl}</text>')
        lines.append(f'<rect x="{ml}" y="{y+1}" width="{bw:.1f}" height="16" rx="3.5" fill="{col}"/>')
        lines.append(f'<text x="{ml+bw+6:.1f}" y="{y+13}" font-size="9.0" font-weight="{fw}" fill="{col}">{tag}</text>')
        y += 30

    by = 186
    lines.append(f'<rect x="12" y="{by}" width="{w-24}" height="46" rx="6" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1.2"/>')
    lines.append(f'<text x="22" y="{by+16}" font-size="9.1" font-weight="700" fill="#0f766e">v5 纯 ACL DMA 收益（p32 12并发）：TTFT 均值 187.4→117.9 ms (-37.1%)</text>')
    lines.append(f'<text x="22" y="{by+30}" font-size="9.0" font-weight="600" fill="#334155">TTFT P99 1705.9→187.1 ms (-89.0%) · 受限内存 P50 272.2→156.4 ms (-42.5%)</text>')
    lines.append(f'<text x="22" y="{by+42}" font-size="8.6" fill="#475569">零跨机写流量（本机 H2D→L2G 写入 21.7 GB/s TP2）· TransferEngine 零冲突共存</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def panel_c_decode_hotpath_telemetry():
    """Panel (c): Decode TPOT & Hot-Path Telemetry (12-concurrency steady-state + v4 overhead proof)."""
    w, h = 500, 240
    ml, mr, mt, mb = 152, 108, 28, 22
    pw = w - ml - mr

    rows = [
        ("G1 无复用 · TPOT 均值", i5_g1["followup_turns"]["tpot_mean_ms"], f'{i5_g1["followup_turns"]["tpot_mean_ms"]:.2f} ms (基准)', "#64748b"),
        ("G2b 上游128 · TPOT 均值", i5_g2b["followup_turns"]["tpot_mean_ms"], f'{i5_g2b["followup_turns"]["tpot_mean_ms"]:.2f} ms (+1.0%)', "#f97316"),
        ("本课题 v4 p32 · TPOT", i5_p32["followup_turns"]["tpot_mean_ms"], f'{i5_p32["followup_turns"]["tpot_mean_ms"]:.2f} ms (+2.2%)', "#0d9488"),
        ("本课题 v4 p16 · TPOT", i5_p16["followup_turns"]["tpot_mean_ms"], f'{i5_p16["followup_turns"]["tpot_mean_ms"]:.2f} ms (+9.4%)', "#14b8a6"),
        ("SEP", 0, "", ""),
        ("v4 p32 · TPOT P99", i5_p32["followup_turns"]["tpot_p99_ms"], f'{i5_p32["followup_turns"]["tpot_p99_ms"]:.2f} ms (基准12.69)', "#0f766e"),
    ]
    max_v = 16.0
    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    lines.append(f'<text x="12" y="15" font-size="9.6" font-weight="700" fill="#475569">12 并发稳态解码 TPOT（ms）及 v4 卸载热路径微秒级开销</text>')
    y = mt + 4
    for lbl, val, tag, col in rows:
        if lbl == "SEP":
            lines.append(f'<line x1="12" y1="{y+3}" x2="{w-12}" y2="{y+3}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>')
            y += 10
            continue
        bw = max(6.0, (val / max_v) * pw)
        is_hl = "p32" in lbl
        fw = "700" if is_hl else "500"
        lcol = "#0f766e" if is_hl else "#334155"
        lines.append(f'<text x="{ml-8}" y="{y+13}" text-anchor="end" font-size="9.5" font-weight="{fw}" fill="{lcol}">{lbl}</text>')
        lines.append(f'<rect x="{ml}" y="{y+1}" width="{bw:.1f}" height="16" rx="3.5" fill="{col}"/>')
        lines.append(f'<text x="{ml+bw+6:.1f}" y="{y+13}" font-size="9.2" font-weight="{fw}" fill="{col if not is_hl else "#0f766e"}">{tag}</text>')
        y += 28

    # Compact telemetry badge box at bottom
    by = 192
    lines.append(f'<rect x="12" y="{by}" width="{w-24}" height="40" rx="6" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1.2"/>')
    lines.append(f'<text x="24" y="{by+16}" font-size="9.2" font-weight="700" fill="#0f766e">v4 热路径实测遥测（12 并发 p32）：all_reduce 跳过 98.8%  ·  异步预发 14.2 μs</text>')
    lines.append(f'<text x="24" y="{by+31}" font-size="9.2" font-weight="600" fill="#334155">非阻塞 D2H 回收 5.6 μs  ·  EOS HBM 中位占用 12.8 ms (1 步)  ·  0 次 PutEnd 漏中</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def panel_d_constrained_eviction():
    """Panel (d): Suite 5B Constrained-DRAM Eviction (16K P-HBM + 2.3GB DRAM, 12-concurrency)."""
    w, h = 500, 240
    ml, mr, mt, mb = 52, 54, 34, 48
    pw, ph = w - ml - mr, h - mt - mb

    groups = [
        ("G1 无解码复用\n(P50 251.5ms)", i5b_g1["followup_turns"]["reusable_history_hit_rate_pct"], i5b_g1["dram_pool_stats"]["broken_chain_orphan_pages"], "#64748b"),
        ("朴素局部 LRU\n(P50 254.5ms)", i5b_lru["followup_turns"]["reusable_history_hit_rate_pct"], i5b_lru["dram_pool_stats"]["broken_chain_orphan_pages"], "#dc2626"),
        ("v5 UB+祖先热度\n(P50 156.4ms)", i6_5b["followup_turns"]["reusable_history_hit_rate_pct"], i6_5b["dram_pool_stats"]["broken_chain_orphan_pages"], "#0f766e"),
    ]

    ymax_r = 78.0
    ymax_o = 2350.0
    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    for yv in [0, 20, 40, 60]:
        yy = mt + ph * (1.0 - yv / ymax_r)
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-6}" y="{yy+4:.1f}" text-anchor="end" font-size="9.4" fill="#0f766e">{yv}%</text>')
    for ov in [0, 500, 1000, 1500, 2000]:
        yy = mt + ph * (1.0 - ov / ymax_o)
        lines.append(f'<text x="{w-mr+6}" y="{yy+4:.1f}" text-anchor="start" font-size="9.0" fill="#b45309">{ov}</text>')

    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<line x1="{w-mr}" y1="{mt}" x2="{w-mr}" y2="{mt+ph}" stroke="#d97706" stroke-width="1.2" stroke-dasharray="3,2"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<text x="14" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="9.8" font-weight="600" fill="#0f766e" transform="rotate(-90 14 {mt+ph/2:.1f})">历史复用率 (%)</text>')
    lines.append(f'<text x="{w-12}" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="9.6" font-weight="600" fill="#b45309" transform="rotate(90 {w-12} {mt+ph/2:.1f})">断链孤儿页 (Pages)</text>')

    # Legend
    lines.append(f'<rect x="{ml+4}" y="9" width="10" height="10" rx="2" fill="#0f766e"/>')
    lines.append(f'<text x="{ml+18}" y="18" font-size="9.1" font-weight="600" fill="#334155">历史复用率 (左轴, 越高越优)</text>')
    lines.append(f'<rect x="{ml+184}" y="9" width="10" height="10" rx="2" fill="#f59e0b"/>')
    lines.append(f'<text x="{ml+198}" y="18" font-size="9.1" font-weight="600" fill="#92400e">断链死孤儿页 (右轴, 越低越优)</text>')

    gw = pw / 3.0
    bw = 34
    for idx, (lbl, rval, oval, rcol) in enumerate(groups):
        cx = ml + (idx + 0.5) * gw
        # Left bar: Reuse %
        hr = (rval / ymax_r) * ph
        yr = mt + ph - hr
        xr = cx - bw - 3
        lines.append(f'<rect x="{xr:.1f}" y="{yr:.1f}" width="{bw}" height="{hr:.1f}" rx="3" fill="{rcol}"/>')
        lines.append(f'<text x="{xr+bw/2:.1f}" y="{yr-4:.1f}" text-anchor="middle" font-size="9.3" font-weight="700" fill="{rcol}">{rval:.1f}%</text>')

        # Right bar: Orphan pages
        ho = max(4.0, (oval / ymax_o) * ph)
        yo = mt + ph - ho
        xo = cx + 3
        ocol = "#f59e0b" if idx != 1 else "#b91c1c"
        lines.append(f'<rect x="{xo:.1f}" y="{yo:.1f}" width="{bw}" height="{ho:.1f}" rx="3" fill="{ocol}" fill-opacity="0.88"/>')
        lines.append(f'<text x="{xo+bw/2:.1f}" y="{yo-4:.1f}" text-anchor="middle" font-size="9.1" font-weight="700" fill="{ocol}">{oval:,}</text>')

        p0, p1 = lbl.split("\n")
        fw = "700" if idx == 2 else "600"
        tcol = "#0f766e" if idx == 2 else ("#b91c1c" if idx == 1 else "#334155")
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+15}" text-anchor="middle" font-size="9.3" font-weight="{fw}" fill="{tcol}">{p0}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+28}" text-anchor="middle" font-size="8.4" fill="#475569">{p1}</text>')

    # Clean callout badge in top whitespace well above bars
    lines.append(f'<rect x="{ml+18}" y="{mt+1}" width="{pw-36:.1f}" height="18" rx="4" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1"/>')
    lines.append(f'<text x="{ml+pw/2:.1f}" y="{mt+13}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#0f766e">vs LRU：复用 +13.3pp · 孤儿页 -83.3% · P50 TTFT -37.8% vs G1</text>')
    lines.append("</svg>")
    return "\n".join(lines)


HTML = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"/><style>
@page {{ size: 320mm 220mm; margin: 0; }}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 20px; background: #ffffff;
  font-family: "PingFang SC", "Hiragino Sans GB", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  color: #0f172a; -webkit-print-color-adjust: exact; print-color-adjust: exact;
}}
.canvas {{ display: inline-block; background: #ffffff; padding: 8px; width: 1060px; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
.panel {{
  border: 1.5px solid #cbd5e1; border-radius: 10px; padding: 10px 12px 8px; background: #fcfdff;
}}
.p-title {{
  font-size: 13px; font-weight: 700; color: #0f172a; margin-bottom: 6px;
  border-left: 3.5px solid #0f766e; padding-left: 8px;
}}
</style></head><body><div class="canvas">
<div class="grid">
  <div class="panel">
    <div class="p-title">(a) 全量 12 并发 Open-SWE v2.0（120 轮）冗余重算削减</div>
    {panel_a_12c_redundant_stacked()}
  </div>
  <div class="panel">
    <div class="p-title">(b) MemFabric UB/HCCS SDMA 零拷贝数据面带宽与延迟提速（Iter 6）</div>
    {panel_b_memfabric_ub_speedup()}
  </div>
  <div class="panel">
    <div class="p-title">(c) 12 并发稳态解码 TPOT 稳定性与 v4 热路径遥测</div>
    {panel_c_decode_hotpath_telemetry()}
  </div>
  <div class="panel">
    <div class="p-title">(d) 受限容量跨节点前缀链淘汰：LRU 雪崩 vs 祖先热度策略</div>
    {panel_d_constrained_eviction()}
  </div>
</div>
</div></body></html>
"""

html_p = REP / "_tmp_plot.html"
pdf_p = REP / "_tmp_plot.pdf"
png_p = REP / "open_swe_v2_iterations.png"
html_p.write_text(HTML, encoding="utf-8")
subprocess.run(
    [CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_p}", f"file://{html_p}"],
    check=True,
    capture_output=True,
)
doc = fitz.open(str(pdf_p))
pix = doc[0].get_pixmap(dpi=300, alpha=False)
raw_p = REP / "_tmp_raw.png"
pix.save(str(raw_p))

im = Image.open(raw_p).convert("RGB")
diff = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255)))
bbox = diff.getbbox()
if bbox:
    pad = 24
    im = im.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(im.width, bbox[2] + pad), min(im.height, bbox[3] + pad)))
im.save(png_p, optimize=True)
for tmp in (html_p, pdf_p, raw_p):
    tmp.unlink(missing_ok=True)
print(f"Rendered {png_p}: {im.size[0]}x{im.size[1]} px")
