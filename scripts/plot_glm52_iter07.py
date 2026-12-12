#!/usr/bin/env python3
"""
Generates a 300-DPI 4-panel Chinese validation figure (reports/glm52_w4a8_openswe_iter07.png)
for Iteration 7: 744B MoE GLM-5.2 W4A8 across all 32 Ascend 910C dies (npu1-23 TP=16 <-> npu1-32 TP=16)
on real nvidia/Open-SWE-Traces (v2.0).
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


g1 = load("iter07_glm52_g1_no_reuse_p128")
g2b = load("iter07_glm52_g2b_upstream_p128")
v5_128 = load("iter07_glm52_g4_v5_bm_p128")
v5_64 = load("iter07_glm52_g4_v5_bm_p64")


def panel_a_redundant():
    """Panel (a): 744B GLM-5.2 Redundant Recomputed Tokens stacked (Short <128 vs Long >=128) + Reuse %."""
    w, h = 500, 244
    ml, mr, mt, mb = 58, 20, 34, 50
    pw, ph = w - ml - mr, h - mt - mb

    items = [
        ("G1 无解码复用\n(page=128)", g1, "#94a3b8", "#64748b"),
        ("G2b 上游+BM\n(p128 · 32漏中)", g2b, "#fb923c", "#ea580c"),
        ("本课题 v5 BM\n(p128 · 0漏中)", v5_128, "#38bdf8", "#0284c7"),
        ("本课题 v5 BM\n(p64 · 0漏中)", v5_64, "#2dd4bf", "#0f766e"),
    ]
    ymax = 12000.0
    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    for yv in [0, 3000, 6000, 9000, 12000]:
        yy = mt + ph * (1.0 - yv / ymax)
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl_y = "0" if yv == 0 else f"{yv//1000}K"
        lines.append(f'<text x="{ml-7}" y="{yy+4:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{lbl_y}</text>')

    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<text x="15" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="10.0" font-weight="600" fill="#1e293b" transform="rotate(-90 15 {mt+ph/2:.1f})">冗余历史重算 (Tokens)</text>')

    # Legend
    lines.append(f'<rect x="{ml+4}" y="9" width="10" height="10" rx="2" fill="#0f766e"/>')
    lines.append(f'<text x="{ml+18}" y="18" font-size="9.1" font-weight="600" fill="#334155">长输出后 (≥128 tok)</text>')
    lines.append(f'<rect x="{ml+142}" y="9" width="10" height="10" rx="2" fill="#94a3b8"/>')
    lines.append(f'<text x="{ml+156}" y="18" font-size="9.1" font-weight="600" fill="#334155">短调用后 (&lt;128 tok) · 顶标复用率</text>')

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
        tcol = "#0f766e" if idx == 3 else ("#0369a1" if idx == 2 else "#334155")
        lines.append(f'<text x="{cx:.1f}" y="{y_short-15:.1f}" text-anchor="middle" font-size="9.5" font-weight="{fw}" fill="{tcol}">{tot:,}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y_short-4:.1f}" text-anchor="middle" font-size="8.6" font-weight="{fw}" fill="{tcol}">({reuse:.2f}%)</text>')

        p0, p1 = lbl.split("\n")
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+15}" text-anchor="middle" font-size="9.1" font-weight="{fw}" fill="{tcol}">{p0}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+29}" text-anchor="middle" font-size="8.3" fill="#475569">{p1}</text>')

    # Callout badge top-right
    lines.append(f'<rect x="{w-mr-214}" y="{mt+3}" width="210" height="20" rx="4" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1"/>')
    lines.append(f'<text x="{w-mr-109}" y="{mt+16}" text-anchor="middle" font-size="8.7" font-weight="700" fill="#0f766e">v5 p64 削减 -85.1% vs G1 (-54.1% vs G2b)</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def panel_b_ttft_speedup():
    """Panel (b): Follow-up TTFT P50 Comparison (Overall, Short <128, Long >=128) + Mean/P99 callout."""
    w, h = 500, 244
    ml, mr, mt, mb = 52, 18, 36, 48
    pw, ph = w - ml - mr, h - mt - mb

    cats = [
        ("续轮总体 P50", [
            g1["followup_turns"]["ttft_p50_ms"],
            g2b["followup_turns"]["ttft_p50_ms"],
            v5_128["followup_turns"]["ttft_p50_ms"],
            v5_64["followup_turns"]["ttft_p50_ms"],
        ]),
        ("短调用后 P50\n(<128 tok)", [
            g1["after_short_decode_lt128"]["ttft_p50_ms"],
            g2b["after_short_decode_lt128"]["ttft_p50_ms"],
            v5_128["after_short_decode_lt128"]["ttft_p50_ms"],
            v5_64["after_short_decode_lt128"]["ttft_p50_ms"],
        ]),
        ("长输出后 P50\n(≥128 tok)", [
            g1["after_long_decode_ge128"]["ttft_p50_ms"],
            g2b["after_long_decode_ge128"]["ttft_p50_ms"],
            v5_128["after_long_decode_ge128"]["ttft_p50_ms"],
            v5_64["after_long_decode_ge128"]["ttft_p50_ms"],
        ]),
    ]
    colors = ["#64748b", "#ea580c", "#0284c7", "#0f766e"]
    names = ["G1 无复用", "G2b 上游128", "v5 BM p128", "v5 BM p64"]
    ymax = 950.0

    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    for yv in [0, 200, 400, 600, 800]:
        yy = mt + ph * (1.0 - yv / ymax)
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-6}" y="{yy+4:.1f}" text-anchor="end" font-size="9.3" fill="#475569">{yv}</text>')

    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<text x="14" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="9.8" font-weight="600" fill="#1e293b" transform="rotate(-90 14 {mt+ph/2:.1f})">续轮 TTFT P50 (ms)</text>')

    # Legend row
    lx = ml + 2
    for nm, col in zip(names, colors):
        lines.append(f'<rect x="{lx}" y="9" width="9" height="9" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx+12}" y="17.5" font-size="8.8" font-weight="600" fill="#334155">{nm}</text>')
        lx += 98 if "G2b" in nm or "p128" in nm else 86

    gw = pw / 3.0
    bw = 25
    gap = 4
    for g_idx, (cat_lbl, vals) in enumerate(cats):
        gcx = ml + (g_idx + 0.5) * gw
        total_w = 4 * bw + 3 * gap
        x0 = gcx - total_w / 2.0
        for b_idx, val in enumerate(vals):
            bx = x0 + b_idx * (bw + gap)
            bh = max(3.0, (val / ymax) * ph)
            by = mt + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{colors[b_idx]}"/>')
            fw = "700" if b_idx >= 2 else "600"
            lines.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="8.0" font-weight="{fw}" fill="{colors[b_idx]}">{val:.0f}</text>')

        parts = cat_lbl.split("\n")
        lines.append(f'<text x="{gcx:.1f}" y="{mt+ph+15}" text-anchor="middle" font-size="9.3" font-weight="700" fill="#1e293b">{parts[0]}</text>')
        if len(parts) > 1:
            lines.append(f'<text x="{gcx:.1f}" y="{mt+ph+28}" text-anchor="middle" font-size="8.3" fill="#475569">{parts[1]}</text>')

    # Highlight badge top-right
    lines.append(f'<rect x="{ml+186}" y="{mt+2}" width="{pw-190:.1f}" height="20" rx="4" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1"/>')
    lines.append(f'<text x="{ml+186+(pw-190)/2:.1f}" y="{mt+15}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#1d4ed8">v5 p128 均值 -14.9% · P99 -29.4% · p64 短轮 P50 -21.2%</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def panel_c_memfabric_tp16():
    """Panel (c): TP=16 MemFabric BigMemory UB/HCCS Aggregate Bandwidth & Local Write (Zero Cross-Node Write)."""
    w, h = 500, 240
    ml, mr, mt, mb = 152, 92, 28, 22
    pw = w - ml - mr

    g2l_p128 = round(16.0 * v5_128["dram_pool_stats"]["bm_get_g2l_gbps"], 1)
    e2e_p128 = round(16.0 * v5_128["dram_pool_stats"]["bm_get_effective_gbps"], 1)
    g2l_p64 = round(16.0 * v5_64["dram_pool_stats"]["bm_get_g2l_gbps"], 1)
    e2e_p64 = round(16.0 * v5_64["dram_pool_stats"]["bm_get_effective_gbps"], 1)
    set_p128 = round(v5_128["dram_pool_stats"]["bm_set_effective_gbps"], 1)

    rows = [
        ("v4 TCP 控制面 (参考)", 0.71, "0.71 GB/s (跨机共享瓶颈)", "#94a3b8"),
        ("D 本机写入 H2D→L2G", set_p128, f"{set_p128:.1f} GB/s (零跨机写)", "#6366f1"),
        ("v5 p128 端到端拉取", e2e_p128, f"{e2e_p128:.1f} GB/s (162× TCP)", "#0284c7"),
        ("v5 p64 端到端拉取", e2e_p64, f"{e2e_p64:.1f} GB/s (163× TCP)", "#0d9488"),
        ("v5 p64 纯 G2L UB", g2l_p64, f"{g2l_p64:.1f} GB/s (228× TCP)", "#0f766e"),
    ]
    max_v = 180.0
    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    lines.append(f'<text x="12" y="15" font-size="9.5" font-weight="700" fill="#475569">744B GLM-5.2 MLA+DSA (k+v+index_k) 跨机 TP=16 聚合数据面带宽</text>')
    y = mt + 4
    for idx, (lbl, val, tag, col) in enumerate(rows):
        bw = max(4.0, (val / max_v) * pw)
        is_hl = idx >= 2
        fw = "700" if is_hl else "500"
        lcol = "#0f766e" if is_hl else "#475569"
        lines.append(f'<text x="{ml-8}" y="{y+13}" text-anchor="end" font-size="9.3" font-weight="{fw}" fill="{lcol}">{lbl}</text>')
        lines.append(f'<rect x="{ml}" y="{y+1}" width="{bw:.1f}" height="16" rx="3.5" fill="{col}"/>')
        lines.append(f'<text x="{ml+bw+6:.1f}" y="{y+13}" font-size="8.9" font-weight="{fw}" fill="{col}">{tag}</text>')
        y += 30

    by = 185
    lines.append(f'<rect x="12" y="{by}" width="{w-24}" height="46" rx="6" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1.2"/>')
    lines.append(f'<text x="22" y="{by+16}" font-size="9.0" font-weight="700" fill="#0f766e">三张量零拷贝 (interface_v1)：p128 14.06 MB/页 · p64 7.03 MB/页</text>')
    lines.append(f'<text x="22" y="{by+30}" font-size="8.9" font-weight="600" fill="#334155">跨机单边拉取 12.6–13.3 GB 总耗时仅 1.75–1.83 s（单次批量拉取 2.8–3.8 ms）</text>')
    lines.append(f'<text x="22" y="{by+42}" font-size="8.5" fill="#475569">MLA TP0 去重使 MemFabric 仅需 17/32 节点加入 · 与 P→D TransferEngine 零冲突共存</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def panel_d_tpot_and_hotpath():
    """Panel (d): 744B TP=16 Decode TPOT Stability & Hot-Path Telemetry."""
    w, h = 500, 240
    ml, mr, mt, mb = 148, 114, 28, 22
    pw = w - ml - mr

    rows = [
        ("G1 无复用 · TPOT", g1["followup_turns"]["tpot_mean_ms"], f'{g1["followup_turns"]["tpot_mean_ms"]:.2f} ms (114.1 tok/s)', "#64748b"),
        ("G2b 上游 · TPOT", g2b["followup_turns"]["tpot_mean_ms"], f'{g2b["followup_turns"]["tpot_mean_ms"]:.2f} ms (+1.01%)', "#ea580c"),
        ("v5 BM p128 · TPOT", v5_128["followup_turns"]["tpot_mean_ms"], f'{v5_128["followup_turns"]["tpot_mean_ms"]:.2f} ms (+0.48% ★)', "#0284c7"),
        ("v5 BM p64 · TPOT", v5_64["followup_turns"]["tpot_mean_ms"], f'{v5_64["followup_turns"]["tpot_mean_ms"]:.2f} ms (+1.87%)', "#0f766e"),
        ("SEP", 0, "", ""),
        ("v5 p128 · TPOT P99", v5_128["followup_turns"]["tpot_p99_ms"], f'{v5_128["followup_turns"]["tpot_p99_ms"]:.2f} ms (G1 43.09)', "#0369a1"),
    ]
    max_v = 50.0
    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    lines.append(f'<text x="12" y="15" font-size="9.5" font-weight="700" fill="#475569">744B TP=16 NPU Graph 解码 TPOT 稳定性与热路径实测遥测</text>')
    y = mt + 4
    for lbl, val, tag, col in rows:
        if lbl == "SEP":
            lines.append(f'<line x1="12" y1="{y+3}" x2="{w-12}" y2="{y+3}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>')
            y += 10
            continue
        bw = max(6.0, (val / max_v) * pw)
        is_hl = "v5" in lbl
        fw = "700" if is_hl else "500"
        lcol = "#0369a1" if "p128" in lbl else ("#0f766e" if "p64" in lbl else "#334155")
        lines.append(f'<text x="{ml-8}" y="{y+13}" text-anchor="end" font-size="9.3" font-weight="{fw}" fill="{lcol}">{lbl}</text>')
        lines.append(f'<rect x="{ml}" y="{y+1}" width="{bw:.1f}" height="16" rx="3.5" fill="{col}"/>')
        lines.append(f'<text x="{ml+bw+6:.1f}" y="{y+13}" font-size="8.9" font-weight="{fw}" fill="{col}">{tag}</text>')
        y += 28

    by = 191
    lines.append(f'<rect x="12" y="{by}" width="{w-24}" height="41" rx="6" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.2"/>')
    lines.append(f'<text x="22" y="{by+16}" font-size="8.9" font-weight="700" fill="#1e40af">TP=16 热路径遥测：all_reduce 跳过 99.61% · 异步预发 15.7–17.5 μs</text>')
    lines.append(f'<text x="22" y="{by+31}" font-size="8.9" font-weight="600" fill="#334155">非阻塞 D2H 回收 4.86 μs · EOS HBM 中位锁定 43.1 ms (1.0 步) · 0 漏中</text>')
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
  border-left: 3.5px solid #0284c7; padding-left: 8px;
}}
</style></head><body><div class="canvas">
<div class="grid">
  <div class="panel">
    <div class="p-title">(a) 744B GLM-5.2 W4A8 冗余历史重算削减（真实 Open-SWE v2.0）</div>
    {panel_a_redundant()}
  </div>
  <div class="panel">
    <div class="p-title">(b) 32-Die 端到端续轮 TTFT P50 收益（总体 / 短工具调用 / 长输出）</div>
    {panel_b_ttft_speedup()}
  </div>
  <div class="panel">
    <div class="p-title">(c) 跨机 TP=16 MemFabric UB/HCCS SDMA 零拷贝拉取与零跨机写</div>
    {panel_c_memfabric_tp16()}
  </div>
  <div class="panel">
    <div class="p-title">(d) 744B TP=16 在线解码 TPOT 稳定性与热路径微秒级遥测</div>
    {panel_d_tpot_and_hotpath()}
  </div>
</div>
</div></body></html>
"""

html_p = REP / "_tmp_glm52_plot.html"
pdf_p = REP / "_tmp_glm52_plot.pdf"
png_p = REP / "glm52_w4a8_openswe_iter07.png"
html_p.write_text(HTML, encoding="utf-8")
subprocess.run(
    [CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_p}", f"file://{html_p}"],
    check=True,
    capture_output=True,
)
doc = fitz.open(str(pdf_p))
pix = doc[0].get_pixmap(dpi=300, alpha=False)
raw_p = REP / "_tmp_glm52_raw.png"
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
