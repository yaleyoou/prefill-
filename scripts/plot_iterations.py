#!/usr/bin/env python3
"""
Generates a 300-DPI 4-panel Chinese progression chart (reports/open_swe_v2_iterations.png)
summarizing Iterations 1 -> 2 -> 3 on real nvidia/Open-SWE-Traces (v2.0) across npu1-23 & npu1-32.
"""
import json
import os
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


i1_g1 = load("iter01_g1_no_reuse")
i1_g2 = load("iter01_g2_upstream_default")
i1_g2b = load("iter01_g2b_upstream_t16")
i2_g4s = load("iter02_g4_proposed_v2_serial")
i2_g4b = load("iter02_g4b_proposed_v2_batchget")
i3_g1 = load("iter03_g1_no_reuse_graph")
i3_g3 = load("iter03_g3_noprepub_v3")
i3_g4 = load("iter03_g4_proposed_v3")


def panel_a_redundant_bars():
    # Redundant Historical Recomputed Tokens across Iterations 1 -> 2 -> 3 (lower is better!)
    w, h = 500, 235
    ml, mr, mt, mb = 56, 20, 26, 48
    pw, ph = w - ml - mr, h - mt - mb

    items = [
        ("Iter1\nG1 无复用", i1_g1["followup_turns"]["total_redundant_recomputed_tokens"], "#94a3b8"),
        ("Iter1\nG2 默认(256)", i1_g2["followup_turns"]["total_redundant_recomputed_tokens"], "#f97316"),
        ("Iter1\nG2b 调优(128)", i1_g2b["followup_turns"]["total_redundant_recomputed_tokens"], "#f59e0b"),
        ("Iter3\nG3 紧耦合无预发", i3_g3["followup_turns"]["total_redundant_recomputed_tokens"], "#3b82f6"),
        ("Iter2\nG4b 双粒度+批量", i2_g4b["followup_turns"]["total_redundant_recomputed_tokens"], "#14b8a6"),
        ("Iter3\nG4 完整方案v3", i3_g4["followup_turns"]["total_redundant_recomputed_tokens"], "#0f766e"),
    ]
    ymax = 11500.0
    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    for yv in [0, 2500, 5000, 7500, 10000]:
        yy = mt + ph * (1.0 - yv / ymax)
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-7}" y="{yy+4:.1f}" text-anchor="end" font-size="9.8" fill="#475569">{yv:,}</text>')
    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<text x="14" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e293b" transform="rotate(-90 14 {mt+ph/2:.1f})">冗余历史重算词元 (Tokens)</text>')

    bw = 42
    step = pw / len(items)
    for idx, (lbl, val, col) in enumerate(items):
        cx = ml + (idx + 0.5) * step
        bh = max(3.0, (val / ymax) * ph)
        by = mt + ph - bh
        lines.append(f'<rect x="{cx-bw/2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3.5" fill="{col}"/>')
        fw = "700" if idx >= 4 else "600"
        tcol = "#0f766e" if idx >= 4 else "#334155"
        lines.append(f'<text x="{cx:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="9.6" font-weight="{fw}" fill="{tcol}">{val:,}</text>')
        lparts = lbl.split("\n")
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+14}" text-anchor="middle" font-size="8.8" fill="#475569">{lparts[0]}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+26}" text-anchor="middle" font-size="8.6" font-weight="{fw}" fill="{tcol}">{lparts[1]}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def panel_b_tight_loop_prepublish():
    # Iteration 3 (6-concurrency tight-loop <0.1ms gap): Reusable History Hit Rate (Overall / Short / Long)
    w, h = 500, 235
    ml, mr, mt, mb = 50, 18, 34, 42
    pw, ph = w - ml - mr, h - mt - mb

    cats = [
        ("followup_turns", "全部 42 续轮"),
        ("after_short_decode_lt128", "短工具调用后(<128)"),
        ("after_long_decode_ge128", "长推理/补丁后(≥128)"),
    ]
    series = [
        (i3_g1, "G1 无复用(静态图)", "#94a3b8"),
        (i3_g3, "G3 双粒度无预发(52盲区未中)", "#3b82f6"),
        (i3_g4, "G4 本课题v3(乐观预发)", "#0f766e"),
    ]

    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    ymin, ymax = 85.0, 101.5
    for yv in [85, 90, 95, 100]:
        yy = mt + ph * (1.0 - (yv - ymin) / (ymax - ymin))
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-6}" y="{yy+4:.1f}" text-anchor="end" font-size="9.8" fill="#475569">{yv}%</text>')
    # Target 95% dashed line (place label on left over G1 bar which is 90.2%)
    y95 = mt + ph * (1.0 - (95.0 - ymin) / (ymax - ymin))
    lines.append(f'<line x1="{ml}" y1="{y95:.1f}" x2="{w-mr}" y2="{y95:.1f}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4,3"/>')
    lines.append(f'<text x="{ml+5}" y="{y95-4:.1f}" text-anchor="start" font-size="8.8" font-weight="700" fill="#dc2626">目标线 95%</text>')

    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<text x="14" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="10.4" font-weight="600" fill="#1e293b" transform="rotate(-90 14 {mt+ph/2:.1f})">可复用历史命中率 (%)</text>')

    # Legend
    lx_list = [ml - 4, ml + 122, ml + 292]
    for si, (_, name, col) in enumerate(series):
        lx = lx_list[si]
        lines.append(f'<rect x="{lx}" y="8" width="9" height="9" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx+13}" y="16" font-size="8.9" font-weight="600" fill="#334155">{name}</text>')

    gw = pw / 3.0
    bw, gap = 30, 8
    tot_w = 3 * bw + 2 * gap
    for ci, (ckey, clbl) in enumerate(cats):
        gx0 = ml + ci * gw + (gw - tot_w) / 2.0
        lines.append(f'<text x="{ml + ci*gw + gw/2:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="9.8" font-weight="700" fill="#1e293b">{clbl}</text>')
        for si, (dobj, _, col) in enumerate(series):
            val = dobj[ckey]["reusable_history_hit_rate_pct"]
            bh = max(2.0, ((val - ymin) / (ymax - ymin)) * ph)
            bx = gx0 + si * (bw + gap)
            by = mt + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            fw = "700" if si == 2 else "600"
            tcol = "#0f766e" if si == 2 else "#334155"
            lines.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="9.0" font-weight="{fw}" fill="{tcol}">{val:.1f}%</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def panel_c_ttft_io_evolution():
    # Iteration 3 (6-concurrency NPU-Graph) Tail TTFT & Long-Decode TTFT Improvement
    w, h = 500, 235
    ml, mr, mt, mb = 160, 108, 24, 22
    pw = w - ml - mr

    rows = [
        ("G1 无复用 · P90 TTFT", i3_g1["followup_turns"]["ttft_p90_ms"], f'{i3_g1["followup_turns"]["ttft_p90_ms"]:.0f} ms', "#64748b"),
        ("G3 无预发 · P90 TTFT", i3_g3["followup_turns"]["ttft_p90_ms"], f'{i3_g3["followup_turns"]["ttft_p90_ms"]:.0f} ms (盲区排队)', "#3b82f6"),
        ("G4 完整v3 · P90 TTFT", i3_g4["followup_turns"]["ttft_p90_ms"], f'{i3_g4["followup_turns"]["ttft_p90_ms"]:.0f} ms (↓34.4%)', "#0f766e"),
        ("SEP", 0, "", ""),
        ("G1 长解码后均值 TTFT", i3_g1["after_long_decode_ge128"]["ttft_mean_ms"], f'{i3_g1["after_long_decode_ge128"]["ttft_mean_ms"]:.0f} ms', "#64748b"),
        ("G4 长解码后均值 TTFT", i3_g4["after_long_decode_ge128"]["ttft_mean_ms"], f'{i3_g4["after_long_decode_ge128"]["ttft_mean_ms"]:.0f} ms (↓39.1%)', "#0f766e"),
    ]
    max_v = 4600.0
    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    lines.append(f'<text x="16" y="14" font-size="10.0" font-weight="700" fill="#475569">6 并发紧耦合 Open-SWE v2.0 续轮尾延迟（P90）与长解码后 TTFT（ms）</text>')
    y = mt + 10
    for lbl, val, tag, col in rows:
        if lbl == "SEP":
            lines.append(f'<line x1="12" y1="{y+4}" x2="{w-12}" y2="{y+4}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>')
            y += 14
            continue
        bw = max(6.0, (val / max_v) * pw)
        is_best = "G4" in lbl
        fw = "700" if is_best else "500"
        lcol = "#0f766e" if is_best else "#334155"
        lines.append(f'<text x="{ml-8}" y="{y+14}" text-anchor="end" font-size="9.8" font-weight="{fw}" fill="{lcol}">{lbl}</text>')
        lines.append(f'<rect x="{ml}" y="{y+2}" width="{bw:.1f}" height="17" rx="3.5" fill="{col}"/>')
        lines.append(f'<text x="{ml+bw+6:.1f}" y="{y+14}" font-size="9.5" font-weight="{fw}" fill="{col if not is_best else "#0f766e"}">{tag}</text>')
        y += 33
    lines.append("</svg>")
    return "\n".join(lines)


def panel_d_throughput_and_tpot():
    # Iteration 1/2 Eager vs Iteration 3 NPU Graph: Throughput (tok/s) & TPOT P50 (ms)
    w, h = 500, 235
    ml, mr, mt, mb = 52, 22, 34, 44
    pw, ph = w - ml - mr, h - mt - mb

    bars = [
        ("Iter1 G1\n(Eager 3并发)", i1_g1["aggregate_output_tok_s"], i1_g1["followup_turns"]["tpot_p50_ms"], "#94a3b8"),
        ("Iter2 G4b\n(Eager 3并发)", i2_g4b["aggregate_output_tok_s"], i2_g4b["followup_turns"]["tpot_p50_ms"], "#3b82f6"),
        ("Iter3 G1\n(Graph 6并发)", i3_g1["aggregate_output_tok_s"], i3_g1["followup_turns"]["tpot_p50_ms"], "#64748b"),
        ("Iter3 G3\n(Graph 无预发)", i3_g3["aggregate_output_tok_s"], i3_g3["followup_turns"]["tpot_p50_ms"], "#0ea5e9"),
        ("Iter3 G4\n(Graph 完整v3)", i3_g4["aggregate_output_tok_s"], i3_g4["followup_turns"]["tpot_p50_ms"], "#0f766e"),
    ]
    ymax = max(b[1] for b in bars) * 1.25
    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    for yv in [0, 80, 160, 240, 320]:
        if yv > ymax:
            continue
        yy = mt + ph * (1.0 - yv / ymax)
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-7}" y="{yy+4:.1f}" text-anchor="end" font-size="9.8" fill="#475569">{yv}</text>')
    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.4"/>')
    lines.append(f'<text x="14" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="10.4" font-weight="600" fill="#1e293b" transform="rotate(-90 14 {mt+ph/2:.1f})">聚合输出吞吐 (tok/s)</text>')
    lines.append(f'<text x="{ml+pw/2:.1f}" y="16" text-anchor="middle" font-size="9.6" font-weight="700" fill="#475569">柱高：聚合输出吞吐（tok/s）  ·  括号内：续轮解码 TPOT P50（ms）</text>')

    bw = 48
    step = pw / len(bars)
    for idx, (lbl, tput, tpot_p50, col) in enumerate(bars):
        cx = ml + (idx + 0.5) * step
        bh = (tput / ymax) * ph
        by = mt + ph - bh
        lines.append(f'<rect x="{cx-bw/2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3.5" fill="{col}"/>')
        fw = "700" if idx == 4 else "600"
        tcol = "#0f766e" if idx == 4 else "#334155"
        lines.append(f'<text x="{cx:.1f}" y="{by-14:.1f}" text-anchor="middle" font-size="9.6" font-weight="{fw}" fill="{tcol}">{tput:.1f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="8.4" fill="#475569">({tpot_p50:.1f}ms)</text>')
        p0, p1 = lbl.split("\n")
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+14}" text-anchor="middle" font-size="8.9" font-weight="{fw}" fill="{tcol}">{p0}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+26}" text-anchor="middle" font-size="8.5" fill="#475569">{p1}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


HTML = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"/><style>
@page {{ size: 320mm 210mm; margin: 0; }}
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
    <div class="p-title">(a) Open-SWE v2.0 跨迭代冗余历史重算削减轨迹</div>
    {panel_a_redundant_bars()}
  </div>
  <div class="panel">
    <div class="p-title">(b) 6 并发紧耦合（0.05 ms）下乐观预发布历史复用率</div>
    {panel_b_tight_loop_prepublish()}
  </div>
  <div class="panel">
    <div class="p-title">(c) 6 并发紧耦合下 P90 尾延迟与长解码后 TTFT 削减</div>
    {panel_c_ttft_io_evolution()}
  </div>
  <div class="panel">
    <div class="p-title">(d) 静态图加速下的端到端吞吐与在线解码 TPOT 稳定性</div>
    {panel_d_throughput_and_tpot()}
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
