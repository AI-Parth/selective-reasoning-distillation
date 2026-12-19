"""Generate clean, publication-grade SVG summary figures for the root README."""

from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parent


def make_accuracy_progression_svg() -> str:
    """Two-panel bar/step chart: 0.6B accuracy progression on GSM8K and MATH-500 L1-3."""
    W, H = 1120, 520

    # (label, sublabel, gsm8k, math, color_group)
    # Verified from paper/tables/fork_repair.tex, paper/tables/baselines.tex,
    # analysis/adaptive_vote/policies.csv, and results/icml_v2/accuracy_replay_dec14/policies.csv
    stages = [
        ("Base 0.6B", "Greedy", 64.22, 69.33, "base"),
        ("Fork KD", "1.8k flip tok", 64.80, 67.20, "train"),
        ("Win-32 KD", "116k tok", 68.40, 68.10, "train"),
        ("Win-256 KD", "833k (29%)", 74.90, 69.30, "train"),
        ("Dense r32+M", "Greedy (c0mix)", 75.97, 75.63, "distill"),
        ("Lead-2 Stop", "3.4-4.5 samp", 81.88, 81.51, "infer"),
        ("SC-16 Vote", "16 samples", 83.17, 81.93, "infer"),
        ("E7 Verifier", "Certified wtd", 83.55, 84.87, "push"),
        ("Cascade", "10-16% 1.7B", 84.08, 83.61, "push"),
        ("RankMix", "8+8 pairwise", 84.31, 86.13, "peak"),
    ]

    palette = {
        "base": "#64748B",
        "train": "#94A3B8",
        "distill": "#0EA5E9",
        "infer": "#0D9488",
        "push": "#2563EB",
        "peak": "#7C3AED",
    }

    refs = {
        "gsm": [
            (76.00, "1.7B (4-bit): 76.0%", "#D97706", "4,3"),
            (82.26, "1.7B (fp16): 82.3%", "#DC2626", "6,3"),
            (93.48, "8B greedy / Pass@16: 93.5%", "#1E293B", "2,3"),
        ],
        "math": [
            (78.10, "1.7B (4-bit): 78.1%", "#D97706", "4,3"),
            (81.93, "1.7B (fp16): 81.9%", "#DC2626", "6,3"),
            (89.08, "8B greedy: 89.1% (Pass@16: 94.1%)", "#1E293B", "2,3"),
        ],
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }',
        "  .title { font-size: 18px; font-weight: 700; fill: #0F172A; }",
        "  .subtitle { font-size: 12.5px; fill: #475569; }",
        "  .panel-title { font-size: 14.5px; font-weight: 700; fill: #0F172A; }",
        "  .panel-gain { font-size: 12px; font-weight: 700; fill: #059669; }",
        "  .axis { font-size: 11px; fill: #64748B; }",
        "  .bar-lbl { font-size: 10.5px; font-weight: 600; fill: #1E293B; }",
        "  .bar-sub { font-size: 9.2px; fill: #64748B; }",
        "  .val { font-size: 10.2px; font-weight: 700; fill: #0F172A; }",
        "  .ref-lbl { font-size: 10px; font-weight: 600; }",
        "  .legend { font-size: 11px; fill: #334155; font-weight: 500; }",
        "</style>",
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>',
        '<text x="28" y="34" class="title">From 64.2% to 84.3% (GSM8K) and 69.3% to 86.1% (MATH-500 L1-3) with a 0.6B Model</text>',
        '<text x="28" y="54" class="subtitle">End-to-end accuracy progression: horizon-matched distillation, adaptive test-time stopping, verifier weighting, and pairwise ranking</text>',
    ]

    # Legend strip
    leg_items = [
        ("Base 0.6B", palette["base"]),
        ("Horizon Distillation", palette["train"]),
        ("Multi-Task KD (r32)", palette["distill"]),
        ("Adaptive / SC Voting", palette["infer"]),
        ("Verifier / Cascade", palette["push"]),
        ("RankMix Peak", palette["peak"]),
    ]
    lx = 28
    for name, col in leg_items:
        parts.append(f'<rect x="{lx}" y="66" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'<text x="{lx+16}" y="75.5" class="legend">{escape(name)}</text>')
        lx += 16 + len(name) * 6.8 + 18

    panels = [
        ("GSM8K Test (n = 1,319)", "+20.09 pp total", 58, 520, "gsm", 60, 96),
        ("MATH-500 Levels 1-3 (n = 238)", "+16.80 pp total", 598, 1086, "math", 60, 96),
    ]

    y_top, y_bot = 118, 424
    for ptitle, pgain, x0, x1, key, ymin, ymax in panels:
        pw = x1 - x0
        parts.append(f'<text x="{x0}" y="104" class="panel-title">{escape(ptitle)}</text>')
        parts.append(f'<text x="{x1}" y="104" text-anchor="end" class="panel-gain">{escape(pgain)}</text>')

        def y_of(val: float) -> float:
            return y_bot - (val - ymin) / (ymax - ymin) * (y_bot - y_top)

        # Horizontal grid lines
        for tick in range(60, 96, 5):
            yy = y_of(tick)
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#F1F5F9" stroke-width="1"/>')
            parts.append(f'<text x="{x0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{tick}%</text>')

        # Axes
        parts.append(f'<line x1="{x0}" y1="{y_bot}" x2="{x1}" y2="{y_bot}" stroke="#CBD5E1" stroke-width="1.3"/>')
        parts.append(f'<line x1="{x0}" y1="{y_top}" x2="{x0}" y2="{y_bot}" stroke="#CBD5E1" stroke-width="1.3"/>')

        # Bars
        n = len(stages)
        slot = pw / n
        bw = slot * 0.64
        for idx, (lbl, sub, g_val, m_val, grp) in enumerate(stages):
            val = g_val if key == "gsm" else m_val
            bx = x0 + idx * slot + (slot - bw) / 2
            by = y_of(val)
            bh = y_bot - by
            col = palette[grp]
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            vtxt = f"{val + 1e-9:.1f}"
            parts.append(f'<rect x="{bx+bw/2-14:.1f}" y="{by-15:.1f}" width="28" height="12" rx="2" fill="#FFFFFF" opacity="0.88"/>')
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-5.5:.1f}" text-anchor="middle" class="val">{vtxt}</text>')
            # Angled labels below x-axis
            cx = bx + bw / 2
            parts.append(
                f'<g transform="translate({cx:.1f},{y_bot+14}) rotate(-28)">'
                f'<text x="0" y="0" text-anchor="end" class="bar-lbl">{escape(lbl)}</text>'
                f'<text x="0" y="12" text-anchor="end" class="bar-sub">{escape(sub)}</text>'
                "</g>"
            )

        # Reference lines drawn on top of bars
        for rval, rlbl, rcol, rdash in refs[key]:
            ry = y_of(rval)
            parts.append(
                f'<line x1="{x0}" y1="{ry:.1f}" x2="{x1}" y2="{ry:.1f}" '
                f'stroke="{rcol}" stroke-width="1.3" stroke-dasharray="{rdash}" opacity="0.88"/>'
            )
            # Label pill on left or right to avoid collision
            if rval > 88:
                parts.append(f'<text x="{x0+6}" y="{ry-5:.1f}" class="ref-lbl" fill="{rcol}">{escape(rlbl)}</text>')
            elif rval > 80:
                parts.append(f'<text x="{x0+6}" y="{ry-5:.1f}" class="ref-lbl" fill="{rcol}">{escape(rlbl)}</text>')
            else:
                parts.append(f'<text x="{x0+6}" y="{ry-4:.1f}" class="ref-lbl" fill="{rcol}">{escape(rlbl)}</text>')

    parts.append(
        '<text x="28" y="502" class="bar-sub">'
        'Source: Verified GSM8K (n=1,319) and MATH-500 L1-3 (n=238) tables in paper/tables/fork_repair.tex, '
        'analysis/adaptive_vote/policies.csv, and results/icml_v2/accuracy_replay_dec14/policies.csv.'
        "</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def make_selective_distillation_svg() -> str:
    """Two-panel summary of ICML 2027 Selective Distillation findings:
    Panel A: Controlled Allocation Deconfounding (A->B->C vs D, E) with GSM8K, Repair R, Retention K.
    Panel B: 8-Token Intervention (Strong8 vs Random8 vs Aligned8) across 3 fresh archives & Llama-3.2-1B + Sampled-Reference D_p.
    """
    W, H = 1120, 495
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }',
        "  .title { font-size: 18px; font-weight: 700; fill: #0F172A; }",
        "  .subtitle { font-size: 12.5px; fill: #475569; }",
        "  .panel-title { font-size: 14.5px; font-weight: 700; fill: #0F172A; }",
        "  .axis { font-size: 11px; fill: #64748B; }",
        "  .lbl { font-size: 11px; font-weight: 600; fill: #1E293B; }",
        "  .sub { font-size: 10px; fill: #64748B; }",
        "  .val { font-size: 10px; font-weight: 700; fill: #0F172A; }",
        "  .callout { font-size: 11px; font-weight: 700; fill: #0F766E; }",
        "  .legend { font-size: 11px; fill: #334155; font-weight: 500; }",
        "</style>",
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>',
        '<text x="28" y="34" class="title">Selective Reasoning Distillation: Allocation Deconfounding, Repair vs. Retention &amp; Multi-Archive Replication</text>',
        '<text x="28" y="54" class="subtitle">Controlled 128,832-label comparisons on 2,013 Qwen3-0.6B trajectories (Panel A) and matched 8-of-64 token interventions (Panel B)</text>',
    ]

    # --- PANEL A: Allocation Deconfounding (Grouped Bars: GSM8K, Repair R, Retention K) ---
    ax0, ax1 = 62, 540
    ay_top, ay_bot = 114, 376
    parts.append(f'<text x="{ax0}" y="86" class="panel-title">A. Controlled Allocation Deconfounding (Qwen3-0.6B)</text>')

    # Legend for Panel A
    a_leg = [("GSM8K Acc", "#1D4ED8"), ("Repair (R)", "#0D9488"), ("Retention (K)", "#D97706")]
    lx = ax0
    for nm, col in a_leg:
        parts.append(f'<rect x="{lx}" y="94" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+14}" y="103" class="legend">{nm}</text>')
        lx += 14 + len(nm) * 6.8 + 16

    alloc_rows = [
        ("A: Full Pool", "Global top-s", 57.44, 30.81, 72.28),
        ("B: Window Pool", "256-tok window", 66.90, 40.38, 81.68),
        ("C: Rank 64", "Equal quota", 70.80, 41.69, 87.01),
        ("D: First 64", "Fixed span", 70.48, 38.14, 88.50),
        ("E: Var. Span", "Surprise span", 70.89, 39.48, 88.39),
    ]

    def ay(v: float) -> float:
        return ay_bot - (v - 20) / (95 - 20) * (ay_bot - ay_top)

    for tick in range(25, 96, 15):
        yy = ay(tick)
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="#F1F5F9" stroke-width="1"/>')
        parts.append(f'<text x="{ax0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{tick}%</text>')

    # Base GSM8K line (64.22%) — drawn AFTER bars so it's legible, badge placed cleanly above bar A
    by_base = ay(64.22)

    parts.append(f'<line x1="{ax0}" y1="{ay_bot}" x2="{ax1}" y2="{ay_bot}" stroke="#CBD5E1" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay_top}" x2="{ax0}" y2="{ay_bot}" stroke="#CBD5E1" stroke-width="1.3"/>')

    slot = (ax1 - ax0) / len(alloc_rows)
    bw = 21
    gap = 4
    cols = ["#1D4ED8", "#0D9488", "#D97706"]
    for i, (name, sub, acc, rep, ret) in enumerate(alloc_rows):
        gx = ax0 + i * slot + (slot - (3 * bw + 2 * gap)) / 2
        for j, val in enumerate([acc, rep, ret]):
            bx = gx + j * (bw + gap)
            by = ay(val)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{ay_bot-by:.1f}" rx="3" fill="{cols[j]}"/>')
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" class="val">{val + 1e-9:.1f}</text>')
        cx = ax0 + i * slot + slot / 2
        parts.append(f'<text x="{cx:.1f}" y="{ay_bot+16}" text-anchor="middle" class="lbl">{escape(name)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ay_bot+29}" text-anchor="middle" class="sub">{escape(sub)}</text>')

    parts.append(f'<line x1="{ax0}" y1="{by_base:.1f}" x2="{ax1}" y2="{by_base:.1f}" stroke="#DC2626" stroke-width="1.4" stroke-dasharray="5,3"/>')
    parts.append(f'<rect x="{ax0+4}" y="{by_base-16:.1f}" width="106" height="14" rx="3" fill="#FFFFFF" opacity="0.94" stroke="#FECACA" stroke-width="0.8"/>')
    parts.append(f'<text x="{ax0+9}" y="{by_base-5.5:.1f}" class="sub" fill="#DC2626" font-weight="700">Frozen base: 64.2%</text>')

    # Callout strip under Panel A
    parts.append(f'<rect x="{ax0}" y="422" width="{ax1-ax0}" height="32" rx="6" fill="#F0FDFA" stroke="#99F6E4"/>')
    parts.append(
        f'<text x="{(ax0+ax1)/2:.1f}" y="442" text-anchor="middle" class="callout">'
        'Windowing: +9.46 pp  |  Equal Quota: +3.90 pp  |  Ranking vs Span: +0.32 pp (18.1% churn)'
        "</text>"
    )

    # --- PANEL B: 8-Token Intervention (Top) + Sampled-Reference D_p Check (Bottom) ---
    bx0, bx1 = 605, 1086
    parts.append(f'<text x="{bx0}" y="86" class="panel-title">B. 8-of-64 Token Intervention (Strong8 vs Controls)</text>')

    # Legend for Panel B
    b_leg = [("Strong8", "#0F766E"), ("Random8", "#64748B"), ("Aligned8", "#CBD5E1")]
    lx = bx0
    for nm, col in b_leg:
        parts.append(f'<rect x="{lx}" y="94" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+14}" y="103" class="legend">{nm}</text>')
        lx += 14 + len(nm) * 6.8 + 18

    # Top half: 3 fresh archives + mean + MATH
    by_top, by_bot = 116, 266

    def by_fn(v: float) -> float:
        return by_bot - (v - 66) / (76 - 66) * (by_bot - by_top)

    for tick in [66, 68, 70, 72, 74, 76]:
        yy = by_fn(tick)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="#F1F5F9" stroke-width="1"/>')
        parts.append(f'<text x="{bx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{tick}%</text>')

    parts.append(f'<line x1="{bx0}" y1="{by_bot}" x2="{bx1}" y2="{by_bot}" stroke="#CBD5E1" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0}" y1="{by_top}" x2="{bx0}" y2="{by_bot}" stroke="#CBD5E1" stroke-width="1.3"/>')

    arch_rows = [
        ("Archive 1", "+3.79 pp", 73.77, 69.98, 68.57),
        ("Archive 2", "+1.74 pp", 71.99, 70.24, 68.84),
        ("Archive 3", "+3.87 pp", 73.01, 69.14, 68.92),
        ("3-Arch Mean", "+3.13 pp*", 72.92, 69.79, 68.78),
        ("MATH L1-3", "+0.63 (ns)", 71.15, 70.52, 70.45),
    ]
    bslot = (bx1 - bx0) / len(arch_rows)
    bbw = 21
    bgap = 3.5
    bcols = ["#0F766E", "#64748B", "#CBD5E1"]
    for i, (nm, dlt, s_v, r_v, a_v) in enumerate(arch_rows):
        gx = bx0 + i * bslot + (bslot - (3 * bbw + 2 * bgap)) / 2
        for j, val in enumerate([s_v, r_v, a_v]):
            x = gx + j * (bbw + bgap)
            y = by_fn(val)
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bbw}" height="{by_bot-y:.1f}" rx="3" fill="{bcols[j]}"/>')
            if j == 0:
                parts.append(f'<text x="{x+bbw/2:.1f}" y="{y-4:.1f}" text-anchor="middle" class="val">{val:.1f}</text>')
        cx = bx0 + i * bslot + bslot / 2
        parts.append(f'<text x="{cx:.1f}" y="{by_bot+15}" text-anchor="middle" class="lbl">{escape(nm)}</text>')
        dcol = "#059669" if not dlt.endswith("(ns)") else "#64748B"
        parts.append(f'<text x="{cx:.1f}" y="{by_bot+27}" text-anchor="middle" class="sub" fill="{dcol}" font-weight="700">{escape(dlt)}</text>')

    # Bottom half of Panel B: Horizontal effect-size card (Replication & Sampled-Reference Check)
    parts.append(f'<rect x="{bx0}" y="304" width="{bx1-bx0}" height="152" rx="8" fill="#F8FAFC" stroke="#E2E8F0"/>')
    parts.append(f'<text x="{bx0+14}" y="324" class="lbl">Cross-Family Replication &amp; Sampled-Reference Sensitivity (D_p)</text>')

    checks = [
        ("Qwen3-0.6B Fresh (Strong8 - Random8)", "+3.13 pp", "R: +6.36 | K: +1.34 | D_p = +4.50", "#0F766E"),
        ("Llama-3.2-1B Planned Replication", "+2.75 pp", "95% CI [1.16, 4.37], Holm p = 0.0022", "#2563EB"),
        ("Random-LoRA Noise Control vs Base", "-0.05 pp", "Greedy D = +20.86  ->  Sampled D_p = -0.04", "#DC2626"),
        ("External Suite (970 items: Minerva+MMLU)", "+3.08 pp", "Window-Full transfers; Strong-Rand +0.79 (ns)", "#D97706"),
    ]
    cy = 347
    for label, eff, detail, col in checks:
        parts.append(f'<circle cx="{bx0+20}" cy="{cy-3.5}" r="4" fill="{col}"/>')
        parts.append(f'<text x="{bx0+30}" y="{cy}" class="lbl">{escape(label)}</text>')
        parts.append(f'<text x="{bx1-14}" y="{cy}" text-anchor="end" class="val" fill="{col}">{escape(eff)}</text>')
        parts.append(f'<text x="{bx0+30}" y="{cy+13}" class="sub">{escape(detail)}</text>')
        cy += 27.5

    parts.append(
        '<text x="28" y="479" class="sub">'
        'Source: Verified 5-seed allocation (C051), 3-archive replication (C052), Llama-3.2-1B replication (C043), '
        'sampled-reference control (C052-RandLoRA), and external evaluation (C056) in analysis/icml_v7/body.tex.'
        "</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    (OUT_DIR / "accuracy_progression.svg").write_text(make_accuracy_progression_svg(), encoding="utf-8")
    (OUT_DIR / "selective_distillation_summary.svg").write_text(make_selective_distillation_svg(), encoding="utf-8")
    print("Wrote assets/accuracy_progression.svg and assets/selective_distillation_summary.svg")


if __name__ == "__main__":
    main()
