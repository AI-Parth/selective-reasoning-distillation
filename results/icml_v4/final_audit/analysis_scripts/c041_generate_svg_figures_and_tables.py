"""
C041 — Publication-Quality Vector SVG Figures (10 Figures) + Source Data + Booktabs LaTeX Tables
Zero external dependencies (pure Python SVG generator using Okabe-Ito colorblind-safe palette).
Generates all 10 requested figures under:
  D:\Research\results\icml_v4\final_audit\figures\fig01..fig10.svg
and underlying JSON source data under:
  D:\Research\results\icml_v4\final_audit\figure_source_data\
plus booktabs LaTeX tables under:
  D:\Research\results\icml_v4\final_audit\14_MANUSCRIPT_READY_TABLES.tex
"""
import json
from pathlib import Path

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#666666"


def svg_header(w, h, title):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#111;} .t{font-size:13px;font-weight:bold;} .ax{font-size:11px;} .tk{font-size:10px;fill:#333;} .lg{font-size:10px;}</style>',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="22" text-anchor="middle" class="t">{title}</text>',
    ]


def line_plot_svg(path: Path, title, xlabel, ylabel, series, xlim, ylim, hlines=None, w=560, h=340):
    L, R, T, B = 64, 24, 38, 52
    pw, ph = w - L - R, h - T - B
    def sx(x): return L + (x - xlim[0]) / (xlim[1] - xlim[0]) * pw
    def sy(y): return T + ph - (y - ylim[0]) / (ylim[1] - ylim[0]) * ph

    out = svg_header(w, h, title)
    # Grid & axes
    for i in range(5):
        yv = ylim[0] + i * (ylim[1] - ylim[0]) / 4
        py = sy(yv)
        out.append(f'<line x1="{L}" y1="{py:.1f}" x2="{w-R}" y2="{py:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
        out.append(f'<text x="{L-8}" y="{py+3:.1f}" text-anchor="end" class="tk">{yv:.1f}</text>')
    out.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T+ph}" stroke="#222" stroke-width="1.2"/>')
    out.append(f'<line x1="{L}" y1="{T+ph}" x2="{w-R}" y2="{T+ph}" stroke="#222" stroke-width="1.2"/>')
    out.append(f'<text x="{L+pw/2:.1f}" y="{h-12}" text-anchor="middle" class="ax">{xlabel}</text>')
    out.append(f'<text x="18" y="{T+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 18 {T+ph/2:.1f})" class="ax">{ylabel}</text>')

    if hlines:
        for yv, lbl, col in hlines:
            py = sy(yv)
            out.append(f'<line x1="{L}" y1="{py:.1f}" x2="{w-R}" y2="{py:.1f}" stroke="{col}" stroke-dasharray="5,4" stroke-width="1.2"/>')
            out.append(f'<text x="{w-R-4}" y="{py-4:.1f}" text-anchor="end" class="tk" fill="{col}">{lbl}</text>')

    # X ticks from first series
    xs_ref = series[0]["x"]
    xlabels = series[0].get("xlabels", [str(v) for v in xs_ref])
    for xv, xl in zip(xs_ref, xlabels):
        px = sx(xv)
        out.append(f'<line x1="{px:.1f}" y1="{T+ph}" x2="{px:.1f}" y2="{T+ph+4}" stroke="#222"/>')
        out.append(f'<text x="{px:.1f}" y="{T+ph+16}" text-anchor="middle" class="tk">{xl}</text>')

    # Series
    for s_idx, s in enumerate(series):
        col = s["color"]
        pts = [(sx(x), sy(y)) for x, y in zip(s["x"], s["y"])]
        if len(pts) > 1 and not s.get("scatter_only"):
            d = " ".join(f"{'M' if i==0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
            out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        errs = s.get("yerr")
        for i, (px, py) in enumerate(pts):
            if errs and errs[i] > 0:
                y1, y2 = sy(s["y"][i] - errs[i]), sy(s["y"][i] + errs[i])
                out.append(f'<line x1="{px:.1f}" y1="{y1:.1f}" x2="{px:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.3"/>')
                out.append(f'<line x1="{px-3:.1f}" y1="{y1:.1f}" x2="{px+3:.1f}" y2="{y1:.1f}" stroke="{col}" stroke-width="1.3"/>')
                out.append(f'<line x1="{px-3:.1f}" y1="{y2:.1f}" x2="{px+3:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.3"/>')
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{col}" stroke="#fff" stroke-width="0.8"/>')
        # Legend entry
        lx, ly = L + 12, T + 14 + s_idx * 16
        out.append(f'<rect x="{lx}" y="{ly-7}" width="12" height="4" fill="{col}"/>')
        out.append(f'<text x="{lx+17}" y="{ly-2}" class="lg">{s["label"]}</text>')

    out.append("</svg>")
    path.write_text("\n".join(out), encoding="utf-8")


def forest_plot_svg(path: Path, title, xlabel, rows, xlim, w=580, h=340):
    # rows: [(label, est, lo, hi, color)]
    L, R, T, B = 205, 24, 38, 48
    pw, ph = w - L - R, h - T - B
    def sx(x): return L + (x - xlim[0]) / (xlim[1] - xlim[0]) * pw
    out = svg_header(w, h, title)
    # Zero line
    zx = sx(0.0)
    out.append(f'<line x1="{zx:.1f}" y1="{T}" x2="{zx:.1f}" y2="{T+ph}" stroke="#444" stroke-dasharray="4,3" stroke-width="1.2"/>')
    out.append(f'<line x1="{L}" y1="{T+ph}" x2="{w-R}" y2="{T+ph}" stroke="#222" stroke-width="1.2"/>')
    for i in range(5):
        xv = xlim[0] + i * (xlim[1] - xlim[0]) / 4
        px = sx(xv)
        out.append(f'<text x="{px:.1f}" y="{T+ph+16}" text-anchor="middle" class="tk">{xv:+.1f}</text>')
    out.append(f'<text x="{L+pw/2:.1f}" y="{h-10}" text-anchor="middle" class="ax">{xlabel}</text>')

    step = ph / (len(rows) + 1)
    for i, (lbl, est, lo, hi, col) in enumerate(rows):
        py = T + (i + 1) * step
        out.append(f'<text x="{L-8}" y="{py+3:.1f}" text-anchor="end" class="tk">{lbl}</text>')
        out.append(f'<line x1="{sx(lo):.1f}" y1="{py:.1f}" x2="{sx(hi):.1f}" y2="{py:.1f}" stroke="{col}" stroke-width="2.2"/>')
        out.append(f'<circle cx="{sx(est):.1f}" cy="{py:.1f}" r="4.5" fill="{col}"/>')
        out.append(f'<text x="{sx(hi)+6:.1f}" y="{py+3:.1f}" class="tk">{est:+.2f}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out), encoding="utf-8")


def main():
    v4 = Path(r"D:\Research\results\icml_v4")
    fig_dir = v4 / "final_audit/figures"
    src_dir = v4 / "final_audit/figure_source_data"
    fig_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    c039 = json.loads((v4 / "C039_repair_retention/c039_verified_stats.json").read_text(encoding="utf-8"))
    c036 = json.loads((v4 / "C036_external_gen/c036_verified_stats.json").read_text(encoding="utf-8"))
    c037 = json.loads((v4 / "C037_long_decode/c037_verified_stats.json").read_text(encoding="utf-8"))
    c026 = json.loads(Path(r"D:\Research\results\icml_v3\C026_min_corrective\c026_3seed_verified_stats.json").read_text(encoding="utf-8"))
    c026_s0 = json.loads(Path(r"D:\Research\results\icml_v3\C026_min_corrective\c026_s0\c026_verified_stats.json").read_text(encoding="utf-8"))
    c028 = json.loads(Path(r"D:\Research\results\icml_v3\C028_moderate_band\c028_3seed_verified_stats.json").read_text(encoding="utf-8"))

    # Fig 1: Local Repair Paradox (FixFlip vs GSM8K)
    f1 = [
        ("E5 sparse_topkl", 43.33, 54.51, C_RED),
        ("E5 kl_prop", 38.36, 71.72, C_BLUE),
        ("E21 48/64", 42.11, 73.92, C_GREEN),
        ("E21 56/64", 39.36, 73.14, C_SKY),
        ("E21 64/64 (all-aligned)", 26.08, 69.04, C_ORANGE),
    ]
    line_plot_svg(
        fig_dir / "fig01_local_repair_paradox.svg",
        "Fig 1: Two Opposite Local-Agreement Failures (Qwen3-0.6B, 3 Seeds)",
        "Local Repair-Fork Agreement FixFlip (%, n=570)", "GSM8K Greedy Accuracy (%, n=1,319)",
        [{"x": [x[1]], "y": [x[2]], "label": f"{x[0]} ({x[1]:.1f}%, {x[2]:.2f}%)", "color": x[3], "scatter_only": True} for x in f1],
        xlim=(22, 48), ylim=(50, 78), hlines=[(64.22, "Base Qwen3-0.6B (64.22%)", C_GRAY)]
    )
    (src_dir / "fig01.json").write_text(json.dumps(f1, indent=2), encoding="utf-8")

    # Fig 2: Complete 7-Point E20/E21 Coverage Sweep (21 models)
    real_x = [33.9, 35.5, 38.5, 52.3, 75.0, 87.5, 100.0]
    e21_y = [71.01, 72.55, 73.62, 73.49, 73.92, 73.14, 69.04]
    e21_sd = [0.31, 0.27, 0.26, 0.79, 0.85, 0.50, 0.16]
    line_plot_svg(
        fig_dir / "fig02_coverage_sweep.svg",
        "Fig 2: 7-Point Supervision Composition Curve (21 Models, 3 Seeds)",
        "Realized Teacher-Aligned Coverage (%)", "GSM8K Accuracy (%, Mean ± Seed SD)",
        [{"x": real_x, "y": e21_y, "yerr": e21_sd, "xlabels": [f"{v:.0f}%" for v in real_x], "label": "E20/E21 (64 labels/trace)", "color": C_BLUE}],
        xlim=(28, 105), ylim=(63, 76), hlines=[(64.22, "Base (64.22%)", C_GRAY)]
    )
    (src_dir / "fig02.json").write_text(json.dumps({"realized_aligned": real_x, "gsm_mean": e21_y, "gsm_sd": e21_sd}, indent=2), encoding="utf-8")

    # Fig 3: Repair-Retention Decomposition (C039)
    p_map = {r["policy"]: r for r in c039["policies"]}
    rr_list = [
        ("E5_sparse_topkl", C_RED), ("E21_64_64", C_ORANGE), ("C026_strong_0", C_SKY),
        ("C026_strong_8", C_BLUE), ("E20_16_64", C_PURPLE), ("C028_notch", C_GREEN),
    ]
    line_plot_svg(
        fig_dir / "fig03_repair_retention.svg",
        "Fig 3: Conditional Repair (R) vs. Retention (K) Profile (GSM8K, 3 Seeds)",
        "Conditional Retention K = P(corr | base corr) (%)", "Conditional Repair R = P(corr | base err) (%)",
        [{"x": [p_map[p]["K_retention_rate_pp"]], "y": [p_map[p]["R_repair_rate_pp"]], "label": f"{p} (K={p_map[p]['K_retention_rate_pp']:.1f}%, R={p_map[p]['R_repair_rate_pp']:.1f}%)", "color": col, "scatter_only": True} for p, col in rr_list],
        xlim=(64, 94), ylim=(26, 50)
    )
    (src_dir / "fig03.json").write_text(json.dumps({p: p_map[p] for p, _ in rr_list}, indent=2), encoding="utf-8")

    # Fig 4: C026 Corrective Dose Response (3-seed + Seed-0 pilots clearly separated)
    ks3 = [0, 4, 8, 14.94]
    ys3 = [c026["arms_3seed"][a]["gsm_mean"] for a in ("strong_0", "strong_4", "strong_8", "strong_16")]
    sd3 = [c026["arms_3seed"][a]["gsm_sd"] for a in ("strong_0", "strong_4", "strong_8", "strong_16")]
    line_plot_svg(
        fig_dir / "fig04_corrective_dose.svg",
        "Fig 4: C026 Corrective Dose Response (n=1,950 Traces, 56/64 Aligned Fixed)",
        "Realized Strong Corrective Labels (out of 64)", "GSM8K Accuracy (%, Mean ± Seed SD)",
        [
            {"x": ks3, "y": ys3, "yerr": sd3, "xlabels": ["0", "4", "8", "14.9*"], "label": "Strong (3-seed mean ± SD)", "color": C_BLUE},
            {"x": [1, 2], "y": [c026_s0["arms"]["strong_1"]["gsm8k_acc_pp"], c026_s0["arms"]["strong_2"]["gsm8k_acc_pp"]], "label": "Strong k=1,2 (Seed-0 pilot only)", "color": C_SKY, "scatter_only": True},
            {"x": [8], "y": [c026["arms_3seed"]["mod_8"]["gsm_mean"]], "yerr": [c026["arms_3seed"]["mod_8"]["gsm_sd"]], "label": "mod_8 (3-seed)", "color": C_ORANGE, "scatter_only": True},
            {"x": [8], "y": [c026["arms_3seed"]["rand_8"]["gsm_mean"]], "yerr": [c026["arms_3seed"]["rand_8"]["gsm_sd"]], "label": "rand_8 (3-seed)", "color": C_PURPLE, "scatter_only": True},
        ],
        xlim=(-1, 16.5), ylim=(68, 75.5)
    )
    (src_dir / "fig04.json").write_text(json.dumps({"3seed": c026["arms_3seed"], "s0_pilots": {"strong_1": c026_s0["arms"]["strong_1"], "strong_2": c026_s0["arms"]["strong_2"]}}, indent=2), encoding="utf-8")

    # Fig 5: Notch Supervision Comparisons (Paired 95% CIs)
    f5_rows = [
        ("Notch − C028 retain (GSM8K)", 1.44, 0.28, 2.60, C_GREEN),
        ("Notch − C028 swap (GSM8K)", 1.14, -0.03, 2.27, C_BLUE),
        ("Notch − E21 48/64 (GSM8K)", 0.35, -0.81, 1.57, C_SKY),
        ("Notch − C026 strong_16 (GSM8K)", 0.20, -0.96, 1.39, C_ORANGE),
        ("Notch − retain (C036 Indep 1043)", c036["contrasts"]["P2_notch_vs_retain"]["indep_pooled_1043"]["delta_pp"],
         c036["contrasts"]["P2_notch_vs_retain"]["indep_pooled_1043"]["ci95"][0],
         c036["contrasts"]["P2_notch_vs_retain"]["indep_pooled_1043"]["ci95"][1], C_GREEN),
        ("Notch − retain (C036 GSM-Plus)", c036["contrasts"]["P2_notch_vs_retain"]["gsm_plus_600"]["delta_pp"],
         c036["contrasts"]["P2_notch_vs_retain"]["gsm_plus_600"]["ci95"][0],
         c036["contrasts"]["P2_notch_vs_retain"]["gsm_plus_600"]["ci95"][1], C_PURPLE),
    ]
    forest_plot_svg(fig_dir / "fig05_notch_comparisons.svg", "Fig 5: Notch Supervision Paired Contrasts (3-Seed, 95% CI)", "Accuracy Difference (percentage points)", f5_rows, xlim=(-3.5, 4.5))
    (src_dir / "fig05.json").write_text(json.dumps(f5_rows, indent=2), encoding="utf-8")

    # Fig 6: Spacing vs Composition (C025 vs C026)
    f6_rows = [
        ("C025 spread − cluster (GSM8K)", 0.23, -0.83, 1.29, C_GRAY),
        ("C025 spread − cluster (MATH)", 0.00, -2.80, 2.80, C_GRAY),
        ("C026 strong_4 − strong_0 (GSM8K)", 2.43, 0.98, 3.89, C_SKY),
        ("C026 strong_8 − strong_0 (GSM8K)", 3.18, 1.59, 4.68, C_BLUE),
        ("C026 strong_8 − rand_8 (GSM8K)", 2.07, 0.53, 3.61, C_GREEN),
        ("C026 strong_8 − mod_8 (GSM8K)", 1.64, 0.18, 3.08, C_ORANGE),
    ]
    forest_plot_svg(fig_dir / "fig06_spacing_vs_composition.svg", "Fig 6: Spatial Spacing Null (C025) vs. Composition Effects (C026)", "Paired Difference (pp, 3-Seed 95% CI)", f6_rows, xlim=(-3.5, 6.0))
    (src_dir / "fig06.json").write_text(json.dumps(f6_rows, indent=2), encoding="utf-8")

    # Fig 7: C036 External Generalization Forest Plot
    c = c036["contrasts"]
    f7_rows = [
        ("P1 strong_8−0 | Indep (n=1043)", c["P1_strong8_vs_strong0"]["indep_pooled_1043"]["delta_pp"], *c["P1_strong8_vs_strong0"]["indep_pooled_1043"]["ci95"], C_BLUE),
        ("P1 strong_8−0 | Orca-Math (500)", c["P1_strong8_vs_strong0"]["orca_math_500"]["delta_pp"], *c["P1_strong8_vs_strong0"]["orca_math_500"]["ci95"], C_BLUE),
        ("P1 strong_8−0 | AQuA-Num (500)", c["P1_strong8_vs_strong0"]["aqua_num_500"]["delta_pp"], *c["P1_strong8_vs_strong0"]["aqua_num_500"]["ci95"], C_BLUE),
        ("P1 strong_8−0 | GSM-Plus* (600)", c["P1_strong8_vs_strong0"]["gsm_plus_600"]["delta_pp"], *c["P1_strong8_vs_strong0"]["gsm_plus_600"]["ci95"], C_SKY),
        ("P2 notch−retain | Indep (n=1043)", c["P2_notch_vs_retain"]["indep_pooled_1043"]["delta_pp"], *c["P2_notch_vs_retain"]["indep_pooled_1043"]["ci95"], C_GREEN),
        ("P2 notch−retain | AQuA-Num (500)", c["P2_notch_vs_retain"]["aqua_num_500"]["delta_pp"], *c["P2_notch_vs_retain"]["aqua_num_500"]["ci95"], C_GREEN),
        ("P2 notch−retain | GSM-Plus* (600)", c["P2_notch_vs_retain"]["gsm_plus_600"]["delta_pp"], *c["P2_notch_vs_retain"]["gsm_plus_600"]["ci95"], C_ORANGE),
        ("S8 kl_prop−sparse | Indep (1043)", c["S8_kl_prop_vs_sparse"]["indep_pooled_1043"]["delta_pp"], *c["S8_kl_prop_vs_sparse"]["indep_pooled_1043"]["ci95"], C_RED),
    ]
    forest_plot_svg(fig_dir / "fig07_external_generalization.svg", "Fig 7: C036 Unseen External Generalization (*Template-Clustered)", "Paired Difference (pp, 10,000-Draw 95% CI)", f7_rows, xlim=(-4.0, 14.0), h=380)
    (src_dir / "fig07.json").write_text(json.dumps(f7_rows, indent=2), encoding="utf-8")

    # Fig 8: C037 Decoding-Budget Sensitivity (512..4096, 3 Seeds, MATH & GSM8K)
    caps_x = [9, 10, 11, 12]
    caps_lbl = ["512", "1024", "2048", "4096"]
    t_gsm = c037["table"]["gsm8k"]
    line_plot_svg(
        fig_dir / "fig08_decoding_budget_gsm8k.svg",
        "Fig 8: C037 Exact Nested Decoding Budget (GSM8K, 3-Seed, 0 Drift)",
        "Exact Nested Decoding Cap (Tokens)", "GSM8K Accuracy (%, 3-Seed Mean)",
        [
            {"x": caps_x, "y": [t_gsm["C028_notch"][k]["mean"] for k in caps_lbl], "xlabels": caps_lbl, "label": "C028 notch", "color": C_GREEN},
            {"x": caps_x, "y": [t_gsm["C028_retain"][k]["mean"] for k in caps_lbl], "label": "C028 retain", "color": C_ORANGE},
            {"x": caps_x, "y": [t_gsm["C026_strong_8"][k]["mean"] for k in caps_lbl], "label": "C026 strong_8", "color": C_BLUE},
            {"x": caps_x, "y": [t_gsm["C026_strong_0"][k]["mean"] for k in caps_lbl], "label": "C026 strong_0", "color": C_RED},
        ],
        xlim=(8.7, 12.3), ylim=(67, 76.5)
    )
    (src_dir / "fig08.json").write_text(json.dumps(c037["table"], indent=2), encoding="utf-8")

    # Fig 9: Cross-Capacity & Cross-Family Generalization (E25 + C028)
    f9_rows = [
        ("Qwen3-0.6B: 16/64 − 0/64 (GSM8K)", 2.60, 1.44, 3.77, C_BLUE),
        ("Qwen3-0.6B: 32/64 − 0/64 (GSM8K)", 2.48, 1.19, 3.77, C_BLUE),
        ("Qwen3-1.7B: 16/64 − 0/64 (GSM8K)", 0.33, -0.48, 1.14, C_ORANGE),
        ("Qwen3-1.7B: 32/64 − 0/64 (GSM8K)", -0.25, -1.09, 0.61, C_ORANGE),
        ("Llama-3.2-1B: 32/64 − 0/64 (GSM8K)", 1.06, -0.25, 2.35, C_GREEN),
        ("Llama-3.2-1B: 32/64 − 0/64 (MATH, 2s)", 5.46, 2.31, 8.82, C_GREEN),
        ("C028 1.7B−0.6B swap interact (GSM)", 0.20, -1.14, 1.57, C_PURPLE),
    ]
    forest_plot_svg(fig_dir / "fig09_cross_capacity.svg", "Fig 9: Cross-Capacity & Cross-Family Generalization (E25 & C028)", "Paired Difference (pp, 95% CI)", f9_rows, xlim=(-3.0, 10.5), h=360)
    (src_dir / "fig09.json").write_text(json.dumps(f9_rows, indent=2), encoding="utf-8")

    # Fig 10: Gradient Conflict (E24 3-Seed + C020 PCGrad Null)
    f10_rows = [
        ("E24 cov_0pct cos(c, pres_cp) ×10", -5.64, -6.05, -5.23, C_RED),
        ("E24 cov_50pct cos(c, pres_cp) ×10", -4.08, -4.65, -3.51, C_BLUE),
        ("C020 PCGrad − Std (GSM8K pp, 2s)", -0.61, -2.16, 0.99, C_ORANGE),
        ("C020 PCGrad − Std (MATH pp, 2s)", 1.26, -2.52, 5.25, C_SKY),
    ]
    forest_plot_svg(fig_dir / "fig10_gradient_conflict.svg", "Fig 10: E24 Gradient Conflict (3s) & C020 PCGrad Null (1.98× Cost)", "Scaled Cosine (×10) / Accuracy Difference (pp)", f10_rows, xlim=(-7.0, 6.5), h=300)
    (src_dir / "fig10.json").write_text(json.dumps(f10_rows, indent=2), encoding="utf-8")

    # Booktabs LaTeX Tables (14_MANUSCRIPT_READY_TABLES.tex)
    tex = r"""% C041 / C042 Manuscript-Ready Booktabs Tables (Verified C001-C039)
% Requires \usepackage{booktabs}
\begin{table}[t]
\centering
\caption{Three-seed supervision composition sweep on GSM8K ($n{=}1{,}319$) and MATH-500 L1--3 ($n{=}238$) at fixed 64 labels/trace (\texttt{Qwen3-0.6B}, $128{,}832$ labels/epoch). Conditional repair $R$ and retention $K$ are computed relative to frozen base \texttt{Qwen3-0.6B} ($64.22\%$, $847/1{,}319$).}
\label{tab:coverage_sweep}
\begin{tabular}{rrrrrrr}
\toprule
Reserved & Realized Aligned & GSM8K (\%) & MATH (\%) & $R$ (\%) & $K$ (\%) & Trunc. \\
\midrule
0/64  & 33.9\%  & 71.01 $\pm$ 0.31 & 66.81 & 42.73 & 86.78 & 86.7 \\
8/64  & 35.5\%  & 72.55 $\pm$ 0.27 & 69.61 & 45.76 & 87.49 & 77.3 \\
16/64 & 38.5\%  & 73.62 $\pm$ 0.26 & 70.31 & 45.13 & 89.49 & 73.7 \\
32/64 & 52.3\%  & 73.49 $\pm$ 0.79 & 69.19 & 44.92 & 89.41 & 72.7 \\
48/64 & 75.0\%  & 73.92 $\pm$ 0.85 & 69.61 & 45.06 & 90.00 & 55.0 \\
56/64 & 87.5\%  & 73.14 $\pm$ 0.50 & 69.89 & 43.01 & 89.93 & 44.0 \\
64/64 & 100.0\% & 69.04 $\pm$ 0.16 & 70.45 & 32.06 & 89.65 & 30.3 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Preregistered genuinely unseen external generalization (\texttt{C036}, $n{=}1{,}643$ deduplicated problems; $4{,}050$ overlapping items excluded). Independent pooled ($n{=}1{,}043$) combines \texttt{Orca-Math-500}, \texttt{AQuA-Num-500}, and \texttt{AIMO-AMC-43}. \texttt{GSM-Plus-600} is template-clustered across 490 source templates. All CIs use 10,000 clustered bootstrap draws; Primary Family $p$-values are Holm-adjusted.}
\label{tab:external_gen}
\begin{tabular}{lrrrr}
\toprule
Contrast (3 Seeds unless noted) & Indep. Pooled (1,043) & Orca-Math (500) & AQuA-Num (500) & GSM-Plus* (600) \\
\midrule
P1: \texttt{strong\_8} $-$ \texttt{strong\_0} & \textbf{+2.17} [0.61, 3.80] & +3.27 & +1.27 & \textbf{+4.83} [2.24, 7.44] \\
P2: \texttt{notch} $-$ \texttt{retain} & \textbf{+1.47} [0.19, 2.78] & +0.27 & +2.60 & $-$0.22 [$-$2.19, 1.75] \\
S3: \texttt{notch} $-$ \texttt{swap} & +1.02 [$-$0.35, 2.36] & $-$0.80 & +2.80 & +0.17 [$-$1.68, 2.02] \\
S4: \texttt{notch} $-$ \texttt{strong\_16} & +0.77 [$-$0.51, 2.08] & +0.33 & +1.27 & +1.61 [$-$0.38, 3.64] \\
S8: \texttt{kl\_prop} $-$ \texttt{sparse} & \textbf{+9.11} [7.19, 11.06] & +6.87 & +11.93 & \textbf{+17.56} [14.25, 20.87] \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Three-seed exact single-trajectory nested decoding (\texttt{C037}, 0 prefix drift across all 12 primary checkpoints). Paired 95\% CIs use 10,000 question-cluster bootstrap draws.}
\label{tab:long_decode}
\begin{tabular}{llrrrrr}
\toprule
Contrast & Dataset & 512 & 1,024 & 2,048 & 4,096 & DiD (4096$-$1024) \\
\midrule
\texttt{strong\_8} $-$ \texttt{strong\_0} & GSM8K & +1.74 & +3.01 & +2.96 & \textbf{+3.08} [1.52, 4.62] & +0.08 [$-$0.18, 0.33] \\
\texttt{strong\_8} $-$ \texttt{strong\_0} & MATH L1--3 & $-$3.36 & $-$1.12 & $-$0.98 & $-$1.12 [$-$4.48, 2.24] & 0.00 [$-$2.24, 2.24] \\
\texttt{notch} $-$ \texttt{retain} & GSM8K & +1.52 & +1.59 & +1.34 & \textbf{+1.26} [0.05, 2.43] & $-$0.33 [$-$0.66, $-$0.03] \\
\texttt{notch} $-$ \texttt{retain} & MATH L1--3 & +0.70 & $-$0.28 & $-$0.28 & $-$0.70 [$-$3.50, 2.24] & $-$0.42 [$-$2.66, 1.82] \\
\bottomrule
\end{tabular}
\end{table}
"""
    (v4 / "final_audit/14_MANUSCRIPT_READY_TABLES.tex").write_text(tex, encoding="utf-8")
    print("Generated all 10 publication SVG figures, source JSONs, and 14_MANUSCRIPT_READY_TABLES.tex cleanly!")


if __name__ == "__main__":
    main()
