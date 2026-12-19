"""Generate publication-quality editable vector SVG figures for ICML v6 (C051-C056) directly from verified JSON reports."""
import json
from pathlib import Path

ROOT = Path(r"D:\Research\results\icml_v6")
FIG_DIR = ROOT / "final_audit" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PAL = {
    "navy": "#1B365D",
    "blue": "#2B6CB0",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "slate": "#475569",
    "light": "#E2E8F0",
    "grid": "#CBD5E1",
    "bg": "#FFFFFF",
    "text": "#0F172A",
    "muted": "#64748B",
}


def svg_header(w, h, title):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'  <title>{title}</title>\n'
        f'  <style>\n'
        f'    text {{ font-family: "Segoe UI", Arial, Helvetica, sans-serif; fill: {PAL["text"]}; }}\n'
        f'    .title {{ font-size: 16px; font-weight: 700; }}\n'
        f'    .sub {{ font-size: 12px; fill: {PAL["muted"]}; }}\n'
        f'    .panel {{ font-size: 13px; font-weight: 700; }}\n'
        f'    .axis {{ font-size: 11px; fill: {PAL["slate"]}; }}\n'
        f'    .val {{ font-size: 10.5px; font-weight: 600; }}\n'
        f'    .ann {{ font-size: 10px; }}\n'
        f'  </style>\n'
        f'  <rect width="{w}" height="{h}" fill="{PAL["bg"]}"/>\n'
    )


def build_fig1_c051():
    d = json.loads((ROOT / "C051_global_vs_span" / "c051_verified_stats.json").read_text(encoding="utf-8"))
    s012 = json.loads((ROOT / "C051_global_vs_span" / "s012" / "c051_s012_summary.json").read_text(encoding="utf-8"))
    g = d["datasets"]["gsm8k"]
    arms = [
        ("A_GlobalFull", "A: GlobalFull\n(4.7% al.)", PAL["red"]),
        ("B_GlobalWindow", "B: GlobalWin\n(32.9% al.)", PAL["amber"]),
        ("C_WindowTop64", "C: WinTop64\n(33.9% al.)", PAL["blue"]),
        ("D_Fixed64", "D: Fixed64\n(81.2% al.)", PAL["teal"]),
        ("E_Span", "E: Span\n(3 seeds)", PAL["navy"]),
    ]
    # Mean cf flip acc from s012
    cf_by_arm = {}
    for r in s012["runs"]:
        cf_by_arm.setdefault(r["arm"], []).append(r["cf_imitation"]["cf_splitB_flip_true_acc"])
    cf_mean = {k: sum(v) / len(v) for k, v in cf_by_arm.items()}

    W, H = 980, 400
    parts = [svg_header(W, H, "C051 Deconfounding Global vs Span Supervision")]
    parts.append(f'  <text x="24" y="28" class="title">C051: Deconfounding Global vs. Windowed Supervision Under One Unified Trainer (5 Seeds, 128,832 Labels/Ep)</text>\n')
    parts.append(f'  <text x="24" y="46" class="sub">GSM8K (n=1,319, base 64.22%). Candidate-window restriction (B-A) recovers +9.46 pp and per-trace quotas (C-B) add +3.90 pp (both p_holm = 3e-5).</text>\n')

    # Left panel: GSM8K accuracy bars
    lx0, ly0, lw, lh = 65, 80, 420, 240
    ymin, ymax = 50.0, 76.0
    def sy(v): return ly0 + lh - (v - ymin) / (ymax - ymin) * lh

    parts.append(f'  <text x="{lx0}" y="70" class="panel">(a) End-to-End GSM8K Accuracy (Mean ± SD)</text>\n')
    for tick in (50, 55, 60, 65, 70, 75):
        y = sy(tick)
        parts.append(f'  <line x1="{lx0}" y1="{y:.1f}" x2="{lx0+lw}" y2="{y:.1f}" stroke="{PAL["grid"]}" stroke-dasharray="2,3"/>\n')
        parts.append(f'  <text x="{lx0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{tick}%</text>\n')
    # Base line
    yb = sy(64.22)
    parts.append(f'  <line x1="{lx0}" y1="{yb:.1f}" x2="{lx0+lw}" y2="{yb:.1f}" stroke="{PAL["slate"]}" stroke-width="1.4" stroke-dasharray="5,4"/>\n')
    parts.append(f'  <text x="{lx0+lw-2}" y="{yb-5:.1f}" text-anchor="end" class="ann" fill="{PAL["slate"]}">Base 64.22%</text>\n')

    bw = 54
    gap = (lw - len(arms) * bw) / (len(arms) + 1)
    cx_list = []
    for i, (k, lbl, col) in enumerate(arms):
        st = g["arms"][k]
        acc, sd = st["acc_mean"], st["acc_sd"]
        x = lx0 + gap + i * (bw + gap)
        cx = x + bw / 2
        cx_list.append(cx)
        y = sy(acc)
        parts.append(f'  <rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{ly0+lh-y:.1f}" fill="{col}" rx="3" opacity="0.90"/>\n')
        # SD error bar
        y1, y2 = sy(acc + sd), sy(acc - sd)
        parts.append(f'  <line x1="{cx:.1f}" y1="{y1:.1f}" x2="{cx:.1f}" y2="{y2:.1f}" stroke="{PAL["text"]}" stroke-width="1.6"/>\n')
        parts.append(f'  <line x1="{cx-6:.1f}" y1="{y1:.1f}" x2="{cx+6:.1f}" y2="{y1:.1f}" stroke="{PAL["text"]}" stroke-width="1.6"/>\n')
        parts.append(f'  <line x1="{cx-6:.1f}" y1="{y2:.1f}" x2="{cx+6:.1f}" y2="{y2:.1f}" stroke="{PAL["text"]}" stroke-width="1.6"/>\n')
        parts.append(f'  <text x="{cx:.1f}" y="{y1-6:.1f}" text-anchor="middle" class="val">{acc:.2f}%</text>\n')
        l1, l2 = lbl.split("\n")
        parts.append(f'  <text x="{cx:.1f}" y="{ly0+lh+16}" text-anchor="middle" class="axis">{l1}</text>\n')
        parts.append(f'  <text x="{cx:.1f}" y="{ly0+lh+29}" text-anchor="middle" class="ann" fill="{PAL["muted"]}">{l2}</text>\n')

    # Callouts for B-A and C-B
    parts.append(f'  <path d="M {cx_list[0]:.1f} {sy(57.44)-26:.1f} L {cx_list[0]:.1f} 92 L {cx_list[1]:.1f} 92 L {cx_list[1]:.1f} {sy(66.90)-24:.1f}" fill="none" stroke="{PAL["navy"]}" stroke-width="1.3"/>\n')
    parts.append(f'  <text x="{(cx_list[0]+cx_list[1])/2:.1f}" y="87" text-anchor="middle" class="val" fill="{PAL["navy"]}">+9.46 pp***</text>\n')
    parts.append(f'  <path d="M {cx_list[1]+6:.1f} {sy(66.90)-24:.1f} L {cx_list[1]+6:.1f} 106 L {cx_list[2]:.1f} 106 L {cx_list[2]:.1f} {sy(70.80)-24:.1f}" fill="none" stroke="{PAL["blue"]}" stroke-width="1.3"/>\n')
    parts.append(f'  <text x="{(cx_list[1]+cx_list[2])/2+3:.1f}" y="102" text-anchor="middle" class="val" fill="{PAL["blue"]}">+3.90 pp***</text>\n')
    parts.append(f'  <line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{PAL["text"]}" stroke-width="1.2"/>\n')

    # Right panel: Repair R, Retention K, and Local CF Flip Imitation (A-D)
    rx0, ry0, rw, rh = 550, 80, 400, 240
    parts.append(f'  <text x="{rx0}" y="70" class="panel">(b) Repair (R), Retention (K) &amp; Local Flip Imitation</text>\n')
    rmin, rmax = 25.0, 95.0
    def sry(v): return ry0 + rh - (v - rmin) / (rmax - rmin) * rh
    for tick in (30, 45, 60, 75, 90):
        y = sry(tick)
        parts.append(f'  <line x1="{rx0}" y1="{y:.1f}" x2="{rx0+rw}" y2="{y:.1f}" stroke="{PAL["grid"]}" stroke-dasharray="2,3"/>\n')
        parts.append(f'  <text x="{rx0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{tick}%</text>\n')

    xs = [rx0 + 45 + i * 100 for i in range(4)]
    r_keys = ["A_GlobalFull", "B_GlobalWindow", "C_WindowTop64", "D_Fixed64"]
    r_lbls = ["A: GlobalFull", "B: GlobalWin", "C: WinTop64", "D: Fixed64"]
    series = [
        ("Retention K (%)", [g["arms"][k]["K_mean"] for k in r_keys], PAL["teal"], "solid"),
        ("Repair R (%)", [g["arms"][k]["R_mean"] for k in r_keys], PAL["blue"], "solid"),
        ("Local CF Flip Imit. (%)", [cf_mean[k] for k in r_keys], PAL["red"], "4,3"),
    ]
    for name, vals, col, dash in series:
        pts = " ".join(f"{xs[i]:.1f},{sry(vals[i]):.1f}" for i in range(4))
        da = f' stroke-dasharray="{dash}"' if dash != "solid" else ""
        parts.append(f'  <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4"{da}/>\n')
        for i, v in enumerate(vals):
            dy = -9 if name.startswith("Retention") else (15 if name.startswith("Repair") else -9)
            if name.startswith("Local") and i in (2, 3):
                dy = 15
            parts.append(f'  <circle cx="{xs[i]:.1f}" cy="{sry(v):.1f}" r="4.2" fill="{col}"/>\n')
            parts.append(f'  <text x="{xs[i]:.1f}" y="{sry(v)+dy:.1f}" text-anchor="middle" class="ann" fill="{col}" font-weight="600">{v:.1f}%</text>\n')
    for i, lbl in enumerate(r_lbls):
        parts.append(f'  <text x="{xs[i]:.1f}" y="{ry0+rh+16}" text-anchor="middle" class="axis">{lbl}</text>\n')
    parts.append(f'  <line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="{PAL["text"]}" stroke-width="1.2"/>\n')
    # Legend
    for idx, (name, _, col, dash) in enumerate(series):
        lx = rx0 + 10 + idx * 133
        ly = ry0 + rh + 44
        da = f' stroke-dasharray="{dash}"' if dash != "solid" else ""
        parts.append(f'  <line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="{col}" stroke-width="2.4"{da}/>\n')
        parts.append(f'  <text x="{lx+22}" y="{ly+4}" class="ann">{name}</text>\n')

    parts.append("</svg>\n")
    (FIG_DIR / "fig1_c051_deconfound.svg").write_text("".join(parts), encoding="utf-8")


def build_fig2_c052():
    d = json.loads((ROOT / "C052_multi_archive" / "c052_verified_stats.json").read_text(encoding="utf-8"))
    rc = json.loads((ROOT / "C052_multi_archive" / "rand_lora_ctrl" / "rand_lora_ctrl_verified.json").read_text(encoding="utf-8"))
    g = d["datasets"]["gsm8k"]["contrasts"]
    sr = g["Strong8_vs_Random8"]
    sa = g["Strong8_vs_Aligned8"]

    W, H = 980, 400
    parts = [svg_header(W, H, "C052 Fresh 3-Archive Replication")]
    parts.append(f'  <text x="24" y="28" class="title">C052: Fresh 3-Archive Sampled-Only Replication (18 Fits) &amp; Norm-Matched Random-LoRA Control</text>\n')
    parts.append(f'  <text x="24" y="46" class="sub">Zero identical rollout sequences vs. original or across archives. Strong8 beats Random8 in 3/3 archives &amp; 6/6 seeds (p_holm = 2e-5).</text>\n')

    # Left panel: Grouped bars per archive + Equal-Arch Mean + RandLoRA Ctrl
    lx0, ly0, lw, lh = 60, 80, 460, 235
    ymin, ymax = 62.0, 76.0
    def sy(v): return ly0 + lh - (v - ymin) / (ymax - ymin) * lh
    parts.append(f'  <text x="{lx0}" y="70" class="panel">(a) GSM8K Accuracy Across Fresh Archives</text>\n')
    for tick in (64, 66, 68, 70, 72, 74, 76):
        y = sy(tick)
        parts.append(f'  <line x1="{lx0}" y1="{y:.1f}" x2="{lx0+lw}" y2="{y:.1f}" stroke="{PAL["grid"]}" stroke-dasharray="2,3"/>\n')
        parts.append(f'  <text x="{lx0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{tick}%</text>\n')
    yb = sy(64.22)
    parts.append(f'  <line x1="{lx0}" y1="{yb:.1f}" x2="{lx0+lw}" y2="{yb:.1f}" stroke="{PAL["slate"]}" stroke-width="1.3" stroke-dasharray="5,4"/>\n')

    groups = []
    for aid in ("arch1", "arch2", "arch3"):
        groups.append((aid.replace("arch", "Archive "), [
            sr["per_archive"][aid]["acc_A"],
            sr["per_archive"][aid]["acc_B"],
            sa["per_archive"][aid]["acc_B"],
        ]))
    groups.append(("Mean (3 Arch)", [
        sum(sr["per_archive"][f"arch{i}"]["acc_A"] for i in (1, 2, 3)) / 3,
        sum(sr["per_archive"][f"arch{i}"]["acc_B"] for i in (1, 2, 3)) / 3,
        sum(sa["per_archive"][f"arch{i}"]["acc_B"] for i in (1, 2, 3)) / 3,
    ]))

    cols = [PAL["navy"], PAL["amber"], PAL["teal"]]
    bw = 22
    for gi, (glbl, vals) in enumerate(groups):
        gx = lx0 + 18 + gi * 95
        for j, v in enumerate(vals):
            x = gx + j * (bw + 3)
            y = sy(v)
            parts.append(f'  <rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{ly0+lh-y:.1f}" fill="{cols[j]}" rx="2"/>\n')
            parts.append(f'  <text x="{x+bw/2:.1f}" y="{y-4:.1f}" text-anchor="middle" class="ann" font-weight="600">{v:.1f}</text>\n')
        parts.append(f'  <text x="{gx+35:.1f}" y="{ly0+lh+16}" text-anchor="middle" class="axis">{glbl}</text>\n')
    # Norm-matched random LoRA bar on far right
    rx = lx0 + 402
    rv = rc["gsm8k"]["mean_acc"]
    parts.append(f'  <rect x="{rx}" y="{sy(rv):.1f}" width="34" height="{ly0+lh-sy(rv):.1f}" fill="{PAL["muted"]}" rx="2"/>\n')
    parts.append(f'  <text x="{rx+17}" y="{sy(rv)-5:.1f}" text-anchor="middle" class="ann" font-weight="600">{rv:.2f}%</text>\n')
    parts.append(f'  <text x="{rx+17}" y="{ly0+lh+16}" text-anchor="middle" class="axis">RandLoRA</text>\n')
    parts.append(f'  <text x="{rx+17}" y="{ly0+lh+28}" text-anchor="middle" class="ann" fill="{PAL["muted"]}">(3s ctrl)</text>\n')
    parts.append(f'  <line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{PAL["text"]}" stroke-width="1.2"/>\n')
    for j, (nm, col) in enumerate([("Strong8", PAL["navy"]), ("Random8", PAL["amber"]), ("Aligned8", PAL["teal"])]):
        lx = lx0 + 15 + j * 100
        parts.append(f'  <rect x="{lx}" y="{ly0+lh+38}" width="12" height="10" fill="{col}" rx="2"/>\n')
        parts.append(f'  <text x="{lx+16}" y="{ly0+lh+47}" class="ann">{nm}</text>\n')

    # Right panel: Forest plot of key primary & sensitivity contrasts (pp with 95% CIs)
    fx0, fy0, fw, fh = 560, 80, 390, 235
    parts.append(f'  <text x="{fx0}" y="70" class="panel">(b) Strong8 − Random8 &amp; Sensitivity CIs (GSM8K, pp)</text>\n')
    xmin, xmax = -1.0, 12.0
    def sx(v): return fx0 + (v - xmin) / (xmax - xmin) * fw
    for tick in (0, 2, 4, 6, 8, 10, 12):
        x = sx(tick)
        sw = "1.5" if tick == 0 else "0.8"
        col = PAL["text"] if tick == 0 else PAL["grid"]
        parts.append(f'  <line x1="{x:.1f}" y1="{fy0}" x2="{x:.1f}" y2="{fy0+fh}" stroke="{col}" stroke-width="{sw}" stroke-dasharray="{"none" if tick==0 else "2,3"}"/>\n')
        parts.append(f'  <text x="{x:.1f}" y="{fy0+fh+16}" text-anchor="middle" class="axis">{tick:+d}</text>\n')

    rows = [
        ("Acc: Strong8 − Random8 (Primary)", sr["delta_pp"], sr["ci95_pp"][0], sr["ci95_pp"][1], PAL["navy"]),
        ("Repair ΔR (Greedy Base)", sr["dR_pp"], sr["dR_ci95"][0], sr["dR_ci95"][1], PAL["blue"]),
        ("Retention ΔK (Greedy Base)", sr["dK_pp"], sr["dK_ci95"][0], sr["dK_ci95"][1], PAL["teal"]),
        ("D = ΔR − ΔK (Primary, Greedy)", sr["D_pp"], sr["D_ci95"][0], sr["D_ci95"][1], PAL["red"]),
        ("D (16-Draw Sampled Base)", sr["sampled_base_16draw_sensitivity"]["sampled_D_pp"],
         sr["sampled_base_16draw_sensitivity"]["sampled_D_ci95"][0], sr["sampled_base_16draw_sensitivity"]["sampled_D_ci95"][1], PAL["amber"]),
        ("D: Strong8 − Aligned8", sa["D_pp"], sa["D_ci95"][0], sa["D_ci95"][1], PAL["navy"]),
    ]
    for i, (lbl, est, lo, hi, col) in enumerate(rows):
        y = fy0 + 22 + i * 36
        parts.append(f'  <text x="{fx0+4}" y="{y-8}" class="ann" font-weight="600">{lbl}</text>\n')
        parts.append(f'  <line x1="{sx(lo):.1f}" y1="{y}" x2="{sx(hi):.1f}" y2="{y}" stroke="{col}" stroke-width="2.6"/>\n')
        parts.append(f'  <circle cx="{sx(est):.1f}" cy="{y}" r="4.5" fill="{col}"/>\n')
        parts.append(f'  <text x="{sx(hi)+6:.1f}" y="{y+4}" class="ann" fill="{col}" font-weight="700">{est:+.2f} [{lo:+.2f}, {hi:+.2f}]</text>\n')

    parts.append("</svg>\n")
    (FIG_DIR / "fig2_c052_multi_archive.svg").write_text("".join(parts), encoding="utf-8")


def build_fig3_c056():
    d = json.loads((ROOT / "C056_external_eval" / "c056_verified_report.json").read_text(encoding="utf-8"))
    W, H = 980, 400
    parts = [svg_header(W, H, "C056 Prospective External Transfer")]
    parts.append(f'  <text x="24" y="28" class="title">C056: Prospective External Transfer on 970 Zero-Overlap Official-Test Items (31 Models)</text>\n')
    parts.append(f'  <text x="24" y="46" class="sub">Primary C052 Strong8−Random8 macro = +0.79 pp [-0.30, +1.88] (p=0.157); C051 B−A macro = +3.08 pp (p=7e-5); prospective D double dissociation holds.</text>\n')

    # Left: Per-benchmark accuracy for Base, Strong8, Random8, Aligned8, C051 A_GlobalFull, C051 B_GlobalWindow
    lx0, ly0, lw, lh = 60, 80, 440, 235
    ymin, ymax = 0.0, 56.0
    def sy(v): return ly0 + lh - (v - ymin) / (ymax - ymin) * lh
    parts.append(f'  <text x="{lx0}" y="70" class="panel">(a) Accuracy by Zero-Overlap Official Test Benchmark</text>\n')
    for tick in (0, 10, 20, 30, 40, 50):
        y = sy(tick)
        parts.append(f'  <line x1="{lx0}" y1="{y:.1f}" x2="{lx0+lw}" y2="{y:.1f}" stroke="{PAL["grid"]}" stroke-dasharray="2,3"/>\n')
        parts.append(f'  <text x="{lx0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{tick}%</text>\n')

    sr = d["c052_contrasts"]["Strong8_minus_Random8_PRIMARY"]["per_benchmark"]
    sa = d["c052_contrasts"]["Strong8_minus_Aligned8"]["per_benchmark"]
    ba = d["c051_contrasts"]["B_minus_A"]["per_benchmark"]
    bms = [("minervamath_test", "MinervaMath\n(n=270)"), ("mmlu_pro_math_test", "MMLU-Pro Math\n(n=400)"), ("mmlu_pro_physics_test", "MMLU-Pro Phys\n(n=300)")]
    cols = [PAL["slate"], PAL["navy"], PAL["amber"], PAL["teal"], PAL["red"]]
    bw = 20
    for gi, (bk, blbl) in enumerate(bms):
        gx = lx0 + 22 + gi * 140
        vals = [d["base_by_ds"][bk], sr[bk]["acc_A"], sr[bk]["acc_B"], sa[bk]["acc_B"], ba[bk]["acc_B"]]
        for j, v in enumerate(vals):
            x = gx + j * (bw + 3)
            parts.append(f'  <rect x="{x:.1f}" y="{sy(v):.1f}" width="{bw}" height="{ly0+lh-sy(v):.1f}" fill="{cols[j]}" rx="2"/>\n')
        l1, l2 = blbl.split("\n")
        parts.append(f'  <text x="{gx+55:.1f}" y="{ly0+lh+16}" text-anchor="middle" class="axis">{l1}</text>\n')
        parts.append(f'  <text x="{gx+55:.1f}" y="{ly0+lh+29}" text-anchor="middle" class="ann" fill="{PAL["muted"]}">{l2}</text>\n')
    parts.append(f'  <line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{PAL["text"]}" stroke-width="1.2"/>\n')
    for j, (nm, col) in enumerate([("Base", PAL["slate"]), ("Strong8", PAL["navy"]), ("Random8", PAL["amber"]), ("Aligned8", PAL["teal"]), ("GlobalFull", PAL["red"])]):
        lx = lx0 + j * 86
        parts.append(f'  <rect x="{lx}" y="{ly0+lh+40}" width="10" height="10" fill="{col}" rx="2"/>\n')
        parts.append(f'  <text x="{lx+14}" y="{ly0+lh+49}" class="ann">{nm}</text>\n')

    # Right: Prospective External D = dR - dK Double Dissociation (Pooled, n=970)
    fx0, fy0, fw, fh = 555, 80, 395, 235
    parts.append(f'  <text x="{fx0}" y="70" class="panel">(b) Prospective External D = ΔR − ΔK (Pooled, n=970)</text>\n')
    xmin, xmax = -12.0, 12.0
    def sx(v): return fx0 + (v - xmin) / (xmax - xmin) * fw
    for tick in (-10, -5, 0, 5, 10):
        x = sx(tick)
        sw = "1.5" if tick == 0 else "0.8"
        col = PAL["text"] if tick == 0 else PAL["grid"]
        parts.append(f'  <line x1="{x:.1f}" y1="{fy0}" x2="{x:.1f}" y2="{fy0+fh}" stroke="{col}" stroke-width="{sw}" stroke-dasharray="{"none" if tick==0 else "2,3"}"/>\n')
        parts.append(f'  <text x="{x:.1f}" y="{fy0+fh+16}" text-anchor="middle" class="axis">{tick:+d} pp</text>\n')

    c51 = d["c051_contrasts"]
    c52 = d["c052_contrasts"]
    frows = [
        ("C051 B−A (Window Restriction)", c51["B_minus_A"]["pooled"]["D_pp"], c51["B_minus_A"]["pooled"]["D_ci95"], PAL["teal"]),
        ("C051 C−B (Per-Trace Quotas)", c51["C_minus_B"]["pooled"]["D_pp"], c51["C_minus_B"]["pooled"]["D_ci95"], PAL["blue"]),
        ("C052 Strong8−Random8 (Primary)", c52["Strong8_minus_Random8_PRIMARY"]["pooled"]["D_pp"], c52["Strong8_minus_Random8_PRIMARY"]["pooled"]["D_ci95"], PAL["amber"]),
        ("C052 Strong8−Aligned8", c52["Strong8_minus_Aligned8"]["pooled"]["D_pp"], c52["Strong8_minus_Aligned8"]["pooled"]["D_ci95"], PAL["navy"]),
        ("C051 C−D (Ranked vs Contig.)", c51["C_minus_D"]["pooled"]["D_pp"], c51["C_minus_D"]["pooled"]["D_ci95"], PAL["red"]),
    ]
    for i, (lbl, est, ci, col) in enumerate(frows):
        y = fy0 + 26 + i * 42
        parts.append(f'  <text x="{fx0+4}" y="{y-10}" class="ann" font-weight="600">{lbl}</text>\n')
        parts.append(f'  <line x1="{sx(ci[0]):.1f}" y1="{y}" x2="{sx(ci[1]):.1f}" y2="{y}" stroke="{col}" stroke-width="2.6"/>\n')
        parts.append(f'  <circle cx="{sx(est):.1f}" cy="{y}" r="4.5" fill="{col}"/>\n')
        tx = sx(ci[1]) + 6 if est >= 0 else sx(ci[0]) - 6
        anch = "start" if est >= 0 else "end"
        parts.append(f'  <text x="{tx:.1f}" y="{y+4}" text-anchor="{anch}" class="ann" fill="{col}" font-weight="700">{est:+.2f}</text>\n')

    parts.append("</svg>\n")
    (FIG_DIR / "fig3_c056_external_transfer.svg").write_text("".join(parts), encoding="utf-8")


def build_fig4_c054():
    d = json.loads((ROOT / "C054_two_round_refresh" / "c054_verified_report.json").read_text(encoding="utf-8"))
    g = d["by_ds"]["gsm8k"]
    W, H = 980, 390
    parts = [svg_header(W, H, "C054 Two-Round Trajectory Refresh")]
    parts.append(f'  <text x="24" y="28" class="title">C054: Two-Round Trajectory Refresh (2×2 × 3 Paired Seeds, Shared Round-1 Checkpoint &amp; Optimizer)</text>\n')
    parts.append(f'  <text x="24" y="46" class="sub">Refreshing Round-2 rollouts HURTS Strong8 by −2.30 pp (p=0.00064) while costing +1.39M extra teacher-scored tokens &amp; ~2.0h per run.</text>\n')

    # Left: 2x2 interaction lines
    lx0, ly0, lw, lh = 75, 80, 390, 235
    ymin, ymax = 68.0, 75.5
    def sy(v): return ly0 + lh - (v - ymin) / (ymax - ymin) * lh
    parts.append(f'  <text x="{lx0}" y="70" class="panel">(a) 2×2 Interaction on GSM8K (3 Paired Seeds)</text>\n')
    for tick in (68, 69, 70, 71, 72, 73, 74, 75):
        y = sy(tick)
        parts.append(f'  <line x1="{lx0}" y1="{y:.1f}" x2="{lx0+lw}" y2="{y:.1f}" stroke="{PAL["grid"]}" stroke-dasharray="2,3"/>\n')
        parts.append(f'  <text x="{lx0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{tick}%</text>\n')

    x_st, x_rf = lx0 + 100, lx0 + 290
    s_st, s_rf = g["cells"]["Strong8_static"]["mean_acc"], g["cells"]["Strong8_refresh"]["mean_acc"]
    r_st, r_rf = g["cells"]["Random8_static"]["mean_acc"], g["cells"]["Random8_refresh"]["mean_acc"]
    parts.append(f'  <line x1="{x_st}" y1="{sy(s_st):.1f}" x2="{x_rf}" y2="{sy(s_rf):.1f}" stroke="{PAL["navy"]}" stroke-width="3"/>\n')
    parts.append(f'  <line x1="{x_st}" y1="{sy(r_st):.1f}" x2="{x_rf}" y2="{sy(r_rf):.1f}" stroke="{PAL["amber"]}" stroke-width="3" stroke-dasharray="5,3"/>\n')
    for x, yv, col, dy in [(x_st, s_st, PAL["navy"], -10), (x_rf, s_rf, PAL["navy"], -10),
                           (x_st, r_st, PAL["amber"], 17), (x_rf, r_rf, PAL["amber"], 17)]:
        parts.append(f'  <circle cx="{x}" cy="{sy(yv):.1f}" r="5.5" fill="{col}"/>\n')
        parts.append(f'  <text x="{x}" y="{sy(yv)+dy:.1f}" text-anchor="middle" class="val" fill="{col}">{yv:.2f}%</text>\n')
    parts.append(f'  <text x="{x_st}" y="{ly0+lh+18}" text-anchor="middle" class="axis">Static Replay (R2)</text>\n')
    parts.append(f'  <text x="{x_rf}" y="{ly0+lh+18}" text-anchor="middle" class="axis">Refreshed Rollouts (R2)</text>\n')
    parts.append(f'  <text x="{(x_st+x_rf)/2:.1f}" y="{sy((s_st+s_rf)/2)-14:.1f}" text-anchor="middle" class="val" fill="{PAL["red"]}">−2.30 pp*** (p=0.00064)</text>\n')
    parts.append(f'  <line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{PAL["text"]}" stroke-width="1.2"/>\n')

    # Right: Contrast summary bars (dAcc, dR, dK)
    rx0, ry0, rw, rh = 540, 80, 400, 235
    parts.append(f'  <text x="{rx0}" y="70" class="panel">(b) Paired Contrasts &amp; Refresh Compute Cost</text>\n')
    xmin, xmax = -6.0, 7.0
    def sx(v): return rx0 + (v - xmin) / (xmax - xmin) * rw
    for tick in (-6, -4, -2, 0, 2, 4, 6):
        x = sx(tick)
        sw = "1.5" if tick == 0 else "0.8"
        col = PAL["text"] if tick == 0 else PAL["grid"]
        parts.append(f'  <line x1="{x:.1f}" y1="{ry0}" x2="{x:.1f}" y2="{ry0+rh}" stroke="{col}" stroke-width="{sw}" stroke-dasharray="{"none" if tick==0 else "2,3"}"/>\n')
        parts.append(f'  <text x="{x:.1f}" y="{ry0+rh+16}" text-anchor="middle" class="axis">{tick:+d} pp</text>\n')

    cs = g["contrasts"]
    crows = [
        ("Strong8 − Random8 (Static)", cs["Strong8_minus_Random8_Static"]["delta_pp"], cs["Strong8_minus_Random8_Static"]["delta_ci95"], PAL["navy"]),
        ("Strong8 − Random8 (Refresh)", cs["Strong8_minus_Random8_Refresh"]["delta_pp"], cs["Strong8_minus_Random8_Refresh"]["delta_ci95"], PAL["blue"]),
        ("Refresh − Static (Strong8)", cs["Strong8_Refresh_minus_Static"]["delta_pp"], cs["Strong8_Refresh_minus_Static"]["delta_ci95"], PAL["red"]),
        ("Refresh − Static (Random8)", cs["Random8_Refresh_minus_Static"]["delta_pp"], cs["Random8_Refresh_minus_Static"]["delta_ci95"], PAL["amber"]),
        ("Interaction (Refresh × Selector)", g["interaction_Refresh_x_Selector"]["delta_pp"], g["interaction_Refresh_x_Selector"]["ci95"], PAL["slate"]),
    ]
    for i, (lbl, est, ci, col) in enumerate(crows):
        y = ry0 + 26 + i * 42
        parts.append(f'  <text x="{rx0+4}" y="{y-10}" class="ann" font-weight="600">{lbl}</text>\n')
        parts.append(f'  <line x1="{sx(ci[0]):.1f}" y1="{y}" x2="{sx(ci[1]):.1f}" y2="{y}" stroke="{col}" stroke-width="2.6"/>\n')
        parts.append(f'  <circle cx="{sx(est):.1f}" cy="{y}" r="4.5" fill="{col}"/>\n')
        parts.append(f'  <text x="{sx(ci[1])+6:.1f}" y="{y+4}" class="ann" fill="{col}" font-weight="700">{est:+.2f} pp</text>\n')

    parts.append("</svg>\n")
    (FIG_DIR / "fig4_c054_two_round.svg").write_text("".join(parts), encoding="utf-8")


def build_fig5_c055():
    p = ROOT / "C055_thinking_mode" / "c055_verified_report.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    if "gsm8k" not in d.get("by_ds", {}):
        return False
    g = d["by_ds"]["gsm8k"]
    m = d["by_ds"].get("math500_l1-3")
    W, H = 960, 380
    parts = [svg_header(W, H, "C055 Thinking Mode Generalization")]
    parts.append(f'  <text x="24" y="28" class="title">C055: Single-Axis Generalization to Qwen3-0.6B → 8B Thinking Mode (enable_thinking=True, 3 Seeds)</text>\n')
    sr = g["Strong8_minus_Random8"]
    parts.append(f'  <text x="24" y="46" class="sub">GSM8K Strong8 − Random8 = {sr["delta_pp"]:+.2f} pp [{sr["delta_ci95"][0]:+.2f}, {sr["delta_ci95"][1]:+.2f}] (p={sr["sign_rand_p"]}), D = {sr["D_pp"]:+.2f} pp. Max eval cap = 2,048 tokens.</text>\n')

    lx0, ly0, lw, lh = 70, 80, 390, 225
    vals = [g["base"]["acc"], g["Strong8"]["mean_acc"], g["Random8"]["mean_acc"]]
    ymin, ymax = max(0.0, min(vals) - 8.0), min(100.0, max(vals) + 8.0)
    def sy(v): return ly0 + lh - (v - ymin) / (ymax - ymin) * lh
    parts.append(f'  <text x="{lx0}" y="70" class="panel">(a) Thinking-Mode GSM8K Accuracy (n=1,319)</text>\n')
    for i, (nm, v, col) in enumerate([("Think Base", vals[0], PAL["slate"]), ("Strong8 (3s)", vals[1], PAL["navy"]), ("Random8 (3s)", vals[2], PAL["amber"])]):
        x = lx0 + 45 + i * 115
        parts.append(f'  <rect x="{x}" y="{sy(v):.1f}" width="70" height="{ly0+lh-sy(v):.1f}" fill="{col}" rx="3"/>\n')
        parts.append(f'  <text x="{x+35}" y="{sy(v)-6:.1f}" text-anchor="middle" class="val">{v:.2f}%</text>\n')
        parts.append(f'  <text x="{x+35}" y="{ly0+lh+16}" text-anchor="middle" class="axis">{nm}</text>\n')
    parts.append(f'  <line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{PAL["text"]}" stroke-width="1.2"/>\n')

    if m is not None:
        rx0, ry0, rw, rh = 530, 80, 390, 225
        mvals = [m["base"]["acc"], m["Strong8"]["mean_acc"], m["Random8"]["mean_acc"]]
        mmin, mmax = max(0.0, min(mvals) - 8.0), min(100.0, max(mvals) + 8.0)
        def smy(v): return ry0 + rh - (v - mmin) / (mmax - mmin) * rh
        parts.append(f'  <text x="{rx0}" y="70" class="panel">(b) Thinking-Mode MATH L1–3 Accuracy (n=238)</text>\n')
        for i, (nm, v, col) in enumerate([("Think Base", mvals[0], PAL["slate"]), ("Strong8 (3s)", mvals[1], PAL["navy"]), ("Random8 (3s)", mvals[2], PAL["amber"])]):
            x = rx0 + 45 + i * 115
            parts.append(f'  <rect x="{x}" y="{smy(v):.1f}" width="70" height="{ry0+rh-smy(v):.1f}" fill="{col}" rx="3"/>\n')
            parts.append(f'  <text x="{x+35}" y="{smy(v)-6:.1f}" text-anchor="middle" class="val">{v:.2f}%</text>\n')
            parts.append(f'  <text x="{x+35}" y="{ry0+rh+16}" text-anchor="middle" class="axis">{nm}</text>\n')
        parts.append(f'  <line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="{PAL["text"]}" stroke-width="1.2"/>\n')

    parts.append("</svg>\n")
    (FIG_DIR / "fig5_c055_thinking_mode.svg").write_text("".join(parts), encoding="utf-8")
    return True


def main():
    build_fig1_c051()
    build_fig2_c052()
    build_fig3_c056()
    build_fig4_c054()
    c55 = build_fig5_c055()
    print(f"Generated SVGs in {FIG_DIR}: fig1..fig4 (+ fig5={c55})")


if __name__ == "__main__":
    main()
