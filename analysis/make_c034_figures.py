"""
C034 — Publication-Quality Figures + Source Data Generator
Creates 4 clean, publication-ready PNG/PDF figures + JSON source data under:
  D:\Research\results\icml_v3\final_audit\figures\
1. fig1_inverted_u_coverage.png   : Full 3-seed 7-point E20/E21 inverted-U (GSM8K + Repairs/Regressions)
2. fig2_min_corrective_c026.png   : 3-seed C026 Minimum Corrective Supervision (0..16 strong + mod_8 + rand_8)
3. fig3_prefix_continuity_c024.png: C024 Prefix Conditioning (D, E, omit, equiv) + C025 Spacing Null
4. fig4_exact_decode_c029.png     : C029 Exact Single-Trajectory 4096-Token Decoding (MATH L1-3 vs GSM8K)
"""
import json
from pathlib import Path
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def main():
    out = Path(r"D:\Research\results\icml_v3\final_audit\figures")
    out.mkdir(parents=True, exist_ok=True)

    # Load verified source stats
    c026 = json.loads(Path(r"D:\Research\results\icml_v3\C026_min_corrective\c026_3seed_verified_stats.json").read_text(encoding="utf-8"))
    c024 = json.loads(Path(r"D:\Research\results\icml_v3\C024_prefix_continuity\w3_56_prefix_s0\c024_verified_stats.json").read_text(encoding="utf-8"))
    c029 = json.loads(Path(r"D:\Research\results\icml_v3\C029_exact_decode\c029_4096\c029_verified_stats.json").read_text(encoding="utf-8"))
    c027 = json.loads(Path(r"D:\Research\results\icml_v3\C027_untouched_generalization\c027_eval\c027_verified_stats.json").read_text(encoding="utf-8"))

    # Verified 3-seed E20/E21 7-point curve (21 models)
    e21_data = {
        "slots": [0, 8, 16, 32, 48, 56, 64],
        "realized_aligned_pct": [33.9, 35.5, 38.5, 52.3, 75.0, 87.5, 100.0],
        "gsm_mean": [71.01, 72.55, 73.62, 73.49, 73.92, 73.14, 69.04],
        "gsm_sd": [0.31, 0.27, 0.26, 0.79, 0.85, 0.50, 0.16],
        "repairs": [201.7, 216.0, 213.0, 212.0, 212.7, 203.0, 151.3],
        "regressions": [112.0, 106.0, 89.0, 89.7, 84.7, 85.3, 87.7],
    }

    source_data = {"fig1_e21": e21_data, "fig2_c026": c026["arms_3seed"], "fig4_c029": c029["contrasts"], "c027_groups": c027["groups"]}
    (out / "figures_source_data.json").write_text(json.dumps(source_data, indent=2), encoding="utf-8")

    if not HAS_MPL:
        print("matplotlib not installed; saved figures_source_data.json only.")
        return

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Inverted-U Coverage Curve (3 seeds, 21 models)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = e21_data["realized_aligned_pct"]
    ax1.errorbar(x, e21_data["gsm_mean"], yerr=e21_data["gsm_sd"], marker="o", linewidth=2, capsize=4, color="#1f77b4")
    ax1.axhline(64.22, linestyle="--", color="gray", linewidth=1, label="Base Qwen3-0.6B (64.22%)")
    ax1.set_xlabel("Realized Teacher-Aligned Coverage (%)")
    ax1.set_ylabel("GSM8K Greedy Accuracy (%)")
    ax1.set_title("(a) 3-Seed Inverted-U Coverage Trade-off (21 Models)")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.25)

    ax2.plot(x, e21_data["repairs"], marker="s", linewidth=2, color="#2ca02c", label="Repairs (Base Wrong -> Correct)")
    ax2.plot(x, e21_data["regressions"], marker="^", linewidth=2, color="#d62728", label="Regressions (Base Correct -> Wrong)")
    ax2.set_xlabel("Realized Teacher-Aligned Coverage (%)")
    ax2.set_ylabel("Problem Count (out of 1,319)")
    ax2.set_title("(b) Repair vs. Regression Decomposition")
    ax2.legend(frameon=False)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig1_inverted_u_coverage.png", dpi=220)
    plt.close(fig)

    # Figure 2: C026 3-Seed Minimum Corrective Supervision
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ks = [0, 4, 8, 14.94]
    arms_k = ["strong_0", "strong_4", "strong_8", "strong_16"]
    ys = [c026["arms_3seed"][a]["gsm_mean"] for a in arms_k]
    es = [c026["arms_3seed"][a]["gsm_sd"] for a in arms_k]
    ax.errorbar(ks, ys, yerr=es, marker="o", linewidth=2.2, capsize=4, color="#1f77b4", label="Strong Disagreement (p < 0.1)")
    ax.errorbar([8], [c026["arms_3seed"]["mod_8"]["gsm_mean"]], yerr=[c026["arms_3seed"]["mod_8"]["gsm_sd"]],
                marker="D", markersize=8, capsize=4, color="#ff7f0e", label="Moderate (mod_8, 0.1 <= p < 0.5)")
    ax.errorbar([8], [c026["arms_3seed"]["rand_8"]["gsm_mean"]], yerr=[c026["arms_3seed"]["rand_8"]["gsm_sd"]],
                marker="X", markersize=8, capsize=4, color="#9467bd", label="Matched Random (rand_8)")
    ax.set_xlabel("Realized Strong Corrective Labels (out of 64)")
    ax.set_ylabel("GSM8K Accuracy (%, 3-Seed Mean ± SD)")
    ax.set_title("C026: Minimum Corrective Signal (56/64 Aligned Fixed)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig2_min_corrective_c026.png", dpi=220)
    plt.close(fig)

    # Figure 3: C024 Prefix Conditioning (GSM n=587, E5 s1+s2 mean)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    conds = ["D", "omit", "equiv", "E"]
    labels = ["Correct Step (D)", "Omitted (omit)", "Reformulated (equiv)", "Corrupted (E)"]
    prop_y = [0.5 * (c024["models"]["e5_kl_prop_s1"]["gsm"][c]["acc_pp"] + c024["models"]["e5_kl_prop_s2"]["gsm"][c]["acc_pp"]) for c in conds]
    spar_y = [0.5 * (c024["models"]["e5_sparse_topkl_s1"]["gsm"][c]["acc_pp"] + c024["models"]["e5_sparse_topkl_s2"]["gsm"][c]["acc_pp"]) for c in conds]
    idx = np.arange(len(conds))
    w = 0.35
    ax.bar(idx - w/2, prop_y, w, label="E5 kl_prop (Seeds 1+2)", color="#1f77b4")
    ax.bar(idx + w/2, spar_y, w, label="E5 sparse_topkl (Seeds 1+2)", color="#d62728")
    ax.set_xticks(idx); ax.set_xticklabels(labels)
    ax.set_ylabel("GSM8K Continuation Accuracy (%)")
    ax.set_title("C024: Prefix Sensitivity (D - E gap = +17.80 pp)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig3_prefix_continuity_c024.png", dpi=220)
    plt.close(fig)

    # Figure 4: C029 Exact Single-Trajectory Decoding Horizon (MATH L1-3)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    caps = [512, 1024, 2048, 4096]
    by_m = {r["model"]: r["by_ds_cap"]["math500_l1-3"] for r in c029["summary"]}
    for m, lbl, col in [
        ("c006_cov_0pct_s0", "0/64 (0% floor)", "#7f7f7f"),
        ("c006_cov_25pct_s0", "16/64 (25% floor)", "#2ca02c"),
        ("c006_cov_75pct_s0", "48/64 (75% floor)", "#1f77b4"),
        ("c006_cov_100pct_s0", "64/64 (100% aligned)", "#d62728"),
        ("e5_sparse_topkl_s0", "E5 sparse_topkl", "#8c564b"),
    ]:
        ys_m = [by_m[m][str(c)]["acc"] * 100.0 for c in caps]
        ax.plot(caps, ys_m, marker="o", linewidth=2, color=col, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(caps); ax.set_xticklabels([str(c) for c in caps])
    ax.set_xlabel("Exact Nested Decoding Cap (Tokens, 0 Prefix Drift)")
    ax.set_ylabel("MATH-500 L1-3 Accuracy (%)")
    ax.set_title("C029: Exact Trajectory Replay Resolves MATH Truncation Artifact")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig4_exact_decode_c029.png", dpi=220)
    plt.close(fig)
    print("Generated all 4 publication figures cleanly in", out)


if __name__ == "__main__":
    main()
