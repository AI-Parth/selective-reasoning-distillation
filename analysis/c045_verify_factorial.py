"""C045 Verification — Controlled 2x2 Factorial Composition Study (Alt-5: S in {4,10} x A in {42,52}, 3 Seeds)."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v5" / "C045_factorial"
ARMS = ["F1_s4_a42_m18", "F2_s4_a52_m8", "F3_s10_a42_m12", "F4_s10_a52_m2"]


def load_ds(path: Path, ds: str) -> dict:
    return {r["id"]: bool(r["correct"]) for l in path.open(encoding="utf-8") if (r := json.loads(l))["ds"] == ds}


def factorial_boot(base, f1, f2, f3, f4, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    ids = sorted(base.keys())
    b = np.array([1.0 if base[i] else 0.0 for i in ids])
    e_idx, k_idx = np.flatnonzero(b == 0), np.flatnonzero(b == 1)

    def m_arr(ml):
        return np.array([np.mean([1.0 if x[i] else 0.0 for x in ml]) for i in ids]) * 100.0

    y1, y2, y3, y4 = m_arr(f1), m_arr(f2), m_arr(f3), m_arr(f4)
    # Main effect of Strong (10 vs 4): ((F3+F4) - (F1+F2)) / 2
    me_S = 0.5 * ((y3 + y4) - (y1 + y2))
    # Main effect of Aligned (52 vs 42, replacing Moderate): ((F2+F4) - (F1+F3)) / 2
    me_A = 0.5 * ((y2 + y4) - (y1 + y3))
    # Interaction: (F4 - F3) - (F2 - F1)
    inter = (y4 - y3) - (y2 - y1)

    def summarize(vec):
        ab = vec[rng.integers(0, len(vec), size=(n_boot, len(vec)))].mean(axis=1)
        eb = vec[e_idx][rng.integers(0, len(e_idx), size=(n_boot, len(e_idx)))].mean(axis=1)
        kb = vec[k_idx][rng.integers(0, len(k_idx), size=(n_boot, len(k_idx)))].mean(axis=1)
        return {
            "dAcc_pp": round(float(vec.mean()), 2),
            "dAcc_ci95": [round(float(np.percentile(ab, 2.5)), 2), round(float(np.percentile(ab, 97.5)), 2)],
            "dR_pp": round(float(vec[e_idx].mean()), 2),
            "dR_ci95": [round(float(np.percentile(eb, 2.5)), 2), round(float(np.percentile(eb, 97.5)), 2)],
            "dK_pp": round(float(vec[k_idx].mean()), 2),
            "dK_ci95": [round(float(np.percentile(kb, 2.5)), 2), round(float(np.percentile(kb, 97.5)), 2)],
        }

    cells = {}
    for nm, y in zip(ARMS, (y1, y2, y3, y4)):
        cells[nm] = {"acc_pct": round(float(y.mean()), 2), "R_pct": round(float(y[e_idx].mean()), 2), "K_pct": round(float(y[k_idx].mean()), 2)}

    return {
        "cells": cells,
        "main_effect_strong_10_vs_4": summarize(me_S),
        "main_effect_aligned_52_vs_42": summarize(me_A),
        "interaction_S_x_A": summarize(inter),
    }


def main():
    base_p = ROOT / "results" / "baselines" / "results" / "qwen3-0.6b.jsonl"
    sdir = OUT_DIR / "run_3s" / "students"
    res = {"datasets": {}}
    for ds in ("gsm8k", "math500_l1-3"):
        base = load_ds(base_p, ds)
        fs = [[load_ds(sdir / f"c045_{arm}_s{s}.jsonl", ds) for s in (0, 1, 2)] for arm in ARMS]
        res["datasets"][ds] = factorial_boot(base, *fs)
    out_p = OUT_DIR / "c045_verified_stats.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")
    g = res["datasets"]["gsm8k"]
    for nm, c in g["cells"].items():
        print(f"  GSM8K {nm:16s}: Acc={c['acc_pct']:.2f}% | R={c['R_pct']:.2f}% | K={c['K_pct']:.2f}%")
    print("  ME Strong (10v4) :", g["main_effect_strong_10_vs_4"])
    print("  ME Aligned (52v42):", g["main_effect_aligned_52_vs_42"])
    print("  Interaction SxA  :", g["interaction_S_x_A"])


if __name__ == "__main__":
    main()
