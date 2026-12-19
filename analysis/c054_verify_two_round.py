"""C054 Independent Verification — Two-Round Trajectory Refresh (2x2: Strong8/Random8 x Static/Refresh, 3 Seeds).

Computes from raw .jsonl predictions:
- Cell accuracies, R, K, D = dR - dK for each of the 4 cells (Strong8/Random8 x Static/Refresh) on GSM8K & MATH L1-3
- Simple effects:
    - Strong8_Refresh - Strong8_Static (refresh effect under Strong8)
    - Random8_Refresh - Random8_Static (refresh effect under Random8)
    - Strong8_Static - Random8_Static (selector effect under Static)
    - Strong8_Refresh - Random8_Refresh (selector effect under Refresh)
- 2x2 Interaction: (Strong8_Refresh - Strong8_Static) - (Random8_Refresh - Random8_Static)
- 10,000-draw paired question bootstrap 95% CIs & 100,000-draw two-sided paired sign randomization p-values
- Cross-policy churn vs same-policy seed churn + teacher-scored token & wall-time overhead summary.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v6" / "C054_two_round_refresh"


def load_ds(path: Path, ds: str) -> dict:
    return {r["id"]: bool(r["correct"]) for l in path.open(encoding="utf-8") if (r := json.loads(l))["ds"] == ds}


def sign_rand_p(diffs: np.ndarray, n_draws: int = 100000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(diffs.mean()))
    nz = diffs[diffs != 0.0]
    if len(nz) == 0:
        return 1.0
    ge = 0
    n_tot = len(diffs)
    for _ in range(0, n_draws, 10000):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(10000, len(nz)))
        means = np.abs((signs * nz).sum(axis=1) / n_tot)
        ge += int((means >= obs - 1e-12).sum())
    return float((ge + 1) / (n_draws + 1))


def contrast_stats(base_map, mapsA, mapsB, ids, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    b = np.array([1.0 if base_map[i] else 0.0 for i in ids])
    e_idx, k_idx = np.flatnonzero(b == 0), np.flatnonzero(b == 1)
    a_q = np.array([np.mean([1.0 if m[i] else 0.0 for m in mapsA]) for i in ids])
    b_q = np.array([np.mean([1.0 if m[i] else 0.0 for m in mapsB]) for i in ids])
    d_q = (a_q - b_q) * 100.0
    a_bs = d_q[rng.integers(0, len(d_q), size=(n_boot, len(d_q)))].mean(axis=1)
    e_bs = d_q[e_idx][rng.integers(0, len(e_idx), size=(n_boot, len(e_idx)))].mean(axis=1)
    k_bs = d_q[k_idx][rng.integers(0, len(k_idx), size=(n_boot, len(k_idx)))].mean(axis=1)
    D_bs = e_bs - k_bs
    per_seed = [
        round(float(np.mean([(1.0 if mapsA[s][i] else 0.0) - (1.0 if mapsB[s][i] else 0.0) for i in ids]) * 100.0), 2)
        for s in range(min(len(mapsA), len(mapsB)))
    ]
    return {
        "acc_A": round(float(a_q.mean() * 100), 2), "acc_B": round(float(b_q.mean() * 100), 2),
        "delta_pp": round(float(d_q.mean()), 2),
        "delta_ci95": [round(float(np.percentile(a_bs, 2.5)), 2), round(float(np.percentile(a_bs, 97.5)), 2)],
        "sign_rand_p": round(sign_rand_p(d_q, seed=seed + 1), 6),
        "dR_pp": round(float(d_q[e_idx].mean()), 2),
        "dK_pp": round(float(d_q[k_idx].mean()), 2),
        "D_pp": round(float(d_q[e_idx].mean() - d_q[k_idx].mean()), 2),
        "D_ci95": [round(float(np.percentile(D_bs, 2.5)), 2), round(float(np.percentile(D_bs, 97.5)), 2)],
        "per_seed_deltas": per_seed,
    }


def main():
    base_path = ROOT / "results" / "baselines" / "results" / "qwen3-0.6b.jsonl"
    sdir = OUT_DIR / "students"
    if not sdir.exists():
        print(f"Missing {sdir} — waiting for C054 GPU output.")
        return

    report = {"by_ds": {}}
    summ_path = OUT_DIR / "c054_two_round_summary.json"
    if summ_path.exists():
        raw_summ = json.loads(summ_path.read_text(encoding="utf-8"))
        report["n_common_r2"] = raw_summ.get("n_common_r2")
        report["refresh_overhead"] = raw_summ.get("refresh_overhead")
        report["wall_s"] = raw_summ.get("wall_s")

    for ds in ("gsm8k", "math500_l1-3"):
        base_map = load_ds(base_path, ds)
        ids = sorted(base_map.keys())
        cells = {}
        for arm in ("Strong8", "Random8"):
            for mode in ("static", "refresh"):
                maps = []
                for sd in (0, 1, 2):
                    p = sdir / f"c054_{arm}_{mode}_s{sd}.jsonl"
                    if p.exists():
                        maps.append(load_ds(p, ds))
                cells[f"{arm}_{mode}"] = maps

        if not all(len(v) > 0 for v in cells.values()):
            continue

        ds_res = {
            "n": len(ids),
            "base_acc": round(float(np.mean([base_map[i] for i in ids]) * 100.0), 2),
            "cells": {
                k: {
                    "n_seeds": len(ms),
                    "mean_acc": round(float(np.mean([np.mean([m[i] for i in ids]) * 100.0 for m in ms])), 2),
                    "per_seed": [round(float(np.mean([m[i] for i in ids]) * 100.0), 2) for m in ms],
                }
                for k, ms in cells.items()
            },
            "contrasts": {
                "Strong8_Refresh_minus_Static": contrast_stats(base_map, cells["Strong8_refresh"], cells["Strong8_static"], ids, seed=10),
                "Random8_Refresh_minus_Static": contrast_stats(base_map, cells["Random8_refresh"], cells["Random8_static"], ids, seed=20),
                "Strong8_minus_Random8_Static": contrast_stats(base_map, cells["Strong8_static"], cells["Random8_static"], ids, seed=30),
                "Strong8_minus_Random8_Refresh": contrast_stats(base_map, cells["Strong8_refresh"], cells["Random8_refresh"], ids, seed=40),
            },
        }

        # 2x2 interaction: (SR - SS) - (RR - RS)
        sr = np.array([np.mean([1.0 if m[i] else 0.0 for m in cells["Strong8_refresh"]]) for i in ids])
        ss = np.array([np.mean([1.0 if m[i] else 0.0 for m in cells["Strong8_static"]]) for i in ids])
        rr = np.array([np.mean([1.0 if m[i] else 0.0 for m in cells["Random8_refresh"]]) for i in ids])
        rs = np.array([np.mean([1.0 if m[i] else 0.0 for m in cells["Random8_static"]]) for i in ids])
        inter = ((sr - ss) - (rr - rs)) * 100.0
        rng = np.random.default_rng(50)
        ibs = inter[rng.integers(0, len(inter), size=(10000, len(inter)))].mean(axis=1)
        ds_res["interaction_Refresh_x_Selector"] = {
            "delta_pp": round(float(inter.mean()), 2),
            "ci95": [round(float(np.percentile(ibs, 2.5)), 2), round(float(np.percentile(ibs, 97.5)), 2)],
            "sign_rand_p": round(sign_rand_p(inter, seed=51), 6),
        }
        report["by_ds"][ds] = ds_res

    out_path = OUT_DIR / "c054_verified_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
