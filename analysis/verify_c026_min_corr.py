"""
C026 — Minimum Corrective Supervision Verification & Response-Curve Analysis
Verifies all 8 arms (strong_0, strong_1, strong_2, strong_4, strong_8, mod_8, rand_8, strong_16)
from raw per-problem GSM8K/MATH predictions, computes repairs/regressions vs untouched Qwen3-0.6B,
paired McNemar + bootstrap 95% CIs, and compares linear vs saturating vs segmented fits.
"""
import json
import math
from pathlib import Path
import numpy as np


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


def paired_boot(diff_arr, n_boot=5000, seed=42):
    arr = np.asarray(diff_arr, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean() * 100.0), [float(np.percentile(means, 2.5) * 100.0), float(np.percentile(means, 97.5) * 100.0)]


def main():
    base_dir = Path(r"D:\Research\results\icml_v3\C026_min_corrective\c026_s0")
    summ = json.loads((base_dir / "c026_summary.json").read_text(encoding="utf-8"))
    # Load untouched base Qwen3-0.6B predictions for repairs/regressions
    base_pred_p = Path(r"D:\Research\results\baselines\results\qwen3-0.6b.jsonl")
    base_rows = {r["id"]: bool(r["correct"]) for r in map(json.loads, base_pred_p.open(encoding="utf-8")) if r.get("ds") == "gsm8k"}

    arms = ["strong_0", "strong_1", "strong_2", "strong_4", "strong_8", "mod_8", "rand_8", "strong_16"]
    preds = {}
    arm_stats = {}
    for arm in arms:
        name = f"c026_{arm}_s0"
        rows = [json.loads(l) for l in (base_dir / "students" / f"{name}.jsonl").open(encoding="utf-8")]
        gsm = {r["id"]: r for r in rows if r["ds"] == "gsm8k"}
        mth = {r["id"]: r for r in rows if r["ds"] == "math500_l1-3"}
        assert len(gsm) == 1319 and len(mth) == 238
        preds[arm] = {"gsm": gsm, "math": mth}
        g_acc = sum(r["correct"] for r in gsm.values()) / len(gsm) * 100.0
        m_acc = sum(r["correct"] for r in mth.values()) / len(mth) * 100.0
        rep = sum(1 for k, r in gsm.items() if (not base_rows[k]) and r["correct"])
        reg = sum(1 for k, r in gsm.items() if base_rows[k] and (not r["correct"]))
        trunc = sum(1 for r in gsm.values() if r["finish"] == "length")
        run_meta = next(x for x in summ["runs"] if x["arm"] == arm)
        arm_stats[arm] = {
            "gsm8k_acc_pp": round(g_acc, 2),
            "math_acc_pp": round(m_acc, 2),
            "repairs": rep,
            "regressions": reg,
            "net_vs_base": rep - reg,
            "gsm_truncated": trunc,
            "mean_strong": round(run_meta["mask_stats"]["strong"], 2),
            "mean_mod": round(run_meta["mask_stats"]["moderate"], 2),
            "mean_aligned": round(run_meta["mask_stats"]["aligned"], 2),
            "gap": round(run_meta["mask_stats"]["gap"], 2),
            "pos_mask_sha256": run_meta["pos_mask_sha256"],
        }

    # Check fork_eval if present
    fork_files = list(base_dir.rglob("fork_eval*.json"))
    fork_data = {}
    for ff in fork_files:
        try:
            fork_data.update(json.loads(ff.read_text(encoding="utf-8")))
        except Exception:
            pass

    gsm_ids = sorted(preds["strong_0"]["gsm"].keys())
    contrasts = {}
    for a, b in [
        ("strong_1", "strong_0"), ("strong_2", "strong_0"), ("strong_4", "strong_0"),
        ("strong_8", "strong_0"), ("strong_16", "strong_0"),
        ("mod_8", "strong_0"), ("rand_8", "strong_0"),
        ("strong_8", "mod_8"), ("strong_8", "rand_8"), ("strong_16", "strong_8"),
    ]:
        da = [int(preds[a]["gsm"][k]["correct"]) for k in gsm_ids]
        db = [int(preds[b]["gsm"][k]["correct"]) for k in gsm_ids]
        w = sum(1 for x, y in zip(da, db) if x == 1 and y == 0)
        l = sum(1 for x, y in zip(da, db) if x == 0 and y == 1)
        dm, ci = paired_boot([x - y for x, y in zip(da, db)])
        contrasts[f"{a}_minus_{b}"] = {
            "delta_pp": round(dm, 2), "ci95": [round(ci[0], 2), round(ci[1], 2)],
            "wins": w, "losses": l, "mcnemar_p": mcnemar_exact(w, l),
        }

    # Fit response models on realized strong count k -> GSM8K accuracy
    ks = np.array([arm_stats[a]["mean_strong"] for a in ["strong_0", "strong_1", "strong_2", "strong_4", "strong_8", "strong_16"]])
    ys = np.array([arm_stats[a]["gsm8k_acc_pp"] for a in ["strong_0", "strong_1", "strong_2", "strong_4", "strong_8", "strong_16"]])
    # 1. Linear: y = a + b*k
    c_lin = np.polyfit(ks, ys, 1)
    rss_lin = float(np.sum((ys - np.polyval(c_lin, ks)) ** 2))
    # 2. Saturating exponential: y = y0 + A*(1 - exp(-k/tau)) via grid search over tau
    best_sat = (1e9, None)
    for tau in np.linspace(0.2, 20.0, 200):
        f = 1.0 - np.exp(-ks / tau)
        X = np.column_stack([np.ones_like(f), f])
        beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
        rss = float(np.sum((ys - X @ beta) ** 2))
        if rss < best_sat[0]:
            best_sat = (rss, {"tau": round(float(tau), 3), "y0": round(float(beta[0]), 2), "A": round(float(beta[1]), 2), "rss": round(rss, 4)})
    # 3. Segmented (piecewise linear with knot k* in {1, 2, 4, 8})
    best_seg = (1e9, None)
    for knot in (1.0, 2.0, 4.0, 8.0):
        X = np.column_stack([np.ones_like(ks), np.minimum(ks, knot), np.maximum(ks - knot, 0.0)])
        beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
        rss = float(np.sum((ys - X @ beta) ** 2))
        if rss < best_seg[0]:
            best_seg = (rss, {"knot": knot, "beta": [round(float(x), 3) for x in beta], "rss": round(rss, 4)})

    out = {
        "experiment_id": summ["experiment_id"],
        "wall_s": summ["wall_s"],
        "arms": arm_stats,
        "contrasts": contrasts,
        "curve_fits": {
            "linear": {"slope": round(float(c_lin[0]), 3), "intercept": round(float(c_lin[1]), 2), "rss": round(rss_lin, 4)},
            "saturating_exp": best_sat[1],
            "segmented_piecewise": best_seg[1],
        },
        "fork_eval": fork_data,
    }
    (base_dir / "c026_verified_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== C026 MINIMUM CORRECTIVE SUPERVISION (Seed 0, n=1950 traces, wall={summ['wall_s']}s) ===")
    for arm in arms:
        st = arm_stats[arm]
        print(f"  {arm:10s} S={st['mean_strong']:5.2f} M={st['mean_mod']:4.2f} A={st['mean_aligned']:5.2f} | GSM={st['gsm8k_acc_pp']:5.2f}% MATH={st['math_acc_pp']:5.2f}% | rep={st['repairs']:3d} reg={st['regressions']:3d} net={st['net_vs_base']:+4d} trunc={st['gsm_truncated']:2d}")
    print("\n=== KEY CONTRASTS (GSM8K) ===")
    for k, v in contrasts.items():
        print(f"  {k:26s} delta={v['delta_pp']:+5.2f} pp {v['ci95']} (w={v['wins']}, l={v['losses']}, p={v['mcnemar_p']:.4g})")
    print("\n=== CURVE FITS (k -> GSM8K) ===")
    print(json.dumps(out["curve_fits"], indent=2))


if __name__ == "__main__":
    main()
