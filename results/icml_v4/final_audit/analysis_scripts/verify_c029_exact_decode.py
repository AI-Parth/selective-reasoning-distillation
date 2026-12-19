"""
C029 — Exact Decoding-Horizon Control Verification
Verifies exact single-trajectory nested prefix slicing at 512, 1024, 2048, 4096 tokens
on MATH-500 L1-3 (238) and GSM8K (1,319) across 6 key models.
Confirms ZERO drift on already-completed outputs and quantifies exact rescues, regressions,
and GSM8K-vs-MATH interaction at each cap.
"""
import json
from pathlib import Path
import numpy as np


def boot(arr, n_boot=5000, seed=42):
    a = np.asarray(arr, float)
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
    return round(float(a.mean() * 100.0), 2), [round(float(np.percentile(m, 2.5) * 100.0), 2), round(float(np.percentile(m, 97.5) * 100.0), 2)]


def main():
    base = Path(r"D:\Research\results\icml_v3\C029_exact_decode\c029_4096")
    summ = json.loads((base / "c029_summary.json").read_text(encoding="utf-8"))
    caps = ["512", "1024", "2048", "4096"]
    models = [r["model"] for r in summ["runs"]]

    preds = {}
    drift_checks = {}
    print(f"=== C029 EXACT NESTED DECODING HORIZON (wall={summ['wall_s']}s) ===")
    for m in models:
        rows = [json.loads(l) for l in (base / "predictions" / f"{m}.jsonl").open(encoding="utf-8")]
        by_ds = {}
        drift = 0
        for r in rows:
            by_ds.setdefault(r["ds"], {})[r["id"]] = r
            # Verify mathematical prefix-identity: if not truncated at cap1, outcome MUST match cap2!
            for c1, c2 in [("512", "1024"), ("1024", "2048"), ("2048", "4096")]:
                if not r["by_cap"][c1]["truncated"]:
                    if r["by_cap"][c1]["correct"] != r["by_cap"][c2]["correct"]:
                        drift += 1
        drift_checks[m] = drift
        assert drift == 0, f"Prefix drift detected for {m}: {drift}"
        preds[m] = by_ds

    print("Exact prefix identity check (drift on completed outputs): 0 across ALL 6 models!")
    for ds in ("gsm8k", "math500_l1-3"):
        print(f"\n--- {ds.upper()} (acc% [trunc]) ---")
        print("Model".ljust(22) + "".join(f"cap={c}".rjust(16) for c in caps) + "  1024->4096 rescues/reg")
        for m in models:
            rs = list(preds[m][ds].values())
            line = m.ljust(22)
            for c in caps:
                acc = sum(r["by_cap"][c]["correct"] for r in rs) / len(rs) * 100.0
                tr = sum(r["by_cap"][c]["truncated"] for r in rs)
                line += f"{acc:6.2f}% [{tr:3d}]".rjust(16)
            resc = sum(1 for r in rs if (not r["by_cap"]["1024"]["correct"]) and r["by_cap"]["4096"]["correct"])
            regr = sum(1 for r in rs if r["by_cap"]["1024"]["correct"] and (not r["by_cap"]["4096"]["correct"]))
            line += f"   +{resc} / -{regr}"
            print(line)

    # Key paired contrasts across caps (64/64 vs 48/64, 16/64 vs 0/64, kl_prop vs sparse)
    contrasts = {}
    print("\n=== PAIRED CONTRASTS ACROSS EXACT CAPS (512 -> 4096) ===")
    for ma, mb, label in [
        ("c006_cov_100pct_s0", "c006_cov_75pct_s0", "64_vs_48"),
        ("c006_cov_25pct_s0", "c006_cov_0pct_s0", "16_vs_0"),
        ("e5_kl_prop_s0", "e5_sparse_topkl_s0", "kl_prop_vs_sparse"),
    ]:
        contrasts[label] = {}
        for ds in ("gsm8k", "math500_l1-3"):
            ids = sorted(preds[ma][ds].keys())
            contrasts[label][ds] = {}
            row_str = f"  {label:18s} {ds:12s}:"
            for c in caps:
                diff = [int(preds[ma][ds][q]["by_cap"][c]["correct"]) - int(preds[mb][ds][q]["by_cap"][c]["correct"]) for q in ids]
                dm, ci = boot(diff)
                contrasts[label][ds][c] = {"delta_pp": dm, "ci95": ci}
                row_str += f"  {c}:{dm:+6.2f}"
            print(row_str)

    out = {"wall_s": summ["wall_s"], "prefix_drift": drift_checks, "summary": summ["runs"], "contrasts": contrasts}
    (base / "c029_verified_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
