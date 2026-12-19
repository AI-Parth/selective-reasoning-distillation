"""
C027 — Untouched Generalization Independent Verification
Verifies all 18 models on frozen benchmarks (related GSM-Symbolic + independent Calc-MAWPS,
MultiArith, AMC23), checks exact overlap report, and computes 3 frozen primary contrasts
with paired question-cluster bootstrap 95% CIs (5,000 draws).
"""
import json
import math
from pathlib import Path
import numpy as np


def paired_boot(diff_arr, n_boot=5000, seed=42):
    arr = np.asarray(diff_arr, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean() * 100.0), [float(np.percentile(means, 2.5) * 100.0), float(np.percentile(means, 97.5) * 100.0)]


def main():
    base = Path(r"D:\Research\results\icml_v3\C027_untouched_generalization\c027_eval")
    summ = json.loads((base / "c027_summary.json").read_text(encoding="utf-8"))
    overlap = summ["overlap"]
    print("=== OVERLAP REPORT ===")
    print(json.dumps(overlap, indent=2))

    models = [r["model"] for r in summ["runs"]]
    preds = {}
    ds_list = None
    for m in models:
        rows = [json.loads(l) for l in (base / "predictions" / f"{m}.jsonl").open(encoding="utf-8")]
        by_ds = {}
        for r in rows:
            by_ds.setdefault(r["ds"], {})[r["id"]] = bool(r["correct"])
        preds[m] = by_ds
        if ds_list is None:
            ds_list = sorted(by_ds.keys())

    # Group means across seeds
    groups = {
        "base": ["base_qwen3_06b"],
        "e5_sparse": ["e5_sparse_topkl_s0", "e5_sparse_topkl_s1", "e5_sparse_topkl_s2"],
        "e5_kl_prop": ["e5_kl_prop_s0", "e5_kl_prop_s1", "e5_kl_prop_s2"],
        "cov_0pct": ["c006_cov_0pct_s0", "c006_cov_0pct_s1", "c006_cov_0pct_s2"],
        "cov_16_64": ["c006_cov_25pct_s0", "c006_cov_25pct_s1", "c006_cov_25pct_s2"],
        "cov_32_64": ["c006_cov_50pct_s0", "c006_cov_50pct_s1", "c006_cov_50pct_s2"],
        "cov_48_64_s0": ["c006_cov_75pct_s0"],
        "cov_64_64_s0": ["c006_cov_100pct_s0"],
    }

    table = {}
    print("\n=== ACCURACY BY GROUP & BENCHMARK (%) ===")
    hdr = "Group".ljust(16) + "".join(ds.rjust(18) for ds in ds_list)
    print(hdr)
    for g, ms in groups.items():
        table[g] = {}
        line = g.ljust(16)
        for ds in ds_list:
            accs = [sum(preds[m][ds].values()) / len(preds[m][ds]) * 100.0 for m in ms]
            table[g][ds] = {"mean": round(float(np.mean(accs)), 2), "sd": round(float(np.std(accs, ddof=1)), 2) if len(accs) > 1 else 0.0, "seeds": [round(a, 2) for a in accs]}
            line += f"{np.mean(accs):18.2f}"
        print(line)

    # Frozen Primary Contrasts
    contrasts = {}
    specs = [
        ("e5_kl_prop_vs_sparse_3seed", ["e5_kl_prop_s0", "e5_kl_prop_s1", "e5_kl_prop_s2"], ["e5_sparse_topkl_s0", "e5_sparse_topkl_s1", "e5_sparse_topkl_s2"]),
        ("cov_16_vs_0_3seed", ["c006_cov_25pct_s0", "c006_cov_25pct_s1", "c006_cov_25pct_s2"], ["c006_cov_0pct_s0", "c006_cov_0pct_s1", "c006_cov_0pct_s2"]),
        ("cov_32_vs_0_3seed", ["c006_cov_50pct_s0", "c006_cov_50pct_s1", "c006_cov_50pct_s2"], ["c006_cov_0pct_s0", "c006_cov_0pct_s1", "c006_cov_0pct_s2"]),
        ("cov_64_vs_48_s0", ["c006_cov_100pct_s0"], ["c006_cov_75pct_s0"]),
    ]
    print("\n=== FROZEN PRIMARY CONTRASTS (paired bootstrap 95% CI) ===")
    for cname, ma, mb in specs:
        contrasts[cname] = {}
        for ds in ds_list:
            ids = sorted(preds[ma[0]][ds].keys())
            per_q = [float(np.mean([int(preds[a][ds][q]) - int(preds[b][ds][q]) for a, b in zip(ma, mb)])) for q in ids]
            dm, ci = paired_boot(per_q)
            per_seed = [round((sum(preds[a][ds].values()) - sum(preds[b][ds].values())) / len(ids) * 100.0, 2) for a, b in zip(ma, mb)]
            contrasts[cname][ds] = {"delta_pp": round(dm, 2), "ci95": [round(ci[0], 2), round(ci[1], 2)], "per_seed": per_seed, "n": len(ids)}
            print(f"  {cname:28s} {ds:18s} {dm:+6.2f} pp [{ci[0]:+6.2f}, {ci[1]:+6.2f}] seeds={per_seed}")

    out = {"wall_s": summ["wall_s"], "overlap": overlap, "groups": table, "contrasts": contrasts}
    (base / "c027_verified_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
