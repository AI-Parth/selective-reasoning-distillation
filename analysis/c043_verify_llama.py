"""C043 Verification — Cross-Family Llama-3.2-1B -> 3B (strong_0, strong_8, rand_8, + retain/notch if present)."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v5" / "C043_llama"


def load_ds(path: Path, ds: str) -> dict:
    return {r["id"]: bool(r["correct"]) for l in path.open(encoding="utf-8") if (r := json.loads(l))["ds"] == ds}


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    from math import comb
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def boot_contrast(base, mA, mB, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    ids = sorted(base.keys())
    b = np.array([1.0 if base[i] else 0.0 for i in ids])
    a = np.array([np.mean([1.0 if m[i] else 0.0 for m in mA]) for i in ids])
    c = np.array([np.mean([1.0 if m[i] else 0.0 for m in mB]) for i in ids])
    d = (a - c) * 100.0
    e_idx = np.flatnonzero(b == 0.0)
    k_idx = np.flatnonzero(b == 1.0)
    a_bs = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    e_bs = d[e_idx][rng.integers(0, len(e_idx), size=(n_boot, len(e_idx)))].mean(axis=1)
    k_bs = d[k_idx][rng.integers(0, len(k_idx), size=(n_boot, len(k_idx)))].mean(axis=1)
    D_bs = e_bs - k_bs
    per_seed = []
    for s in range(min(len(mA), len(mB))):
        aa = np.array([1 if mA[s][i] else 0 for i in ids])
        cc = np.array([1 if mB[s][i] else 0 for i in ids])
        per_seed.append({
            "seed": s,
            "acc_A": round(float(aa.mean() * 100), 2),
            "acc_B": round(float(cc.mean() * 100), 2),
            "delta_pp": round(float((aa.mean() - cc.mean()) * 100), 2),
            "mcnemar_p": round(mcnemar_exact(aa, cc), 5),
        })
    return {
        "n": len(ids), "acc_A": round(float(a.mean() * 100), 2), "acc_B": round(float(c.mean() * 100), 2),
        "delta_pp": round(float(d.mean()), 2),
        "ci95_pp": [round(float(np.percentile(a_bs, 2.5)), 2), round(float(np.percentile(a_bs, 97.5)), 2)],
        "dR_pp": round(float(d[e_idx].mean()), 2),
        "dR_ci95": [round(float(np.percentile(e_bs, 2.5)), 2), round(float(np.percentile(e_bs, 97.5)), 2)],
        "dK_pp": round(float(d[k_idx].mean()), 2),
        "dK_ci95": [round(float(np.percentile(k_bs, 2.5)), 2), round(float(np.percentile(k_bs, 97.5)), 2)],
        "D_dR_minus_dK_pp": round(float(d[e_idx].mean() - d[k_idx].mean()), 2),
        "D_ci95": [round(float(np.percentile(D_bs, 2.5)), 2), round(float(np.percentile(D_bs, 97.5)), 2)],
        "per_seed": per_seed,
    }


def main():
    pdir = OUT_DIR / "primary" / "students"
    sdir = OUT_DIR / "secondary" / "students"
    res = {"datasets": {}}
    for ds in ("gsm8k", "math500_l1-3", "svamp"):
        base = load_ds(pdir / "llama32_1b_base.jsonl", ds)
        arms = {}
        for arm in ("strong_0", "strong_8", "rand_8"):
            arms[arm] = [load_ds(pdir / f"c043_llama32_{arm}_s{s}.jsonl", ds) for s in (0, 1, 2)]
        for arm in ("retain", "notch"):
            if (sdir / f"c043_llama32_{arm}_s0.jsonl").exists():
                arms[arm] = [load_ds(sdir / f"c043_llama32_{arm}_s{s}.jsonl", ds) for s in (0, 1, 2)]
        ds_out = {"base_acc_pct": round(100.0 * sum(base.values()) / len(base), 2), "contrasts": {}}
        ds_out["contrasts"]["strong8_vs_strong0"] = boot_contrast(base, arms["strong_8"], arms["strong_0"])
        ds_out["contrasts"]["strong8_vs_rand8"] = boot_contrast(base, arms["strong_8"], arms["rand_8"])
        ds_out["contrasts"]["rand8_vs_strong0"] = boot_contrast(base, arms["rand_8"], arms["strong_0"])
        if "notch" in arms and "retain" in arms:
            ds_out["contrasts"]["notch_vs_retain"] = boot_contrast(base, arms["notch"], arms["retain"])
        res["datasets"][ds] = ds_out
    out_p = OUT_DIR / "c043_verified_stats.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")
    for ds, d in res["datasets"].items():
        c = d["contrasts"]["strong8_vs_strong0"]
        print(f"  [{ds:12s}] base={d['base_acc_pct']:.2f}% | s8-s0={c['delta_pp']:+.2f} {c['ci95_pp']} | dR={c['dR_pp']:+.2f}, dK={c['dK_pp']:+.2f}, D={c['D_dR_minus_dK_pp']:+.2f} {c['D_ci95']}")


if __name__ == "__main__":
    main()
