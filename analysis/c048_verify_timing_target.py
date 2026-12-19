"""C048 Verification — Timing (early_strong8 vs late_strong8 vs C026 strong_8) & Target-Source (notch_onehot vs C028 notch)."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v5" / "C048_timing_target"


def load_ds(path: Path, ds: str) -> dict:
    return {r["id"]: bool(r["correct"]) for l in path.open(encoding="utf-8") if (r := json.loads(l))["ds"] == ds}


def find_ds(pattern: str, ds: str, expected_n: int) -> dict:
    for p in ROOT.rglob(pattern):
        m = load_ds(p, ds)
        if len(m) == expected_n:
            return m
    raise FileNotFoundError(f"{pattern} ({ds}, n={expected_n})")


def boot_pair(base, mA, mB, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    ids = sorted(base.keys())
    b = np.array([1.0 if base[i] else 0.0 for i in ids])
    a = np.array([np.mean([1.0 if x[i] else 0.0 for x in mA]) for i in ids])
    c = np.array([np.mean([1.0 if x[i] else 0.0 for x in mB]) for i in ids])
    d = (a - c) * 100.0
    e_idx, k_idx = np.flatnonzero(b == 0), np.flatnonzero(b == 1)
    ab = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    eb = d[e_idx][rng.integers(0, len(e_idx), size=(n_boot, len(e_idx)))].mean(axis=1)
    kb = d[k_idx][rng.integers(0, len(k_idx), size=(n_boot, len(k_idx)))].mean(axis=1)
    return {
        "acc_A": round(float(a.mean() * 100), 2), "acc_B": round(float(c.mean() * 100), 2),
        "delta_pp": round(float(d.mean()), 2),
        "ci95_pp": [round(float(np.percentile(ab, 2.5)), 2), round(float(np.percentile(ab, 97.5)), 2)],
        "dR_pp": round(float(d[e_idx].mean()), 2),
        "dK_pp": round(float(d[k_idx].mean()), 2),
        "D_dR_minus_dK_pp": round(float(d[e_idx].mean() - d[k_idx].mean()), 2),
    }


def main():
    base_p = ROOT / "results" / "baselines" / "results" / "qwen3-0.6b.jsonl"
    sdir = OUT_DIR / "run_3s" / "students"
    res = {"datasets": {}}
    for ds, exp_n in (("gsm8k", 1319), ("math500_l1-3", 238)):
        base = load_ds(base_p, ds)
        early = [load_ds(sdir / f"c048_early_strong8_s{s}.jsonl", ds) for s in (0, 1, 2)]
        late = [load_ds(sdir / f"c048_late_strong8_s{s}.jsonl", ds) for s in (0, 1, 2)]
        noh = [load_ds(sdir / f"c048_notch_onehot_s{s}.jsonl", ds) for s in (0, 1, 2)]
        s8 = [find_ds(f"c026_strong_8_s{s}.jsonl", ds, exp_n) for s in (0, 1, 2)]
        s0 = [find_ds(f"c026_strong_0_s{s}.jsonl", ds, exp_n) for s in (0, 1, 2)]
        nsoft = [find_ds(f"*notch*s{s}.jsonl", ds, exp_n) for s in (0, 1, 2)]
        res["datasets"][ds] = {
            "early_vs_late_strong8": boot_pair(base, early, late),
            "early_strong8_vs_strong0": boot_pair(base, early, s0),
            "late_strong8_vs_strong0": boot_pair(base, late, s0),
            "topnll_strong8_vs_early": boot_pair(base, s8, early),
            "notch_soft_vs_notch_onehot": boot_pair(base, nsoft, noh),
        }
    out_p = OUT_DIR / "c048_verified_stats.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")
    for k, v in res["datasets"]["gsm8k"].items():
        print(f"  GSM8K {k:28s}: {v['acc_A']:.2f}% vs {v['acc_B']:.2f}% => {v['delta_pp']:+.2f} {v['ci95_pp']} (dR={v['dR_pp']:+.2f}, dK={v['dK_pp']:+.2f})")


if __name__ == "__main__":
    main()
