"""C044 Verification — Matched Selective-Distillation Baselines & Aligned-Coverage Generality."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v5" / "C044_selectors"
ARMS = ["uniform_rand", "student_entropy", "teacher_margin", "dial_opd", "tip_soft_or",
        "entropy_cov32", "dial_opd_cov32", "tip_cov32"]


def load_ds(path: Path, ds: str) -> dict:
    return {r["id"]: bool(r["correct"]) for l in path.open(encoding="utf-8") if (r := json.loads(l))["ds"] == ds}


def rk_stats(base, mod_list):
    ids = sorted(base.keys())
    b = np.array([1.0 if base[i] else 0.0 for i in ids])
    m = np.array([np.mean([1.0 if x[i] else 0.0 for x in mod_list]) for i in ids])
    e, k = b == 0, b == 1
    return {
        "n_seeds": len(mod_list),
        "acc_pct": round(float(m.mean() * 100), 2),
        "R_pct": round(float(m[e].mean() * 100), 2),
        "K_pct": round(float(m[k].mean() * 100), 2),
        "regressions_mean": round(float(((b == 1) & (m < 0.5)).sum()), 1) if len(mod_list) == 1 else round(float(sum((1 - m[k]))), 1),
    }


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
        "delta_pp": round(float(d.mean()), 2),
        "ci95_pp": [round(float(np.percentile(ab, 2.5)), 2), round(float(np.percentile(ab, 97.5)), 2)],
        "dR_pp": round(float(d[e_idx].mean()), 2),
        "dK_pp": round(float(d[k_idx].mean()), 2),
        "dK_ci95": [round(float(np.percentile(kb, 2.5)), 2), round(float(np.percentile(kb, 97.5)), 2)],
    }


def main():
    base_p = ROOT / "results" / "baselines" / "results" / "qwen3-0.6b.jsonl"
    res = {"datasets": {}}
    for ds in ("gsm8k", "math500_l1-3"):
        base = load_ds(base_p, ds)
        arm_maps = {}
        for arm in ARMS:
            ms = []
            for s in (0, 1, 2):
                for sub in ("s0", "s1s2"):
                    p = OUT_DIR / sub / "students" / f"c044_{arm}_s{s}.jsonl"
                    if p.exists():
                        ms.append(load_ds(p, ds))
                        break
            if ms:
                arm_maps[arm] = ms
        ds_out = {"arms": {a: rk_stats(base, ms) for a, ms in arm_maps.items()}, "aligned_generality_pairs": {}}
        for pure, cov in [("student_entropy", "entropy_cov32"), ("dial_opd", "dial_opd_cov32"), ("tip_soft_or", "tip_cov32")]:
            if pure in arm_maps and cov in arm_maps:
                ds_out["aligned_generality_pairs"][f"{cov}_vs_{pure}"] = boot_pair(base, arm_maps[cov], arm_maps[pure])
        res["datasets"][ds] = ds_out
    out_p = OUT_DIR / "c044_verified_stats.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")
    for a, st in res["datasets"]["gsm8k"]["arms"].items():
        print(f"  GSM8K {a:18s}: Acc={st['acc_pct']:.2f}% | R={st['R_pct']:.2f}% | K={st['K_pct']:.2f}% (seeds={st['n_seeds']})")
    for k, v in res["datasets"]["gsm8k"]["aligned_generality_pairs"].items():
        print(f"  PAIR  {k:32s}: dAcc={v['delta_pp']:+.2f} {v['ci95_pp']} | dR={v['dR_pp']:+.2f}, dK={v['dK_pp']:+.2f} {v['dK_ci95']}")


if __name__ == "__main__":
    main()
