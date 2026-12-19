"""Independent C012 Part 1 Verification for E25 (Qwen3-1.7B -> Qwen3-8B coverage)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

E25Q_DIR = Path(r"D:\Research\results\icml_v2\E25_generalization\e25_q17b_s0")
OUT_JSON = E25Q_DIR / "e25_q17b_verified_stats.json"


def find_base_q17b():
    for p in Path(r"D:\Research\results").rglob("*.jsonl"):
        if "1.7b" in p.name.lower() or "1_7b" in p.name.lower() or "q17b" in p.name.lower():
            if "base" in p.name.lower() or p.parent.name == "results":
                rows = [json.loads(l) for l in p.open(encoding="utf-8")]
                gsm = [r for r in rows if r.get("ds") == "gsm8k"]
                if len(gsm) == 1319:
                    return {r["id"]: int(r["correct"]) for r in gsm}, str(p)
    return None, None


def mcnemar_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 20261216):
    a = a.astype(int); b = b.astype(int)
    n = len(a)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    diff = float((a - b).mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    return {
        "n": n, "acc_a": round(float(a.mean()), 4), "acc_b": round(float(b.mean()), 4),
        "diff_pp": round(100.0 * diff, 2),
        "ci95_pp": [round(100.0 * float(np.percentile(diffs, 2.5)), 2), round(100.0 * float(np.percentile(diffs, 97.5)), 2)],
        "n10": n10, "n01": n01, "mcnemar_p": float(f"{p:.6g}"),
    }


def main():
    base_gsm, base_path = find_base_q17b()
    sd = E25Q_DIR / "students"
    r0 = [json.loads(l) for l in (sd / "e25_q17b_cov_0pct_s0.jsonl").open(encoding="utf-8")]
    r50 = [json.loads(l) for l in (sd / "e25_q17b_cov_50pct_s0.jsonl").open(encoding="utf-8")]

    out = {"base_gsm_path": base_path, "by_ds": {}}
    print("=== E25 QWEN3-1.7B -> 8B COVERAGE GENERALIZATION (C012 Part 1, Seed 0) ===")
    if base_gsm:
        print(f"Base Qwen3-1.7B GSM8K ({base_path}): {np.mean(list(base_gsm.values()))*100:.2f}%")
    for ds in ["gsm8k", "math500_l1-3", "svamp"]:
        m0 = {r["id"]: int(r["correct"]) for r in r0 if r["ds"] == ds}
        m50 = {r["id"]: int(r["correct"]) for r in r50 if r["ds"] == ds}
        ids = sorted(m0.keys())
        assert set(m50.keys()) == set(ids)
        v0 = np.array([m0[i] for i in ids])
        v50 = np.array([m50[i] for i in ids])
        c = mcnemar_boot(v50, v0)
        entry = {"n": len(ids), "cov_0pct_acc": round(float(v0.mean()), 4),
                 "cov_50pct_acc": round(float(v50.mean()), 4), "cov_50pct_vs_0pct": c}
        if ds == "gsm8k" and base_gsm is not None:
            vb = np.array([base_gsm[i] for i in ids])
            rep0, reg0 = int(((vb == 0) & (v0 == 1)).sum()), int(((vb == 1) & (v0 == 0)).sum())
            rep50, reg50 = int(((vb == 0) & (v50 == 1)).sum()), int(((vb == 1) & (v50 == 0)).sum())
            entry["base_acc"] = round(float(vb.mean()), 4)
            entry["cov_0pct_rep_reg"] = {"repairs": rep0, "regressions": reg0, "net": rep0 - reg0, "base_rel_reg": round(reg0 / int(vb.sum()), 4)}
            entry["cov_50pct_rep_reg"] = {"repairs": rep50, "regressions": reg50, "net": rep50 - reg50, "base_rel_reg": round(reg50 / int(vb.sum()), 4)}
            print(f"  [gsm8k] cov_0pct: {v0.mean()*100:.2f}% (rep={rep0}, reg={reg0} [{reg0/vb.sum()*100:.1f}%]) | cov_50pct: {v50.mean()*100:.2f}% (rep={rep50}, reg={reg50} [{reg50/vb.sum()*100:.1f}%])")
        print(f"  [{ds:12s} (n={len(ids):4d})] 50% ({v50.mean()*100:5.2f}%) vs 0% ({v0.mean()*100:5.2f}%): {c['diff_pp']:+5.2f} pp {c['ci95_pp']} | p={c['mcnemar_p']} (n10={c['n10']}, n01={c['n01']})")
        out["by_ds"][ds] = entry

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
