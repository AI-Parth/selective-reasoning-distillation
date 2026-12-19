"""Independent C017 Verification for Llama-3.2-1B-Instruct -> Llama-3.2-3B-Instruct Multi-Seed."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

S0_DIR = Path(r"D:\Research\results\icml_v2\E25_generalization\e25_llama32_s0\students")
MS_DIR = Path(r"D:\Research\results\icml_v2\E25_generalization\e25_llama32_ms\students")
OUT_JSON = Path(r"D:\Research\results\icml_v2\E25_generalization\e25_llama32_ms\e25_llama32_3seed_verified_stats.json")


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


def load_ds_map(path: Path):
    by_ds = {}
    for l in path.open(encoding="utf-8"):
        r = json.loads(l)
        by_ds.setdefault(r["ds"], {})[r["id"]] = int(r["correct"])
    return by_ds


def main():
    base = load_ds_map(MS_DIR / "llama32_1b_base.jsonl")
    files = {
        (0, "cov_0pct"): S0_DIR / "e25_llama32_cov_0pct_s0.jsonl",
        (0, "cov_25pct"): MS_DIR / "e25_llama32_cov_25pct_s0.jsonl",
        (0, "cov_50pct"): S0_DIR / "e25_llama32_cov_50pct_s0.jsonl",
        (1, "cov_0pct"): MS_DIR / "e25_llama32_cov_0pct_s1.jsonl",
        (1, "cov_25pct"): MS_DIR / "e25_llama32_cov_25pct_s1.jsonl",
        (1, "cov_50pct"): MS_DIR / "e25_llama32_cov_50pct_s1.jsonl",
        (2, "cov_0pct"): MS_DIR / "e25_llama32_cov_0pct_s2.jsonl",
        (2, "cov_25pct"): MS_DIR / "e25_llama32_cov_25pct_s2.jsonl",
        (2, "cov_50pct"): MS_DIR / "e25_llama32_cov_50pct_s2.jsonl",
    }
    loaded = {k: load_ds_map(p) for k, p in files.items()}

    out = {"base_acc": {ds: round(float(np.mean(list(m.values()))), 4) for ds, m in base.items()},
           "per_seed": {}, "joint": {}}
    print("=== C017 LLAMA-3.2-1B -> 3B MULTI-SEED VERIFICATION ===")
    print("Base:", {k: f"{v*100:.2f}%" for k, v in out["base_acc"].items()})

    for ds in ["gsm8k", "math500_l1-3", "svamp"]:
        ids = sorted(base[ds].keys())
        vb = np.array([base[ds][i] for i in ids])
        seeds = [1, 2] if ds == "math500_l1-3" else [0, 1, 2]
        print(f"\n  [{ds} (n={len(ids)}, seeds={seeds})]")
        mat = {a: [] for a in ["cov_0pct", "cov_25pct", "cov_50pct"]}
        out["per_seed"][ds] = {}
        for s in seeds:
            vecs = {}
            out["per_seed"][ds][f"s{s}"] = {}
            for a in ["cov_0pct", "cov_25pct", "cov_50pct"]:
                v = np.array([loaded[(s, a)][ds][i] for i in ids])
                vecs[a] = v; mat[a].append(v)
                rep = int(((vb == 0) & (v == 1)).sum())
                reg = int(((vb == 1) & (v == 0)).sum())
                out["per_seed"][ds][f"s{s}"][a] = {
                    "acc": round(float(v.mean()), 4), "rep": rep, "reg": reg,
                    "base_rel_reg": round(reg / max(int(vb.sum()), 1), 4),
                }
            c50 = mcnemar_boot(vecs["cov_50pct"], vecs["cov_0pct"])
            c25 = mcnemar_boot(vecs["cov_25pct"], vecs["cov_0pct"])
            out["per_seed"][ds][f"s{s}"]["50_vs_0"] = c50
            out["per_seed"][ds][f"s{s}"]["25_vs_0"] = c25
            print(f"    s{s}: 0%={vecs['cov_0pct'].mean()*100:5.2f}% | 25%={vecs['cov_25pct'].mean()*100:5.2f}% ({c25['diff_pp']:+5.2f}, p={c25['mcnemar_p']}) | 50%={vecs['cov_50pct'].mean()*100:5.2f}% ({c50['diff_pp']:+5.2f} {c50['ci95_pp']}, p={c50['mcnemar_p']})")

        # Joint problem-clustered bootstrap
        rng = np.random.default_rng(20261216)
        idx = rng.integers(0, len(ids), size=(5000, len(ids)))
        m0 = np.stack(mat["cov_0pct"], axis=0)
        m25 = np.stack(mat["cov_25pct"], axis=0)
        m50 = np.stack(mat["cov_50pct"], axis=0)
        d50_seeds = (m50.mean(axis=1) - m0.mean(axis=1)) * 100.0
        b50 = (m50.mean(axis=0) - m0.mean(axis=0))[idx].mean(axis=1) * 100.0
        d25_seeds = (m25.mean(axis=1) - m0.mean(axis=1)) * 100.0
        b25 = (m25.mean(axis=0) - m0.mean(axis=0))[idx].mean(axis=1) * 100.0
        out["joint"][ds] = {
            "seeds": seeds,
            "mean_0pct": round(float(m0.mean()), 4),
            "mean_25pct": round(float(m25.mean()), 4),
            "mean_50pct": round(float(m50.mean()), 4),
            "50_vs_0_mean_pp": round(float(d50_seeds.mean()), 2),
            "50_vs_0_sd_pp": round(float(d50_seeds.std(ddof=1)), 2),
            "50_vs_0_prob_ci95_pp": [round(float(np.percentile(b50, 2.5)), 2), round(float(np.percentile(b50, 97.5)), 2)],
            "25_vs_0_mean_pp": round(float(d25_seeds.mean()), 2),
            "25_vs_0_sd_pp": round(float(d25_seeds.std(ddof=1)), 2),
            "25_vs_0_prob_ci95_pp": [round(float(np.percentile(b25, 2.5)), 2), round(float(np.percentile(b25, 97.5)), 2)],
        }
        j = out["joint"][ds]
        print(f"    JOINT ({len(seeds)} seeds): 50% vs 0% = {j['50_vs_0_mean_pp']:+5.2f} pp (SD={j['50_vs_0_sd_pp']:.2f}, prob-CI={j['50_vs_0_prob_ci95_pp']})")

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
