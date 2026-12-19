"""Independent 3-Seed Verification for C017 (Qwen3-1.7B) and C018 (E22 Mechanism Replication)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

BASE_06B = Path(r"D:\Research\results\baselines\results\qwen3-0.6b.jsonl")
BASE_17B = Path(r"D:\Research\results\baselines\results\qwen3-1.7b.jsonl")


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


def verify_c017_q17b():
    print("=== C017 QWEN3-1.7B -> 8B 3-SEED VERIFICATION ===")
    base = load_ds_map(BASE_17B)
    d0 = Path(r"D:\Research\results\icml_v2\E25_generalization\e25_q17b_s0\students")
    d1 = Path(r"D:\Research\results\icml_v2\E25_generalization\e25_q17b_s1\students")
    d2 = Path(r"D:\Research\results\icml_v2\E25_generalization\e25_q17b_s2\students")
    files = {
        (0, "cov_0pct"): d0 / "e25_q17b_cov_0pct_s0.jsonl",
        (0, "cov_25pct"): d2 / "e25_q17b_cov_25pct_s0.jsonl",
        (0, "cov_50pct"): d0 / "e25_q17b_cov_50pct_s0.jsonl",
        (1, "cov_0pct"): d1 / "e25_q17b_cov_0pct_s1.jsonl",
        (1, "cov_25pct"): d1 / "e25_q17b_cov_25pct_s1.jsonl",
        (1, "cov_50pct"): d1 / "e25_q17b_cov_50pct_s1.jsonl",
        (2, "cov_0pct"): d2 / "e25_q17b_cov_0pct_s2.jsonl",
        (2, "cov_25pct"): d2 / "e25_q17b_cov_25pct_s2.jsonl",
        (2, "cov_50pct"): d2 / "e25_q17b_cov_50pct_s2.jsonl",
    }
    loaded = {k: load_ds_map(p) for k, p in files.items()}
    out = {"per_seed": {}, "joint": {}}

    for ds in ["gsm8k", "math500_l1-3", "svamp"]:
        ids = sorted(loaded[(0, "cov_0pct")][ds].keys())
        vb = np.array([base[ds][i] for i in ids]) if ds in base else None
        print(f"\n  [{ds} (n={len(ids)})]")
        mat = {a: [] for a in ["cov_0pct", "cov_25pct", "cov_50pct"]}
        out["per_seed"][ds] = {}
        for s in [0, 1, 2]:
            vecs = {}
            out["per_seed"][ds][f"s{s}"] = {}
            for a in ["cov_0pct", "cov_25pct", "cov_50pct"]:
                v = np.array([loaded[(s, a)][ds][i] for i in ids])
                vecs[a] = v; mat[a].append(v)
                rec = {"acc": round(float(v.mean()), 4)}
                if vb is not None:
                    rep = int(((vb == 0) & (v == 1)).sum())
                    reg = int(((vb == 1) & (v == 0)).sum())
                    rec.update({"rep": rep, "reg": reg, "base_rel_reg": round(reg / int(vb.sum()), 4)})
                out["per_seed"][ds][f"s{s}"][a] = rec
            c25 = mcnemar_boot(vecs["cov_25pct"], vecs["cov_0pct"])
            c50 = mcnemar_boot(vecs["cov_50pct"], vecs["cov_0pct"])
            out["per_seed"][ds][f"s{s}"]["25_vs_0"] = c25
            out["per_seed"][ds][f"s{s}"]["50_vs_0"] = c50
            print(f"    s{s}: 0%={vecs['cov_0pct'].mean()*100:5.2f}% | 25%={vecs['cov_25pct'].mean()*100:5.2f}% ({c25['diff_pp']:+5.2f}, p={c25['mcnemar_p']}) | 50%={vecs['cov_50pct'].mean()*100:5.2f}% ({c50['diff_pp']:+5.2f} {c50['ci95_pp']}, p={c50['mcnemar_p']})")

        rng = np.random.default_rng(20261216)
        idx = rng.integers(0, len(ids), size=(5000, len(ids)))
        m0, m25, m50 = [np.stack(mat[a], axis=0) for a in ["cov_0pct", "cov_25pct", "cov_50pct"]]
        d25 = (m25.mean(axis=1) - m0.mean(axis=1)) * 100.0
        d50 = (m50.mean(axis=1) - m0.mean(axis=1)) * 100.0
        b25 = (m25.mean(axis=0) - m0.mean(axis=0))[idx].mean(axis=1) * 100.0
        b50 = (m50.mean(axis=0) - m0.mean(axis=0))[idx].mean(axis=1) * 100.0
        out["joint"][ds] = {
            "mean_0pct": round(float(m0.mean()), 4), "mean_25pct": round(float(m25.mean()), 4), "mean_50pct": round(float(m50.mean()), 4),
            "25_vs_0_mean_pp": round(float(d25.mean()), 2), "25_vs_0_sd_pp": round(float(d25.std(ddof=1)), 2),
            "25_vs_0_prob_ci95_pp": [round(float(np.percentile(b25, 2.5)), 2), round(float(np.percentile(b25, 97.5)), 2)],
            "50_vs_0_mean_pp": round(float(d50.mean()), 2), "50_vs_0_sd_pp": round(float(d50.std(ddof=1)), 2),
            "50_vs_0_prob_ci95_pp": [round(float(np.percentile(b50, 2.5)), 2), round(float(np.percentile(b50, 97.5)), 2)],
        }
        j = out["joint"][ds]
        print(f"    JOINT (3 seeds): 25% vs 0% = {j['25_vs_0_mean_pp']:+5.2f} pp (SD={j['25_vs_0_sd_pp']:.2f}, CI={j['25_vs_0_prob_ci95_pp']}) | 50% vs 0% = {j['50_vs_0_mean_pp']:+5.2f} pp (SD={j['50_vs_0_sd_pp']:.2f}, CI={j['50_vs_0_prob_ci95_pp']})")

    out_p = Path(r"D:\Research\results\icml_v2\E25_generalization\e25_q17b_3seed_verified_stats.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")


def verify_c018_e22():
    print("\n=== C018 E22 MECHANISM REPLICATION (SEEDS 0, 1, 2) ===")
    base = load_ds_map(BASE_06B)
    d0 = Path(r"D:\Research\results\icml_v2\E22_selection_vs_target\e22_s0\students")
    d12 = Path(r"D:\Research\results\icml_v2\E22_selection_vs_target\e22_s1s2\students")
    s12_summ = json.loads((d12.parent / "e22_summary.json").read_text(encoding="utf-8"))
    # Verify identical pos_mask_sha256 for aligned_teacher vs aligned_parent in s1 & s2!
    by_name = {r["name"]: r for r in s12_summ["runs"]}
    for s in [1, 2]:
        assert by_name[f"e22_aligned_teacher_s{s}"]["pos_mask_sha256"] == by_name[f"e22_aligned_parent_s{s}"]["pos_mask_sha256"]
        assert by_name[f"e22_aligned_teacher_s{s}"]["target_source_sha256"] != by_name[f"e22_aligned_parent_s{s}"]["target_source_sha256"]
    print("Verified exact pos_mask_sha256 identity & target_source_sha256 separation in Seeds 1 & 2!")

    arms = ["aligned_teacher", "aligned_parent", "random_posmatched"]
    loaded = {}
    for s in [0, 1, 2]:
        dd = d0 if s == 0 else d12
        for a in arms:
            loaded[(s, a)] = load_ds_map(dd / f"e22_{a}_s{s}.jsonl")

    out = {"per_seed": {}, "joint": {}}
    for ds in ["gsm8k", "math500_l1-3"]:
        ids = sorted(loaded[(0, "aligned_teacher")][ds].keys())
        vb = np.array([base[ds][i] for i in ids]) if ds in base else None
        print(f"\n  [{ds} (n={len(ids)})]")
        mat = {a: [] for a in arms}
        out["per_seed"][ds] = {}
        for s in [0, 1, 2]:
            vecs = {}
            out["per_seed"][ds][f"s{s}"] = {}
            for a in arms:
                v = np.array([loaded[(s, a)][ds][i] for i in ids])
                vecs[a] = v; mat[a].append(v)
                rec = {"acc": round(float(v.mean()), 4)}
                if vb is not None:
                    rec["rep"] = int(((vb == 0) & (v == 1)).sum())
                    rec["reg"] = int(((vb == 1) & (v == 0)).sum())
                out["per_seed"][ds][f"s{s}"][a] = rec
            cp = mcnemar_boot(vecs["aligned_parent"], vecs["aligned_teacher"])
            cr = mcnemar_boot(vecs["aligned_teacher"], vecs["random_posmatched"])
            out["per_seed"][ds][f"s{s}"]["parent_vs_teacher"] = cp
            out["per_seed"][ds][f"s{s}"]["teacher_vs_random"] = cr
            print(f"    s{s}: teacher={vecs['aligned_teacher'].mean()*100:5.2f}% | parent={vecs['aligned_parent'].mean()*100:5.2f}% ({cp['diff_pp']:+5.2f}, p={cp['mcnemar_p']}) | rand={vecs['random_posmatched'].mean()*100:5.2f}% (t-r={cr['diff_pp']:+5.2f}, p={cr['mcnemar_p']})")

        rng = np.random.default_rng(20261216)
        idx = rng.integers(0, len(ids), size=(5000, len(ids)))
        mt, mp, mr = [np.stack(mat[a], axis=0) for a in arms]
        dp = (mp.mean(axis=1) - mt.mean(axis=1)) * 100.0
        dr = (mt.mean(axis=1) - mr.mean(axis=1)) * 100.0
        bp = (mp.mean(axis=0) - mt.mean(axis=0))[idx].mean(axis=1) * 100.0
        br = (mt.mean(axis=0) - mr.mean(axis=0))[idx].mean(axis=1) * 100.0
        out["joint"][ds] = {
            "mean_teacher": round(float(mt.mean()), 4), "mean_parent": round(float(mp.mean()), 4), "mean_random": round(float(mr.mean()), 4),
            "parent_vs_teacher_mean_pp": round(float(dp.mean()), 2), "parent_vs_teacher_sd_pp": round(float(dp.std(ddof=1)), 2),
            "parent_vs_teacher_prob_ci95_pp": [round(float(np.percentile(bp, 2.5)), 2), round(float(np.percentile(bp, 97.5)), 2)],
            "teacher_vs_random_mean_pp": round(float(dr.mean()), 2), "teacher_vs_random_sd_pp": round(float(dr.std(ddof=1)), 2),
            "teacher_vs_random_prob_ci95_pp": [round(float(np.percentile(br, 2.5)), 2), round(float(np.percentile(br, 97.5)), 2)],
        }
        j = out["joint"][ds]
        print(f"    JOINT (3 seeds): parent-teacher={j['parent_vs_teacher_mean_pp']:+5.2f} pp (SD={j['parent_vs_teacher_sd_pp']:.2f}, CI={j['parent_vs_teacher_prob_ci95_pp']}) | teacher-rand={j['teacher_vs_random_mean_pp']:+5.2f} pp (SD={j['teacher_vs_random_sd_pp']:.2f}, CI={j['teacher_vs_random_prob_ci95_pp']})")

    out_p = Path(r"D:\Research\results\icml_v2\E22_selection_vs_target\e22_3seed_verified_stats.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    verify_c017_q17b()
    verify_c018_e22()
