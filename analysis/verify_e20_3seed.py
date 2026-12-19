"""Independent C008 / C015 Verification for E20 (3-Seed Ordinary-Token Coverage Replication)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

BASE_GSM = Path(r"D:\Research\results\icml_v2\E1_learning_horizon\e1a_s0\base_06b.jsonl")
SEED_DIRS = {
    0: Path(r"D:\Research\results\icml_v2\E15B_E17_coverage\c006_s0"),
    1: Path(r"D:\Research\results\icml_v2\E20_coverage_replication\e20_s1"),
    2: Path(r"D:\Research\results\icml_v2\E20_coverage_replication\e20_s2"),
}
ARMS = ["cov_0pct", "cov_12_5pct", "cov_25pct", "cov_50pct"]
OUT_JSON = Path(r"D:\Research\results\icml_v2\E20_coverage_replication\e20_3seed_verified_stats.json")


def find_base_gsm():
    # Locate the canonical untouched base Qwen3-0.6B greedy GSM8K predictions
    candidates = [
        Path(r"D:\Research\results\icml_v2\E15B_E17_coverage\c006_s0\c006_verified_stats.json"),
        Path(r"D:\Research\results\baselines\qwen3_0.6b.jsonl"),
        Path(r"D:\Research\results\students\base.jsonl"),
    ]
    for p in Path(r"D:\Research\results").rglob("*.jsonl"):
        if p.name in ("qwen3_0.6b.jsonl", "base_06b.jsonl", "qwen3-0.6b.jsonl", "base.jsonl"):
            rows = [json.loads(l) for l in p.open(encoding="utf-8")]
            gsm = [r for r in rows if r.get("ds") == "gsm8k"]
            if len(gsm) == 1319:
                return {r["id"]: bool(r["correct"]) for r in gsm}, str(p)
    raise FileNotFoundError("Could not locate base 0.6B GSM8K predictions")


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
        "n": n,
        "acc_a": round(float(a.mean()), 4),
        "acc_b": round(float(b.mean()), 4),
        "diff_pp": round(100.0 * diff, 2),
        "ci95_pp": [round(100.0 * float(np.percentile(diffs, 2.5)), 2), round(100.0 * float(np.percentile(diffs, 97.5)), 2)],
        "n10": n10, "n01": n01, "mcnemar_p": float(f"{p:.6g}"),
    }


def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = max(prev, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = val; prev = val
    return [float(f"{x:.6g}") for x in adj]


def has_loop(text: str) -> bool:
    if len(text) < 200:
        return False
    tail = text[-120:]
    return text.count(tail[:40]) >= 3


def main():
    base_map, base_path = find_base_gsm()
    ref_ids = sorted(base_map.keys())
    base_vec = np.array([int(base_map[i]) for i in ref_ids])
    print(f"Base 0.6B GSM8K loaded from {base_path}: {base_vec.mean()*100:.2f}% ({base_vec.sum()}/{len(base_vec)})")

    per_seed = {}
    gsm_mat = {arm: [] for arm in ARMS}
    math_mat = {arm: [] for arm in ARMS}
    reg_mat = {arm: [] for arm in ARMS}
    rep_mat = {arm: [] for arm in ARMS}

    for s, sdir in SEED_DIRS.items():
        fe_path = sdir / "adapters" / "fork_eval.json"
        fe = json.loads(fe_path.read_text(encoding="utf-8")) if fe_path.exists() else {}
        s_out = {"seed_dir": str(sdir), "arms": {}, "contrasts_vs_0pct_gsm": {}, "contrasts_vs_0pct_math": {}}
        gsm_vecs = {}
        math_vecs = {}

        for arm in ARMS:
            name = f"c006_{arm}_s{s}"
            tlog = json.loads((sdir / "adapters" / name / "train_log.json").read_text(encoding="utf-8"))
            assert int(tlog["seed"]) == s, f"Seed mismatch in {name}: {tlog['seed']} != {s}"
            assert int(tlog["n_supervised_tokens"]) == 128832
            assert int(tlog["shortages"]) == 0

            rows = [json.loads(l) for l in (sdir / "students" / f"{name}.jsonl").open(encoding="utf-8")]
            gsm = {r["id"]: r for r in rows if r["ds"] == "gsm8k"}
            mth = {r["id"]: r for r in rows if r["ds"] != "gsm8k"}
            assert len(gsm) == 1319 and set(gsm.keys()) == set(ref_ids)
            m_ids = sorted(mth.keys())
            assert len(m_ids) == 238

            gv = np.array([int(gsm[i]["correct"]) for i in ref_ids])
            mv = np.array([int(mth[i]["correct"]) for i in m_ids])
            gsm_vecs[arm] = gv
            math_vecs[arm] = mv
            gsm_mat[arm].append(gv)
            math_mat[arm].append(mv)

            repairs = int(((base_vec == 0) & (gv == 1)).sum())
            regs = int(((base_vec == 1) & (gv == 0)).sum())
            reg_mat[arm].append(regs)
            rep_mat[arm].append(repairs)

            trunc_g = sum(1 for r in gsm.values() if r.get("finish") == "length")
            loops_g = sum(1 for r in gsm.values() if has_loop(r.get("output", "")))
            mean_len_g = float(np.mean([r["n_tokens"] for r in gsm.values()]))

            # Fork eval FixFlip
            fe_rec = fe.get(name, {})
            s_out["arms"][arm] = {
                "train_seed_verified": int(tlog["seed"]),
                "steps": int(tlog["steps"]),
                "n_supervised_tokens": int(tlog["n_supervised_tokens"]),
                "shortages": int(tlog["shortages"]),
                "gsm8k_acc": round(float(gv.mean()), 4),
                "math_acc": round(float(mv.mean()), 4),
                "repairs_on_base_err": repairs,
                "regressions_on_base_corr": regs,
                "net_gain": repairs - regs,
                "gsm_truncated": trunc_g,
                "gsm_loops": loops_g,
                "gsm_mean_tokens": round(mean_len_g, 1),
                "fork_eval": fe_rec,
            }

        # Within-seed paired contrasts vs cov_0pct
        pvals_g, keys_g = [], []
        for arm in ["cov_12_5pct", "cov_25pct", "cov_50pct"]:
            cg = mcnemar_boot(gsm_vecs[arm], gsm_vecs["cov_0pct"])
            cm = mcnemar_boot(math_vecs[arm], math_vecs["cov_0pct"])
            s_out["contrasts_vs_0pct_gsm"][arm] = cg
            s_out["contrasts_vs_0pct_math"][arm] = cm
            pvals_g.append(cg["mcnemar_p"]); keys_g.append(arm)
        for arm, hp in zip(keys_g, holm_adjust(pvals_g)):
            s_out["contrasts_vs_0pct_gsm"][arm]["holm_p"] = hp

        # Monotonicity check within seed
        accs = [s_out["arms"][a]["gsm8k_acc"] for a in ARMS]
        s_out["strictly_monotonic_gsm"] = all(accs[i] < accs[i + 1] for i in range(3))
        s_out["non_decreasing_gsm"] = all(accs[i] <= accs[i + 1] for i in range(3))
        per_seed[f"seed_{s}"] = s_out

    # 3-seed joint problem-clustered bootstrap (resampling problem IDs jointly across all 3 seeds & arms!)
    rng = np.random.default_rng(20261216)
    idx_g = rng.integers(0, 1319, size=(5000, 1319))
    idx_m = rng.integers(0, 238, size=(5000, 238))
    joint = {"arms": {}, "contrasts_vs_0pct_gsm": {}, "contrasts_vs_0pct_math": {}}
    for arm in ARMS:
        ga = np.stack(gsm_mat[arm], axis=0)  # [3, 1319]
        ma = np.stack(math_mat[arm], axis=0)  # [3, 238]
        s_g = ga.mean(axis=1)
        s_m = ma.mean(axis=1)
        joint["arms"][arm] = {
            "gsm_seed_accs": [round(float(x), 4) for x in s_g],
            "gsm_mean": round(float(s_g.mean()), 4),
            "gsm_sd": round(float(s_g.std(ddof=1)), 4),
            "math_seed_accs": [round(float(x), 4) for x in s_m],
            "math_mean": round(float(s_m.mean()), 4),
            "math_sd": round(float(s_m.std(ddof=1)), 4),
            "mean_repairs": round(float(np.mean(rep_mat[arm])), 1),
            "mean_regressions": round(float(np.mean(reg_mat[arm])), 1),
        }

    g0 = np.stack(gsm_mat["cov_0pct"], axis=0).mean(axis=0)  # [1319]
    m0 = np.stack(math_mat["cov_0pct"], axis=0).mean(axis=0)  # [238]
    for arm in ["cov_12_5pct", "cov_25pct", "cov_50pct"]:
        ga = np.stack(gsm_mat[arm], axis=0)
        g0_all = np.stack(gsm_mat["cov_0pct"], axis=0)
        seed_diffs_g = (ga.mean(axis=1) - g0_all.mean(axis=1)) * 100.0
        dg = ga.mean(axis=0) - g0
        b_dg = dg[idx_g].mean(axis=1) * 100.0
        joint["contrasts_vs_0pct_gsm"][arm] = {
            "seed_diffs_pp": [round(float(x), 2) for x in seed_diffs_g],
            "mean_diff_pp": round(float(seed_diffs_g.mean()), 2),
            "sd_diff_pp": round(float(seed_diffs_g.std(ddof=1)), 2),
            "prob_cluster_ci95_pp": [round(float(np.percentile(b_dg, 2.5)), 2), round(float(np.percentile(b_dg, 97.5)), 2)],
            "all_3_seeds_positive": bool(all(x > 0 for x in seed_diffs_g)),
        }

        ma = np.stack(math_mat[arm], axis=0)
        m0_all = np.stack(math_mat["cov_0pct"], axis=0)
        seed_diffs_m = (ma.mean(axis=1) - m0_all.mean(axis=1)) * 100.0
        dm = ma.mean(axis=0) - m0
        b_dm = dm[idx_m].mean(axis=1) * 100.0
        joint["contrasts_vs_0pct_math"][arm] = {
            "seed_diffs_pp": [round(float(x), 2) for x in seed_diffs_m],
            "mean_diff_pp": round(float(seed_diffs_m.mean()), 2),
            "sd_diff_pp": round(float(seed_diffs_m.std(ddof=1)), 2),
            "prob_cluster_ci95_pp": [round(float(np.percentile(b_dm, 2.5)), 2), round(float(np.percentile(b_dm, 97.5)), 2)],
        }

    out = {"base_gsm_path": base_path, "base_gsm_acc": round(float(base_vec.mean()), 4), "per_seed": per_seed, "three_seed_joint": joint}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== PER-SEED INDEPENDENT RESULTS (Seeds 0, 1, 2) ===")
    for s in [0, 1, 2]:
        sd = per_seed[f"seed_{s}"]
        print(f"\n  [Seed {s}] monotonic={sd['strictly_monotonic_gsm']}")
        for arm in ARMS:
            a = sd["arms"][arm]
            print(f"    {arm:12s}: GSM={a['gsm8k_acc']*100:5.2f}% MATH={a['math_acc']*100:5.2f}% | rep={a['repairs_on_base_err']:3d} reg={a['regressions_on_base_corr']:3d} net={a['net_gain']:+4d} | trunc={a['gsm_truncated']:2d} loops={a['gsm_loops']:2d} len={a['gsm_mean_tokens']:5.1f}")
        for arm in ["cov_12_5pct", "cov_25pct", "cov_50pct"]:
            cg = sd["contrasts_vs_0pct_gsm"][arm]
            print(f"    {arm:12s} vs 0%: GSM {cg['diff_pp']:+5.2f} pp {cg['ci95_pp']} p={cg['mcnemar_p']} (holm={cg['holm_p']})")

    print("\n=== 3-SEED JOINT SUMMARY ===")
    for arm in ARMS:
        ja = joint["arms"][arm]
        print(f"  {arm:12s}: GSM mean={ja['gsm_mean']*100:5.2f}% (SD={ja['gsm_sd']*100:4.2f}%) | MATH mean={ja['math_mean']*100:5.2f}% (SD={ja['math_sd']*100:4.2f}%) | rep={ja['mean_repairs']:5.1f} reg={ja['mean_regressions']:5.1f}")
    for arm in ["cov_12_5pct", "cov_25pct", "cov_50pct"]:
        jc = joint["contrasts_vs_0pct_gsm"][arm]
        jm = joint["contrasts_vs_0pct_math"][arm]
        print(f"  {arm:12s} vs 0%: GSM {jc['mean_diff_pp']:+5.2f} pp (SD={jc['sd_diff_pp']:4.2f}, seeds={jc['seed_diffs_pp']}, prob-CI={jc['prob_cluster_ci95_pp']}) | MATH {jm['mean_diff_pp']:+5.2f} pp (prob-CI={jm['prob_cluster_ci95_pp']})")


if __name__ == "__main__":
    main()
