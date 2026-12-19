"""
C036 — Full 28-Model External Generalization Verification (10,000-draw clustered bootstrap + Holm)
Verifies suite SHA-256 match between primary & secondary runs, computes template-clustered
bootstrap on GSM-Plus-600 and question-clustered bootstrap on independent benchmarks
(Orca-Math-500, AQuA-Num-500, AIMO-AMC), Holm-adjusted p-values for primary family,
and base-relative repair/retention decomposition on the unseen external suite.
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def clustered_boot(diff_by_cluster, n_boot=10000, seed=42):
    # diff_by_cluster: list of (sum_diff, weight) per cluster (for template clustering)
    sums = np.array([x[0] for x in diff_by_cluster], dtype=float)
    wts = np.array([x[1] for x in diff_by_cluster], dtype=float)
    obs = float(sums.sum() / wts.sum() * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boot_vals = (sums[idx].sum(axis=1) / wts[idx].sum(axis=1)) * 100.0
    ci = [round(float(np.percentile(boot_vals, 2.5)), 2), round(float(np.percentile(boot_vals, 97.5)), 2)]
    # Two-sided bootstrap p-value
    p = float(2.0 * min(np.mean(boot_vals <= 0.0), np.mean(boot_vals >= 0.0)))
    return round(obs, 2), ci, min(1.0, p)


def main():
    root = Path(r"D:\Research\results\icml_v4\C036_external_gen")
    s1 = json.loads((root / "primary/c036_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((root / "secondary/c036_summary.json").read_text(encoding="utf-8"))
    assert s1["manifest"]["suite_sha256"] == s2["manifest"]["suite_sha256"], "Suite SHA mismatch!"

    preds = {}
    tpl_map = {}
    for sub in ("primary", "secondary"):
        for fp in (root / sub / "predictions").glob("*.jsonl"):
            m = fp.stem
            by_ds = defaultdict(dict)
            for ln in fp.open(encoding="utf-8"):
                r = json.loads(ln)
                by_ds[r["ds"]][r["id"]] = int(r["correct"])
                tpl_map[(r["ds"], r["id"])] = r.get("template_id", r["id"])
            preds[m] = dict(by_ds)

    ds_list = ["orca_math_500", "aqua_num_500", "aimo_amc", "gsm_plus_600"]
    indep_ds = ["orca_math_500", "aqua_num_500", "aimo_amc"]

    groups = {
        "base": ["base_qwen3_06b"],
        "C026_strong_0": ["c026_strong_0_s0", "c026_strong_0_s1", "c026_strong_0_s2"],
        "C026_strong_8": ["c026_strong_8_s0", "c026_strong_8_s1", "c026_strong_8_s2"],
        "C026_strong_16": ["c026_strong_16_s0", "c026_strong_16_s1", "c026_strong_16_s2"],
        "C026_mod_8_s0": ["c026_mod_8_s0"],
        "C026_rand_8_s0": ["c026_rand_8_s0"],
        "C028_retain": ["wave58_retain_s0", "wave58_retain_s1", "wave58_retain_s2"],
        "C028_swap": ["wave58_swap_s0", "wave58_swap_s1", "wave58_swap_s2"],
        "C028_notch": ["wave58_notch_s0", "wave58_notch_s1", "wave58_notch_s2"],
        "E21_48_64_s0": ["c006_cov_75pct_s0"],
        "E5_kl_prop": ["e5_kl_prop_s0", "e5_kl_prop_s1", "e5_kl_prop_s2"],
        "E5_sparse": ["e5_sparse_topkl_s0", "e5_sparse_topkl_s1", "e5_sparse_topkl_s2"],
    }

    print(f"=== C036 GENUINELY UNSEEN EXTERNAL GENERALIZATION (suite_sha={s1['manifest']['suite_sha256'][:12]}, n=1,643) ===")
    print("Group".ljust(18) + "".join(d.rjust(15) for d in ds_list) + "   Indep-Macro")
    grp_table = {}
    for g, ms in groups.items():
        grp_table[g] = {}
        line = g.ljust(18)
        ind_vals = []
        for ds in ds_list:
            accs = [sum(preds[m][ds].values()) / len(preds[m][ds]) * 100.0 for m in ms]
            mean_a = float(np.mean(accs))
            sd_a = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
            grp_table[g][ds] = {"mean": round(mean_a, 2), "sd": round(sd_a, 2), "seeds": [round(x, 2) for x in accs]}
            line += f"{mean_a:15.2f}"
            if ds in indep_ds:
                ind_vals.append(mean_a)
        macro = float(np.mean(ind_vals))
        grp_table[g]["indep_macro"] = round(macro, 2)
        print(line + f"{macro:14.2f}")

    # Preregistered Primary (1-2) and Secondary (3-8) Contrasts
    contrast_specs = [
        ("P1_strong8_vs_strong0", ["c026_strong_8_s0", "c026_strong_8_s1", "c026_strong_8_s2"], ["c026_strong_0_s0", "c026_strong_0_s1", "c026_strong_0_s2"]),
        ("P2_notch_vs_retain", ["wave58_notch_s0", "wave58_notch_s1", "wave58_notch_s2"], ["wave58_retain_s0", "wave58_retain_s1", "wave58_retain_s2"]),
        ("S3_notch_vs_swap", ["wave58_notch_s0", "wave58_notch_s1", "wave58_notch_s2"], ["wave58_swap_s0", "wave58_swap_s1", "wave58_swap_s2"]),
        ("S4_notch_vs_strong16", ["wave58_notch_s0", "wave58_notch_s1", "wave58_notch_s2"], ["c026_strong_16_s0", "c026_strong_16_s1", "c026_strong_16_s2"]),
        ("S5_notch_vs_48_64_s0", ["wave58_notch_s0"], ["c006_cov_75pct_s0"]),
        ("S6_strong8_vs_rand8_s0", ["c026_strong_8_s0"], ["c026_rand_8_s0"]),
        ("S7_strong8_vs_mod8_s0", ["c026_strong_8_s0"], ["c026_mod_8_s0"]),
        ("S8_kl_prop_vs_sparse", ["e5_kl_prop_s0", "e5_kl_prop_s1", "e5_kl_prop_s2"], ["e5_sparse_topkl_s0", "e5_sparse_topkl_s1", "e5_sparse_topkl_s2"]),
    ]

    contrasts = {}
    print("\n=== 10,000-DRAW CLUSTERED PAIRED CONTRASTS (template-clustered on GSM-Plus) ===")
    for cname, ma, mb in contrast_specs:
        contrasts[cname] = {}
        for ds in ds_list:
            ids = sorted(preds[ma[0]][ds].keys())
            by_cl = defaultdict(list)
            for q in ids:
                d_val = float(np.mean([preds[a][ds][q] - preds[b][ds][q] for a, b in zip(ma, mb)]))
                by_cl[tpl_map[(ds, q)]].append(d_val)
            cl_list = [(sum(vs), len(vs)) for vs in by_cl.values()]
            dm, ci, pv = clustered_boot(cl_list, n_boot=10000)
            per_s = [round((sum(preds[a][ds].values()) - sum(preds[b][ds].values())) / len(ids) * 100.0, 2) for a, b in zip(ma, mb)]
            contrasts[cname][ds] = {"delta_pp": dm, "ci95": ci, "p_boot": round(pv, 5), "per_seed": per_s}
        # Pooled independent (1,043 items: Orca + AQuA + AIMO-AMC)
        cl_ind = []
        for ds in indep_ds:
            for q in sorted(preds[ma[0]][ds].keys()):
                cl_ind.append((float(np.mean([preds[a][ds][q] - preds[b][ds][q] for a, b in zip(ma, mb)])), 1.0))
        dm_i, ci_i, pv_i = clustered_boot(cl_ind, n_boot=10000)
        contrasts[cname]["indep_pooled_1043"] = {"delta_pp": dm_i, "ci95": ci_i, "p_boot": round(pv_i, 5)}
        print(f"  {cname:24s} | Indep1043={dm_i:+6.2f} {ci_i} | Orca={contrasts[cname]['orca_math_500']['delta_pp']:+5.2f} AQuA={contrasts[cname]['aqua_num_500']['delta_pp']:+5.2f} AMC={contrasts[cname]['aimo_amc']['delta_pp']:+5.2f} | GSM+={contrasts[cname]['gsm_plus_600']['delta_pp']:+5.2f} {contrasts[cname]['gsm_plus_600']['ci95']}")

    # Holm adjustment for Primary Family (2 contrasts) on Indep_pooled_1043 & GSM-Plus
    holm = {}
    for target_key in ("indep_pooled_1043", "gsm_plus_600", "orca_math_500", "aqua_num_500"):
        ps = sorted([(contrasts[c][target_key]["p_boot"], c) for c in ("P1_strong8_vs_strong0", "P2_notch_vs_retain")])
        adj = {}
        prev = 0.0
        for rank, (pv, c) in enumerate(ps):
            val = min(1.0, max(prev, pv * (len(ps) - rank)))
            prev = val
            adj[c] = round(val, 5)
        holm[target_key] = adj
    print("\n=== HOLM-ADJUSTED P-VALUES (PRIMARY FAMILY) ===")
    print(json.dumps(holm, indent=2))

    # Base-relative Repair vs Retention on C036 Indep-Pooled (1,043) & GSM-Plus (600) for P1 & P2
    rr_ext = {}
    for ds_key, ds_set in [("indep_pooled_1043", indep_ds), ("gsm_plus_600", ["gsm_plus_600"])]:
        err_q = [(ds, q) for ds in ds_set for q in sorted(preds["base_qwen3_06b"][ds]) if preds["base_qwen3_06b"][ds][q] == 0]
        cor_q = [(ds, q) for ds in ds_set for q in sorted(preds["base_qwen3_06b"][ds]) if preds["base_qwen3_06b"][ds][q] == 1]
        rr_ext[ds_key] = {}
        for cname, ma, mb in contrast_specs[:2]:
            dR = [float(np.mean([preds[a][ds][q] - preds[b][ds][q] for a, b in zip(ma, mb)])) for ds, q in err_q]
            dK = [float(np.mean([preds[a][ds][q] - preds[b][ds][q] for a, b in zip(ma, mb)])) for ds, q in cor_q]
            r_m, r_ci, _ = clustered_boot([(x, 1.0) for x in dR], n_boot=10000)
            k_m, k_ci, _ = clustered_boot([(x, 1.0) for x in dK], n_boot=10000)
            rr_ext[ds_key][cname] = {"cond_repair_pp": r_m, "repair_ci95": r_ci, "cond_retention_pp": k_m, "retention_ci95": k_ci, "R_minus_K_pp": round(r_m - k_m, 2)}
    print("\n=== C036 EXTERNAL REPAIR vs RETENTION ===")
    print(json.dumps(rr_ext, indent=2))

    out = {"wall_primary_s": s1["wall_s"], "wall_secondary_s": s2["wall_s"], "manifest": s1["manifest"],
           "groups": grp_table, "contrasts": contrasts, "holm_primary": holm, "repair_retention": rr_ext}
    (root / "c036_verified_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
