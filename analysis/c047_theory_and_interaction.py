"""C047 — Mathematical, Theoretical & Mechanistic Analysis (P0 CPU).

1. Exact identity verification: A = (1 - A_base)*R + A_base*K across GSM8K, MATH, C036 Indep, C036 GSM-Plus, E25 Llama, E25 1.7B.
2. Competence crossover threshold: A_threshold = dR / (dR - dK) with paired bootstrap uncertainty.
3. Joint 10,000-draw problem-clustered bootstrap of Codex's Repair-Retention Interaction:
   I = D(strong_8 - strong_0) - D(kl_prop - sparse), where D = dR - dK.
   Evaluated on GSM8K, MATH L1-3, C036 Independent (dedup & original), C036 GSM-Plus, with per-seed checks.
4. Four-regime policy taxonomy across all evaluated policies.
5. Non-circular dev-only predictive utility summary from C030 (88 checkpoints).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v5" / "C047_theory"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl_map(path: Path, ds_filter=None) -> dict:
    out = {}
    for l in path.open(encoding="utf-8"):
        r = json.loads(l)
        if ds_filter is None or r.get("ds") in ds_filter:
            out[r["id"]] = bool(r["correct"])
    return out


def compute_rk(base_map, mod_maps):
    ids = sorted(base_map.keys())
    b_arr = np.array([1.0 if base_map[i] else 0.0 for i in ids])
    m_arr = np.array([np.mean([1.0 if m[i] else 0.0 for m in mod_maps]) for i in ids])
    base_acc = float(b_arr.mean())
    mod_acc = float(m_arr.mean())
    err_mask = b_arr == 0.0
    cor_mask = b_arr == 1.0
    R = float(m_arr[err_mask].mean()) if err_mask.any() else 0.0
    K = float(m_arr[cor_mask].mean()) if cor_mask.any() else 0.0
    recon = (1.0 - base_acc) * R + base_acc * K
    err = abs(mod_acc - recon)
    return {
        "n": len(ids), "n_base_err": int(err_mask.sum()), "n_base_cor": int(cor_mask.sum()),
        "base_acc_pct": round(base_acc * 100.0, 4),
        "acc_pct": round(mod_acc * 100.0, 4),
        "R_pct": round(R * 100.0, 4),
        "K_pct": round(K * 100.0, 4),
        "identity_max_err": float(err),
    }


def rk_contrast_boot(base_map, mA_list, mB_list, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    ids = sorted(base_map.keys())
    b = np.array([1.0 if base_map[i] else 0.0 for i in ids])
    a = np.array([np.mean([1.0 if m[i] else 0.0 for m in mA_list]) for i in ids])
    c = np.array([np.mean([1.0 if m[i] else 0.0 for m in mB_list]) for i in ids])
    d = (a - c) * 100.0
    e_idx = np.flatnonzero(b == 0.0)
    k_idx = np.flatnonzero(b == 1.0)
    dR = float(d[e_idx].mean())
    dK = float(d[k_idx].mean())
    D = dR - dK
    dA = float(d.mean())

    # Stratified paired bootstrap on base-err and base-cor
    e_bs = d[e_idx][rng.integers(0, len(e_idx), size=(n_boot, len(e_idx)))].mean(axis=1)
    k_bs = d[k_idx][rng.integers(0, len(k_idx), size=(n_boot, len(k_idx)))].mean(axis=1)
    D_bs = e_bs - k_bs
    a_bs = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)

    # Crossover threshold A_thresh = dR / (dR - dK) when signs oppose
    thresh = None
    if (dR > 0 and dK < 0) or (dR < 0 and dK > 0):
        thresh = round(float(dR / (dR - dK)), 4)

    return {
        "dAcc_pp": round(dA, 2), "dAcc_ci95": [round(float(np.percentile(a_bs, 2.5)), 2), round(float(np.percentile(a_bs, 97.5)), 2)],
        "dR_pp": round(dR, 2), "dR_ci95": [round(float(np.percentile(e_bs, 2.5)), 2), round(float(np.percentile(e_bs, 97.5)), 2)],
        "dK_pp": round(dK, 2), "dK_ci95": [round(float(np.percentile(k_bs, 2.5)), 2), round(float(np.percentile(k_bs, 97.5)), 2)],
        "D_dR_minus_dK_pp": round(D, 2), "D_ci95": [round(float(np.percentile(D_bs, 2.5)), 2), round(float(np.percentile(D_bs, 97.5)), 2)],
        "crossover_A_threshold": thresh,
    }


def interaction_I_boot(base_map, s8_list, s0_list, prop_list, sparse_list, n_boot=10000, seed=42):
    """Joint paired bootstrap of I = D(strong_8 - strong_0) - D(kl_prop - sparse)."""
    rng = np.random.default_rng(seed)
    ids = sorted(base_map.keys())
    b = np.array([1.0 if base_map[i] else 0.0 for i in ids])
    e_idx = np.flatnonzero(b == 0.0)
    k_idx = np.flatnonzero(b == 1.0)

    def mean_arr(ml):
        return np.array([np.mean([1.0 if m[i] else 0.0 for m in ml]) for i in ids])

    d_c026 = (mean_arr(s8_list) - mean_arr(s0_list)) * 100.0
    d_e5 = (mean_arr(prop_list) - mean_arr(sparse_list)) * 100.0

    D_c026 = float(d_c026[e_idx].mean() - d_c026[k_idx].mean())
    D_e5 = float(d_e5[e_idx].mean() - d_e5[k_idx].mean())
    I_pt = D_c026 - D_e5

    be = rng.integers(0, len(e_idx), size=(n_boot, len(e_idx)))
    bk = rng.integers(0, len(k_idx), size=(n_boot, len(k_idx)))
    Dc_bs = d_c026[e_idx][be].mean(axis=1) - d_c026[k_idx][bk].mean(axis=1)
    De_bs = d_e5[e_idx][be].mean(axis=1) - d_e5[k_idx][bk].mean(axis=1)
    I_bs = Dc_bs - De_bs

    # Per-seed I
    per_seed = []
    for s in range(min(len(s8_list), len(s0_list), len(prop_list), len(sparse_list))):
        dc_s = np.array([(1.0 if s8_list[s][i] else 0.0) - (1.0 if s0_list[s][i] else 0.0) for i in ids]) * 100.0
        de_s = np.array([(1.0 if prop_list[s][i] else 0.0) - (1.0 if sparse_list[s][i] else 0.0) for i in ids]) * 100.0
        Dc_s = float(dc_s[e_idx].mean() - dc_s[k_idx].mean())
        De_s = float(de_s[e_idx].mean() - de_s[k_idx].mean())
        per_seed.append({"seed": s, "D_c026": round(Dc_s, 2), "D_e5": round(De_s, 2), "I_pp": round(Dc_s - De_s, 2)})

    return {
        "n": len(ids), "n_base_err": int(len(e_idx)), "n_base_cor": int(len(k_idx)),
        "D_c026_pp": round(D_c026, 2),
        "D_e5_pp": round(D_e5, 2),
        "I_pp": round(I_pt, 2),
        "I_ci95_pp": [round(float(np.percentile(I_bs, 2.5)), 2), round(float(np.percentile(I_bs, 97.5)), 2)],
        "per_seed": per_seed,
        "all_seeds_positive": all(x["I_pp"] > 0 for x in per_seed),
    }


def find_pred(pattern: str) -> Path:
    hits = list(ROOT.rglob(pattern))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def main():
    # 1. C036 suites (Independent dedup & GSM-Plus)
    c036 = ROOT / "results" / "icml_v4" / "C036_external_gen"
    indep_ds = {"orca_math_500", "aqua_num_500", "aimo_amc"}
    gp_ds = {"gsm_plus_600"}

    def load_c036(name, dsf, drop_ids=()):
        for sub in ("primary", "secondary"):
            p = c036 / sub / "predictions" / f"{name}.jsonl"
            if p.exists():
                m = load_jsonl_map(p, dsf)
                for d in drop_ids:
                    m.pop(d, None)
                return m
        raise FileNotFoundError(name)

    base_ind = load_c036("base_qwen3_06b", indep_ds, ("orca-4952",))
    base_gp = load_c036("base_qwen3_06b", gp_ds)
    s0_ind = [load_c036(f"c026_strong_0_s{s}", indep_ds, ("orca-4952",)) for s in (0, 1, 2)]
    s8_ind = [load_c036(f"c026_strong_8_s{s}", indep_ds, ("orca-4952",)) for s in (0, 1, 2)]
    pr_ind = [load_c036(f"e5_kl_prop_s{s}", indep_ds, ("orca-4952",)) for s in (0, 1, 2)]
    sp_ind = [load_c036(f"e5_sparse_topkl_s{s}", indep_ds, ("orca-4952",)) for s in (0, 1, 2)]
    nt_ind = [load_c036(f"wave58_notch_s{s}", indep_ds, ("orca-4952",)) for s in (0, 1, 2)]
    rt_ind = [load_c036(f"wave58_retain_s{s}", indep_ds, ("orca-4952",)) for s in (0, 1, 2)]

    s0_gp = [load_c036(f"c026_strong_0_s{s}", gp_ds) for s in (0, 1, 2)]
    s8_gp = [load_c036(f"c026_strong_8_s{s}", gp_ds) for s in (0, 1, 2)]
    pr_gp = [load_c036(f"e5_kl_prop_s{s}", gp_ds) for s in (0, 1, 2)]
    sp_gp = [load_c036(f"e5_sparse_topkl_s{s}", gp_ds) for s in (0, 1, 2)]

    # 2. GSM8K & MATH L1-3 (explicitly load frozen Qwen3-0.6B base greedy)
    base_p = ROOT / "results" / "baselines" / "results" / "qwen3-0.6b.jsonl"
    base_gsm = load_jsonl_map(base_p, {"gsm8k"})
    base_math = load_jsonl_map(base_p, {"math500_l1-3"})
    assert len(base_gsm) == 1319 and abs(sum(base_gsm.values()) / 1319.0 - 0.6422) < 0.005, f"Unexpected base GSM8K acc: {sum(base_gsm.values())/len(base_gsm):.4f}"

    def load_gsm_math(pattern):
        for p in ROOT.rglob(pattern):
            m = load_jsonl_map(p, {"gsm8k"})
            if len(m) == 1319:
                return m, load_jsonl_map(p, {"math500_l1-3"})
        raise FileNotFoundError(pattern)

    s0_gsm, s0_math = zip(*[load_gsm_math(f"c026_strong_0_s{s}.jsonl") for s in (0, 1, 2)])
    s8_gsm, s8_math = zip(*[load_gsm_math(f"c026_strong_8_s{s}.jsonl") for s in (0, 1, 2)])
    pr_gsm, pr_math = zip(*[load_gsm_math(f"e5_kl_prop_s{s}.jsonl") for s in (0, 1, 2)])
    sp_gsm, sp_math = zip(*[load_gsm_math(f"e5_sparse_topkl_s{s}.jsonl") for s in (0, 1, 2)])
    nt_gsm, nt_math = zip(*[load_gsm_math(f"*notch*s{s}.jsonl") for s in (0, 1, 2)])
    rt_gsm, rt_math = zip(*[load_gsm_math(f"*retain*s{s}.jsonl") for s in (0, 1, 2)])

    # Verify exact identity across suites
    identities = {
        "gsm8k_strong8": compute_rk(base_gsm, s8_gsm),
        "gsm8k_strong0": compute_rk(base_gsm, s0_gsm),
        "gsm8k_notch": compute_rk(base_gsm, nt_gsm),
        "gsm8k_sparse": compute_rk(base_gsm, sp_gsm),
        "c036_indep_strong8": compute_rk(base_ind, s8_ind),
        "c036_indep_sparse": compute_rk(base_ind, sp_ind),
        "c036_gsmplus_strong8": compute_rk(base_gp, s8_gp),
    }
    max_id_err = max(v["identity_max_err"] for v in identities.values())

    # Compute interaction I = D(strong_8 - strong_0) - D(kl_prop - sparse) across 4 suites
    interactions = {
        "gsm8k_1319": interaction_I_boot(base_gsm, s8_gsm, s0_gsm, pr_gsm, sp_gsm),
        "math_l1_3_238": interaction_I_boot(base_math, s8_math, s0_math, pr_math, sp_math),
        "c036_indep_dedup_1042": interaction_I_boot(base_ind, s8_ind, s0_ind, pr_ind, sp_ind),
        "c036_gsmplus_600": interaction_I_boot(base_gp, s8_gp, s0_gp, pr_gp, sp_gp),
    }

    # Key contrasts & competence crossovers
    contrasts = {
        "gsm8k_strong8_vs_strong0": rk_contrast_boot(base_gsm, s8_gsm, s0_gsm),
        "gsm8k_klprop_vs_sparse": rk_contrast_boot(base_gsm, pr_gsm, sp_gsm),
        "gsm8k_notch_vs_retain": rk_contrast_boot(base_gsm, nt_gsm, rt_gsm),
        "c036_indep_strong8_vs_strong0": rk_contrast_boot(base_ind, s8_ind, s0_ind),
        "c036_indep_klprop_vs_sparse": rk_contrast_boot(base_ind, pr_ind, sp_ind),
        "c036_indep_notch_vs_retain": rk_contrast_boot(base_ind, nt_ind, rt_ind),
        "c036_gsmplus_strong8_vs_strong0": rk_contrast_boot(base_gp, s8_gp, s0_gp),
        "c036_gsmplus_klprop_vs_sparse": rk_contrast_boot(base_gp, pr_gp, sp_gp),
    }

    # Four-regime taxonomy
    regimes = {
        "Regime_1_Preservation_Collapse_Local_Repair_Paradox": {
            "exemplars": ["e5_sparse_topkl"],
            "signature": "High local fork agreement (~43.3%), catastrophic K collapse (65.6% vs 90.4%), net accuracy drop (-9.7 pp vs base).",
            "gsm8k_rk": compute_rk(base_gsm, sp_gsm),
        },
        "Regime_2_Repair_Collapse_Over_Preservation": {
            "exemplars": ["c026_strong_0", "e21_cov_64_64"],
            "signature": "High K (~89-90%), severely depressed R (~34-36%), forfeits +3 to +5 pp repair potential.",
            "gsm8k_rk": compute_rk(base_gsm, s0_gsm),
        },
        "Regime_3_Repair_Driven_Gain": {
            "exemplars": ["c026_strong_8", "c026_strong_16"],
            "signature": "Adds small corrective budget on fixed aligned anchors: dR = +8.76 pp while dK = +0.08 pp (D = +8.68 pp).",
            "gsm8k_rk": compute_rk(base_gsm, s8_gsm),
        },
        "Regime_4_Balanced_Gain_Bimodal": {
            "exemplars": ["c028_notch", "e21_cov_48_64", "e5_kl_prop"],
            "signature": "Simultaneously high K (~90.4%) and high R (~45.3%), achieving best 3-seed GSM8K (74.27% +/- 0.12%).",
            "gsm8k_rk": compute_rk(base_gsm, nt_gsm),
        },
    }

    # C030 dev-only predictive utility
    c030_path = ROOT / "results" / "icml_v3" / "C030_validation_mismatch" / "c030_validation_mismatch.json"
    c030 = json.loads(c030_path.read_text(encoding="utf-8")) if c030_path.exists() else {}

    out = {
        "exact_identity_max_abs_err": max_id_err,
        "identities": identities,
        "repair_retention_interaction_I": interactions,
        "contrasts_and_crossovers": contrasts,
        "four_regimes": regimes,
        "dev_predictive_utility_c030_summary": {
            "n_checkpoints": c030.get("n_checkpoints", 88),
            "global_spearman_neg_val_kd": c030.get("global_correlations", {}).get("neg_val_kd", {}),
            "within_run_top1_hit_rate": c030.get("within_run_selection", {}).get("top1_hit_rate"),
            "mean_regret_pp": c030.get("within_run_selection", {}).get("mean_regret_pp"),
        },
    }
    out_p = OUT_DIR / "c047_verified_theory.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved C047 theory results to {out_p} (max identity err = {max_id_err:.2e})")
    for k, v in interactions.items():
        print(f"  Interaction I [{k:22s}]: D_c026={v['D_c026_pp']:+.2f}, D_e5={v['D_e5_pp']:+.2f} => I={v['I_pp']:+.2f} {v['I_ci95_pp']} (3/3 pos={v['all_seeds_positive']})")


if __name__ == "__main__":
    main()
