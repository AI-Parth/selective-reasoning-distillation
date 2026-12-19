"""C052 Independent Verification — Multi-Archive Replication (3 Fresh Sampled-Only Archives x 2 Seeds = 18 Fits).

Computes from raw .jsonl predictions:
- Per-archive and equal-archive-weighted GSM8K & MATH L1-3 accuracy, R, K, D = dR - dK
- Primary Holm-adjusted GSM8K family (2 endpoints): Strong8 - Random8 accuracy & Strong8 - Random8 D
- 10,000-draw paired question bootstrap 95% CIs + 100,000-draw two-sided paired sign randomization p-values
- Archive dispersion vs seed dispersion + paired leave-one-archive-out (LOAO) estimates
- Sampled-base (16-draw) weighted R/K/D sensitivity reusing analysis/review_response/review_inputs.npz
- Cross-policy answer churn vs same-policy seed churn
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v6" / "C052_multi_archive"


def load_ds(path: Path, ds: str) -> dict:
    return {r["id"]: bool(r["correct"]) for l in path.open(encoding="utf-8") if (r := json.loads(l))["ds"] == ds}


def sign_rand_p(diffs: np.ndarray, n_draws: int = 100000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(diffs.mean()))
    nz = diffs[diffs != 0.0]
    if len(nz) == 0:
        return 1.0
    ge = 0
    n_tot = len(diffs)
    for _ in range(0, n_draws, 10000):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(10000, len(nz)))
        means = np.abs((signs * nz).sum(axis=1) / n_tot)
        ge += int((means >= obs - 1e-12).sum())
    return float((ge + 1) / (n_draws + 1))


def sign_rand_D_p(diffs: np.ndarray, e_idx: np.ndarray, k_idx: np.ndarray, n_draws: int = 100000, seed: int = 43) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(diffs[e_idx].mean() - diffs[k_idx].mean()))
    # Paired sign flip per question simultaneously across e_idx and k_idx
    n_e, n_k = len(e_idx), len(k_idx)
    de, dk = diffs[e_idx], diffs[k_idx]
    ge = 0
    for _ in range(0, n_draws, 5000):
        se = rng.choice(np.array([-1.0, 1.0]), size=(5000, n_e))
        sk = rng.choice(np.array([-1.0, 1.0]), size=(5000, n_k))
        Ds = np.abs((se * de).mean(axis=1) - (sk * dk).mean(axis=1))
        ge += int((Ds >= obs - 1e-12).sum())
    return float((ge + 1) / (n_draws + 1))


def holm_adjust(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - idx)))
        prev = adj
        out[k] = round(adj, 6)
    return out


def eval_contrast_equal_archive(base_map, arch_pairs, ids, sampled_p=None, n_boot=10000, seed=42):
    """arch_pairs: dict[arch_id] -> (list_of_A_maps, list_of_B_maps). Averages seeds within archive, then archives equally."""
    rng = np.random.default_rng(seed)
    b = np.array([1.0 if base_map[i] else 0.0 for i in ids])
    e_idx, k_idx = np.flatnonzero(b == 0), np.flatnonzero(b == 1)

    arch_ids = sorted(arch_pairs.keys())
    per_arch = {}
    arch_d_vecs = []
    all_seed_deltas = []

    for aid in arch_ids:
        mA, mB = arch_pairs[aid]
        a_q = np.array([np.mean([1.0 if m[i] else 0.0 for m in mA]) for i in ids])
        b_q = np.array([np.mean([1.0 if m[i] else 0.0 for m in mB]) for i in ids])
        d_q = (a_q - b_q) * 100.0
        arch_d_vecs.append(d_q)
        seed_ds = []
        for s in range(min(len(mA), len(mB))):
            sd = float(np.mean([(1.0 if mA[s][i] else 0.0) - (1.0 if mB[s][i] else 0.0) for i in ids]) * 100.0)
            seed_ds.append(round(sd, 2))
            all_seed_deltas.append(sd)
        per_arch[f"arch{aid}"] = {
            "acc_A": round(float(a_q.mean() * 100), 2), "acc_B": round(float(b_q.mean() * 100), 2),
            "delta_pp": round(float(d_q.mean()), 2),
            "dR_pp": round(float(d_q[e_idx].mean()), 2),
            "dK_pp": round(float(d_q[k_idx].mean()), 2),
            "D_pp": round(float(d_q[e_idx].mean() - d_q[k_idx].mean()), 2),
            "per_seed_deltas": seed_ds,
        }

    # Equal-archive average difference per question
    d_eq = np.mean(arch_d_vecs, axis=0)
    a_bs = d_eq[rng.integers(0, len(d_eq), size=(n_boot, len(d_eq)))].mean(axis=1)
    e_bs = d_eq[e_idx][rng.integers(0, len(e_idx), size=(n_boot, len(e_idx)))].mean(axis=1)
    k_bs = d_eq[k_idx][rng.integers(0, len(k_idx), size=(n_boot, len(k_idx)))].mean(axis=1)
    D_bs = e_bs - k_bs

    # Leave-one-archive-out (LOAO)
    loao = {}
    if len(arch_ids) >= 2:
        for drop_i, aid in enumerate(arch_ids):
            kept = [v for j, v in enumerate(arch_d_vecs) if j != drop_i]
            dm = np.mean(kept, axis=0)
            loao[f"drop_arch{aid}"] = {
                "delta_pp": round(float(dm.mean()), 2),
                "D_pp": round(float(dm[e_idx].mean() - dm[k_idx].mean()), 2),
            }

    # Sampled-base weighted sensitivity (if 16-draw p_i provided)
    sampled_sens = None
    if sampled_p is not None:
        w_err = 1.0 - sampled_p
        w_cor = sampled_p
        sr = float(np.sum(w_err * d_eq) / np.sum(w_err))
        sk = float(np.sum(w_cor * d_eq) / np.sum(w_cor))
        idx_bs = rng.integers(0, len(d_eq), size=(n_boot, len(d_eq)))
        sr_bs = (w_err[idx_bs] * d_eq[idx_bs]).sum(axis=1) / w_err[idx_bs].sum(axis=1)
        sk_bs = (w_cor[idx_bs] * d_eq[idx_bs]).sum(axis=1) / w_cor[idx_bs].sum(axis=1)
        sD_bs = sr_bs - sk_bs
        sampled_sens = {
            "sampled_dR_pp": round(sr, 2), "sampled_dK_pp": round(sk, 2),
            "sampled_D_pp": round(sr - sk, 2),
            "sampled_D_ci95": [round(float(np.percentile(sD_bs, 2.5)), 2), round(float(np.percentile(sD_bs, 97.5)), 2)],
        }

    arch_means = [v["delta_pp"] for v in per_arch.values()]
    # Cross-policy vs same-policy seed churn (within each archive)
    cross_all, cross_e, cross_k = [], [], []
    sameA_all, sameB_all = [], []
    for aid in arch_ids:
        mA, mB = arch_pairs[aid]
        for s in range(min(len(mA), len(mB))):
            sw = np.array([1.0 if mA[s][q] != mB[s][q] else 0.0 for q in ids]) * 100.0
            cross_all.append(float(sw.mean())); cross_e.append(float(sw[e_idx].mean())); cross_k.append(float(sw[k_idx].mean()))
        for i1 in range(len(mA)):
            for i2 in range(i1 + 1, len(mA)):
                sameA_all.append(float(np.mean([mA[i1][q] != mA[i2][q] for q in ids]) * 100.0))
        for i1 in range(len(mB)):
            for i2 in range(i1 + 1, len(mB)):
                sameB_all.append(float(np.mean([mB[i1][q] != mB[i2][q] for q in ids]) * 100.0))
    return {
        "n_archives": len(arch_ids),
        "delta_pp": round(float(d_eq.mean()), 2),
        "ci95_pp": [round(float(np.percentile(a_bs, 2.5)), 2), round(float(np.percentile(a_bs, 97.5)), 2)],
        "sign_rand_p_acc": round(sign_rand_p(d_eq), 6),
        "dR_pp": round(float(d_eq[e_idx].mean()), 2),
        "dR_ci95": [round(float(np.percentile(e_bs, 2.5)), 2), round(float(np.percentile(e_bs, 97.5)), 2)],
        "dK_pp": round(float(d_eq[k_idx].mean()), 2),
        "dK_ci95": [round(float(np.percentile(k_bs, 2.5)), 2), round(float(np.percentile(k_bs, 97.5)), 2)],
        "D_pp": round(float(d_eq[e_idx].mean() - d_eq[k_idx].mean()), 2),
        "D_ci95": [round(float(np.percentile(D_bs, 2.5)), 2), round(float(np.percentile(D_bs, 97.5)), 2)],
        "sign_rand_p_D": round(sign_rand_D_p(d_eq, e_idx, k_idx), 6),
        "archive_sd_pp": round(float(np.std(arch_means, ddof=1)), 2) if len(arch_means) > 1 else 0.0,
        "all_seed_sd_pp": round(float(np.std(all_seed_deltas, ddof=1)), 2) if len(all_seed_deltas) > 1 else 0.0,
        "churn": {
            "cross_policy_all_pct": round(float(np.mean(cross_all)), 2),
            "cross_policy_base_wrong_pct": round(float(np.mean(cross_e)), 2),
            "cross_policy_base_right_pct": round(float(np.mean(cross_k)), 2),
            "same_armA_seed_churn_pct": round(float(np.mean(sameA_all)), 2) if sameA_all else None,
            "same_armB_seed_churn_pct": round(float(np.mean(sameB_all)), 2) if sameB_all else None,
        },
        "per_archive": per_arch,
        "leave_one_archive_out": loao,
        "sampled_base_16draw_sensitivity": sampled_sens,
    }


def main():
    base_p = ROOT / "results/baselines/results/qwen3-0.6b.jsonl"
    # Optional 16-draw sampled base success rates from review_inputs.npz
    rev_npz_p = ROOT / "analysis/review_response/review_inputs.npz"
    rev_npz = np.load(rev_npz_p, allow_pickle=True) if rev_npz_p.exists() else None

    res = {"datasets": {}}
    for ds in ("gsm8k", "math500_l1-3"):
        base = load_ds(base_p, ds)
        ids = sorted(base.keys())
        sp_vec = None
        if rev_npz is not None and f"draws__{ds}" in rev_npz and f"greedy__{ds}" in rev_npz:
            g_ref = np.array([1 if base[q] else 0 for q in ids], dtype=np.int8)
            assert np.array_equal(g_ref, rev_npz[f"greedy__{ds}"]), f"Greedy alignment mismatch on {ds}"
            sp_vec = rev_npz[f"draws__{ds}"].astype(np.float64).mean(axis=1)

        avail_arch = []
        for aid in (1, 2, 3):
            if (OUT_DIR / f"arch{aid}" / "students" / f"c052_arch{aid}_Strong8_s11.jsonl").exists():
                avail_arch.append(aid)

        contrasts = {}
        for cname, a, b in [("Strong8_vs_Random8", "Strong8", "Random8"),
                            ("Strong8_vs_Aligned8", "Strong8", "Aligned8"),
                            ("Random8_vs_Aligned8", "Random8", "Aligned8")]:
            apairs = {}
            for aid in avail_arch:
                sdir = OUT_DIR / f"arch{aid}" / "students"
                mA = [load_ds(sdir / f"c052_arch{aid}_{a}_s{s}.jsonl", ds) for s in (11, 29) if (sdir / f"c052_arch{aid}_{a}_s{s}.jsonl").exists()]
                mB = [load_ds(sdir / f"c052_arch{aid}_{b}_s{s}.jsonl", ds) for s in (11, 29) if (sdir / f"c052_arch{aid}_{b}_s{s}.jsonl").exists()]
                if mA and mB:
                    apairs[aid] = (mA, mB)
            if apairs:
                contrasts[cname] = eval_contrast_equal_archive(base, apairs, ids, sampled_p=sp_vec)

        prim_holm = {}
        if "Strong8_vs_Random8" in contrasts:
            sr = contrasts["Strong8_vs_Random8"]
            prim_holm = holm_adjust({"Strong8_vs_Random8_Acc": sr["sign_rand_p_acc"], "Strong8_vs_Random8_D": sr["sign_rand_p_D"]})

        res["datasets"][ds] = {
            "n_archives_available": len(avail_arch),
            "base_acc_pct": round(100.0 * sum(base.values()) / len(base), 2),
            "contrasts": contrasts,
            "primary_holm_p": prim_holm,
        }

    out_p = OUT_DIR / "c052_verified_stats.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")
    for ds, d in res["datasets"].items():
        if "Strong8_vs_Random8" in d["contrasts"]:
            v = d["contrasts"]["Strong8_vs_Random8"]
            print(f"  [{ds:12s}] (arch={v['n_archives']}) Strong8-Random8: dAcc={v['delta_pp']:+.2f} {v['ci95_pp']} (holm={d['primary_holm_p']['Strong8_vs_Random8_Acc']}) | D={v['D_pp']:+.2f} {v['D_ci95']} (holm={d['primary_holm_p']['Strong8_vs_Random8_D']})")


if __name__ == "__main__":
    main()
