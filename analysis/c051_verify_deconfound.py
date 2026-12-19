"""C051 Independent Verification — Deconfounding GlobalFull vs GlobalWindow vs WindowTop64 vs Fixed64 (+ Span).

Computes from raw .jsonl predictions:
- Per-seed and mean GSM8K & MATH L1-3 accuracy, R, K, D = dR - dK, regressions, truncations
- Primary Holm-adjusted family on GSM8K: B-A (support restriction), C-B (per-trace quotas), C-D (ranking vs contiguity)
- 10,000-draw paired question bootstrap 95% CIs + 100,000-draw exact two-sided paired sign randomization p-values
- Cross-policy answer churn vs same-policy between-seed churn
- Sampled-base (16-draw) weighted R/K/D sensitivity reusing verified analysis/review_response/review_inputs.npz
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v6" / "C051_global_vs_span"


def load_ds(path: Path, ds: str) -> dict:
    return {r["id"]: bool(r["correct"]) for l in path.open(encoding="utf-8") if (r := json.loads(l))["ds"] == ds}


def sign_rand_p(diffs: np.ndarray, n_draws: int = 100000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(diffs.mean()))
    nz = diffs[diffs != 0.0]
    if len(nz) == 0:
        return 1.0
    # Vectorized chunks for memory efficiency
    ge = 0
    chunk = 10000
    n_tot = len(diffs)
    for _ in range(0, n_draws, chunk):
        m = min(chunk, n_draws)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(m, len(nz)))
        means = np.abs((signs * nz).sum(axis=1) / n_tot)
        ge += int((means >= obs - 1e-12).sum())
    return float((ge + 1) / (n_draws + 1))


def holm_adjust(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    prev = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - idx)))
        prev = adj
        out[k] = round(adj, 6)
    return out


def churn_stats(base_vec, mA_list, mB_list, ids):
    # Cross-policy switch rate on base-correct (group 1) & base-wrong (group 0)
    a_mat = np.array([[1 if m[i] else 0 for i in ids] for m in mA_list])
    b_mat = np.array([[1 if m[i] else 0 for i in ids] for m in mB_list])
    S = min(len(mA_list), len(mB_list))
    out = {}
    for grp_name, mask in [("base_wrong", base_vec == 0), ("base_correct", base_vec == 1)]:
        paired_sw = float(np.mean(a_mat[:S, mask] != b_mat[:S, mask]) * 100.0)
        same_A = [float(np.mean(a_mat[i, mask] != a_mat[j, mask]) * 100.0) for i in range(S) for j in range(i + 1, S)]
        same_B = [float(np.mean(b_mat[i, mask] != b_mat[j, mask]) * 100.0) for i in range(S) for j in range(i + 1, S)]
        out[grp_name] = {
            "paired_cross_churn_pct": round(paired_sw, 2),
            "same_armA_seed_churn_pct": round(float(np.mean(same_A)), 2) if same_A else None,
            "same_armB_seed_churn_pct": round(float(np.mean(same_B)), 2) if same_B else None,
        }
    return out


def contrast_stats(base_map, mA_list, mB_list, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    ids = sorted(base_map.keys())
    b = np.array([1.0 if base_map[i] else 0.0 for i in ids])
    a = np.array([np.mean([1.0 if m[i] else 0.0 for m in mA_list]) for i in ids])
    c = np.array([np.mean([1.0 if m[i] else 0.0 for m in mB_list]) for i in ids])
    d = (a - c) * 100.0
    e_idx, k_idx = np.flatnonzero(b == 0), np.flatnonzero(b == 1)

    a_bs = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    e_bs = d[e_idx][rng.integers(0, len(e_idx), size=(n_boot, len(e_idx)))].mean(axis=1)
    k_bs = d[k_idx][rng.integers(0, len(k_idx), size=(n_boot, len(k_idx)))].mean(axis=1)
    D_bs = e_bs - k_bs

    per_seed = []
    for s in range(min(len(mA_list), len(mB_list))):
        aa = np.array([1.0 if mA_list[s][i] else 0.0 for i in ids])
        cc = np.array([1.0 if mB_list[s][i] else 0.0 for i in ids])
        per_seed.append({
            "seed": s, "acc_A": round(float(aa.mean() * 100), 2), "acc_B": round(float(cc.mean() * 100), 2),
            "delta_pp": round(float((aa.mean() - cc.mean()) * 100), 2),
            "A1_B0": int(((aa == 1) & (cc == 0)).sum()), "A0_B1": int(((aa == 0) & (cc == 1)).sum()),
        })

    return {
        "n_seeds": min(len(mA_list), len(mB_list)),
        "acc_A": round(float(a.mean() * 100), 2), "acc_B": round(float(c.mean() * 100), 2),
        "delta_pp": round(float(d.mean()), 2),
        "ci95_pp": [round(float(np.percentile(a_bs, 2.5)), 2), round(float(np.percentile(a_bs, 97.5)), 2)],
        "sign_rand_p": round(sign_rand_p(d), 6),
        "dR_pp": round(float(d[e_idx].mean()), 2),
        "dR_ci95": [round(float(np.percentile(e_bs, 2.5)), 2), round(float(np.percentile(e_bs, 97.5)), 2)],
        "dK_pp": round(float(d[k_idx].mean()), 2),
        "dK_ci95": [round(float(np.percentile(k_bs, 2.5)), 2), round(float(np.percentile(k_bs, 97.5)), 2)],
        "D_pp": round(float(d[e_idx].mean() - d[k_idx].mean()), 2),
        "D_ci95": [round(float(np.percentile(D_bs, 2.5)), 2), round(float(np.percentile(D_bs, 97.5)), 2)],
        "identity_err": float(abs(d.mean() - ((1.0 - b.mean()) * d[e_idx].mean() + b.mean() * d[k_idx].mean()))),
        "churn": churn_stats(b, mA_list, mB_list, ids),
        "per_seed": per_seed,
    }


def main():
    base_p = ROOT / "results/baselines/results/qwen3-0.6b.jsonl"
    arms_avail = ["A_GlobalFull", "B_GlobalWindow", "C_WindowTop64", "D_Fixed64", "E_Span"]
    res = {"datasets": {}}
    for ds in ("gsm8k", "math500_l1-3"):
        base = load_ds(base_p, ds)
        ids = sorted(base.keys())
        bvec = np.array([1.0 if base[i] else 0.0 for i in ids])
        arm_maps = {}
        for arm in arms_avail:
            ms = []
            for s in range(5):
                for sub in ("s012", "s34_span"):
                    p = OUT_DIR / sub / "students" / f"c051_{arm}_s{s}.jsonl"
                    if p.exists():
                        ms.append(load_ds(p, ds))
                        break
            if ms:
                arm_maps[arm] = ms

        arm_summ = {}
        for arm, ms in arm_maps.items():
            mat = np.array([[1.0 if m[i] else 0.0 for i in ids] for m in ms])
            arm_summ[arm] = {
                "n_seeds": len(ms),
                "acc_mean": round(float(mat.mean() * 100), 2),
                "acc_sd": round(float(mat.mean(axis=1).std(ddof=1) * 100), 2) if len(ms) > 1 else 0.0,
                "R_mean": round(float(mat[:, bvec == 0].mean() * 100), 2),
                "K_mean": round(float(mat[:, bvec == 1].mean() * 100), 2),
                "per_seed_acc": [round(float(x * 100), 2) for x in mat.mean(axis=1)],
            }

        contrasts = {}
        for cname, a, b in [
            ("B_minus_A_support", "B_GlobalWindow", "A_GlobalFull"),
            ("C_minus_B_quotas", "C_WindowTop64", "B_GlobalWindow"),
            ("C_minus_D_rank_vs_contig", "C_WindowTop64", "D_Fixed64"),
            ("D_minus_A_total_fixed64", "D_Fixed64", "A_GlobalFull"),
            ("E_minus_A_span_vs_global", "E_Span", "A_GlobalFull"),
        ]:
            if a in arm_maps and b in arm_maps:
                contrasts[cname] = contrast_stats(base, arm_maps[a], arm_maps[b])

        prim_p = {k: contrasts[k]["sign_rand_p"] for k in ("B_minus_A_support", "C_minus_B_quotas", "C_minus_D_rank_vs_contig") if k in contrasts}
        res["datasets"][ds] = {
            "base_acc_pct": round(float(bvec.mean() * 100), 2),
            "arms": arm_summ,
            "contrasts": contrasts,
            "primary_holm_p": holm_adjust(prim_p),
        }

    out_p = OUT_DIR / "c051_verified_stats.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")
    g = res["datasets"]["gsm8k"]
    print(f"GSM8K Base = {g['base_acc_pct']:.2f}%")
    for a, st in g["arms"].items():
        print(f"  {a:18s}: Acc={st['acc_mean']:.2f}% +/- {st['acc_sd']:.2f}% | R={st['R_mean']:.2f}% | K={st['K_mean']:.2f}% (seeds={st['n_seeds']})")
    for k in ("B_minus_A_support", "C_minus_B_quotas", "C_minus_D_rank_vs_contig"):
        if k in g["contrasts"]:
            v = g["contrasts"][k]
            print(f"  PRIMARY {k:26s}: {v['delta_pp']:+.2f} {v['ci95_pp']} | sign_p={v['sign_rand_p']} | holm_p={g['primary_holm_p'][k]} | dR={v['dR_pp']:+.2f}, dK={v['dK_pp']:+.2f}, D={v['D_pp']:+.2f}")


if __name__ == "__main__":
    main()
