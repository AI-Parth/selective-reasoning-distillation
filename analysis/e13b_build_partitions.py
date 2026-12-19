"""Build E13B zero-overlap retrospective & prospective counterfactual-horizon partitions (CPU).

Produces:
  - Track 1 (Retrospective empirical counterfactual horizon on E2's split-A problems):
      Confound-residualized Estimator B_late (uncertainty AUC strictly over k in [16, 256])
      -> Low vs High halves (matched rollout counts).
  - Track 2 (Prospective predicted counterfactual horizon on the DISJOINT split-A problems
      NOT in E2's 600 training problems — zero overlap between predictor training and distillation!):
      Ridge predictor trained ONLY on E2 split-A prefix/local features (available for all rollouts),
      OLS-residualized against confounds -> Low / Med / High tertiles (matched rollout counts).
"""
import json
import math
import random
from pathlib import Path

import numpy as np

ROOT = Path("D:/Research")
E2_DIR = ROOT / "results/icml_v2/E2_consequence_horizon/e2_qwen3_06b_clean_v2/runs/e2_qwen3_06b_clean_v1"
OUT_DIR = ROOT / "results/icml_v2/E13B_counterfactual_horizon"
LOG_STRONG = math.log(0.1)


def binary_entropy(p):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def spearman_rho(x, y):
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean(); ry -= ry.mean()
    d = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float((rx @ ry) / d) if d > 1e-12 else 0.0


def main():
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Load all GSM8K train rollouts
    rdir = ROOT / "results/scoring/rollouts"
    rows = [json.loads(l) for l in (rdir / "student.jsonl").open(encoding="utf-8")]
    off = np.load(rdir / "student_lp.npz")["offsets"]
    t_lp = np.load(rdir / "teacher_lp.npz")["tok_lp"].astype(np.float32)
    t_top_lps = np.load(rdir / "teacher_lp.npz")["top_lps"].astype(np.float32)

    prob_ok = {}
    for r in rows:
        prob_ok.setdefault(r["id"], []).append(int(r["correct"]))
    prob_diff = {pid: 1.0 - float(np.mean(v)) for pid, v in prob_ok.items()}

    # Load E2 pairs & token features to compute cross-fitted B_late (strictly k in [16..256])
    pairs = [json.loads(l) for l in (E2_DIR / "counterfactual_pairs.jsonl").open(encoding="utf-8")]
    t_npz = np.load(E2_DIR / "token_features.npz")
    tok_stats = t_npz["tok_stats"]
    fork_ent = t_npz["fork_ent"]
    fork_margin = t_npz["fork_margin"]
    off_labels = list(t_npz["offsets"])
    ks_late = [16, 32, 64, 128, 256]
    k_idx = [off_labels.index(str(k)) for k in ks_late]

    is_a = np.array([p["split"] == "A" for p in pairs])
    is_b = ~is_a
    y = np.array([int(p["repaired"]) for p in pairs], dtype=int)
    a_pids = sorted({p["problem_id"] for p in pairs if p["split"] == "A"})
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(a_pids))
    pid_fold = {a_pids[idx]: int(i % 5) for i, idx in enumerate(perm)}

    # Cross-fitted posterior p_i(k) for k in [16, 32, 64, 128, 256]
    P_late = np.zeros((len(pairs), len(ks_late)))
    for j, (k, ki) in enumerate(zip(ks_late, k_idx)):
        Xk = np.array([
            [float(fork_ent[i]), float(fork_margin[i]), float(p["teacher_probability"]),
             float(p["teacher_top1_probability"] - p["teacher_probability"]), math.log1p(p["position"]),
             *tok_stats[i, ki].tolist()]
            for i, p in enumerate(pairs)
        ], dtype=np.float32)
        for fold in range(5):
            tr = np.array([p["split"] == "A" and pid_fold[p["problem_id"]] != fold for p in pairs])
            va = np.array([p["split"] == "A" and pid_fold[p["problem_id"]] == fold for p in pairs])
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xk[tr], y[tr])
            P_late[va, j] = clf.predict_proba(Xk[va])[:, 1]
        clf_all = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xk[is_a], y[is_a])
        P_late[is_b, j] = clf_all.predict_proba(Xk[is_b])[:, 1]

    log_kl = np.log2(np.array(ks_late, dtype=np.float64) + 1.0)
    b_late = np.array([float(np.trapezoid(binary_entropy(P_late[i]), log_kl) / (log_kl[-1] - log_kl[0])) for i in range(len(pairs))])

    # Prefix-only features available for EVERY rollout (strictly <= p0, zero future leakage!)
    def rollout_prefix_feats(row_idx, p0):
        r = rows[row_idx]
        a, b = int(off[row_idx]), int(off[row_idx + 1])
        pre_lp = t_lp[a : a + max(1, p0)]
        t_top1_p = math.exp(max(float(t_top_lps[a + p0, 0]), -50.0))
        t_tok_p = math.exp(max(float(t_lp[a + p0]), -50.0))
        return [
            math.log1p(p0),
            float(len(r["prompt_ids"])),
            float(t_tok_p),
            float(t_top1_p - t_tok_p),
            float(pre_lp.mean()),
            float(pre_lp.min()),
            float((pre_lp < LOG_STRONG).mean()),
            float(prob_diff[r["id"]]),
        ]

    # Train zero-overlap prospective predictor on E2 split-A first-fork pairs (fork_rank == 0)
    e2_a_first = [i for i, p in enumerate(pairs) if p["split"] == "A" and p["fork_rank"] == 0]
    e2_b_first = [i for i, p in enumerate(pairs) if p["split"] == "B" and p["fork_rank"] == 0]
    X_e2_a = np.array([rollout_prefix_feats(pairs[i]["rollout_id"], pairs[i]["position"]) for i in e2_a_first])
    y_e2_a = b_late[e2_a_first]
    X_e2_b = np.array([rollout_prefix_feats(pairs[i]["rollout_id"], pairs[i]["position"]) for i in e2_b_first])
    y_e2_b = b_late[e2_b_first]

    prosp_reg = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(X_e2_a, y_e2_a)
    pred_b = prosp_reg.predict(X_e2_b)
    print(f"STRICT ZERO-OVERLAP (prefix<=p0 -> B_late k in [16..256]) OOS Split-B Spearman rho = {spearman_rho(y_e2_b, pred_b):+.4f}")

    # Collect all 2,013 eligible failed split-A rollouts
    e2_a_pid_set = set(a_pids)
    e2_pid_to_blate = {}
    for i in e2_a_first:
        e2_pid_to_blate.setdefault(pairs[i]["problem_id"], []).append(float(b_late[i]))
    e2_pid_to_blate = {k: float(np.mean(v)) for k, v in e2_pid_to_blate.items()}

    retro_items, prosp_items = [], []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(t_lp[a:b] < LOG_STRONG)
        if not len(strong) or L - int(strong[0]) < 256:
            continue
        p0 = int(strong[0])
        nll_mean = float(np.clip(-t_lp[a + p0 : a + p0 + 256], 0.0, 20.0).mean())
        conf = [float(L), float(p0), nll_mean, float(len(r["prompt_ids"])), float(prob_diff[r["id"]])]
        item = {"row": i, "pid": r["id"], "p0": p0, "L": L, "conf": conf}
        if r["id"] in e2_pid_to_blate:
            item["score_raw"] = e2_pid_to_blate[r["id"]]
            retro_items.append(item)
        else:
            pf = np.array([rollout_prefix_feats(i, p0)])
            item["score_raw"] = float(prosp_reg.predict(pf)[0])
            prosp_items.append(item)

    def partition_residualized(items, n_groups, group_names):
        C = np.array([[1.0] + x["conf"] for x in items], dtype=np.float64)
        y_s = np.array([x["score_raw"] for x in items], dtype=np.float64)
        lam = 1e-4 * np.eye(C.shape[1]); lam[0, 0] = 0.0
        beta = np.linalg.solve(C.T @ C + lam, C.T @ y_s)
        resid = y_s - C @ beta
        pid_sc = {}
        for x, rv in zip(items, resid):
            pid_sc.setdefault(x["pid"], []).append(float(rv))
        pids = sorted(pid_sc.keys(), key=lambda p: float(np.mean(pid_sc[p])))
        cuts = [int(round(len(pids) * k / n_groups)) for k in range(n_groups + 1)]
        by_g = {}
        for gi, gname in enumerate(group_names):
            pset = set(pids[cuts[gi] : cuts[gi + 1]])
            by_g[gname] = [x for x in items if x["pid"] in pset]
        min_n = min(len(v) for v in by_g.values())
        bal = {}
        for gname in group_names:
            by_g[gname] = by_g[gname][:min_n]
            cs = np.array([x["conf"] for x in by_g[gname]])
            hs = np.array([x["score_raw"] for x in by_g[gname]])
            bal[gname] = {
                "n_rollouts": len(by_g[gname]),
                "n_problems": len({x["pid"] for x in by_g[gname]}),
                "mean_score": round(float(hs.mean()), 4),
                "mean_len": round(float(cs[:, 0].mean()), 1),
                "mean_p0": round(float(cs[:, 1].mean()), 1),
                "mean_dis_mag": round(float(cs[:, 2].mean()), 4),
                "mean_diff": round(float(cs[:, 4].mean()), 4),
            }
        return {g: [x["row"] for x in by_g[g]] for g in group_names}, bal

    retro_rows, retro_bal = partition_residualized(retro_items, 2, ["retro_low", "retro_high"])
    prosp_rows, prosp_bal = partition_residualized(prosp_items, 3, ["prosp_low", "prosp_med", "prosp_high"])
    print("RETROSPECTIVE (E2 split-A, empirical B_late):", json.dumps(retro_bal, indent=2))
    print("PROSPECTIVE (disjoint split-A, zero-overlap predicted B_late):", json.dumps(prosp_bal, indent=2))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "e13b_partitions.json").write_text(json.dumps({
        "zero_overlap_prosp_oos_b_rho": round(spearman_rho(y_e2_b, pred_b), 4),
        "retro_balance": retro_bal,
        "prosp_balance": prosp_bal,
        "groups": {**retro_rows, **prosp_rows},
    }, indent=2))


if __name__ == "__main__":
    main()
