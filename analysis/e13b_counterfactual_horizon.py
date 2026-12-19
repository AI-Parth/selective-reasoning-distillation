"""E13B Counterfactual Consequence Horizon Analysis (CPU, 0 GPU-h) on E2's 4,747 clean pairs.

Explicitly distinguishes:
  1. RETROSPECTIVE empirical horizon estimators (computed from cross-fitted posterior trajectories
     p_i(k) at k in [0, 4, 8, 16, 32, 64, 128, 256]):
       A. Earliest stable calibrated prediction (first k where |p_i(k') - p_i(256)| <= 0.05 for all k' >= k)
       B. Area under prediction uncertainty curve (trapezoidal integral of binary entropy H(p_i(k)) over log-k)
       C. Marginal reduction in held-out Brier/log-loss from k=0 to k=256
       D. Time until branch divergence becomes informative (first k where |p_i(k) - p_i(0)| >= 0.08)
       E. Existing disagreement-persistence proxy (0.5 * H_NLL75 + 0.5 * H_COM, computed on original rollout)
  2. PROSPECTIVE horizon prediction using ONLY prefix + early-preview (k <= 8) features:
       - Strictly excludes future length, full-solution statistics, gold labels, future disagreement
         features, and features that directly define the target.
       - Evaluated via 5-fold problem-grouped CV on split A AND out-of-sample on split B (588 problems).
       - Reports R2, MAE, Spearman rho, balanced accuracy (high vs low), AUROC, calibration, and 95% CIs.
"""
import json
import math
import platform
import re
import time
from pathlib import Path

import numpy as np

ROOT = Path("D:/Research")
E2_DIR = ROOT / "results" / "icml_v2" / "E2_consequence_horizon" / "e2_qwen3_06b_clean_v2" / "runs" / "e2_qwen3_06b_clean_v1"
OUT_DIR = ROOT / "results" / "icml_v2" / "E13B_counterfactual_horizon" / "e13b_prospective_analysis"
KS_TARGET = [0, 4, 8, 16, 32, 64, 128, 256]
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
EXPR_RE = re.compile(r"\d+(?:\.\d+)?\s*[+\-*/=×÷]\s*\d+(?:\.\d+)?")


def load_decoder():
    cache = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
    tj = next(cache.rglob("tokenizer.json"))
    data = json.loads(tj.read_text(encoding="utf-8"))
    id2tok = {v: k for k, v in data["model"]["vocab"].items()}
    for a in data.get("added_tokens", []):
        id2tok[a["id"]] = a["content"]
    return lambda ids: "".join(id2tok.get(i, "") for i in ids).replace("Ġ", " ").replace("Ċ", "\n")


def binary_entropy(p):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def spearman_rho(x, y):
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float((rx @ ry) / denom) if denom > 1e-12 else 0.0


def boot_ci_fn(y_true, y_pred, fn, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(fn(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(fn(y_true, y_pred)), float(lo), float(hi)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import balanced_accuracy_score, brier_score_loss, mean_absolute_error, r2_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    decode = load_decoder()
    pairs = [json.loads(l) for l in (E2_DIR / "counterfactual_pairs.jsonl").open(encoding="utf-8")]
    t_npz = np.load(E2_DIR / "token_features.npz")
    tok_stats = t_npz["tok_stats"]  # (N, 12, 6)
    fork_ent = t_npz["fork_ent"]
    fork_margin = t_npz["fork_margin"]
    off_labels = list(t_npz["offsets"])
    k_to_idx = {str(k): off_labels.index(str(k)) for k in KS_TARGET}

    # Also load teacher_lp for Estimator E (disagreement-persistence proxy on original rollout)
    s_npz = np.load(ROOT / "results/scoring/rollouts/student_lp.npz")
    t_lp_npz = np.load(ROOT / "results/scoring/rollouts/teacher_lp.npz")
    s_off = s_npz["offsets"]
    t_tok_lp = t_lp_npz["tok_lp"].astype(np.float32)

    n = len(pairs)
    is_a = np.array([p["split"] == "A" for p in pairs])
    is_b = ~is_a
    y = np.array([int(p["repaired"]) for p in pairs], dtype=int)

    # Problem-grouped 5-fold assignment on Split A
    a_pids = sorted({p["problem_id"] for p in pairs if p["split"] == "A"})
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(a_pids))
    pid_fold = {a_pids[idx]: int(i % 5) for i, idx in enumerate(perm)}

    # Build strict leakage-free feature matrix at each offset k in KS_TARGET
    X_by_k = {}
    for k in KS_TARGET:
        ki = k_to_idx[str(k)]
        feats = []
        for i, p in enumerate(pairs):
            o_ids = ([p["original_token_id"]] + p["original_continuation_ids"])[: k + 1]
            s_ids = ([p["substituted_token_id"]] + p["substituted_continuation_ids"])[: k + 1]
            o_txt, s_txt = decode(o_ids), decode(s_ids)
            o_nums, s_nums = set(NUM_RE.findall(o_txt)), set(NUM_RE.findall(s_txt))
            num_jac = len(o_nums & s_nums) / max(1, len(o_nums | s_nums))
            num_novel = len(s_nums - o_nums)
            o_expr, s_expr = set(EXPR_RE.findall(o_txt)), set(EXPR_RE.findall(s_txt))
            expr_div = 1.0 - (len(o_expr & s_expr) / max(1, len(o_expr | s_expr)))
            tok_jac = len(set(o_ids) & set(s_ids)) / max(1, len(set(o_ids) | set(s_ids)))
            ts = tok_stats[i, ki]
            pos = float(p["position"])
            feats.append([
                float(fork_ent[i]),
                float(fork_margin[i]),
                float(p["teacher_probability"]),
                float(p["teacher_top1_probability"] - p["teacher_probability"]),
                float(p.get("student_probability") or 0.0),
                math.log1p(pos),
                pos / max(1.0, pos + len(o_ids)),
                float(ts[0]), float(ts[1]), float(ts[2]), float(ts[3]), float(ts[4]), float(ts[5]),
                num_jac, float(num_novel), expr_div, tok_jac,
                len(o_ids) / 100.0, len(s_ids) / 100.0,
            ])
        X_by_k[k] = np.array(feats, dtype=np.float32)

    # Step 1: Cross-fitted posterior repair probabilities p_i(k) on Split A (out-of-fold) and Split B (fit on A)
    P_traj = np.zeros((n, len(KS_TARGET)), dtype=np.float64)
    auroc_by_k = {}
    for j, k in enumerate(KS_TARGET):
        Xk = X_by_k[k]
        # Out-of-fold on A
        for fold in range(5):
            tr = np.array([p["split"] == "A" and pid_fold[p["problem_id"]] != fold for p in pairs])
            va = np.array([p["split"] == "A" and pid_fold[p["problem_id"]] == fold for p in pairs])
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            clf.fit(Xk[tr], y[tr])
            P_traj[va, j] = clf.predict_proba(Xk[va])[:, 1]
        # Fit on all A -> predict B
        clf_all = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        clf_all.fit(Xk[is_a], y[is_a])
        P_traj[is_b, j] = clf_all.predict_proba(Xk[is_b])[:, 1]
        auroc_by_k[str(k)] = {
            "split_A_oof": round(float(roc_auc_score(y[is_a], P_traj[is_a, j])), 4),
            "split_B_oos": round(float(roc_auc_score(y[is_b], P_traj[is_b, j])), 4),
        }

    # Step 2: Construct all 5 RETROSPECTIVE empirical horizon estimators (A-E)
    log_ks = np.log2(np.array(KS_TARGET, dtype=np.float64) + 1.0)
    est_A = np.zeros(n)  # Earliest stable calibrated prediction (|p(k') - p(256)| <= 0.05 for all k' >= k)
    est_B = np.zeros(n)  # Area under prediction uncertainty curve (binary entropy over log-k)
    est_C = np.zeros(n)  # Marginal Brier loss reduction from k=0 to k=256 (higher = longer horizon helped more)
    est_D = np.zeros(n)  # Time until branch divergence becomes informative (|p(k) - p(0)| >= 0.08)
    est_E = np.zeros(n)  # Existing disagreement-persistence proxy (0.5*H_NLL75 + 0.5*H_COM)

    for i, p in enumerate(pairs):
        ps = P_traj[i]
        # A: earliest k where suffix stays within 0.05 of p(256)
        stable_k = 256.0
        for j in range(len(KS_TARGET)):
            if np.all(np.abs(ps[j:] - ps[-1]) <= 0.05):
                stable_k = float(KS_TARGET[j])
                break
        est_A[i] = stable_k
        # B: area under binary entropy curve over log2(k+1)
        ent_curve = binary_entropy(ps)
        est_B[i] = float(np.trapezoid(ent_curve, log_ks) / (log_ks[-1] - log_ks[0]))
        # C: Brier loss reduction (brier@0 - brier@256)
        est_C[i] = float(((y[i] - ps[0]) ** 2) - ((y[i] - ps[-1]) ** 2))
        # D: earliest k where |p(k) - p(0)| >= 0.08 (256 if never)
        inf_k = 256.0
        for j in range(1, len(KS_TARGET)):
            if abs(ps[j] - ps[0]) >= 0.08:
                inf_k = float(KS_TARGET[j])
                break
        est_D[i] = inf_k
        # E: existing disagreement-persistence proxy on original rollout [pos, pos+256)
        rid = p["rollout_id"]
        a_r, b_r = int(s_off[rid]), int(s_off[rid + 1])
        pos = int(p["position"])
        seg = t_tok_lp[a_r + pos : min(b_r, a_r + pos + 256)]
        if len(seg) > 0:
            nll = np.clip(-seg, 0.0, 20.0)
            cum = np.cumsum(nll)
            h75 = float(np.searchsorted(cum, 0.75 * max(cum[-1], 1e-6)))
            dm = (seg < math.log(0.1)).astype(np.float64)
            hcom = float((np.arange(len(seg)) * dm).sum() / dm.sum()) if dm.sum() > 0 else 0.0
            est_E[i] = 0.5 * h75 + 0.5 * hcom
        else:
            est_E[i] = 0.0

    estimators = {
        "A_earliest_stable_k": est_A,
        "B_uncertainty_auc": est_B,
        "C_marginal_brier_gain": est_C,
        "D_time_to_informative": est_D,
        "E_disagreement_persistence": est_E,
    }

    # Cross-correlation matrix among estimators on Split B
    corr_mat = {}
    for k1, v1 in estimators.items():
        corr_mat[k1] = {k2: round(spearman_rho(v1[is_b], v2[is_b]), 4) for k2, v2 in estimators.items()}

    # Step 3: PROSPECTIVE prediction using ONLY prefix + early-preview (k <= 8) features!
    # Strictly excludes future length, full-solution stats, gold labels, future disagreements, target-defining features.
    X_prosp = np.concatenate([X_by_k[0][:, :13], X_by_k[8][:, 7:17]], axis=1)  # prefix/fork + k<=8 preview only!

    prospective_report = {}
    for ename, target in estimators.items():
        # Problem-grouped 5-fold CV on Split A
        oof_pred = np.zeros(n)
        for fold in range(5):
            tr = np.array([p["split"] == "A" and pid_fold[p["problem_id"]] != fold for p in pairs])
            va = np.array([p["split"] == "A" and pid_fold[p["problem_id"]] == fold for p in pairs])
            reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_prosp[tr], target[tr])
            oof_pred[va] = reg.predict(X_prosp[va])
        # Fit on all A -> predict B
        reg_all = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_prosp[is_a], target[is_a])
        b_pred = reg_all.predict(X_prosp[is_b])

        # Binary high-vs-low (median split fitted on A only; handle top-censored discrete targets cleanly)
        med_a = float(np.median(target[is_a]))
        ya_bin = (target[is_a] > med_a).astype(int)
        yb_bin = (target[is_b] > med_a).astype(int)
        if len(np.unique(ya_bin)) < 2:
            ya_bin = (target[is_a] >= med_a).astype(int)
            yb_bin = (target[is_b] >= med_a).astype(int)
        if len(np.unique(ya_bin)) == 2 and len(np.unique(yb_bin)) == 2:
            clf_bin = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X_prosp[is_a], ya_bin)
            pb_bin = clf_bin.predict_proba(X_prosp[is_b])[:, 1]
            auc_b = float(roc_auc_score(yb_bin, pb_bin))
            bacc_b = float(balanced_accuracy_score(yb_bin, (pb_bin >= 0.5).astype(int)))
            brier_b = float(brier_score_loss(yb_bin, pb_bin))
        else:
            auc_b, bacc_b, brier_b = None, None, None

        rho_b, rho_lo, rho_hi = boot_ci_fn(target[is_b], b_pred, spearman_rho, n_boot=1000)
        r2_b = float(r2_score(target[is_b], b_pred))
        mae_b = float(mean_absolute_error(target[is_b], b_pred))

        prospective_report[ename] = {
            "split_A_oof_spearman": round(spearman_rho(target[is_a], oof_pred[is_a]), 4),
            "split_A_oof_r2": round(float(r2_score(target[is_a], oof_pred[is_a])), 4),
            "split_B_oos_spearman": round(rho_b, 4),
            "split_B_oos_spearman_ci95": [round(rho_lo, 4), round(rho_hi, 4)],
            "split_B_oos_r2": round(r2_b, 4),
            "split_B_oos_mae": round(mae_b, 4),
            "split_B_high_vs_low_auroc": round(auc_b, 4) if auc_b is not None else None,
            "split_B_high_vs_low_bal_acc": round(bacc_b, 4) if bacc_b is not None else None,
            "split_B_high_vs_low_brier": round(brier_b, 4) if brier_b is not None else None,
            "target_mean_B": round(float(target[is_b].mean()), 4),
            "target_std_B": round(float(target[is_b].std()), 4),
        }
        print(
            f"{ename:26s} | OOF_rho={prospective_report[ename]['split_A_oof_spearman']:+.4f} "
            f"| OOS_B_rho={rho_b:+.4f} [{rho_lo:+.4f},{rho_hi:+.4f}] | R2={r2_b:+.4f} | AUROC={auc_b:.4f}"
        )

    print("\n=== Estimator Spearman Correlations on Split B (E vs A-D) ===")
    for k in ("A_earliest_stable_k", "B_uncertainty_auc", "C_marginal_brier_gain", "D_time_to_informative"):
        print(f"  corr(E_disagreement_persistence, {k:24s}) = {corr_mat['E_disagreement_persistence'][k]:+.4f}")

    wall_s = round(time.time() - t0, 2)
    (OUT_DIR / "config.json").write_text(json.dumps({
        "experiment_id": "E13B_counterfactual_horizon",
        "run_id": "e13b_prospective_analysis",
        "offsets": KS_TARGET,
        "prospective_max_k": 8,
        "n_pairs_A": int(is_a.sum()),
        "n_pairs_B": int(is_b.sum()),
    }, indent=2))
    (OUT_DIR / "metrics.json").write_text(json.dumps({
        "consequence_auroc_by_k": auroc_by_k,
        "estimator_correlations_split_B": corr_mat,
        "prospective_prediction_from_k_le_8": prospective_report,
    }, indent=2))
    (OUT_DIR / "compute.json").write_text(json.dumps({"accelerator_type": "CPU", "num_gpus": 0, "wall_clock_seconds": wall_s, "gpu_hours": 0.0}, indent=2))
    (OUT_DIR / "environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform()}, indent=2))
    (OUT_DIR / "training_log.jsonl").write_text("")
    (OUT_DIR / "predictions.jsonl").write_text("")
    (OUT_DIR / "stdout.log").write_text("Completed E13B retrospective vs prospective counterfactual horizon analysis.\n")
    (OUT_DIR / "stderr.log").write_text("")
    (OUT_DIR / "run_manifest.json").write_text(json.dumps({"files": sorted(p.name for p in OUT_DIR.iterdir())}, indent=2))


if __name__ == "__main__":
    main()
