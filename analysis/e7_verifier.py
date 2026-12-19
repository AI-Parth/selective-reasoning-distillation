"""E7 External Verifier (CPU): Lightweight learned answer-selection verifiers trained EXCLUSIVELY
on GSM8K train split-A rollouts and evaluated out-of-sample on saved 16-sample test candidates
(c0mix_r32_e3 on GSM8K test n=1,319 and MATH-500 L1-3 n=238).

Never trains on official test labels or test candidates.
"""
import json
import math
import platform
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("D:/Research")
OUT_DIR = ROOT / "results" / "icml_v2" / "E7_verifier" / "e7_lightweight_verifier"
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
BOX_RE = re.compile(r"\\boxed\{([^{}]*)\}")


def _ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def lp_feats(lp_arr, text, n_tok, truncated):
    """Features computable identically on both train rollouts and test 16-sample candidates."""
    n = len(lp_arr)
    if n == 0:
        mean_lp, tail_lp, min_w, std_lp, p10_lp = -5.0, -5.0, -5.0, 0.0, -5.0
    else:
        mean_lp = float(lp_arr.mean())
        tail_lp = float(lp_arr[-min(64, n) :].mean())
        std_lp = float(lp_arr.std())
        p10_lp = float(np.percentile(lp_arr, 10))
        if n <= 64:
            min_w = mean_lp
        else:
            cs = np.concatenate([[0.0], np.cumsum(lp_arr, dtype=np.float64)])
            min_w = float(((cs[64:] - cs[:-64]) / 64.0).min())
    has_box = float(bool(BOX_RE.search(text))) if text else 0.0
    n_nums = len(NUM_RE.findall(text)) if text else 0
    n_eq = text.count("=") if text else 0
    return [
        mean_lp,
        tail_lp,
        min_w,
        std_lp,
        p10_lp,
        math.log1p(n_tok),
        float(truncated),
        has_box,
        math.log1p(n_nums),
        math.log1p(n_eq),
    ]


def load_train_split_a():
    """Load GSM8K train split-A rollouts ONLY for verifier training."""
    rdir = ROOT / "results" / "scoring" / "rollouts"
    rows = [json.loads(l) for l in (rdir / "student.jsonl").open(encoding="utf-8")]
    s_npz = np.load(rdir / "student_lp.npz")
    off = s_npz["offsets"]
    tok_lp = s_npz["tok_lp"].astype(np.float32)

    X_a, y_a = [], []
    for i, r in enumerate(rows):
        if r["split"] != "A":
            continue
        a, b = int(off[i]), int(off[i + 1])
        lp = tok_lp[a:b]
        text = r.get("output", "")
        X_a.append(lp_feats(lp, text, len(r["gen_ids"]), r.get("finish") == "length"))
        y_a.append(int(r["correct"]))
    return np.array(X_a, dtype=np.float32), np.array(y_a, dtype=int)


def load_test_candidates(tag="c0mix_r32_e3"):
    items = json.load(open(ROOT / "results" / "offline_vote" / f"{tag}_cache.json", encoding="utf-8"))
    meta = json.load(open(ROOT / "results" / "conf" / f"{tag}.json", encoding="utf-8"))
    z = np.load(ROOT / "results" / "conf" / f"{tag}.npz")
    pos = {pid: k for k, pid in enumerate(meta["ids"])}
    off, prob, samp = z["off"], z["prob"], z["samp"]
    lp_all = z["lp"].astype(np.float32)
    cf_all = z["conf"].astype(np.float32)
    where = {(int(p), int(s)): k for k, (p, s) in enumerate(zip(prob, samp))}
    out = []
    for x in items:
        if x["id"] not in pos:
            continue
        i = pos[x["id"]]
        cands = []
        for j, s in enumerate(x["s"]):
            k = where[(i, j)]
            lp = lp_all[off[k] : off[k + 1]]
            cf = cf_all[off[k] : off[k + 1]]
            text = s.get("t", "")
            n_tok = int(s.get("n", len(lp)))
            trunc = bool(s.get("tr", n_tok >= 1024))
            cands.append({
                "ans": s.get("a"),
                "ok": bool(s.get("ok")),
                "n_tok": n_tok,
                "mean_lp": float(lp.mean()) if len(lp) else -5.0,
                "mean_cf": float(cf.mean()) if len(cf) else 0.0,
                "feats": lp_feats(lp, text, n_tok, trunc),
            })
        out.append({"ds": x["ds"], "id": x["id"], "cands": cands})
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_tr, y_tr = load_train_split_a()
    print(f"Loaded train split-A verifier data: {X_tr.shape}, pos_rate={y_tr.mean():.4f}")

    logreg = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X_tr, y_tr)
    mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=0)).fit(X_tr, y_tr)

    test_items = load_test_candidates("c0mix_r32_e3")
    results = {}

    for ds in sorted({x["ds"] for x in test_items}):
        sub = [x for x in test_items if x["ds"] == ds]
        X_te = np.array([c["feats"] for x in sub for c in x["cands"]], dtype=np.float32)
        y_te = np.array([int(c["ok"]) for x in sub for c in x["cands"]], dtype=int)
        t_inf0 = time.time()
        p_lr = logreg.predict_proba(X_te)[:, 1]
        p_mlp = mlp.predict_proba(X_te)[:, 1]
        inf_ms = round((time.time() - t_inf0) * 1000.0, 2)

        idx = 0
        methods = defaultdict(list)
        wp_aucs = {"mean_lp": [], "mean_cf": [], "logreg": [], "mlp": []}

        for x in sub:
            cands = x["cands"]
            m = len(cands)
            pl = p_lr[idx : idx + m]
            pm = p_mlp[idx : idx + m]
            idx += m

            ys = [int(c["ok"]) for c in cands]
            methods["pass@16"].append(int(any(ys)))

            # Majority vote (answer frequency)
            valid = [(c["ans"], c["ok"]) for c in cands if c["ans"] is not None]
            if valid:
                cnt = Counter(a for a, _ in valid)
                top_ans = cnt.most_common(1)[0][0]
                methods["majority_vote"].append(int(any(ok for a, ok in valid if a == top_ans)))
            else:
                methods["majority_vote"].append(0)

            # Best single candidate by mean_lp, self_conf, logreg, mlp
            methods["best_mean_lp"].append(ys[int(np.argmax([c["mean_lp"] for c in cands]))])
            methods["best_self_conf"].append(ys[int(np.argmax([c["mean_cf"] for c in cands]))])
            methods["best_logreg_verifier"].append(ys[int(np.argmax(pl))])
            methods["best_mlp_verifier"].append(ys[int(np.argmax(pm))])

            # Verifier-weighted vote (sum of predicted correctness prob per answer)
            for vname, probs in (("logreg_weighted_vote", pl), ("mlp_weighted_vote", pm)):
                w_ans = defaultdict(float)
                ok_ans = {}
                for c, pr in zip(cands, probs):
                    if c["ans"] is not None:
                        w_ans[c["ans"]] += float(pr)
                        ok_ans[c["ans"]] = ok_ans.get(c["ans"], False) or bool(c["ok"])
                if w_ans:
                    best_a = max(w_ans.items(), key=lambda kv: kv[1])[0]
                    methods[vname].append(int(ok_ans[best_a]))
                else:
                    methods[vname].append(0)

            if len(set(ys)) == 2:
                wp_aucs["mean_lp"].append(float(roc_auc_score(ys, [c["mean_lp"] for c in cands])))
                wp_aucs["mean_cf"].append(float(roc_auc_score(ys, [c["mean_cf"] for c in cands])))
                wp_aucs["logreg"].append(float(roc_auc_score(ys, pl)))
                wp_aucs["mlp"].append(float(roc_auc_score(ys, pm)))

        mv = float(np.mean(methods["majority_vote"]))
        p16 = float(np.mean(methods["pass@16"]))
        acc_map = {k: round(float(np.mean(v)), 4) for k, v in methods.items()}
        results[ds] = {
            "n_problems": len(sub),
            "accuracy": acc_map,
            "gap_closed_vs_pass16": {
                k: round((v - mv) / max(p16 - mv, 1e-6), 4)
                for k, v in acc_map.items() if k not in ("pass@16", "majority_vote")
            },
            "within_problem_auroc": {k: round(float(np.mean(v)), 4) for k, v in wp_aucs.items()},
            "calibration": {
                "logreg_brier": round(float(brier_score_loss(y_te, p_lr)), 4),
                "logreg_ece": round(_ece(y_te, p_lr), 4),
                "mlp_brier": round(float(brier_score_loss(y_te, p_mlp)), 4),
                "mlp_ece": round(_ece(y_te, p_mlp), 4),
            },
            "verifier_inference_ms": inf_ms,
        }
        print(f"\n=== E7 {ds} (n={len(sub)}) ===")
        print("Accuracy:", acc_map)
        print("Within-problem AUROC:", results[ds]["within_problem_auroc"])
        print("Calibration:", results[ds]["calibration"])

    wall_s = round(time.time() - t0, 2)
    (OUT_DIR / "config.json").write_text(json.dumps({
        "experiment_id": "E7_verifier",
        "run_id": "e7_lightweight_verifier",
        "train_source": "gsm8k_train_split_A_only",
        "test_source": "c0mix_r32_e3_16_samples",
        "n_train_rollouts": int(len(X_tr)),
    }, indent=2))
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    (OUT_DIR / "compute.json").write_text(json.dumps({
        "accelerator_type": "CPU", "num_gpus": 0, "wall_clock_seconds": wall_s, "gpu_hours": 0.0,
    }, indent=2))
    (OUT_DIR / "environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform()}, indent=2))
    (OUT_DIR / "training_log.jsonl").write_text("")
    (OUT_DIR / "predictions.jsonl").write_text("")
    (OUT_DIR / "stdout.log").write_text("Completed E7 lightweight verifier.\n")
    (OUT_DIR / "stderr.log").write_text("")
    (OUT_DIR / "run_manifest.json").write_text(json.dumps({"files": sorted(p.name for p in OUT_DIR.iterdir())}, indent=2))


if __name__ == "__main__":
    main()
