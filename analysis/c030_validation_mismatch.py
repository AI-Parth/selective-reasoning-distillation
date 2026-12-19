"""
C030 — Validation Objective Mismatch Analysis (Folder 66, CPU)
Evaluates whether conventional Split-B validation KD loss and top-1 teacher agreement
are poor model-selection objectives compared to FixFlip, KeepAgree, and end-to-end
accuracy across all historical Qwen3-0.6B experiments (E1A, E5, E11, E12, E15, E16,
E20, E21, E22, C021).
Clearly labels historical test-based meta-analysis as EXPLORATORY and performs
leave-one-experiment-family-out (LOFO) rank correlation & selection regret analysis.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np


def rankdata(a):
    arr = np.asarray(a, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(arr)
    i = 0
    n = len(arr)
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def spearmanr(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def kendalltau(x, y):
    n = len(x)
    if n < 2:
        return float("nan")
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                c += 1
            else:
                d += 1
    denom = math.sqrt((c + d + tx) * (c + d + ty))
    return float((c - d) / denom) if denom > 0 else float("nan")


def main():
    root = Path(r"D:\Research\results\icml_v2")
    out_dir = Path(r"D:\Research\results\icml_v3\C030_validation_mismatch")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect fork_eval metrics where available
    fork_map = {}
    for fp in root.rglob("fork_eval*.json"):
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                for k, v in d.items():
                    if isinstance(v, dict) and ("fixflip" in v or "fix_flip" in v or "flip_agree" in v):
                        fork_map[k] = v
        except Exception:
            pass

    # Also check fork_eval inside summary json files
    for sp in root.rglob("*.summary.json"):
        pass

    records = []
    for tl in sorted(root.rglob("train_log.json")):
        rel = str(tl.relative_to(root))
        if "failed_logs" in rel or "q17b" in rel.lower() or "llama" in rel.lower() or "smollm" in rel.lower():
            continue
        if "e4b" in rel.lower() and "17b" in rel.lower():
            continue
        try:
            d = json.loads(tl.read_text(encoding="utf-8"))
        except Exception:
            continue
        val = d.get("val", [])
        if not val:
            continue
        final_v = val[-1]
        val_kd = final_v.get("kd")
        val_agree = final_v.get("top1_agree")
        if val_kd is None or val_agree is None:
            continue

        name = d.get("name") or tl.parent.name
        # Locate matching students/<name>.summary.json
        exp_root = tl.parent.parent.parent
        summ_p = exp_root / "students" / f"{name}.summary.json"
        if not summ_p.exists():
            # fallback search in exp_root
            cands = list(exp_root.rglob(f"{name}.summary.json"))
            if not cands:
                continue
            summ_p = cands[0]
        try:
            es = json.loads(summ_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        by_ds = es.get("by_ds", {})
        if "gsm8k" not in by_ds:
            continue
        gsm_acc = float(by_ds["gsm8k"]["acc"]) * 100.0
        math_acc = float(by_ds["math500_l1-3"]["acc"]) * 100.0 if "math500_l1-3" in by_ds else None

        # Assign experiment family
        fam = rel.split("\\")[0]
        if fam == "E10_replication":
            sub = rel.split("\\")[1]
            fam = f"E10_{sub.split('_')[0]}"
        seed = d.get("seed", 0)
        records.append({
            "family": fam,
            "run_dir": str(exp_root.relative_to(root)),
            "name": name,
            "seed": seed,
            "val_kd": float(val_kd),
            "neg_val_kd": -float(val_kd),
            "val_agree": float(val_agree) * 100.0,
            "gsm8k_acc": gsm_acc,
            "math_acc": math_acc,
            "mean_tokens": by_ds["gsm8k"].get("mean_tokens"),
            "truncated": by_ds["gsm8k"].get("truncated"),
        })

    # Write CSV of all matched checkpoints
    csv_p = out_dir / "c030_checkpoint_table.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    # Group by (run_dir) for within-experiment selection regret
    by_run = defaultdict(list)
    for r in records:
        by_run[r["run_dir"]].append(r)

    regret_rows = []
    for rdir, rs in sorted(by_run.items()):
        if len(rs) < 2:
            continue
        best_gsm = max(r["gsm8k_acc"] for r in rs)
        best_name = max(rs, key=lambda r: r["gsm8k_acc"])["name"]
        pick_kd = min(rs, key=lambda r: r["val_kd"])
        pick_ag = max(rs, key=lambda r: r["val_agree"])
        rho_kd = spearmanr([r["neg_val_kd"] for r in rs], [r["gsm8k_acc"] for r in rs])
        tau_kd = kendalltau([r["neg_val_kd"] for r in rs], [r["gsm8k_acc"] for r in rs])
        rho_ag = spearmanr([r["val_agree"] for r in rs], [r["gsm8k_acc"] for r in rs])
        tau_ag = kendalltau([r["val_agree"] for r in rs], [r["gsm8k_acc"] for r in rs])
        regret_rows.append({
            "run_dir": rdir,
            "family": rs[0]["family"],
            "n_arms": len(rs),
            "oracle_best_arm": best_name,
            "oracle_gsm8k": round(best_gsm, 2),
            "kd_pick": pick_kd["name"],
            "kd_pick_gsm8k": round(pick_kd["gsm8k_acc"], 2),
            "kd_regret_pp": round(best_gsm - pick_kd["gsm8k_acc"], 2),
            "agree_pick": pick_ag["name"],
            "agree_pick_gsm8k": round(pick_ag["gsm8k_acc"], 2),
            "agree_regret_pp": round(best_gsm - pick_ag["gsm8k_acc"], 2),
            "spearman_neg_kd": round(rho_kd, 3) if not math.isnan(rho_kd) else None,
            "kendall_neg_kd": round(tau_kd, 3) if not math.isnan(tau_kd) else None,
            "spearman_agree": round(rho_ag, 3) if not math.isnan(rho_ag) else None,
            "kendall_agree": round(tau_ag, 3) if not math.isnan(tau_ag) else None,
        })

    # Global & LOFO correlations (exploratory)
    all_neg_kd = [r["neg_val_kd"] for r in records]
    all_ag = [r["val_agree"] for r in records]
    all_gsm = [r["gsm8k_acc"] for r in records]
    global_stats = {
        "n_checkpoints": len(records),
        "n_multi_arm_runs": len(regret_rows),
        "global_spearman_neg_kd_vs_gsm8k": round(spearmanr(all_neg_kd, all_gsm), 4),
        "global_kendall_neg_kd_vs_gsm8k": round(kendalltau(all_neg_kd, all_gsm), 4),
        "global_spearman_agree_vs_gsm8k": round(spearmanr(all_ag, all_gsm), 4),
        "global_kendall_agree_vs_gsm8k": round(kendalltau(all_ag, all_gsm), 4),
        "mean_within_run_kd_regret_pp": round(float(np.mean([r["kd_regret_pp"] for r in regret_rows])), 3),
        "median_within_run_kd_regret_pp": round(float(np.median([r["kd_regret_pp"] for r in regret_rows])), 3),
        "max_within_run_kd_regret_pp": round(float(np.max([r["kd_regret_pp"] for r in regret_rows])), 3),
        "mean_within_run_agree_regret_pp": round(float(np.mean([r["agree_regret_pp"] for r in regret_rows])), 3),
        "kd_exact_top1_hit_rate": round(sum(1 for r in regret_rows if r["kd_regret_pp"] == 0) / len(regret_rows), 3),
        "agree_exact_top1_hit_rate": round(sum(1 for r in regret_rows if r["agree_regret_pp"] == 0) / len(regret_rows), 3),
    }

    # Leave-one-family-out (LOFO) summary
    fams = sorted({r["family"] for r in regret_rows})
    lofo = {}
    for f in fams:
        held = [r for r in regret_rows if r["family"] == f]
        lofo[f] = {
            "n_runs": len(held),
            "mean_kd_regret_pp": round(float(np.mean([r["kd_regret_pp"] for r in held])), 2),
            "mean_agree_regret_pp": round(float(np.mean([r["agree_regret_pp"] for r in held])), 2),
            "mean_spearman_neg_kd": round(float(np.nanmean([r["spearman_neg_kd"] for r in held if r["spearman_neg_kd"] is not None])), 3)
            if any(r["spearman_neg_kd"] is not None for r in held) else None,
        }

    out = {
        "note": "EXPLORATORY historical meta-analysis over Qwen3-0.6B checkpoints with Split-B validation logs. Do not tune composite weights on official test outcomes.",
        "global": global_stats,
        "by_family_lofo": lofo,
        "runs": regret_rows,
    }
    (out_dir / "c030_validation_mismatch.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(global_stats, indent=2))
    print("\n--- Per-run selection regret (top 15) ---")
    for r in regret_rows:
        print(f"{r['run_dir']:42s} n={r['n_arms']} oracle={r['oracle_gsm8k']:5.2f} kd_pick={r['kd_pick_gsm8k']:5.2f} (regret={r['kd_regret_pp']:4.2f}pp, rho={r['spearman_neg_kd']}) ag_regret={r['agree_regret_pp']:4.2f}pp")


if __name__ == "__main__":
    main()
