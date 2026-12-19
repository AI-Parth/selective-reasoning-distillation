"""E3 Local Repair Paradox: offline per-problem transition matrices, exact McNemar tests,
5,000-resample problem-clustered bootstrap CIs, and collateral damage analysis.

Can be re-run anytime to incorporate newly downloaded adapters (e.g. E1A matched-span runs).
"""
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np

ROOT = Path("D:/Research")
OUT_DIR = ROOT / "results" / "icml_v2" / "E3_repair_paradox" / "e3_existing_students"


def exact_mcnemar_p(b, c):
    """Exact two-sided binomial McNemar p-value for discordant pairs (b=C->I, c=I->C)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum 2 * sum_{i=0..k} C(n, i) * 0.5^n using log-gamma for numerical stability
    log2n = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c - log2n)
    return float(min(1.0, 2.0 * tail))


def bootstrap_diff_ci(a_corr, b_corr, n_boot=5000, seed=0):
    """Problem-clustered bootstrap 95% CI for mean(a_corr - b_corr)."""
    rng = np.random.default_rng(seed)
    diff = a_corr.astype(np.float64) - b_corr.astype(np.float64)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def load_preds(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[(r["ds"], r["id"])] = r
    return rows


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Discover all existing evaluated student jsonls (deduplicated by stem, preferring latest)
    search_dirs = [
        ROOT / "results" / "students_eval" / "students",
        ROOT / "results" / "students_eval2" / "students",
        ROOT / "results" / "students_eval3" / "students",
        ROOT / "results" / "students_eval4" / "students",
        ROOT / "results" / "students_eval5" / "students",
    ]
    model_files = {}
    for d in search_dirs:
        if d.exists():
            for p in sorted(d.glob("*.jsonl")):
                model_files[p.stem] = p

    assert "base_qwen3-0.6b" in model_files, "Base predictions missing"
    base = load_preds(model_files["base_qwen3-0.6b"])

    fork_eval = {}
    fe_path = ROOT / "results" / "students" / "fork_eval.json"
    if fe_path.exists():
        fork_eval = json.loads(fe_path.read_text())
    fe_fp16_path = ROOT / "results" / "students" / "c0mix_r32_e3" / "fork_eval_fp16.json"
    if fe_fp16_path.exists():
        fe16 = json.loads(fe_fp16_path.read_text())
        for k, v in fe16.items():
            fork_eval.setdefault(k, v)

    all_models = {name: load_preds(p) for name, p in sorted(model_files.items())}
    datasets = sorted({ds for ds, _ in base.keys()})

    summary_rows = []
    transitions_out = OUT_DIR / "transitions.jsonl"
    with transitions_out.open("w", encoding="utf-8") as tf:
        for name, preds in all_models.items():
            row_summary = {"model": name, "by_ds": {}, "fork_eval": fork_eval.get(name)}
            for ds in datasets:
                keys = sorted(k for k in base if k[0] == ds and k in preds)
                b_arr = np.array([int(base[k]["correct"]) for k in keys])
                m_arr = np.array([int(preds[k]["correct"]) for k in keys])
                cc = int(((b_arr == 1) & (m_arr == 1)).sum())
                ci = int(((b_arr == 1) & (m_arr == 0)).sum())
                ic = int(((b_arr == 0) & (m_arr == 1)).sum())
                ii = int(((b_arr == 0) & (m_arr == 0)).sum())
                diff, lo, hi = bootstrap_diff_ci(m_arr, b_arr, n_boot=5000, seed=0)
                pval = exact_mcnemar_p(ci, ic)
                lens = [int(preds[k]["n_tokens"]) for k in keys]
                trunc = sum(1 for k in keys if preds[k]["finish"] == "length")
                row_summary["by_ds"][ds] = {
                    "n": len(keys),
                    "acc": round(float(m_arr.mean()), 4),
                    "base_acc": round(float(b_arr.mean()), 4),
                    "delta_vs_base": round(diff, 4),
                    "ci95_delta": [round(lo, 4), round(hi, 4)],
                    "mcnemar_p_vs_base": round(pval, 6),
                    "C_to_C": cc,
                    "C_to_I": ci,
                    "I_to_C": ic,
                    "I_to_I": ii,
                    "regression_rate_given_base_correct": round(ci / max(cc + ci, 1), 4),
                    "repair_rate_given_base_wrong": round(ic / max(ic + ii, 1), 4),
                    "mean_tokens": round(float(np.mean(lens)), 1),
                    "truncation_rate": round(trunc / max(len(keys), 1), 4),
                }
                for k in keys:
                    bc, mc = int(base[k]["correct"]), int(preds[k]["correct"])
                    tr = {(1, 1): "C->C", (1, 0): "C->I", (0, 1): "I->C", (0, 0): "I->I"}[(bc, mc)]
                    tf.write(json.dumps({
                        "model": name, "dataset": ds, "problem_id": k[1],
                        "base_correct": bool(bc), "model_correct": bool(mc), "transition": tr,
                        "n_tokens": int(preds[k]["n_tokens"]), "truncated": preds[k]["finish"] == "length",
                    }) + "\n")
            summary_rows.append(row_summary)

    # Key paired comparisons
    pairs_to_test = [
        ("c1_errwin256", "c1_errwin"),
        ("c1_errwin", "c1_randwin"),
        ("c1_errwin256", "c1_randwin256"),
        ("c1_errwin256", "c0_all"),
        ("n1_cfflip", "n1_cfnoflip"),
        ("n1_cfflip", "base_qwen3-0.6b"),
        ("errwinmix256_r32_e3", "c0mix_r32_e3"),
    ]
    paired_tests = []
    for a_name, b_name in pairs_to_test:
        if a_name not in all_models or b_name not in all_models:
            continue
        rec = {"model_a": a_name, "model_b": b_name, "by_ds": {}}
        for ds in datasets:
            keys = sorted(k for k in all_models[a_name] if k[0] == ds and k in all_models[b_name])
            a_arr = np.array([int(all_models[a_name][k]["correct"]) for k in keys])
            b_arr = np.array([int(all_models[b_name][k]["correct"]) for k in keys])
            a_only = int(((a_arr == 1) & (b_arr == 0)).sum())
            b_only = int(((a_arr == 0) & (b_arr == 1)).sum())
            diff, lo, hi = bootstrap_diff_ci(a_arr, b_arr, n_boot=5000, seed=0)
            rec["by_ds"][ds] = {
                "n": len(keys),
                "acc_a": round(float(a_arr.mean()), 4),
                "acc_b": round(float(b_arr.mean()), 4),
                "delta_a_minus_b": round(diff, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "a_only": a_only,
                "b_only": b_only,
                "mcnemar_p": round(exact_mcnemar_p(b_only, a_only), 6),
            }
        paired_tests.append(rec)

    # Print concise table for GSM8K
    print(f"{'Model':22s} | {'GSM8K':>6s} | {'C->I':>4s} | {'I->C':>4s} | {'Reg%':>5s} | {'Rep%':>5s} | {'FixFlip':>7s} | {'Keep%':>6s}")
    for r in summary_rows:
        g = r["by_ds"]["gsm8k"]
        fe = r["fork_eval"] or {}
        ff = f"{fe['fix_flip']*100:.1f}%" if "fix_flip" in fe else "  -- "
        ka = f"{fe['keep_agree']*100:.1f}%" if "keep_agree" in fe else "  -- "
        print(
            f"{r['model']:22s} | {g['acc']*100:5.1f}% | {g['C_to_I']:4d} | {g['I_to_C']:4d} | "
            f"{g['regression_rate_given_base_correct']*100:4.1f}% | {g['repair_rate_given_base_wrong']*100:4.1f}% | {ff:>7s} | {ka:>6s}"
        )

    wall_s = round(time.time() - t0, 2)
    (OUT_DIR / "config.json").write_text(json.dumps({
        "experiment_id": "E3_repair_paradox",
        "run_id": "e3_existing_students",
        "n_bootstrap": 5000,
        "seed": 0,
        "models": sorted(all_models.keys()),
    }, indent=2))
    (OUT_DIR / "metrics.json").write_text(json.dumps({"models": summary_rows, "paired_tests": paired_tests}, indent=2))
    (OUT_DIR / "paired_tests.json").write_text(json.dumps(paired_tests, indent=2))
    (OUT_DIR / "compute.json").write_text(json.dumps({
        "accelerator_type": "CPU",
        "num_gpus": 0,
        "wall_clock_seconds": wall_s,
        "gpu_hours": 0.0,
        "training_tokens_processed": 0,
        "supervised_target_tokens": 0,
        "teacher_scoring_cost": 0,
        "counterfactual_generation_cost": 0,
        "evaluation_cost_seconds": wall_s,
        "peak_memory_gb": None,
        "optimizer_steps": 0,
    }, indent=2))
    (OUT_DIR / "environment.json").write_text(json.dumps({
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }, indent=2))
    (OUT_DIR / "training_log.jsonl").write_text("")
    (OUT_DIR / "predictions.jsonl").write_text("")
    (OUT_DIR / "stdout.log").write_text("Completed offline E3 analysis.\n")
    (OUT_DIR / "stderr.log").write_text("")
    (OUT_DIR / "run_manifest.json").write_text(json.dumps({
        "experiment_id": "E3_repair_paradox",
        "run_id": "e3_existing_students",
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": sorted(p.name for p in OUT_DIR.iterdir()),
    }, indent=2))


if __name__ == "__main__":
    main()
