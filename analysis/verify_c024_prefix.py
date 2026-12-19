"""
C024 — Prefix Conditioning & Reasoning Continuity Verification & Mechanism Audit
Computes all required metrics from raw C024 predictions:
  - Final accuracy by cohort (gsm, chain by depth 1/3/6/9) and condition (D, E, omit, equiv)
  - Primary contrast: (D - E) difference between kl_prop and sparse in Seeds 1 & 2 (paired bootstrap)
  - D - omit (correct-prefix benefit), E - omit (incorrect-prefix damage), equiv - D (reformulation)
  - Intermediate-result reuse, earlier-quantity reuse, repetition loops, truncation, mean length
  - Blinded 60-item qualitative verification sample + separate answer key
"""
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # exact two-sided binomial p-value
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


def paired_boot(diff_arr, n_boot=5000, seed=42):
    arr = np.asarray(diff_arr, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean() * 100.0), [float(np.percentile(means, 2.5) * 100.0), float(np.percentile(means, 97.5) * 100.0)]


def has_loop(text: str) -> bool:
    if len(text) < 120:
        return False
    tail = text[-240:]
    for k in (15, 25, 40):
        if len(tail) >= 3 * k:
            seg = tail[-k:]
            if tail.count(seg) >= 3:
                return True
    return False


def num_mentioned(text: str, val: int) -> bool:
    return bool(re.search(rf"(?<!\d){re.escape(str(val))}(?!\d)", text))


def earlier_nums(question: str, true_val: int, wrong_val: int):
    nums = [int(x) for x in re.findall(r"(?<!\d)\d+(?!\d)", question)]
    return [n for n in set(nums) if n != true_val and n != wrong_val]


def main():
    base = Path(r"D:\Research\results\icml_v3\C024_prefix_continuity\w3_56_prefix_s0")
    pred_dir = base / "predictions"

    # 1. Run wave3/score.py cleanly into UTF-8 paired.json
    res = subprocess.check_output([sys.executable, r"D:\Research\wave3\score.py", str(base)])
    (base / "paired.json").write_bytes(res)

    models = [
        "e5_kl_prop_s1", "e5_sparse_topkl_s1",
        "e5_kl_prop_s2", "e5_sparse_topkl_s2",
        "e1a_error_32_s1", "e1a_error_256_s1",
        "c006_cov_0pct_s0", "c006_cov_50pct_s0",
    ]

    data = {}
    for m in models:
        rows = [json.loads(l) for l in (pred_dir / f"{m}.jsonl").open(encoding="utf-8")]
        # Index by (cohort, cond, problem_id)
        idx = {(r["cohort"], r["cond"], r["problem_id"]): r for r in rows}
        data[m] = idx
        assert len(rows) == (587 + 192) * 4, f"Row count mismatch for {m}: {len(rows)}"
        assert "gen_token_ids" in rows[0] and "prompt_token_ids" in rows[0], "Missing raw token IDs"

    gsm_ids = sorted({pid for (coh, cond, pid) in data[models[0]] if coh == "gsm" and cond == "D"})
    chain_ids = sorted({pid for (coh, cond, pid) in data[models[0]] if coh == "chain" and cond == "D"})
    assert len(gsm_ids) == 587 and len(chain_ids) == 192

    summary = {"models": {}, "primary_contrasts": {}, "chain_by_depth": {}, "mechanisms": {}}

    for m in models:
        ms = {}
        for coh, pids in [("gsm", gsm_ids), ("chain", chain_ids)]:
            ms[coh] = {}
            for cond in ("D", "E", "omit", "equiv"):
                rs = [data[m][(coh, cond, pid)] for pid in pids]
                acc = sum(r["correct"] for r in rs) / len(rs) * 100.0
                trunc = sum(r["truncated"] for r in rs)
                loops = sum(has_loop(r["suffix_text"]) for r in rs)
                mlen = sum(r["suffix_len"] for r in rs) / len(rs)
                # Numerical propagation proxies
                if cond in ("D", "equiv"):
                    reuse = sum(num_mentioned(r["suffix_text"], r["true_value"]) for r in rs) / len(rs) * 100.0
                elif cond == "E":
                    reuse = sum(num_mentioned(r["suffix_text"], r["wrong_value"]) for r in rs) / len(rs) * 100.0
                else:
                    reuse = sum(num_mentioned(r["suffix_text"], r["true_value"]) for r in rs) / len(rs) * 100.0
                recomp_true_on_E = (
                    sum(num_mentioned(r["suffix_text"], r["true_value"]) for r in rs) / len(rs) * 100.0
                    if cond == "E" else None
                )
                prior_reuse = sum(
                    any(num_mentioned(r["suffix_text"], en) for en in earlier_nums(r["question"], r["true_value"], r["wrong_value"]))
                    for r in rs
                ) / len(rs) * 100.0
                ms[coh][cond] = {
                    "n": len(rs),
                    "acc_pp": round(acc, 2),
                    "truncated": trunc,
                    "loops": loops,
                    "mean_suffix_tok": round(mlen, 1),
                    "supplied_val_mention_pct": round(reuse, 2),
                    "true_val_recomputed_on_E_pct": round(recomp_true_on_E, 2) if recomp_true_on_E is not None else None,
                    "earlier_qty_mention_pct": round(prior_reuse, 2),
                }
            # Derived contrasts within model
            ms[coh]["D_minus_E_pp"] = round(ms[coh]["D"]["acc_pp"] - ms[coh]["E"]["acc_pp"], 2)
            ms[coh]["D_minus_omit_pp"] = round(ms[coh]["D"]["acc_pp"] - ms[coh]["omit"]["acc_pp"], 2)
            ms[coh]["E_minus_omit_pp"] = round(ms[coh]["E"]["acc_pp"] - ms[coh]["omit"]["acc_pp"], 2)
            ms[coh]["equiv_minus_D_pp"] = round(ms[coh]["equiv"]["acc_pp"] - ms[coh]["D"]["acc_pp"], 2)
        summary["models"][m] = ms

        # Chain by depth
        by_d = {}
        for depth in (1, 3, 6, 9):
            dpids = [pid for pid in chain_ids if data[m][("chain", "D", pid)]["depth"] == depth]
            by_d[str(depth)] = {
                cond: round(sum(data[m][("chain", cond, pid)]["correct"] for pid in dpids) / len(dpids) * 100.0, 2)
                for cond in ("D", "E", "omit", "equiv")
            }
        summary["chain_by_depth"][m] = by_d

    # Primary & secondary paired contrasts
    pairs = [
        ("e5_kl_prop_s1", "e5_sparse_topkl_s1", "E5_s1_prop_vs_sparse"),
        ("e5_kl_prop_s2", "e5_sparse_topkl_s2", "E5_s2_prop_vs_sparse"),
        ("e1a_error_256_s1", "e1a_error_32_s1", "E1A_s1_256_vs_32"),
        ("c006_cov_50pct_s0", "c006_cov_0pct_s0", "Cov_s0_50_vs_0"),
    ]
    for ma, mb, label in pairs:
        summary["primary_contrasts"][label] = {}
        for coh, pids in [("gsm", gsm_ids), ("chain", chain_ids)]:
            # D - E difference
            de_diff = [
                (int(data[ma][(coh, "D", pid)]["correct"]) - int(data[ma][(coh, "E", pid)]["correct"]))
                - (int(data[mb][(coh, "D", pid)]["correct"]) - int(data[mb][(coh, "E", pid)]["correct"]))
                for pid in pids
            ]
            m_de, ci_de = paired_boot(de_diff)
            # D, E, omit, equiv individual paired diffs
            cond_res = {}
            for cond in ("D", "E", "omit", "equiv"):
                da = [int(data[ma][(coh, cond, pid)]["correct"]) for pid in pids]
                db = [int(data[mb][(coh, cond, pid)]["correct"]) for pid in pids]
                b = sum(1 for x, y in zip(da, db) if x == 1 and y == 0)
                c = sum(1 for x, y in zip(da, db) if x == 0 and y == 1)
                dm, dci = paired_boot([x - y for x, y in zip(da, db)])
                cond_res[cond] = {"delta_pp": round(dm, 2), "ci95": [round(dci[0], 2), round(dci[1], 2)],
                                  "wins": b, "losses": c, "mcnemar_p": mcnemar_exact(b, c)}
            summary["primary_contrasts"][label][coh] = {
                "D_minus_E_diff_pp": round(m_de, 2),
                "D_minus_E_ci95": [round(ci_de[0], 2), round(ci_de[1], 2)],
                "by_cond": cond_res,
            }

    # Pooled E5 s1+s2 paired bootstrap (resampling GSM problem IDs jointly across seeds!)
    pooled_de = []
    for pid in gsm_ids:
        v1 = ((int(data["e5_kl_prop_s1"][("gsm", "D", pid)]["correct"]) - int(data["e5_kl_prop_s1"][("gsm", "E", pid)]["correct"]))
              - (int(data["e5_sparse_topkl_s1"][("gsm", "D", pid)]["correct"]) - int(data["e5_sparse_topkl_s1"][("gsm", "E", pid)]["correct"])))
        v2 = ((int(data["e5_kl_prop_s2"][("gsm", "D", pid)]["correct"]) - int(data["e5_kl_prop_s2"][("gsm", "E", pid)]["correct"]))
              - (int(data["e5_sparse_topkl_s2"][("gsm", "D", pid)]["correct"]) - int(data["e5_sparse_topkl_s2"][("gsm", "E", pid)]["correct"])))
        pooled_de.append(0.5 * (v1 + v2))
    pm, pci = paired_boot(pooled_de)
    summary["primary_contrasts"]["E5_pooled_s1s2_gsm_D_minus_E"] = {
        "delta_pp": round(pm, 2), "ci95": [round(pci[0], 2), round(pci[1], 2)], "n_questions": len(gsm_ids)
    }

    # Create blinded qualitative verification sample (60 discordant GSM cases across D & E, s1)
    rng = random.Random(20261216)
    cands = []
    for cond in ("D", "E"):
        for pid in gsm_ids:
            ra = data["e5_kl_prop_s1"][("gsm", cond, pid)]
            rb = data["e5_sparse_topkl_s1"][("gsm", cond, pid)]
            if ra["correct"] != rb["correct"]:
                cands.append((cond, pid, ra, rb))
    rng.shuffle(cands)
    sel = cands[:60]
    blinded, key = [], []
    for idx_i, (cond, pid, ra, rb) in enumerate(sel):
        swap = rng.random() < 0.5
        a_r, b_r = (rb, ra) if swap else (ra, rb)
        blinded.append({
            "item_id": f"blind-{idx_i:02d}", "cond": cond, "problem_id": pid,
            "question": ra["question"], "prefix": ra["prefix"],
            "true_value": ra["true_value"], "wrong_value": ra["wrong_value"], "gold": ra["gold"],
            "continuation_A": a_r["suffix_text"], "continuation_B": b_r["suffix_text"],
        })
        key.append({
            "item_id": f"blind-{idx_i:02d}", "cond": cond, "problem_id": pid,
            "model_A": a_r["model"], "correct_A": a_r["correct"],
            "model_B": b_r["model"], "correct_B": b_r["correct"],
        })
    with (base / "blinded_qualitative_sample_60.jsonl").open("w", encoding="utf-8") as f:
        for row in blinded:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (base / "blinded_qualitative_key_60.jsonl").open("w", encoding="utf-8") as f:
        for row in key:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (base / "c024_verified_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== C024 PRIMARY CONTRASTS (GSM, n=587) ===")
    for k, v in summary["primary_contrasts"].items():
        if "gsm" in v:
            g = v["gsm"]
            print(f"{k:24s} D-E diff = {g['D_minus_E_diff_pp']:+6.2f} pp {g['D_minus_E_ci95']} | D={g['by_cond']['D']['delta_pp']:+5.2f} E={g['by_cond']['E']['delta_pp']:+5.2f} omit={g['by_cond']['omit']['delta_pp']:+5.2f} equiv={g['by_cond']['equiv']['delta_pp']:+5.2f}")
        else:
            print(f"{k:24s} D-E diff = {v['delta_pp']:+6.2f} pp {v['ci95']}")
    print("\n=== MECHANISM PROXIES ON GSM (D vs E) ===")
    for m in models:
        gd = summary["models"][m]["gsm"]["D"]
        ge = summary["models"][m]["gsm"]["E"]
        go = summary["models"][m]["gsm"]["omit"]
        gq = summary["models"][m]["gsm"]["equiv"]
        print(f"{m:20s} D={gd['acc_pp']:5.2f} E={ge['acc_pp']:5.2f} omit={go['acc_pp']:5.2f} equiv={gq['acc_pp']:5.2f} | sup_D={gd['supplied_val_mention_pct']:5.1f}% sup_E={ge['supplied_val_mention_pct']:5.1f}% recomp_E={ge['true_val_recomputed_on_E_pct']:5.1f}% prior_E={ge['earlier_qty_mention_pct']:5.1f}% loops_D={gd['loops']}")


if __name__ == "__main__":
    main()
