"""CPU Mask & Collapse Audit for E5 (Priority 2 prereq, 2026-12-14).

Audits all 6 E5 arms on exact training masks (2,013 eligible split-A failed rollouts)
and on GSM8K test predictions (1,319 problems) to check whether sparse_topkl's
-21.07 pp collapse is caused by masking/coverage/truncation/grading/output-length bugs
or genuine behavioral regression.
"""
import json
import math
import re
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\Research\kaggle\18_e5_cgd")
import e5_cgd as E5

ROLL_DIR = Path(r"D:\Research\results\scoring\rollouts")
E5_OUT = Path(r"D:\Research\results\icml_v2\E5_consequence_distillation\e5_learned_cgd_s0\students")
BASE_PRED = Path(r"D:\Research\results\icml_v2\E6_adaptive_inference\e6_adaptive_s0\e6\base_06b_greedy.jsonl")
OUT_JSON = Path(r"D:\Research\results\icml_v2\audit_2026_12_14\e5_mask_audit.json")


def load_id_to_token():
    # Pure-Python tokenizer.json reader (avoids transformers import issues on local CPU)
    cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-0.6B" / "snapshots"
    tok_json = next(cache.rglob("tokenizer.json"))
    data = json.loads(tok_json.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    id2tok = {int(v): k for k, v in vocab.items()}
    for item in data.get("added_tokens", []):
        id2tok[int(item["id"])] = item["content"]
    return id2tok


def classify_token(tok_str):
    # Clean GPT-2/BPE byte markers
    s = tok_str.replace("Ġ", " ").replace("Ċ", "\n")
    if not s.strip() or all(c in " \t\r\n.,:;!?()[]{}\"'`~*_-#\\" for c in s):
        return "formatting"
    if re.search(r"\d", s):
        return "number"
    return "other"


def run_stats(mask):
    pos = np.flatnonzero(mask)
    if len(pos) == 0:
        return 0, 0.0, 0.0
    breaks = np.where(np.diff(pos) > 1)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, len(pos)]
    lens = ends - starts
    return len(lens), float(lens.mean()), float((lens == 1).mean())


def load_gsm8k_preds(path):
    out = {}
    for l in Path(path).open(encoding="utf-8"):
        r = json.loads(l)
        ds = r.get("ds") or r.get("dataset")
        if ds != "gsm8k":
            continue
        pid = str(r.get("id") or r.get("problem_id"))
        out[pid] = r
    return out


def has_repetition_loop(text):
    # Detect 4+ consecutive repeats of any 15+ char substring near end
    tail = text[-400:]
    return bool(re.search(r"(.{15,80})\1{3,}", tail, flags=re.DOTALL))


def main():
    rows = [json.loads(l) for l in (ROLL_DIR / "student.jsonl").open(encoding="utf-8")]
    off = np.load(ROLL_DIR / "student_lp.npz")["offsets"]
    t = np.load(ROLL_DIR / "teacher_lp.npz")
    tok_lp = t["tok_lp"].astype(np.float32)
    top_lps = t["top_lps"].astype(np.float32)
    id2tok = load_id_to_token()

    elig = E5.get_eligible(rows, off, tok_lp)
    base_preds = load_gsm8k_preds(BASE_PRED)
    assert len(base_preds) == 1319

    arms = ["fixed_64", "random_alloc", "kl_prop", "heuristic_disagreement_persistence", "cgd_learned_cf", "sparse_topkl"]
    report = {"n_eligible_rollouts": len(elig), "n_eligible_problems": len({rows[i]["id"] for i, *_ in elig}), "arms": {}}

    for arm in arms:
        items, _ = E5.build_arm_masks(rows, off, tok_lp, arm, seed=0, top_lps=top_lps)
        n_rollouts_cov = 0
        prob_cov = set()
        per_ex_labels = []
        nlls = []
        rel_pos = []
        n_runs_list, mean_rl_list, iso_frac_list = [], [], []
        fmt_cnt, num_cnt, boxed_near_cnt, tot_tok = 0, 0, 0, 0

        for i, m in items:
            c = int(m.sum())
            per_ex_labels.append(c)
            if c > 0:
                n_rollouts_cov += 1
                prob_cov.add(rows[i]["id"])
                a, b = int(off[i]), int(off[i + 1])
                L = b - a
                ps = np.flatnonzero(m)
                nlls.append(-tok_lp[a + ps])
                rel_pos.append(ps / max(L, 1))
                nr, mrl, isof = run_stats(m)
                n_runs_list.append(nr)
                mean_rl_list.append(mrl)
                iso_frac_list.append(isof)

                gids = rows[i]["gen_ids"]
                # Check final-answer region (last 10% of sequence or inside \boxed)
                tail_start = int(0.9 * L)
                for p in ps:
                    tot_tok += 1
                    if p >= tail_start:
                        boxed_near_cnt += 1
                    cat = classify_token(id2tok.get(int(gids[p]), ""))
                    if cat == "formatting":
                        fmt_cnt += 1
                    elif cat == "number":
                        num_cnt += 1

        all_nll = np.concatenate(nlls)
        all_rel = np.concatenate(rel_pos)
        per_ex_arr = np.array(per_ex_labels)

        # Eval diagnostics on GSM8K
        ep = load_gsm8k_preds(E5_OUT / f"e5_{arm}_s0.jsonl")
        assert len(ep) == 1319
        cc = ci = ic = ii = 0
        lens, trunc, no_boxed, loops = [], 0, 0, 0
        ci_trunc, ci_no_boxed, ci_loops = 0, 0, 0
        for pid, r in ep.items():
            b_ok = bool(base_preds[pid]["correct"])
            m_ok = bool(r["correct"])
            txt = r.get("output", "")
            nt = int(r.get("n_tokens", 0))
            is_tr = (r.get("finish") == "length")
            is_nb = ("\\boxed" not in txt)
            is_lp = has_repetition_loop(txt)
            lens.append(nt)
            trunc += int(is_tr)
            no_boxed += int(is_nb)
            loops += int(is_lp)
            if b_ok and m_ok:
                cc += 1
            elif b_ok and not m_ok:
                ci += 1
                ci_trunc += int(is_tr)
                ci_no_boxed += int(is_nb)
                ci_loops += int(is_lp)
            elif not b_ok and m_ok:
                ic += 1
            else:
                ii += 1

        # Read training log for val agree & steps
        tlog = json.loads((E5_OUT.parent / "adapters" / f"e5_{arm}_s0" / "train_log.json").read_text())

        report["arms"][arm] = {
            "mask_audit": {
                "total_supervised_labels": int(per_ex_arr.sum()),
                "rollouts_with_labels": n_rollouts_cov,
                "rollout_coverage_frac": round(n_rollouts_cov / len(elig), 4),
                "unique_problems_covered": len(prob_cov),
                "labels_per_rollout": {
                    "min": int(per_ex_arr.min()),
                    "p10": float(np.percentile(per_ex_arr, 10)),
                    "median": float(np.median(per_ex_arr)),
                    "mean": round(float(per_ex_arr.mean()), 2),
                    "p90": float(np.percentile(per_ex_arr, 90)),
                    "max": int(per_ex_arr.max()),
                },
                "teacher_nll": {
                    "mean": round(float(all_nll.mean()), 4),
                    "p10": round(float(np.percentile(all_nll, 10)), 4),
                    "p50": round(float(np.percentile(all_nll, 50)), 4),
                    "p90": round(float(np.percentile(all_nll, 90)), 4),
                },
                "relative_position": {
                    "mean": round(float(all_rel.mean()), 4),
                    "median": round(float(np.median(all_rel)), 4),
                },
                "contiguity": {
                    "mean_runs_per_covered_rollout": round(float(np.mean(n_runs_list)), 2),
                    "mean_run_length": round(float(np.mean(mean_rl_list)), 2),
                    "frac_runs_length_1": round(float(np.mean(iso_frac_list)), 4),
                },
                "token_composition": {
                    "formatting_frac": round(fmt_cnt / tot_tok, 4),
                    "number_frac": round(num_cnt / tot_tok, 4),
                    "last_10pct_final_region_frac": round(boxed_near_cnt / tot_tok, 4),
                },
                "optimizer_steps": tlog["steps"],
                "final_val_kd": round(tlog["val"][-1]["kd"], 4),
                "final_val_top1_agree": round(tlog["val"][-1]["top1_agree"], 4),
            },
            "eval_gsm8k_audit": {
                "acc": round((cc + ic) / 1319, 4),
                "C_to_C": cc, "C_to_I": ci, "I_to_C": ic, "I_to_I": ii,
                "retention_of_base_correct": round(cc / (cc + ci), 4),
                "mean_tokens": round(float(np.mean(lens)), 1),
                "median_tokens": float(np.median(lens)),
                "p90_tokens": float(np.percentile(lens, 90)),
                "truncated_count": trunc,
                "no_boxed_count": no_boxed,
                "repetition_loop_count": loops,
                "among_C_to_I_regressions": {
                    "truncated": ci_trunc,
                    "no_boxed": ci_no_boxed,
                    "repetition_loops": ci_loops,
                },
            },
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved audit to {OUT_JSON}\n")
    print(f"{'Arm':34s} | {'CovRoll':7s} | {'MeanNLL':7s} | {'RelPos':6s} | {'Runs':5s} | {'RunLen':6s} | {'Fmt%':5s} | {'Acc%':6s} | {'C->I':4s} | {'Trunc':5s} | {'NoBox':5s} | {'Loops':5s} | {'MeanTok':7s}")
    print("-" * 145)
    for arm in arms:
        m = report["arms"][arm]["mask_audit"]
        e = report["arms"][arm]["eval_gsm8k_audit"]
        print(f"{arm:34s} | {m['rollouts_with_labels']:7d} | {m['teacher_nll']['mean']:7.3f} | {m['relative_position']['mean']:6.3f} | {m['contiguity']['mean_runs_per_covered_rollout']:5.1f} | {m['contiguity']['mean_run_length']:6.1f} | {m['token_composition']['formatting_frac']*100:5.1f} | {e['acc']*100:6.2f} | {e['C_to_I']:4d} | {e['truncated_count']:5d} | {e['no_boxed_count']:5d} | {e['repetition_loop_count']:5d} | {e['mean_tokens']:7.1f}")


if __name__ == "__main__":
    main()
