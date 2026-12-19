"""E9 Mechanistic Controls (CPU): Disagreement token categorization & repair/consequence breakdown
on E2's 4,747 clean engine-matched counterfactual pairs.

Categories (per Section 12):
  - numbers
  - arithmetic_operators
  - math_expressions
  - reasoning_connectives
  - natural_language
  - formatting
  - final_answers
"""
import json
import platform
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("D:/Research")
E2_DIR = ROOT / "results" / "icml_v2" / "E2_consequence_horizon" / "e2_qwen3_06b_clean_v2" / "runs" / "e2_qwen3_06b_clean_v1"
OUT_DIR = ROOT / "results" / "icml_v2" / "E9_mechanistic_controls" / "e9_token_categories_qwen06b"

CONNECTIVES = {
    "so", "therefore", "thus", "hence", "then", "next", "now", "first", "second", "third",
    "finally", "however", "but", "since", "because", "if", "let", "to", "find", "total",
    "remaining", "left", "each", "per", "altogether", "combined", "step",
}


def categorize_token(tok_str, prefix_tail=""):
    s = tok_str.strip()
    low = s.lower()
    if not s or all(c in "\n\r\t " for c in tok_str) or s in (".", ",", ":", ";", "(", ")", "[", "]", "{", "}", "**", "-", "•"):
        return "formatting"
    if "boxed" in low or "####" in s or "boxed{" in prefix_tail[-12:].lower():
        return "final_answers"
    if re.fullmatch(r"-?\d+(?:\.\d+)?%?", s):
        return "numbers"
    if re.fullmatch(r"[+\-*/=×÷<>≤≥^]+", s) or low in ("plus", "minus", "times", "divided", "equals"):
        return "arithmetic_operators"
    if any(ch in s for ch in "+-*/=×÷\\$%^") or re.search(r"\d", s):
        return "math_expressions"
    if low in CONNECTIVES:
        return "reasoning_connectives"
    return "natural_language"


def load_decoder():
    cache = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
    tj = next(cache.rglob("tokenizer.json"))
    data = json.loads(tj.read_text(encoding="utf-8"))
    id2tok = {v: k for k, v in data["model"]["vocab"].items()}
    for a in data.get("added_tokens", []):
        id2tok[a["id"]] = a["content"]

    def decode(ids):
        # Byte-level BPE clean decode for Qwen2/3 ('Ġ' -> ' ', 'Ċ' -> '\n')
        return "".join(id2tok.get(i, "") for i in ids).replace("Ġ", " ").replace("Ċ", "\n")

    return decode


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    decode = load_decoder()

    pairs = [json.loads(l) for l in (E2_DIR / "counterfactual_pairs.jsonl").open(encoding="utf-8")]
    by_cat_orig = defaultdict(list)
    by_cat_sub = defaultdict(list)
    annotated = []

    for p in pairs:
        pre_txt = decode(p["gen_prefix_ids"][-10:])
        o_str = decode([p["original_token_id"]])
        s_str = decode([p["substituted_token_id"]])
        cat_o = categorize_token(o_str, pre_txt)
        cat_s = categorize_token(s_str, pre_txt)
        by_cat_orig[cat_o].append(p)
        by_cat_sub[cat_s].append(p)
        annotated.append({
            "pair_idx": p["pair_idx"],
            "problem_id": p["problem_id"],
            "split": p["split"],
            "position": p["position"],
            "orig_token": o_str,
            "sub_token": s_str,
            "cat_orig": cat_o,
            "cat_sub": cat_s,
            "repaired": bool(p["repaired"]),
            "damaged": bool(p["damaged"]),
            "student_entropy": p.get("student_entropy"),
            "teacher_probability": p.get("teacher_probability"),
        })

    def summarize(group_dict):
        out = {}
        for cat in sorted(group_dict.keys()):
            ps = group_dict[cat]
            rep = np.array([int(x["repaired"]) for x in ps])
            dmg = np.array([int(x["damaged"]) for x in ps])
            ent = np.array([float(x.get("student_entropy") or 0.0) for x in ps])
            pos = np.array([int(x["position"]) for x in ps])
            out[cat] = {
                "n": len(ps),
                "share": round(len(ps) / len(pairs), 4),
                "repair_rate": round(float(rep.mean()), 4),
                "damage_rate": round(float(dmg.mean()), 4),
                "mean_entropy": round(float(ent.mean()), 4),
                "median_pos": float(np.median(pos)),
            }
        return out

    summ_orig = summarize(by_cat_orig)
    summ_sub = summarize(by_cat_sub)

    print("=== E9 Token Category Breakdown (by Original Student Token) ===")
    print(f"{'Category':22s} | {'N':>5s} | {'Share':>6s} | {'Repair%':>7s} | {'Dmg%':>5s} | {'Ent':>5s} | {'MedPos':>6s}")
    for cat, d in sorted(summ_orig.items(), key=lambda kv: -kv[1]["repair_rate"]):
        print(f"{cat:22s} | {d['n']:5d} | {d['share']*100:5.1f}% | {d['repair_rate']*100:6.2f}% | {d['damage_rate']*100:4.2f}% | {d['mean_entropy']:5.2f} | {d['median_pos']:6.1f}")

    print("\n=== E9 Token Category Breakdown (by Teacher Substituted Token) ===")
    for cat, d in sorted(summ_sub.items(), key=lambda kv: -kv[1]["repair_rate"]):
        print(f"{cat:22s} | {d['n']:5d} | {d['share']*100:5.1f}% | {d['repair_rate']*100:6.2f}% | {d['damage_rate']*100:4.2f}% | {d['mean_entropy']:5.2f} | {d['median_pos']:6.1f}")

    wall_s = round(time.time() - t0, 2)
    with (OUT_DIR / "categorized_pairs.jsonl").open("w", encoding="utf-8") as f:
        for r in annotated:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT_DIR / "config.json").write_text(json.dumps({"experiment_id": "E9_mechanistic_controls", "run_id": "e9_token_categories_qwen06b", "n_pairs": len(pairs)}, indent=2))
    (OUT_DIR / "metrics.json").write_text(json.dumps({"by_orig_token": summ_orig, "by_sub_token": summ_sub}, indent=2))
    (OUT_DIR / "compute.json").write_text(json.dumps({"accelerator_type": "CPU", "num_gpus": 0, "wall_clock_seconds": wall_s, "gpu_hours": 0.0}, indent=2))
    (OUT_DIR / "environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform()}, indent=2))
    (OUT_DIR / "training_log.jsonl").write_text("")
    (OUT_DIR / "predictions.jsonl").write_text("")
    (OUT_DIR / "stdout.log").write_text("Completed E9 token category analysis.\n")
    (OUT_DIR / "stderr.log").write_text("")
    (OUT_DIR / "run_manifest.json").write_text(json.dumps({"files": sorted(p.name for p in OUT_DIR.iterdir())}, indent=2))


if __name__ == "__main__":
    main()
