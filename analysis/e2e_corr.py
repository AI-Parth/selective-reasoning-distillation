"""Across students: does fork repair or val agreement predict end-to-end accuracy?"""
import json
from scipy.stats import spearmanr, pearsonr
ev = json.load(open("results/students/fork_eval.json"))
e2e = json.load(open("results/students_eval/students/summary.json"))["results"]
import os
if os.path.exists("results/students_eval2/students/summary.json"):
    e2e.update(json.load(open("results/students_eval2/students/summary.json"))["results"])
if os.path.exists("results/students_eval3/students/summary.json"):
    e2e.update(json.load(open("results/students_eval3/students/summary.json"))["results"])
if os.path.exists("results/students/c0mix_r32_e3/fork_eval_fp16.json"):
    ev["c0mix_r32_e3"] = json.load(open("results/students/c0mix_r32_e3/fork_eval_fp16.json"))["c0mix_r32_e3"]
if os.path.exists("results/d1/analysis.json"):  # D1 greedy for its adapter (same vLLM protocol)
    A = json.load(open("results/d1/analysis.json")); g = A["configs"]["greedy"]
    e2e.setdefault(A["adapter"], {ds: g[ds] for ds in ("gsm8k", "math500_l1-3") if ds in g})
rows = []
for k, r in e2e.items():
    key = "base" if k.startswith("base") else k
    tl = f"results/students/{k}/train_log.json"
    try:
        val = json.load(open(tl))["val"][-1]["top1_agree"]
    except Exception:
        val = 0.891 if key == "base" else None
    fx = ev.get(key, {}).get("fix_flip")
    rows.append((k, fx, val, r["gsm8k"]["acc"], r["math500_l1-3"]["acc"]))
    print(k, fx, val, r["gsm8k"]["acc"], r["math500_l1-3"]["acc"])
out = {}
for name, idx in (("fix_flip", 1), ("val_agree", 2)):
    sub = [r for r in rows if r[idx] is not None and not r[0].startswith("base")]
    x = [r[idx] for r in sub]
    for ds, j in (("gsm8k", 3), ("math", 4)):
        y = [r[j] for r in sub]
        out[f"{name}~{ds}"] = {"n": len(sub), "spearman": spearmanr(x, y)[0], "pearson": pearsonr(x, y)[0]}
print(json.dumps(out, indent=1))
json.dump(out, open("results/students_eval/e2e_corr.json", "w"), indent=1)
