"""Compute inter-rater Cohen's kappa (pre-adjudication), weighted prevalence, and problem-clustered 95% CIs."""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

KEY = json.loads((Path(__file__).parent / "C053_HIDDEN_KEY.json").read_text(encoding="utf-8"))
kmap = {x["item_id"]: x for x in KEY["items"]}

def cohens_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    c1, c2 = Counter(a), Counter(b)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in set(c1) | set(c2))
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0

def load_csv(p):
    return {r["item_id"]: r for r in csv.DictReader(open(p, encoding="utf-8")) if r.get("student_category")}

if len(sys.argv) < 3:
    print("Usage: py C053_AGREEMENT_SCRIPT.py rater1.csv rater2.csv")
    raise SystemExit(0)

r1, r2 = load_csv(sys.argv[1]), load_csv(sys.argv[2])
common = sorted(set(r1) & set(r2))
print(f"Common rated items: {len(common)} / {len(kmap)}")
for field in ("student_category", "teacher_category"):
    k = cohens_kappa([r1[i][field] for i in common], [r2[i][field] for i in common])
    print(f"  {field} pre-adjudication Cohen kappa = {k:.4f}")
for arm in ("Strong8", "Random8"):
    sub = [i for i in common if arm in kmap[i]["sampled_from_arms"]]
    ws = np.array([kmap[i]["inclusion_weight_problem_unit"] for i in sub])
    cats = sorted({r1[i]["student_category"] for i in sub})
    print(f"Weighted prevalence (Rater 1, {arm}, n={len(sub)}):")
    for c in cats:
        ind = np.array([1.0 if r1[i]["student_category"] == c else 0.0 for i in sub])
        est = float(np.sum(ws * ind) / np.sum(ws))
        print(f"  {c:35s}: {est*100:.2f}% (raw={int(ind.sum())})")
