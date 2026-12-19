"""D1 analysis: best student x test-time compute. Paired exact McNemar tests on the same test items.
Usage: python analysis/d1_analyze.py [results/d1/students-or-root]
Reads results.json + base_test.json (written by kaggle/07_d1/d1.py) and compares against 06 greedy students and
the local 1.7B NF4 run."""
import json, os, sys, glob
from scipy.stats import binomtest

root = sys.argv[1] if len(sys.argv) > 1 else "results/d1"
def find(name):
    hits = glob.glob(f"{root}/**/{name}", recursive=True)
    assert hits, f"{name} not found under {root}"
    return hits[0]

R = json.load(open(find("results.json"), encoding="utf-8"))
base = json.load(open(find("base_test.json"), encoding="utf-8"))
keys = [(r["ds"], r["id"]) for r in base]
D1 = {name: dict(zip(keys, map(bool, v))) for name, v in R["items"].items()}

def load_jsonl(path):
    return {(r["ds"], r.get("id", r.get("question"))): bool(r["correct"])
            for r in map(json.loads, open(path, encoding="utf-8"))}
ext = {}
for n in ("c0_all", "base_qwen3-0.6b", "c1_errwin256"):
    for d in ("results/students_eval/students", "results/students_eval2/students"):
        p = f"{d}/{n}.jsonl"
        if os.path.exists(p):
            ext[n] = load_jsonl(p); break
for m in ("qwen3-1.7b", "qwen3-4b", "qwen3-8b"):
    if os.path.exists(f"results/baselines/results/{m}.jsonl"):
        ext[m] = load_jsonl(f"results/baselines/results/{m}.jsonl")
if os.path.exists("results/quant_local/qwen3-1.7b-nf4.jsonl"):
    ext["qwen3-1.7b-nf4"] = load_jsonl("results/quant_local/qwen3-1.7b-nf4.jsonl")
for p in glob.glob("results/students/c0mix_r32_e3/eval/*.jsonl") + glob.glob("results/students_eval3/students/c0mix*.jsonl"):
    ext[os.path.basename(p)[:-6]] = load_jsonl(p)

def mcnemar(A, B, ds):
    ks = [k for k in A if k[0] == ds and k in B]
    a = sum(A[k] and not B[k] for k in ks); b = sum(B[k] and not A[k] for k in ks)
    p = binomtest(a, a + b, 0.5).pvalue if a + b else 1.0
    return {"n": len(ks), "acc_a": round(100 * sum(A[k] for k in ks) / len(ks), 2),
            "acc_b": round(100 * sum(B[k] for k in ks) / len(ks), 2),
            "a_only": a, "b_only": b, "diff_pts": round(100 * (a - b) / len(ks), 2), "p": round(p, 4)}

out = {"adapter": R.get("adapter"), "configs": R["configs"], "paired": {}}
print("adapter", R.get("adapter"))
for name, c in R["configs"].items():
    print(f"{name:22s} {json.dumps(c)}")
pairs = [("greedy", e) for e in ext] + [(f, s) for f in D1 if f.startswith("F1") for s in ("SC_n4", "SC_n8", "greedy")]
pairs += [("SC_n16", "SC_n8"), ("SC_n8", "greedy")]
pairs += [(f"SC_n{n}", m) for n in (8, 16) for m in ("qwen3-1.7b", "qwen3-4b", "qwen3-1.7b-nf4")]
for a, b in pairs:
    A = D1[a]; B = D1.get(b, ext.get(b))
    if B is None:
        continue
    for ds in sorted({k[0] for k in keys}):
        r = mcnemar(A, B, ds)
        if r["n"] == 0:
            continue
        out["paired"][f"{a} vs {b} | {ds}"] = r
        print(f"{a:18s} vs {b:16s} {ds:13s} n={r['n']} {r['acc_a']:.1f} vs {r['acc_b']:.1f} "
              f"diff={r['diff_pts']:+.1f} p={r['p']:.4f}")
json.dump(out, open(f"{root}/analysis.json", "w"), indent=1)
