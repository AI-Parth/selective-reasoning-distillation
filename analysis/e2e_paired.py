"""Paired exact McNemar tests between students on the same items (06 outputs)."""
import json, sys
from scipy.stats import binomtest
D = "results/students_eval/students"
def load(n):
    return {(r["ds"], r.get("id", r["question"])): bool(r["correct"]) for r in map(json.loads, open(f"{D}/{n}.jsonl", encoding="utf-8"))}
pairs = [("c1_errwin", "c1_randwin"), ("n1_cfflip", "n1_cfnoflip"), ("c0_all", "c2_loop"), ("c0_all", "base_qwen3-0.6b"),
         ("n1_cfflip", "base_qwen3-0.6b"), ("c1_randwin", "c0_all")] + [tuple(a.split(":")) for a in sys.argv[1:]]
out = {}
for a, b in pairs:
    A, B = load(a), load(b)
    for ds in ("gsm8k", "math500_l1-3"):
        ks = [k for k in A if k[0] == ds and k in B]
        n01 = sum(A[k] and not B[k] for k in ks); n10 = sum(B[k] and not A[k] for k in ks)
        p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        d = (n01 - n10) / len(ks)
        out[f"{a} vs {b} | {ds}"] = {"n": len(ks), "a_only": n01, "b_only": n10, "diff_pts": round(100 * d, 2), "p": round(p, 4)}
        print(f"{a:12s} vs {b:16s} {ds:13s} n={len(ks)} a_only={n01} b_only={n10} diff={100*d:+.1f} p={p:.4f}")
json.dump(out, open("results/students_eval/paired.json", "w"), indent=1)
