"""Offline voting policies on saved self-consistency samples (CPU only, no new generation).

For each run dir (05 base student, D1 distilled student, ...) with base_test.json + sc_samples.json (16 samples per
test problem, texts + token counts), simulate:
  fixed      : majority of the first n samples (the SC curve; reproduces the run's own SC_n numbers)
  adaptive   : draw samples one at a time, stop once the leading answer leads the runner-up by >= m votes
               (after at least n_min samples), cap 16  [Adaptive-Consistency style]
  reconverge : horizon-aware pruning. A sample whose numbers in its first H tokens equal those of an earlier kept
               sample is stopped at H tokens and its vote copies that sample (lexical re-convergence, which predicts
               fork outcomes at AUROC 0.80 by 256 tokens in our horizon study)
Token positions inside a text are approximated by characters (chars per token measured per sample).
Usage: python -X utf8 analysis/offline_vote.py results/branch/branch:base results/d1/d1:c0_r32_e3 ...
"""
import json, os, re, sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kaggle", "05_branching"))
import branch as B  # noqa: E402  (extract/grade/vote; math_verify with Windows-safe timeouts)

OUT = "results/offline_vote"
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def cache(run_dir, tag):
    p = f"{OUT}/{tag}_cache.json"
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    base = json.load(open(f"{run_dir}/base_test.json", encoding="utf-8"))
    sc = {s["id"]: s for s in json.load(open(f"{run_dir}/sc_samples.json", encoding="utf-8"))}
    items = []
    for i, r in enumerate(base):
        s = sc[r["id"]]
        smp = []
        for t, n in zip(s["texts"], s["ntok"]):
            a = B.extract(t)
            smp.append({"a": a, "ok": bool(a is not None and B.grade(r["answer"], t)), "n": int(n),
                        "cpt": max(len(t), 1) / max(int(n), 1), "t": t})
        items.append({"ds": r["ds"], "id": r["id"], "greedy_ok": bool(r["correct"]), "greedy_n": len(r["gen"]),
                      "s": smp})
        if i % 200 == 0:
            print(tag, i, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(items, open(p, "w", encoding="utf-8"))
    return items


def majority(samples):
    """(answer, correct) of the plurality answer; ties -> earliest sample with a tied answer (as B.vote)."""
    ans = [s["a"] for s in samples if s["a"] is not None]
    if not ans:
        return None, samples[0]["ok"]
    win = Counter(ans).most_common(1)[0][0]
    return win, next(s["ok"] for s in samples if s["a"] == win)


def run_fixed(it, n):
    _, ok = majority(it["s"][:n])
    return ok, n, sum(s["n"] for s in it["s"][:n])


def run_adaptive(it, m, n_min=2, cap=16):
    drawn = []
    for s in it["s"][:cap]:
        drawn.append(s)
        if len(drawn) >= n_min:
            c = Counter(x["a"] for x in drawn if x["a"] is not None).most_common(2)
            lead = c[0][1] if c else 0
            second = c[1][1] if len(c) > 1 else 0
            if lead - second >= m:
                break
    _, ok = majority(drawn)
    return ok, len(drawn), sum(s["n"] for s in drawn)


def sig(s, H):
    return tuple(NUM.findall(s["t"][: int(H * s["cpt"])]))


def run_reconverge(it, n, H):
    kept, votes, tok = [], [], 0
    for s in it["s"][:n]:
        if s["n"] > H:
            g = sig(s, H)
            twin = next((k for k in kept if sig(k, H) == g), None) if g else None
            if twin is not None:  # stop at H, copy the earlier sample's vote
                tok += H
                votes.append(twin)
                continue
        kept.append(s)
        votes.append(s)
        tok += s["n"]
    _, ok = majority(votes)
    return ok, n, tok


def summarize(items, fn):
    out = {}
    for ds in sorted({x["ds"] for x in items}):
        rs = [fn(x) for x in items if x["ds"] == ds]
        out[ds] = {"acc": round(100 * sum(r[0] for r in rs) / len(rs), 2),
                   "samples": round(sum(r[1] for r in rs) / len(rs), 2),
                   "tokens": round(sum(r[2] for r in rs) / len(rs), 1), "n": len(rs)}
    return out


def main():
    res = {}
    for arg in sys.argv[1:]:
        d, tag = arg.split(":")
        items = cache(d, tag)
        R = res[tag] = {}
        R["greedy"] = summarize(items, lambda x: (x["greedy_ok"], 1, x["greedy_n"]))
        for n in (1, 2, 3, 4, 6, 8, 12, 16):
            R[f"fixed_n{n}"] = summarize(items, lambda x, n=n: run_fixed(x, n))
        for m in (2, 3, 4, 5):
            R[f"adaptive_m{m}"] = summarize(items, lambda x, m=m: run_adaptive(x, m))
        for n in (4, 8, 16):
            for H in (64, 128, 256):
                R[f"reconv_n{n}_H{H}"] = summarize(items, lambda x, n=n, H=H: run_reconverge(x, n, H))
        # re-convergence agreement: when two samples share their first-H numbers, how often do final answers agree?
        for H in (64, 128, 256):
            same = agree = 0
            for x in items:
                ss = [s for s in x["s"] if s["n"] > H]
                for i in range(len(ss)):
                    for j in range(i + 1, len(ss)):
                        gi, gj = sig(ss[i], H), sig(ss[j], H)
                        if gi and gi == gj:
                            same += 1
                            agree += ss[i]["a"] == ss[j]["a"]
            R[f"pair_agree_H{H}"] = {"pairs": same, "answer_agree": round(agree / max(same, 1), 4)}
        print(tag)
        for k, v in R.items():
            print(f"  {k:22s} {json.dumps(v)}")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
