"""Offline: length-capped voting. Samples still running at L tokens are aborted (cost L) and excluded from the vote;
combined with adaptive early stopping (margin m). Also length-weighted voting. Uses results/offline_vote caches."""
import json, sys
from collections import Counter, defaultdict

def vote(samples, weight=None):
    c = defaultdict(float)
    for s in samples:
        if s["a"] is not None:
            c[s["a"]] += 1.0 if weight is None else weight(s)
    if not c:
        return False
    win = max(c, key=c.get)
    return next(s["ok"] for s in samples if s["a"] == win)

def run(it, L, m=None, n=16, weight=None):
    used, tok = [], 0
    for s in it["s"][:n]:
        if s["n"] > L:
            tok += L
        else:
            tok += s["n"]; used.append(s)
        if m is not None and len(used) >= 2:
            c = Counter(x["a"] for x in used if x["a"] is not None).most_common(2)
            if c and c[0][1] - (c[1][1] if len(c) > 1 else 0) >= m:
                break
    if not used:  # everything ran long: fall back to the first sample's (truncated) answer
        return it["s"][0]["ok"], tok
    return vote(used, weight), tok

out = {}
for tag in sys.argv[1:]:
    it = json.load(open(f"results/offline_vote/{tag}_cache.json", encoding="utf-8"))
    for ds in ("gsm8k", "math500_l1-3"):
        X = [x for x in it if x["ds"] == ds]
        for name, kw in [("fixed8", dict(n=8)), ("fixed16", dict(n=16)), ("adapt_m2", dict(m=2)), ("adapt_m3", dict(m=3)),
                         ("fixed8_w1/len", dict(n=8, weight=lambda s: 1 / max(s["n"], 1)))]:
            for L in (1024, 768, 640, 512, 384):
                r = [run(x, L, **kw) for x in X]
                acc = 100 * sum(a for a, _ in r) / len(r); tok = sum(t for _, t in r) / len(r)
                out[f"{tag}|{ds}|{name}|L{L}"] = {"acc": round(acc, 2), "tokens": round(tok)}
                print(f"{tag:10s} {ds:13s} {name:14s} L{L:<5d} acc {acc:5.1f}  tok {tok:6.0f}")
json.dump(out, open("results/offline_vote/lencap.json", "w"), indent=1)
