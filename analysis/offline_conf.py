"""Confidence-aware voting on saved self-consistency samples (CPU only; per-token confidences from kaggle/12_conf_score).

For each student tag with results/offline_vote/{tag}_cache.json (answers, correctness, token counts per sample) and
results/conf/{tag}.npz (per generated token: lp = log-prob of sampled token, conf = -mean top-20 log-prob,
ent = entropy), test:
  diag      : how well sample-level confidence separates right from wrong samples (global and within-problem AUROC)
  weighted  : confidence-weighted vote / keep only the most confident eta% of n samples (DeepConf-offline style)
  online    : DeepConf-online style. First n_init samples run to the end and set a per-problem threshold from their
              lowest windowed confidence; later samples are aborted as soon as their sliding-window confidence falls
              below it (aborted samples cost the tokens generated so far and do not vote); sampling stops when the
              leader is m votes ahead (adaptive) or at the cap.
Usage: MV_NO_TIMEOUT=1 python -X utf8 analysis/offline_conf.py c0mix_r32_e3 c0_r32_e3
"""
import json, os, sys
from collections import Counter, defaultdict

import numpy as np

OV = "results/offline_vote"
CONF = os.environ.get("CONF_DIR", "results/conf")
OUT = "results/offline_vote/conf.json"
REFS = {"1.7B fp16": "results/baselines/results/qwen3-1.7b.jsonl"}


def load(tag):
    items = json.load(open(f"{OV}/{tag}_cache.json", encoding="utf-8"))
    meta = json.load(open(f"{CONF}/{tag}.json", encoding="utf-8"))
    z = np.load(f"{CONF}/{tag}.npz")
    pos = {pid: k for k, pid in enumerate(meta["ids"])}
    items = [x for x in items if x["id"] in pos]  # smoke runs score a subset
    off, prob, samp = z["off"], z["prob"], z["samp"]
    lp, cf = z["lp"].astype(np.float32), z["conf"].astype(np.float32)
    where = {(int(p), int(s)): k for k, (p, s) in enumerate(zip(prob, samp))}
    for x in items:
        i = pos[x["id"]]
        for j, s in enumerate(x["s"]):
            k = where[(i, j)]
            s["lp"], s["cf"] = lp[off[k]:off[k + 1]], cf[off[k]:off[k + 1]]
            s.pop("t", None)
    return items


def windows(c, W):
    """sliding-window means of c (length max(1, len-W+1)); whole-sequence mean if shorter than W."""
    if len(c) == 0:
        return np.zeros(1, np.float32)
    if len(c) <= W:
        return np.array([c.mean()], np.float32)
    cs = np.concatenate([[0.0], np.cumsum(c, dtype=np.float64)])
    return ((cs[W:] - cs[:-W]) / W).astype(np.float32)


def scores(s, W=128):
    g = windows(s["cf"], W)
    k = max(1, int(0.1 * len(g)))
    return {"mean_lp": float(s["lp"].mean()) if len(s["lp"]) else 0.0,
            "mean_conf": float(s["cf"].mean()) if len(s["cf"]) else 0.0,
            "tail_conf": float(s["cf"][-W:].mean()) if len(s["cf"]) else 0.0,
            "lowest_group": float(g.min()),
            "bottom10": float(np.sort(g)[:k].mean())}


def auroc(pos, neg):
    if not pos or not neg:
        return None
    a = np.array(pos)[:, None]
    b = np.array(neg)[None, :]
    return float(((a > b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size))


def vote(samples, weight=None):
    """(correct) of the (weighted) plurality answer among finished samples with an answer."""
    w = defaultdict(float)
    for s in samples:
        if s["a"] is not None:
            w[s["a"]] += 1.0 if weight is None else weight(s)
    if not w:
        return samples[0]["ok"] if samples else False
    win = max(w, key=lambda a: (w[a], -next(i for i, s in enumerate(samples) if s["a"] == a)))
    return next(s["ok"] for s in samples if s["a"] == win)


def run_weighted(x, n, key, eta=None, power=1.0):
    ss = x["s"][:n]
    if eta is not None:
        keep = max(1, int(round(eta * len(ss))))
        ss = sorted(ss, key=lambda s: -s["sc"][key])[:keep]
    wfun = None if key is None else (lambda s: max(s["sc"][key], 1e-6) ** power)
    if key == "mean_lp":
        wfun = lambda s: float(np.exp(s["sc"]["mean_lp"]))
    return vote(ss, wfun), n, sum(s["n"] for s in x["s"][:n])


def run_online(x, n_init=4, m=2, cap=16, W=128, pct=0, weighted=True, min_tok=None):
    """pct = percentile of warm-up lowest-group confidences used as the abort threshold (0 = their minimum)."""
    min_tok = W if min_tok is None else min_tok
    done, tok = [], 0
    for s in x["s"][:n_init]:
        done.append(s)
        tok += s["n"]
    thr = float(np.percentile([s["sc"]["lowest_group"] for s in done], pct))
    drawn = len(done)
    for s in x["s"][n_init:cap]:
        c = Counter(d["a"] for d in done if d["a"] is not None).most_common(2)
        lead = (c[0][1] if c else 0) - (c[1][1] if len(c) > 1 else 0)
        if m is not None and lead >= m:
            break
        drawn += 1
        g = windows(s["cf"], W)
        # g[t] is the mean over tokens t..t+W-1, available once token t+W-1 is generated
        bad = np.nonzero(g < thr)[0] if len(s["cf"]) > W else np.array([], int)
        if len(bad) and bad[0] + W >= min_tok:
            tok += int(bad[0] + W)
            continue
        done.append(s)
        tok += s["n"]
    wfun = (lambda d: d["sc"]["lowest_group"]) if weighted else None
    return vote(done, wfun), drawn, tok


def summarize(items, fn):
    out, per = {}, {}
    for ds in sorted({x["ds"] for x in items}):
        rs = [(x["id"], fn(x)) for x in items if x["ds"] == ds]
        out[ds] = {"acc": round(100 * sum(r[1][0] for r in rs) / len(rs), 2),
                   "samples": round(sum(r[1][1] for r in rs) / len(rs), 2),
                   "tokens": round(sum(r[1][2] for r in rs) / len(rs), 1)}
        per.update({(ds, i): bool(r[0]) for i, r in rs})
    return out, per


def mcnemar(A, R):
    from scipy.stats import binomtest
    ks = [k for k in A if k in R]
    a = sum(A[k] and not R[k] for k in ks)
    b = sum(R[k] and not A[k] for k in ks)
    return binomtest(a, a + b, .5).pvalue if a + b else 1.0


def main():
    refs = {n: {(r["ds"], r.get("id")): bool(r["correct"]) for r in map(json.loads, open(p, encoding="utf-8"))}
            for n, p in REFS.items()}
    res = {}
    for tag in sys.argv[1:]:
        items = load(tag)
        for x in items:
            for s in x["s"]:
                s["sc"] = scores(s)
        R = res[tag] = {"diag": {}, "policies": {}}
        # --- diagnostics
        for ds in sorted({x["ds"] for x in items}):
            X = [x for x in items if x["ds"] == ds]
            d = R["diag"][ds] = {}
            for key in ("mean_lp", "mean_conf", "tail_conf", "lowest_group", "bottom10"):
                pos = [s["sc"][key] for x in X for s in x["s"] if s["ok"]]
                neg = [s["sc"][key] for x in X for s in x["s"] if not s["ok"]]
                win = []  # within-problem AUROC, averaged over problems with both outcomes
                for x in X:
                    p_ = [s["sc"][key] for s in x["s"] if s["ok"]]
                    n_ = [s["sc"][key] for s in x["s"] if not s["ok"]]
                    if p_ and n_:
                        win.append(auroc(p_, n_))
                r3 = lambda v: None if v is None else round(float(v), 3)
                d[key] = {"auroc": r3(auroc(pos, neg)), "within": r3(np.mean(win) if win else None),
                          "n_mixed": len(win)}
            tr = [s for x in X for s in x["s"] if s["n"] >= 1024]
            ok_fin = [s for x in X for s in x["s"] if s["n"] < 1024]
            d["trunc_vs_finished_lowest_group_auroc"] = round(auroc([s["sc"]["lowest_group"] for s in ok_fin],
                                                                    [s["sc"]["lowest_group"] for s in tr]) or 0, 3)
        # --- policies
        P = {}
        P["fixed_n8"] = lambda x: run_weighted(x, 8, None)
        P["fixed_n16"] = lambda x: run_weighted(x, 16, None)
        for n in (8, 16):
            for key in ("mean_lp", "mean_conf", "lowest_group", "tail_conf"):
                P[f"w_{key}_n{n}"] = lambda x, n=n, key=key: run_weighted(x, n, key)
            for eta in (0.1, 0.5):
                P[f"top{int(eta * 100)}_lowest_group_n{n}"] = lambda x, n=n, eta=eta: run_weighted(x, n, "lowest_group", eta)
        from offline_vote import run_adaptive
        P["adaptive_m2"] = lambda x: run_adaptive(x, 2)
        P["adaptive_m3"] = lambda x: run_adaptive(x, 3)
        for W in (64, 128):
            for pct in (0, 10, 50):
                for m in (2, 3, None):
                    for ni in (2, 4):
                        P[f"online_W{W}_p{pct}_m{m}_init{ni}"] = (
                            lambda x, W=W, pct=pct, m=m, ni=ni: run_online(x, n_init=ni, m=m, W=W, pct=pct))
        per_all = {}
        for name, fn in P.items():  # noqa
            out, per = summarize(items, fn)
            for rn, ref in refs.items():
                for ds in out:
                    out[ds][f"p_vs_{rn}"] = round(mcnemar({k: v for k, v in per.items() if k[0] == ds}, ref), 3)
            R["policies"][name] = out
            per_all[name] = per
        print(tag)
        for ds, d in R["diag"].items():
            print(" ", ds, json.dumps(d))
        for name, out in R["policies"].items():
            print(f"  {name:34s}", "  ".join(f"{ds[:5]} {v['acc']:.1f}@{v['tokens']:.0f} (p={v['p_vs_1.7B fp16']})"
                                             for ds, v in out.items()))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
