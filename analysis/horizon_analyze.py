"""Decision-horizon curve: AUROC (train split A, test split B) for predicting whether a fork flips the answer, from
information available k tokens after the fork. Reads results/horizon/{horizon.npz,continuations.jsonl}.
Writes results/horizon/horizon.json, paper/tables/horizon.tex, paper/figs/horizon.pdf
"""
import json
import re

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

D = "results/horizon"
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def auc_ci(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    a = roc_auc_score(y, s)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            bs.append(roc_auc_score(y[i], s[i]))
    return float(a), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fit_eval(Xa, ya, Xb, yb, pca=None, C=0.1):
    steps = [StandardScaler()] + ([PCA(pca, random_state=0)] if pca else []) + \
            [LogisticRegression(C=C, max_iter=2000, class_weight="balanced")]
    m = make_pipeline(*steps).fit(Xa, ya)
    return auc_ci(yb, m.predict_proba(Xb)[:, 1])


def main():
    d = np.load(f"{D}/horizon.npz")
    ks, layers = list(d["ks"]), list(d["layers"])
    y = d["flip"].astype(int)
    A, B = d["split"] == "A", d["split"] == "B"
    print(f"n={len(y)} A={A.sum()} B={B.sum()} flip rate A={y[A].mean():.3f} B={y[B].mean():.3f}")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    cont = [json.loads(l) for l in open(f"{D}/continuations.jsonl", encoding="utf-8")]
    sub_t = [tok(c["sub"], add_special_tokens=False)["input_ids"] for c in cont]
    orig_t = [tok(c["orig"], add_special_tokens=False)["input_ids"] for c in cont]

    def lex(k):
        """re-convergence features of the first k+1 tokens of each arm"""
        f = []
        for s, o in zip(sub_t, orig_t):
            ss, oo = tok.decode(s[:k + 1]), tok.decode(o[:k + 1])
            o_all = tok.decode(o)
            ns, no = set(NUM.findall(ss)), set(NUM.findall(oo))
            novel = len([x for x in ns if x not in set(NUM.findall(o_all))])
            jac = len(ns & no) / max(1, len(ns | no))
            same = float(np.mean([a == b for a, b in zip(s[1:k + 1], o[1:k + 1])])) if k else 0.0
            f.append([novel, jac, same, len(ns)])
        return np.array(f, np.float32)

    res = {"n": int(len(y)), "nB": int(B.sum()), "flip_rate_B": float(y[B].mean()), "rows": []}
    for ki, k in enumerate(ks):
        row = {"k": int(k)}
        es, eo = d["ent_sub"][:, :k + 1], d["ent_orig"][:, :k + 1]
        ent = np.stack([np.nanmean(es, 1), np.nanmax(es, 1), np.nanmean(eo, 1), np.nanmean(es, 1) - np.nanmean(eo, 1)], 1)
        ent = np.nan_to_num(ent)
        row["entropy"] = fit_eval(ent[A], y[A], ent[B], y[B], C=1.0)
        lx = lex(k)
        row["lexical"] = fit_eval(lx[A], y[A], lx[B], y[B], C=1.0)
        for l in layers:
            hs = d[f"h_sub_{l}"][:, ki].astype(np.float32)
            ho = d[f"h_orig_{l}"][:, ki].astype(np.float32)
            row[f"h_sub_L{l}"] = fit_eval(hs[A], y[A], hs[B], y[B], pca=128)
            row[f"h_diff_L{l}"] = fit_eval((hs - ho)[A], y[A], (hs - ho)[B], y[B], pca=128)
        hs = d["h_sub_20"][:, ki].astype(np.float32)
        ho = d["h_orig_20"][:, ki].astype(np.float32)
        pa = PCA(64, random_state=0).fit(hs[A])
        pd_ = PCA(64, random_state=0).fit((hs - ho)[A])
        allf = np.concatenate([pa.transform(hs), pd_.transform(hs - ho), ent, lx], 1)
        row["all"] = fit_eval(allf[A], y[A], allf[B], y[B])
        res["rows"].append(row)
        print(k, {kk: round(v[0], 3) for kk, v in row.items() if kk != "k"}, flush=True)
    json.dump(res, open(f"{D}/horizon.json", "w"), indent=1)

    # table
    cols = ["entropy", "lexical", "h_sub_L20", "h_diff_L20", "h_sub_L28", "h_diff_L28", "all"]
    names = ["Entropy", "Lexical", "$h$ L20", "$\\Delta h$ L20", "$h$ L28", "$\\Delta h$ L28", "All"]
    with open("paper/tables/horizon.tex", "w") as f:
        f.write("\\begin{tabular}{r" + "c" * len(cols) + "}\n\\toprule\n$k$ & " + " & ".join(names) + " \\\\\n\\midrule\n")
        for r in res["rows"]:
            f.write(f"{r['k']} & " + " & ".join(f"{r[c][0]:.3f}" for c in cols) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    x = [r["k"] for r in res["rows"]]
    for c, nm, col in [("entropy", "entropy", "#7a7a7a"), ("lexical", "lexical", "#b5651d"),
                       ("h_diff_L20", r"$\Delta h$ L20", "#1f5fa8"), ("all", "all", "#222222")]:
        m = [r[c][0] for r in res["rows"]]
        lo = [r[c][1] for r in res["rows"]]
        hi = [r[c][2] for r in res["rows"]]
        ax.plot(x, m, marker="o", ms=4, lw=2, color=col, label=nm)
        ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
    ax.axhline(0.5, color="#bbbbbb", lw=1, ls="--")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x])
    ax.set_xlabel("tokens after the fork, $k$")
    ax.set_ylabel("flip AUROC (split B)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig("paper/figs/horizon.pdf")
    fig.savefig(f"{D}/horizon.png", dpi=150)
    print("wrote table+figure")


if __name__ == "__main__":
    main()
