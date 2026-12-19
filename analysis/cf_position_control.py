"""Control for R1: can entropy + position alone find answer-flipping tokens as well as the G4 hidden-state probe?
Usage: python analysis/cf_position_control.py results/probes/probes   -> prints a table and writes cf_control.json"""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

d = sys.argv[1]
m = dict(np.load(f"{d}/meta.npz"))
cf = [json.loads(l) for l in open(f"{d}/cf.jsonl")]
flip = {(c["row"], c["pos"]): c["flip"] for c in cf}
m["cf"] = np.array([flip.get((int(r), int(p)), False) for r, p in zip(m["row"], m["pos"])])
ev, tr = m["eval"], ~m["eval"] & ~m["val"]
neg = (~m["dis"]) | (m["cfpos"] & ~m["cf"])
mtr = tr & (m["cf"] | neg)
pos = m["pos"].astype(np.float32)
# relative position needs rollout length: use max pos per row as proxy
L = {}
for r, p in zip(m["row"], m["pos"]):
    L[r] = max(L.get(r, 0), p)
rel = np.array([p / max(1, L[r]) for r, p in zip(m["row"], m["pos"])], np.float32)
ent = m["entropy"].astype(np.float32)
mp = m["maxprob"].astype(np.float32)
feats = {"pos_only": np.c_[np.log1p(pos), rel],
         "entropy+maxprob": np.c_[ent, mp],
         "entropy+maxprob+pos": np.c_[ent, mp, np.log1p(pos), rel, ent * np.log1p(pos)]}
wr = ev & m["wrong"]
y = m["cf"][wr]
ent_w = ent[wr]
def report(s):
    out = {"auroc": float(roc_auc_score(y, s))}
    for q in (0.05, 0.10):
        k = int(round(q * len(s)))
        top = np.argsort(-s)[:k]
        out[f"recall@{int(q*100)}%"] = float(y[top].sum() / y.sum())
    return out
res = {"n_eval_tokens": int(wr.sum()), "n_pos": int(y.sum()),
       "entropy": report(ent_w), "neg_position": report(-pos[wr])}
for name, X in feats.items():
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[mtr], m["cf"][mtr])
    res[f"LR[{name}]"] = report(clf.decision_function(X[wr]))
json.dump(res, open(f"{d}/cf_control.json", "w"), indent=1)
for k, v in res.items():
    print(k, v)

# within the tested candidates only (first <=4 strong disagreements of wrong rollouts): removes the
# "untested later positions are negatives" artifact; positives = flips, negatives = tested non-flips
cand = m["cfpos"]
rank = np.zeros(len(pos), np.int32)
order = {}
for k in np.nonzero(cand)[0]:
    order.setdefault(int(m["row"][k]), []).append(k)
for r, ks in order.items():
    for j, k in enumerate(sorted(ks, key=lambda k: pos[k])):
        rank[k] = j
for split_name, sel in (("eval", cand & ev), ("train", cand & tr)):
    yy = m["cf"][sel]
    if yy.sum() == 0 or yy.all():
        continue
    out = {"n": int(sel.sum()), "flip_rate": float(yy.mean()),
           "auroc_entropy": float(roc_auc_score(yy, ent[sel])),
           "auroc_neg_maxprob": float(roc_auc_score(yy, -mp[sel])),
           "auroc_neg_position": float(roc_auc_score(yy, -pos[sel])),
           "auroc_neg_candidate_rank": float(roc_auc_score(yy, -rank[sel])),
           "flip_rate_by_rank": [float(m["cf"][sel & (rank == j)].mean()) for j in range(4)]}
    res[f"within_candidates_{split_name}"] = out
    print(f"within_candidates_{split_name}", out)
json.dump(res, open(f"{d}/cf_control.json", "w"), indent=1)
