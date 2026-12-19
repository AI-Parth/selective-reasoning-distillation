# Token-level premise check (P1) from 03 scoring outputs. Usage: python analysis/premise_p1.py results/scoring/rollouts
import numpy as np, json, sys
from sklearn.metrics import roc_auc_score
d = sys.argv[1]
s = np.load(f'{d}/student_lp.npz'); t = np.load(f'{d}/teacher_lp.npz')
off = s['offsets']; lp = s['top_lps'].astype(np.float32)
p = np.exp(lp); rest = np.clip(1 - p.sum(1), 1e-9, 1)
ent = -(p * lp).sum(1) - rest * np.log(rest)          # top-5 entropy + lumped tail
maxp = p[:, 0]
rows = [json.loads(l) for l in open(f'{d}/student.jsonl', encoding='utf-8')]
gen = np.concatenate([np.array(r['gen_ids']) for r in rows])
wrong = np.concatenate([np.full(len(r['gen_ids']), not r['correct']) for r in rows])
greedy = np.concatenate([np.full(len(r['gen_ids']), r['sample'] == 'greedy') for r in rows])
dis = t['top_ids'][:, 0] != gen
strong = np.exp(t['tok_lp'].astype(np.float32)) < 0.1
low = ent < 0.1
def rep(name, m):
    print(f"{name}: n={m.sum()} rate={m.mean():.4f} lowent_share={low[m].mean():.4f} "
          f"AUROC(entropy)={roc_auc_score(m, ent):.3f} AUROC(1-maxp)={roc_auc_score(m, -maxp):.3f}")
print('low-entropy token share', low.mean().round(4), 'greedy rollouts tokens', greedy.sum())
for sub, mk in [('all', np.ones_like(low)), ('wrong rollouts', wrong), ('greedy', greedy), ('greedy&wrong', greedy & wrong)]:
    print('==', sub)
    for nm, lab in [('dis', dis), ('strong', strong)]:
        m = mk
        y = lab[m]; e = ent[m]; mp = maxp[m]; l = low[m]
        print(f"  {nm}: rate={y.mean():.4f} lowent_share={l[y].mean():.4f} AUROC(ent)={roc_auc_score(y, e):.3f} "
              f"recall@top10%ent={(y & (e >= np.quantile(e, .9))).sum() / y.sum():.3f}")
# first strong disagreement in wrong greedy rollouts
fe, fl = [], []
for i, r in enumerate(rows):
    a, b = off[i], off[i + 1]
    if r['correct']: continue
    idx = np.nonzero(strong[a:b])[0]
    if len(idx): fe.append(ent[a + idx[0]]); fl.append(low[a + idx[0]])
print('first strong-dis in wrong rollouts: n', len(fe), 'lowent share', np.mean(fl).round(4), 'median ent', np.median(fe).round(3))
