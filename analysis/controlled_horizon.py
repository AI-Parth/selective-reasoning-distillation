"""Run from project root. Prefixes include the substituted token at offset zero."""
import json, re, argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata, binomtest
from tokenizers import Tokenizer

def read(p):
    with open(p,encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f]

def evaluate(records):
    a,b=([r for r in records if r[0]==sp] for sp in 'AB')
    result=dict(train=len(a),test=len(b),positives=sum(int(r[1]) for r in b))
    if min(len(set(r[1] for r in z)) for z in (a,b)) < 2:
        return result
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight="balanced",max_iter=2000))
    m.fit([r[3] for r in a],[r[1] for r in a])
    y=np.array([r[1] for r in b],int)
    s=m.predict_proba([r[3] for r in b])[:,1]
    groups,inv=np.unique([r[2] for r in b],return_inverse=True)
    rng=np.random.default_rng(42)
    # Weighted Mann-Whitney, preserving ties, cluster resampling by problem.
    ix=np.unique(s,return_inverse=True)[1]
    vals=[]
    for _ in range(1500):
        w=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[inv]
        pos=np.bincount(ix,weights=w*y)
        neg=np.bincount(ix,weights=w*(1-y))
        if pos.sum()*neg.sum():
            vals.append(pos@(neg.cumsum()-.5*neg)/(pos.sum()*neg.sum()))
    return dict(**result,problems=len(groups),auc=round(float(roc_auc_score(y,s)),4),
                ci95=np.round(np.percentile(vals,[2.5,97.5]),4).tolist())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tokenizer',default=None)
    p.add_argument('--pairs',help='fresh long pairs with orig_ids and sub_ids')
    p.add_argument('--root',default='results')
    p.add_argument('--out',default='results/controlled.json')
    args=p.parse_args()
    root=Path(args.root)
    tok=Tokenizer.from_file(args.tokenizer or str(next((Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots').glob('*/tokenizer.json'))))
    rows=read(root/'scoring/rollouts/student.jsonl')
    assert not ({r['id'] for r in rows if r['split']=='A'} & {r['id'] for r in rows if r['split']=='B'})
    out={}
    if not args.pairs:
        long=read(root/'horizon/long_items.jsonl')
        for k in (64,128,256):
            rec=[]
            for c in long:
                r=rows[c['row']]
                n=len(r['gen_ids'])-c['pos']-1
                rec.append((c['split'],c['flip'],r['id'],[min(k,n),min(k,c['cont_len']),int(n<=k),int(c['cont_len']<=k)]))
            out[f'length_proxy_{k}']=evaluate(rec)
        def load(name):
            data=read(root/f'students_eval/students/c1_{name}.jsonl')
            return {(r['ds'],r['id']):int(r['correct']) for r in data}
        arms=list(map(load,['errwin256','randwin256','errwin','randwin']))
        assert all(a.keys()==arms[0].keys() for a in arms)
        for ds in sorted(set(k[0] for k in arms[0])):
            v=np.array([[a[k] for a in arms] for k in arms[0] if k[0]==ds])
            delta=v@np.array([1,-1,-1,1])
            rng=np.random.default_rng(41)
            bs=[rng.choice(delta,len(delta)).mean()*100 for _ in range(5000)]
            out[ds]=dict(n=len(v),interaction_pp=round(100*float(delta.mean()),3),
                ci95=np.round(np.percentile(bs,[2.5,97.5]),3).tolist())
    pairs=read(args.pairs or root/'horizon/continuations.jsonl')
    for c in pairs:
        r=rows[c['row']]
        assert c['split']==r['split']
        if not args.pairs:
            for key in ['sub','orig']:
                c[key+'_ids']=tok.encode(c[key],add_special_tokens=False).ids
        c['problem']=r['id']
    answer=re.compile(r'\\boxed|final answer|answer\s*(?:is|:)|####',re.I)
    num=re.compile(r'-?\d+(?:\.\d+)?')
    def prefix(c,k):
        x,y=c['sub_ids'],c['orig_ids']
        if min(len(x),len(y))<k+1: return
        u,v=[tok.decode(t[:k+1],skip_special_tokens=False) for t in (x,y)]
        if answer.search(u) or answer.search(v) or '<|im_end|>' in u+v: return
        a,b=set(num.findall(u)),set(num.findall(v))
        return (c['split'],c['flip'],c['problem'],[len(a-b),len(b-a),len(a&b)/max(1,len(a|b))])
    ks=[0,4,8,16,32]+([64,128,256] if args.pairs else [])
    cohort=[c for c in pairs if prefix(c,ks[-1]) is not None and (not args.pairs or min(len(c['sub_ids']),len(c['orig_ids']))>ks[-1]+1)]
    for k in ks:
        for label,sub in [('available',pairs),('common',cohort)]:
            out[f'{label}_{k}']=evaluate([x for c in sub if (x:=prefix(c,k)) is not None])
    Path(args.out).write_text(json.dumps(out,indent=2))
    print(json.dumps(out))
if __name__=='__main__': main()
