"""C060 independent human results. Requires two different completed exports and the private C053 key."""
import json, csv, sys, hashlib, argparse
from pathlib import Path
from collections import Counter
import numpy as np
FIELDS=['student_category','teacher_category','replacement_indeterminate_suffix','ambiguous_or_partial_token']
CATS=['new_math_error','valid_alt_or_wording','notation_or_formatting','propagated_earlier_error','insufficient_context_or_ambiguous']
def read(p,ids,who):
    with open(p,encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f)) if str(p).lower().endswith('.csv') else json.load(f)
    if len(rows)!=len(ids) or {r['item_id'] for r in rows}!=ids:raise ValueError('Missing, duplicate or unknown items')
    for r in rows:
        if r.get("rater")!=who:raise ValueError("Use independent A and B exports in order")
        for k in FIELDS:
            if r.get(k) not in (CATS if k.endswith('category') else ['yes','no']):raise ValueError((k,r['item_id']))
    return {r['item_id']:r for r in rows}
def kappa(x,y):
    assert len(x)==len(y)>0
    ca,cb=Counter(x),Counter(y)
    po=sum(u==v for u,v in zip(x,y))/len(x)
    pe=sum(ca[k]*cb[k] for k in ca)/len(x)**2
    return dict(agreement=po,kappa=(po-pe)/(1-pe) if pe<1 else None,n=len(x),counts_A=dict(ca),counts_B=dict(cb))
def analyze(key,ra,rb):
    mapping={};ids=sorted(x['item_id'] for x in key)
    for row in key:
        for arm in row['sampled_from_arms']:
            pair=(row['problem_id'],arm)
            if pair in mapping:raise ValueError('Duplicate arm on problem')
            mapping[pair]=row['item_id']
    problems=sorted({p for p,m in mapping})
    assert len(ids)==299 and len(problems)==150 and len(mapping)==300
    idx=np.random.default_rng(20261219).integers(150,size=(12000,150))
    out=dict(n_unique=len(ids),n_problems=len(problems),agreement={},prevalence={})
    for k in FIELDS:
        out['agreement'][k]=kappa(*[[r[i][k] for i in ids] for r in [ra,rb]])
        for value in (CATS if k.endswith('category') else ['yes']):
            all_raters=[]
            for name,r in [('A',ra),('B',rb)]:
                a,b=[np.array([r[mapping[p,arm]][k]==value for p in problems],float) for arm in ['Strong8','Random8']]
                all_raters.append((a,b))
                out['prevalence'][name+'_'+k+'_'+value]={'Strong8_count':int(a.sum()),'Random8_count':int(b.sum())}
            for name,(a,b) in zip(['A','B','mean'],[ *all_raters,np.mean(all_raters,axis=0)]):
                entry=out['prevalence'].setdefault(name+'_'+k+'_'+value,{})
                for label,v in [('Strong8',a),('Random8',b),('paired_difference',a-b)]:
                    entry[label]={'percent_or_pp':float(100*v.mean()),'CI95':np.percentile(100*v[idx].mean(1),[2.5,97.5]).tolist()}
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('key','A','B','output'):ap.add_argument(k,type=Path)
    args=ap.parse_args()
    key=json.loads(args.key.read_text(encoding='utf-8-sig'))['items']
    ids={k['item_id'] for k in key}
    ra,rb=read(args.A,ids,'A'),read(args.B,ids,'B')
    if all(all(ra[i][k]==rb[i][k] for k in FIELDS) for i in ids):raise ValueError('Identical exports require independent provenance review')
    out=analyze(key,ra,rb)
    out['input_digests']=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.key,args.A,args.B)]
    with args.output.open('x',encoding='utf8') as f:json.dump(out,f,indent=2,allow_nan=False)
