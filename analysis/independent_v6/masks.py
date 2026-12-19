import json,hashlib, re, numpy as np
from pathlib import Path
V=Path("results/icml_v6")
def get(s):return json.loads(next(V.glob(s)).read_text(encoding="utf8"))
import collections,heapq,csv
root=Path("kaggle/parthasati12_rollouts_ds/gsm8k")
rr=[json.loads(l) for l in (root/'student.jsonl').open(encoding='utf8')]
off=np.load(root/'student_lp.npz')['offsets']
t=np.load(root/'teacher_lp.npz')
f=t['tok_lp'];top=t['top_ids']
assert all(r['split']==('A' if int(hashlib.md5(r['id'].encode()).hexdigest(),16)%4 else 'B') for r in rr)
def eligible(lp):
    e={}
    for i,r in enumerate(rr):
        if r['split']!='A' or r['correct']:continue
        v=lp[off[i]:off[i+1]]
        z=np.flatnonzero(v<float(np.log(.1)))
        if z.size and v.size-z[0]>=256:e[i]=int(z[0])
    return e
e=eligible(f.astype('f4'));ef=eligible(f)
print('FP16 v promoted anchor differences',sum(e.get(i)!=ef.get(i) for i in set(e)|set(ef)))
ix=np.array(list(e));starts=np.array(list(e.values()));lens=np.diff(off)[ix]
allpos=np.concatenate([np.arange(off[i],off[i+1]) for i in e])
win=off[ix,None]+starts[:,None]+np.arange(256)
n=len(ix);budget=64*n
def pool(p):return p[np.argsort(f[p],kind='stable')[:budget]]
A=pool(allpos);B=pool(win.flatten())
C=np.take_along_axis(win,np.argsort(f[win],axis=1,kind='stable')[:,:64],axis=1).ravel()
D=win[:,:64].ravel()
scores=-f[win].astype(float).mean(1)
rank=np.argsort(np.argsort(scores,kind='stable'),kind='stable')
pr=np.linspace(.05,1,n)[rank]**3
q=[(-pr[i]/8,i) for i in range(n)];heapq.heapify(q)
le=np.full(n,8);left=budget-n*8
while left and q:
    cost,i=heapq.heappop(q)
    if le[i]>left:continue
    left-=le[i];le[i]*=2
    if le[i]<256:heapq.heappush(q,(cost/2,i))
E=win[np.arange(256)<le[:,None]]
ms=get('C051*/s012/*summary*')['runs']+get('C051*/s34*/*summary*')['runs']
print('traces/probs',n,len(set(rr[i]['id'] for i in e)),'BC overlap',len(np.intersect1d(B,C)))
for k,v in zip('ABCDE',[A,B,C,D,E]):
    assert len(np.unique(v))==budget
    m=np.zeros(len(f),bool);m[v]=1;h=hashlib.sha256()
    for i in ix:
        z=np.flatnonzero(m[off[i]:off[i+1]])
        h.update(np.array([i,len(z),*z],dtype='<i4').tobytes())
    rs=[r for r in ms if r['arm'][0]==k]
    assert all(r['pos_mask_sha256']==h.hexdigest()[:16] and r['n_supervised_tokens']==budget and r['steps']==167 for r in rs)
    print(k,h.hexdigest()[:16],budget-m[win].sum(),np.round(100*np.mean(f[v].astype(float)>=np.log(.5)),3),
        'imitation flip and noflip',np.array([[x['cf_imitation'][f'cf_splitB_flip_{u}_acc'] for u in ['true','false']] for x in rs]).mean(0))
for j in [1,2,3]:
    runs=get(f'C052*/arch{j}/*summary*')['runs']
    assert len(set(r['mask_stats']['anchor56_sha256'] for r in runs))==1
    assert len(set(r['mask_stats']['pos_mask_sha256'] for r in runs))==3
    assert len({(r['n_supervised_tokens'],r['steps'],r['microbatches']) for r in runs})==1
    assert all(r['nonfinite_losses']==0 and r['mask_stats']['reserve56_equals_strong8_all'] for r in runs)
    print('archive',j,runs[0]['n_supervised_tokens'],runs[0]['steps'])
def common(el):
    groups=collections.defaultdict(list)
    for i,p in el.items():
        x=f[off[i]+p:off[i]+p+256].astype(float)
        if (x<np.log(.1)).sum()>=8 and (x>=np.log(.5)).sum()>=64 and ((x>=np.log(.1))&(x<np.log(.5))).sum()>=8:groups[rr[i]['id']].append(i)
    return groups
g=common(ef);g2=common(e)
print('problem counts',len(g),len(g2),'traces',sum(map(len,g.values())),sum(map(len,g2.values())))
rng=np.random.default_rng(20261218)
pids=sorted(rng.choice(sorted(g),150,replace=False))
picked=set()
for pid in pids:
    i=rng.choice(g[pid]);p=ef[i]
    x=f[off[i]+p:off[i]+p+256].astype(float)
    al=np.flatnonzero(x>=np.log(.5))
    no=set(al[np.rint(np.linspace(0,len(al)-1,56)).astype(int)])
    st=np.argsort(x,kind='stable')[:8]
    rand=np.random.default_rng(int.from_bytes(hashlib.sha256(f'c026_rand8|{i}'.encode()).digest()[:8],'little'))
    rd=[]
    for pos in st:
        candidates=[j for j in range(256) if j not in no and j not in rd]
        rd.append(rand.choice([j for j in candidates if j//32==pos//32] or candidates))
    for arm,z in [('Strong8',st),('Random8',rd)]:picked.add((i,p+rng.choice(z),arm))
key=get('C053*/*KEY*');blind=get('C053*/*ITEMS.json')
assert {x['item_id'] for x in blind}=={x['item_id'] for x in key['items']} and len(blind)==len(key['items'])==299
observed=set()
ct=collections.Counter()
for x in key['items']:
    i=x['row_idx'];v=x['abs_pos']
    assert rr[i]['id']==x['problem_id'] and rr[i]['gen_ids'][v]==x['student_token_id'] and top[off[i]+v,0]==x['teacher_top1_id']
    for a in x['sampled_from_arms']:
        observed.add((i,v,a));ct[a]+=int(x['student_token_id']==x['teacher_top1_id'])
print('C053 site mismatches',len(observed^picked),'matches',ct,'outside promoted cohort',sum(i not in g2[rr[i]['id']] or ef[i]!=e[i] for i,v,a in observed))
print('C053 item count',len(blind),'arm sites',len(observed),'pids',len(pids))

