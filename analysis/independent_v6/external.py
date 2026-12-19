import json,hashlib, re, numpy as np
from pathlib import Path
V=Path("results/icml_v6")
def get(s):return json.loads(next(V.glob(s)).read_text(encoding="utf8"))
import collections,csv
O=Path(__file__).parent
def norm(q):
    return ' '.join(re.findall(r'[a-z0-9]+',q.lower().split('\noptions:')[0].split('\nsolve the problem step by step')[0]))
def grams(t):
    w=t.split();return {tuple(w[i:i+5]) for i in range(len(w)-4)} or {tuple(w)}
prior=set()
for p in Path('results').rglob('*benchmarks.json'):
    if 'icml_v' in str(p) and 'icml_v6' not in str(p):
        prior.update(norm(x['question']) for x in json.loads(p.read_text(encoding='utf8')))
for p in [Path('results/baselines/results/qwen3-0.6b.jsonl'),Path('kaggle/parthasati12_rollouts_ds/gsm8k/student.jsonl')]:
    prior.update(norm(json.loads(l)['question']) for l in p.open(encoding='utf8'))
a=dict(np.load(O/'grades.npz'));bench={x['id']:x for x in get('C056*/*benchmarks*')}
ds=['minervamath_test','mmlu_pro_math_test','mmlu_pro_physics_test']
ids=np.concatenate([a['ids__'+d] for d in ds])
src=np.repeat([0,1,2],[270,400,300])
qq=[bench[i]['question'].split('\nOptions:')[0] for i in ids]
sol=np.array([bool(re.search(r'\bSolution\s*:',q,re.I)) for q in qq])
fig=np.array([bool(re.search(r'\bfig\.|shown in (?:the )?(?:figure|diagram|graph)|see fig|as shown|shown above',q,re.I)) for q in qq])
print('solution/figure',sol.sum(),ids[fig])
normed=[norm(q) for q in qq]
cache=collections.defaultdict(set);gs={}
for q in sorted(prior):
    gs[q]=grams(q)
    for t in gs[q]:cache[t].add(q)
hits=[]
for i,q in enumerate(normed):
    z=grams(q);cand=set().union(*(cache[t] for t in z))
    if q in prior or any(len(z&gs[v])>=.8*len(z|gs[v]) for v in cand):hits.append(ids[i])
print('prior',len(prior),'overlap',hits)
# Exploratory family rule. Group by identical normalized first question or shared long prefix or numeric template.
overlap=np.isin(ids,hits)
parent=list(range(len(ids)))
def root(i):
    while parent[i]!=i:i=parent[i]
    return i
dct={}
for i,q in enumerate(qq):
    t=norm(re.split(r'\b(?:solution|subproblem\s*\d+)\s*:',q,flags=re.I)[0])
    for k in [t,' '.join(t.split()[:20]),re.sub('[0-9]+','#',t)]:
        key=(src[i],k)
        if key in dct:parent[root(i)]=root(dct[key])
        dct[key]=i
cl=np.array([root(i) for i in range(len(ids))])
print('clusters',[(len(set(cl[src==j])),max(collections.Counter(cl[src==j]).values())) for j in range(3)])
with (O/'external_flags.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['id','cluster','solution_context','figure_reference','overlap']);w.writerows(zip(ids,cl,sol,fig,overlap))
def mat(pattern):
    return np.hstack([np.vstack([a[k] for k in sorted(a) if re.fullmatch('c056_'+pattern+'__'+d,k)]) for d in ds])
S,R,L=[mat('c052_arch._'+z+'8_s.*') for z in ['Strong','Random','Aligned']]
A,B,C,D=[mat('c051_'+z+'_.*') for z in 'ABCD']
mats=np.array([(p-q).mean(0)*100 for p,q in [(S,R),(S,L),(B,A),(C,B),(C,D)]])
rng=np.random.default_rng(99812)
for name,mask in [('all',src>=0),('no_overlap',~overlap),('no_figure_or_overlap',~(fig|overlap)),('no_figure_solution_overlap',~(sol|fig|overlap))]:
    mu=np.zeros(len(mats));boot=np.zeros((12000,len(mats)));sign=np.zeros((100000,len(mats)))
    for j in range(3):
        idx=(src==j)&mask
        c,g,n=np.unique(cl[idx],return_inverse=True,return_counts=True)
        blocks=np.stack([np.bincount(g,weights=x[idx]) for x in mats]).T
        mu+=blocks.sum(0)/n.sum()/3
        draw=rng.integers(len(c),size=(12000,len(c)))
        boot+=blocks[draw].sum(1)/n[draw].sum(1)[:,None]/3
        for k in range(0,len(sign),2500):
            sign[k:k+2500]+=(rng.integers(2,size=(2500,len(c)),dtype='int8')*2-1)@blocks/n.sum()/3
    ps=(1+(abs(sign)>=abs(mu)-1e-9).sum(0))/(1+len(sign))
    print(name,mask.sum(), 'SR SL BA CB CD rows mean lo hi P',np.round(np.vstack((mu,np.percentile(boot,[2.5,97.5],axis=0),ps)).T,4))

