"""Run from repository root with Python 3 and numpy. Reads existing outputs only."""
import json,numpy as np
from pathlib import Path
R=Path('results/icml_v3')
G,M='gsm8k','math500_l1-3'
def rows(p):
 with p.open(encoding='utf8') as f:
  for line in f:yield json.loads(line)
def one(pattern):
 p,=R.glob(pattern)
 return p
ref={}
def series(p,cap=None):
 out={}
 for z in rows(p):
  ds,i=z['ds'],z['id']
  if ds not in (G,M):continue
  assert ref.setdefault((ds,i),(z['question'],str(z['answer'])))==(z['question'],str(z['answer']))
  assert i not in out.setdefault(ds,{})
  v=z['by_cap'][str(cap)] if cap else z
  out[ds][i]=int(v['correct'])
 return {ds:np.array([v[k] for k in sorted(v)]) for ds,v in out.items()}
def ci(x):
 v=x.mean(0);n=len(v);rng=np.random.default_rng(141217)
 a=np.concatenate([rng.choice(v,(200,n)).mean(1) for _ in range(50)])
 return np.round(100*np.array([v.mean(),*np.quantile(a,[.025,.975])]),3)
def mean(x):return np.round(x.mean(1)*100,2)
base=series(Path('results/baselines/results/qwen3-0.6b.jsonl'))[G]
for group,arms in [('C026',['strong_0','strong_4','strong_8','strong_16','mod_8','rand_8']),('C025',['spread','cluster','random'])]:
 data={}
 for arm in arms:
  prefix='c026_' if group=='C026' else 'wave57_'
  ps=[one(f'{group}*/*/students/{prefix}{arm}_s{s}.jsonl') for s in range(3)]
  vals=[series(p) for p in ps]
  x,y=[np.stack([z[ds] for z in vals]) for ds in (G,M)]
  assert x.shape==(3,1319) and y.shape==(3,238)
  data[arm]=x,y
  logs=[json.loads((p.parents[1]/'adapters'/p.stem/'train_log.json').read_text()) for p in ps]
  assert [t['seed'] for t in logs]==[0,1,2]
  if group=='C026':assert len({t['pos_mask_sha256'] for t in logs})==1 and all(t['n_train_items']==1950 for t in logs)
  print(arm,mean(x),mean(y),'means',round(x.mean()*100,3),round(y.mean()*100,3),'repair/loss',((x-base)==1).sum(1),((x-base)==-1).sum(1),'steps',[t['steps'] for t in logs])
 for a,b in ([('strong_8','strong_0'),('strong_4','strong_0'),('strong_16','strong_0'),('strong_8','mod_8'),('strong_8','rand_8'),('strong_16','strong_8'),('strong_8','strong_4')] if group=='C026' else [('spread','cluster'),('spread','random')]):
  d,m=[i-j for i,j in zip(data[a],data[b])]
  print(a,b,mean(d),ci(d),ci(m),'repair/retain net',d[:,base==0].sum(),d[:,base==1].sum(),'replication only',ci(d[1:]))
for p in R.glob('C029*/*/predictions/*.jsonl'):
 counts={}
 for z in rows(p):
  n=len(z['gen_token_ids']);assert n==z['n_tokens_4096']
  prev=None
  for t,v in sorted(z['by_cap'].items(),key=lambda pair:int(pair[0])):
   assert v['n_tokens']==min(n,int(t))
   if prev and not prev['truncated']:assert v['correct']==prev['correct']
   prev=v
   counts.setdefault((z['ds'],t),[]).append(v['correct'])
 print(p.stem,[[sum(counts[ds,t]) for t in ['512','1024','2048','4096']] for ds in (G,M)])
for p in R.glob('C028*/*/students/*_s?.jsonl'):
 x=series(p);print(p.stem,[round(100*x[t].mean(),2) for t in (G,M)])

for ds in [G,M]:
 def capdata(p,t):return series(one('C029*/*/predictions/*'+p+'*.jsonl'),t)[ds]
 a,b=[[capdata(k,t) for t in [1024,4096]] for k in ['cov_100pct','cov_75pct']]
 for d in [a[0]-b[0],a[1]-b[1],a[1]-b[1]-a[0]+b[0]]:
  print(ds,ci(d[None,:]))
 for model in [58,59]:
  u,v=[series(one(f'C028*/*/students/wave{model}_{k}_s0.jsonl'))[ds] for k in ['swap','retain']]
  print(ds,model,ci((u-v)[None,:]))

