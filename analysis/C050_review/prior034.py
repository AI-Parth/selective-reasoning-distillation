from pathlib import Path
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
V=Path('results/icml_v2')
data={}
def add(name,ps):
 vals=[series(p) for p in ps]
 data[name]=[np.stack([v[ds] for v in vals]) for ds in [G,M]]
 x,y=data[name]
 assert x.shape[1]==1319 and y.shape[1]==238
 print(name,mean(x),round(100*x.mean(),2),mean(y),round(100*y.mean(),2),'repair/loss','n/a' if name.startswith('59') else (((x-base)==1).sum(1),((x-base)==-1).sum(1)))
for k in ['58_notch','58_swap','58_retain','59_swap','59_retain']:
 ps=[one(f'C028*/*/students/wave{k}_s{i}.jsonl') for i in range(3)]
 logs=[json.loads((p.parents[1]/'adapters'/p.stem/'train_log.json').read_text(encoding='utf8')) for p in ps]
 assert [t['seed'] for t in logs]==[0,1,2] and len(set(t.get('pos_mask_sha256') or t['mask_sha256'] for t in logs))==1
 add(k,ps)
for k in [25,50,75]:
 add(str(k),[next(p for p in V.glob(f'*/*/students/c006_cov_{k}pct_s{i}.jsonl') if p.parents[1].name!='e21_s1s2') for i in range(3)])
for k in ['strong_16','strong_8','strong_0']:
 add(k,[one(f'C026*/*/students/c026_{k}_s{i}.jsonl') for i in range(3)])
for p in R.glob('C033*/*/students/*.jsonl'):add(p.stem[4:].replace('_s0',''),[p])
def diff(a,b):
 d,m=[i-j for i,j in zip(data[a],data[b])]
 print(a,b,ci(d),ci(m),'rep/ret','n/a' if a.startswith('59') else (d[:,base==0].sum(),d[:,base==1].sum()),'wins losses', (d>0).sum(1),(d<0).sum(1))
 return d,m
for k in ['58_retain','58_swap','25','50','75','strong_16','strong_8']:
 d,m=diff('58_notch',k)
 if k=='58_retain':print('replications',ci(d[1:]),ci(m[1:]))
diff('58_retain','50')
a=diff('59_swap','59_retain');b=diff('58_swap','58_retain')
print('interaction',[ci(i-j) for i,j in zip(a,b)])
diff('targeted_discordant_paired','unchanged_parent')
diff('targeted_discordant_paired','same_mask_teacher_only')
s=json.loads(one('C033*/*/c033_split_audit.json').read_text(encoding='utf8'))
print({k:len(v) if isinstance(v,list) else str(v)[:40] for k,v in s.items()})

assert len(set(s['retained_mine_ids']))==305 and len(set(s['dev_ids']))==256 and not set(s['retained_mine_ids'])&set(s['dev_ids'])
def norm(t):return ' '.join(t.lower().split())
p=one('C033*/*/students/e23_unchanged_parent.jsonl')
dev={norm(z['question']) for z in rows(p) if z['ds']=='transfer_dev'}
assert set(s['dev_ids'])=={z['id'] for z in rows(p) if z['ds']=='gsm8k_dev'}
for p in R.glob('C033*/*/students/*.jsonl'):
 print(p.stem,[(ds,len(v),sum(v)) for ds in ['gsm8k_dev','transfer_dev'] for v in [[r['correct'] for r in rows(p) if r['ds']==ds]]])
def strat(d):
 z=d.mean(0);rng=np.random.default_rng(123)
 a,b=[z[base==i] for i in (0,1)]
 boot=lambda v:np.concatenate([rng.choice(v,(200,len(v))).mean(1) for _ in range(50)])
 print('conditional repair/retain',ci(d[:,base==0]),ci(d[:,base==1]),'diff',np.round(100*np.r_[a.mean()-b.mean(),np.quantile(boot(a)-boot(b),[.025,.975])],2))
for x,y in [('strong_8','strong_0'),('58_notch','58_retain'),('58_notch','75')]:
 print(x,y);strat(data[x][0]-data[y][0])
pred=one('C027*/*/predictions')
forms=json.loads((pred.parent/'c027_benchmarks.json').read_text(encoding='utf8'))
print('MultiArith exact overlap',len(dev & {norm(z['question']) for z in forms if z['ds']=='multiarith'}))
from collections import defaultdict
sets=defaultdict(set)
for z in forms: sets[z['ds']].add(norm(z['question']))
print('unique',len(set.union(*sets.values())),len(sets['multiarith']),len(sets['multiarith']&sets['calc_mawps']))
print('base',base.sum(),len(base))
print('C027 order: span-global, 16-0, 32-0, 64-48')
for ds in ['gsm_symbolic_500','multiarith','calc_mawps','amc23']:
 keys={(z['id'],z['question'],str(z['answer'])) for z in forms if z['ds']==ds}
 def mat(name,seeds=3):
  out=[]
  for i in range(seeds):
   vals={(z['id'],z['question'],str(z['answer'])):int(z['correct']) for z in rows(pred/(name+'_s'+str(i)+'.jsonl')) if z['ds']==ds}
   assert vals.keys()==keys
   out.append([vals[k] for k in sorted(keys)])
  return np.array(out)
 if ds=='multiarith':
  a=mat('e5_kl_prop')-mat('e5_sparse_topkl')
  ix=np.array([norm(k[1]) not in dev for k in sorted(keys)])
  print("remaining MultiArith",ix.sum(),mean(a[:,ix]),ci(a[:,ix]))
 print(ds,len(keys))
 for d in [mat('e5_kl_prop')-mat('e5_sparse_topkl'),mat('c006_cov_25pct')-mat('c006_cov_0pct'),mat('c006_cov_50pct')-mat('c006_cov_0pct'),mat('c006_cov_100pct',1)-mat('c006_cov_75pct',1)]:print(mean(d),ci(d))


