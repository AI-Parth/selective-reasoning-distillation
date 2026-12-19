"""Offline replay, no test-label fitting. Run with Python 3.12 from D:/Research.
Requires numpy, scipy, sklearn, existing analysis/e7_verifier.py and saved raw runs.
Routing policies receive answer strings and weights only. Saved labels score chosen candidates.
"""
from pathlib import Path
import json,sys,collections,hashlib,csv
import numpy as np
from scipy.stats import binomtest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
root=Path.cwd()
sys.path.insert(0,str(root/'analysis'))
import e7_verifier as v
v.ROOT=root
out=root/'results/icml_v2/accuracy_replay_dec14'
out.mkdir(exist_ok=True)
def read(f):return [json.loads(x) for x in f.open(encoding='utf8')]
def byid(rows):
 d={x['id']:x for x in rows}
 assert len(rows)==len(d)==1557
 return d
def load(tag):return byid(json.loads((root/'results/offline_vote'/f'{tag}_cache.json').read_text(encoding='utf8')))
A=load('c0mix_r32_e3');B=load('c0_r32_e3');C=load('base')
L=byid(read(root/'results/baselines/results/qwen3-1.7b.jsonl'))
Q=byid(read(root/'results/students_eval/students/c0mix_r32_e3.jsonl'))
assert A.keys()==B.keys()==C.keys()==L.keys()==Q.keys()
assert all(Q[i]['question']==L[i]['question'] and Q[i]['answer']==L[i]['answer'] for i in A)
X,y=v.load_train_split_a()
clf=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),max_iter=300,random_state=0)).fit(X,y)
# Learn within-question preferences on split A only, both pair orientations.
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax
train=[r for r in read(root/'results/scoring/rollouts/student.jsonl') if r['split']=='A']
groups=collections.defaultdict(list)
for idx,ex in enumerate(train):groups[ex['id']].append(idx)
assert len(train)==len(y) and all(len(ii)==2 for ii in groups.values())
order=np.array(list(groups.values())).ravel()
X,y=X[order],y[order]
assert not set(r['id'] for r in train).intersection(A)
scale=StandardScaler().fit(X)
xx=scale.transform(X)
delta=(xx[::2]-xx[1::2])*(y[::2]-y[1::2])[:,None]
delta=delta[y[::2]!=y[1::2]]
ranker=LogisticRegression(fit_intercept=False,max_iter=2000).fit(np.vstack([delta,-delta]),np.repeat([1,0],len(delta)))
print('Discordant training pairs',len(delta))
def confidence(tag,data):
 rows=v.load_test_candidates(tag)
 for r in rows:assert [x['ans'] for x in r['cands']]==[x['a'] for x in data[r['id']]['s']]
 p=clf.predict_proba(np.array([x['feats'] for r in rows for x in r['cands']],dtype=np.float32))[:,1].reshape(len(rows),16)
 rank=ranker.decision_function(scale.transform(np.array([x['feats'] for r in rows for x in r['cands']],dtype=np.float32))).reshape(len(rows),16)
 return {r['id']:w for r,w in zip(rows,p)},{r['id']:w for r,w in zip(rows,rank)}

pa,ra=confidence('c0mix_r32_e3',A);pb,rb=confidence('c0_r32_e3',B)
def vote(answers,weights):
 c=collections.Counter(a for a in answers if a is not None)
 if not c:return None,0,0
 counts=sorted(c.values(),reverse=True)+[0]
 score={a:0. for a in c}
 for a,w in zip(answers,weights):
  if a is not None:score[a]+=float(w)
 best=max(score,key=score.get)
 return answers.index(best),counts[0]-counts[1],c[best]
def decide(answers,weights,policy):
 if policy=='certified':
  scores={}
  for n,(answer,weight) in enumerate(zip(answers,weights),1):
   assert 0<=weight<=1
   if answer is not None:scores[answer]=scores.get(answer,0)+float(weight)
   leaders=sorted(scores.values(),reverse=True)+[0.,0.]
   if leaders[0]-leaders[1]>len(answers)-n+1e-8:break
 elif policy=='adaptive':
  for n in range(2,len(answers)+1):
   if vote(answers[:n],[1]*n)[1]>=2:break
 elif policy in ('fast','safe','exact'):
  for n in ([4,8,10,12,14,16] if policy=='exact' else [4,8,16]):
   top,margin,count=vote(answers[:n],weights[:n])
   if policy=='exact' and margin>len(answers)-n:break
   if policy=='safe' and count>=n*0.875:break
   if policy=='fast' and margin>=3 and count>=n/2:break
 elif policy=='cascade':
  for n in [4,8,16]:
   if vote(answers[:n],[1]*n)[1]>=3:break
 else:n=len(answers)
 j,margin,count=vote(answers[:n],weights[:n])
 route=(policy in ['cascade','route16'] and (margin<=2 or count<=n//4)) or (policy=='route4' and count<3) or (policy=='route2' and count<2)
 return j,n,route
R=[]
for i,r in A.items():
 a,b,c=[D[i]['s'] for D in [A,B,C]]
 assert all(D[i]['ds']==r['ds'] for D in [B,C,L,Q]) and len(a)==len(b)==len(c)==16
 t=L[i];w=pa[i].tolist();z=pb[i].tolist()
 row={'id':i,'ds':r['ds'],'methods':{}}
 def record(name,ok,small,big=0,chosen=None):
  row['methods'][name]=[int(ok),small,big,chosen]
 record('greedy06',Q[i]['correct'],Q[i]['n_tokens'])
 record('greedy17',t['correct'],0,t['n_tokens'])
 for name,pool,weights,policy in [
 ('SC4',a[:4],None,''),('SC8',a[:8],None,''),('SC16',a,None,''),('E7',a,w,''),
 ('early16',a,None,'adaptive'),('early8',a[:8],None,'adaptive'),
 ('mix8_8',a[:8]+b[:8],w[:8]+z[:8],''),('mix16_16',a+b,w+z,''),
 ('diverse16',a[:8]+b[:4]+c[:4],None,''),('diverse48',a+b+c,None,''),
 ('rank16',a,softmax(ra[i]).tolist(),''),('rank8',a[:8],softmax(ra[i][:8]).tolist(),''),
 ('rankblend',a,(softmax(ra[i]*0.5)*w).tolist(),''),
 ('rankmix',[s for pair in zip(a[:8],b[:8]) for s in pair],softmax([p for pair in zip(ra[i][:8],rb[i][:8]) for p in pair]).tolist(),''),
 ('certifiedE7',a,w,'certified'),('weightedFast',a,w,'fast'),('weightedSafe',a,w,'safe'),
 ('exactSC',a,None,'exact'),('weighted8',a[:8],w[:8],''),
 ('interleaved', [s for pair in zip(a[:8],b[:8]) for s in pair],[p for pair in zip(w,z) for p in pair],'fast'),
 ('route2',a[:2],None,'route2'),('route4',a[:4],None,'route4'),
 ('route16',a,w,'route16'),('cascade',a,w,'cascade')]:
  j,n,route=decide([x['a'] for x in pool],weights or [1]*len(pool),policy)
  cost=sum(x['n'] for x in pool[:n])
  if route:record(name,t['correct'],cost,t['n_tokens'],'1.7B')
  elif j is None:record(name,False,cost)
  else:record(name,pool[j]['ok'],cost,0,pool[j]['a'])
 row['margin']=vote([x['a'] for x in a],[1]*16)[1]
 row['oracle']=int(any(x['ok'] for x in a))
 R.append(row)
with (out/'per_question.jsonl').open('w',encoding='utf8') as f:
 for x in R:f.write(json.dumps(x)+'\n')
def contrast(x):
 a=int((x>0).sum());b=int((x<0).sum());N=len(x)
 boot=np.random.default_rng(143).multinomial(N,[a/N,b/N,1-(a+b)/N],20000)
 lo,hi=np.percentile((boot[:,0]-boot[:,1])*100/N,[2.5,97.5])
 return [a,b,round(100*x.mean(),2),round(lo,2),round(hi,2),float(binomtest(a,a+b).pvalue) if a+b else 1.]
S=[]
for ds in ['gsm8k','math500_l1-3']:
 rr=[r for r in R if r['ds']==ds]
 assert len(rr)==(1319 if ds=='gsm8k' else 238)
 m={k:np.array([r['methods'][k][:3] for r in rr]) for k in rr[0]['methods']}
 print(ds,'method correct accuracy small_tokens large_tokens call% wins losses delta CI p vs E7')
 assert all(x['methods']['certifiedE7'][3]==x['methods']['E7'][3] and x['methods']['certifiedE7'][0]==x['methods']['E7'][0] for x in rr)
 assert np.array_equal(m['SC16'][:,0],m['exactSC'][:,0])
 for k,a in m.items():
  q=[k,int(a[:,0].sum()),round(a[:,0].mean()*100,2),round(a[:,1].mean(),1),round(a[:,2].mean(),1),round((a[:,2]>0).mean()*100,2)]
  for ref in ['E7','greedy17','SC16']:
   u=contrast(a[:,0]-m[ref][:,0])
   if ref=='E7' and k.startswith('rank'):print(*q,*u[:-1],round(u[-1],5))
   S.append([ds,len(rr)]+q+[ref]+u)
 for lo,hi in [(0,2),(3,6),(7,16)]:
  idx=[lo<=r['margin']<=hi for r in rr]
  print(lo,sum(idx),*[round(100*m[k][idx,0].mean(),2) for k in ['E7','greedy17']],sum(r['oracle'] for r in rr if lo<=r['margin']<=hi))
with (out/'policies.csv').open('w',newline='',encoding='utf8') as f:
 writer=csv.writer(f);writer.writerow('dataset n method correct accuracy_pct small_tokens large_tokens large_call_pct reference wins losses delta_pp ci_low ci_high paired_p'.split());writer.writerows(S)

