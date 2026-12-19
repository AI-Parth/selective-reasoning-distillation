import json,numpy as np
from pathlib import Path
from collections import Counter
R=Path('results/icml_v4')
def read(p):return [json.loads(l) for l in p.open(encoding='utf8')]
def get(n):
 p,=R.glob('C036*/*/predictions/'+n+'.jsonl')
 return sorted(read(p),key=lambda z:z['id'])
b=get('base_qwen3_06b')
B=np.array([z['correct'] for z in b],int)
np.seterr(invalid='ignore') # Some AMC resamples lack base-correct examples. Do not infer AMC subgroup effects.
print(len(set(' '.join(z['question'].lower().split()) for z in b)),Counter(z['id'].split('-')[1] for z in b if z['ds']=='aqua_num_500'))
ds=np.array([z['ds'] for z in b])
ix=[np.where(ds==d)[0] for d in ['orca_math_500','aqua_num_500','aimo_amc','gsm_plus_600']]
def arm(n):
 a=[]
 for s in range(3):
  v=get(n+'_s'+str(s))
  assert len(v)==len(b) and all(all(i[k]==j[k] for k in ['id','question','answer','template_id']) for i,j in zip(v,b))
  a.append([i['correct'] for i in v])
 return np.array(a,int)
def ci(x):return np.round(np.nanpercentile(x,[2.5,97.5])*100,3)
rng=np.random.default_rng(234)
for a,c in [('c026_strong_8','c026_strong_0'),('wave58_notch','wave58_retain'),('e5_kl_prop','e5_sparse_topkl')]:
 d=arm(a)-arm(c);v=d.mean(0);print(a)
 boots=[];seeds=[]
 for ind in ix+[np.concatenate(ix[:3])]:
  _,g=np.unique([b[i]['template_id'] for i in ind],return_inverse=True)
  arr=np.stack([np.bincount(g,weights=w[ind]) for w in [v,np.ones(len(b)),v*(1-B),1-B,v*B,B]],1)
  s=np.vstack([arr[rng.integers(len(arr),size=(200,len(arr)))].sum(1) for _ in range(50)])
  y=s[:,0]/s[:,1];boots.append(y);seeds.append(d[:,ind].mean(1))
  print(ds[ind[0]],len(ind),len(arr),np.round(100*seeds[-1],2),round(v[ind].mean()*100,2),ci(y),'R-K',ci(s[:,2]/s[:,3]-s[:,4]/s[:,5]))
 macro=np.mean(boots[:3],0)
 print('macro',100*np.mean(seeds[:3],0),100*np.mean(seeds[:3]),ci(macro),'p',2*np.mean(macro<=0))

print("Question duplicates, pooled and related effects and AQuA split sensitivity")
from collections import defaultdict
byq=defaultdict(list)
for z in b:byq[' '.join(z['question'].lower().split())].append((z['id'],z['answer'],z['template_id']))
print([v for v in byq.values() if len(v)>1])
for k in ['c026_strong_8','wave58_notch','e5_kl_prop']:
 c={'c026_strong_8':'c026_strong_0','wave58_notch':'wave58_retain','e5_kl_prop':'e5_sparse_topkl'}[k]
 d=(arm(k)-arm(c)).mean(0)
 for j in [np.concatenate(ix[:3]),ix[3],ix[1][[b[i]['id'].startswith('aqua-train') for i in ix[1]]],ix[1][[not b[i]['id'].startswith('aqua-train') for i in ix[1]]]]:
  print(k,len(j),np.round([100*d[j].mean(),100*d[j[B[j]==0]].mean(),100*d[j[B[j]==1]].mean()],3))
for a,c in [('c026_strong_8','c026_strong_0'),('wave58_notch','wave58_retain'),('wave59_notch','wave59_retain')]:
 data={}
 for armname in [a,c]:
  for i in range(3):
   glob='C037*/*/predictions' if not a.startswith('wave59') else 'C038*/*/students' if armname==a else '../icml_v3/C028*/*/students'
   p,=R.glob(glob+'/'+armname+'_s'+str(i)+'.jsonl')
   for t in read(p):
    key=(t['ds'],t['id'])
    if 'by_cap' in t:
     assert len(t['gen_token_ids'])==t['n_tokens_4096']
     v=[int(t['by_cap'][str(l)]['correct']) for l in (1024,4096)]
    else:v=[int(t['correct'])]
    if key not in data:data[key]=[t['question'],str(t['answer']),[]]
    assert data[key][:2]==[t['question'],str(t['answer'])]
    data[key][2].append(v)
 for ds0 in set(k[0] for k in data):
  x=np.array([v[2] for k,v in data.items() if k[0]==ds0])
  print(a,ds0,x.shape,np.round(100*(x[:,:3]-x[:,3:]).mean((0,1)),2))

print("Interaction order C026, E5, difference. Within each row N, effect, 95% CI, seed estimates.")
u=arm('c026_strong_8')-arm('c026_strong_0')
e=arm('e5_kl_prop')-arm('e5_sparse_topkl')
rng=np.random.default_rng(777)
for j in [np.concatenate(ix[:3]),ix[3]]:
 _,g=np.unique([b[i]['template_id'] for i in j],return_inverse=True)
 def effect(d):
  z=d.mean(0)
  arr=np.stack([np.bincount(g,weights=w[j]) for w in [z*(1-B),1-B,z*B,B]],1)
  delta=lambda a:100*(a[...,0]/a[...,1]-a[...,2]/a[...,3])
  v=np.concatenate([delta(arr[rng.integers(len(arr),size=(200,len(arr)))].sum(1)) for _ in range(50)])
  print(len(j),delta(arr.sum(0)),np.percentile(v,[2.5,97.5]),100*(d[:,j[B[j]==0]].mean(1)-d[:,j[B[j]==1]].mean(1)))
 for d in [u,e,u-e]:effect(d)
for a,c in [('c026_strong_8','c026_strong_0'),('wave58_notch','wave58_retain')]:
 d=arm(a)-arm(c)
 for split in ['all','exclude_aqua_train']:
  h=np.array([i for i in np.concatenate(ix[:3]) if b[i]['id']!='orca-4952' and (split=='all' or not b[i]['id'].startswith('aqua-train'))])
  print(a,split,len(h),d[:,h].mean()*100)


