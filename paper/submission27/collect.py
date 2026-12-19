from pathlib import Path
import numpy as np,json,re
R=Path('results');o=Path('paper/submission27/reanalysis');o.mkdir(exist_ok=True)
p={};ref={};T={}
G='gsm8k';M='math500_l1-3'
def add(name,file,restrict=None,cap=None):
 for line in file.open(encoding='utf8'):
  z=json.loads(line);d=z['ds']
  if restrict and d not in restrict:continue
  i=z['id']
  assert ref.setdefault((d,i),z['question'])==z['question']
  assert i not in p.setdefault(name+'__'+d,{})
  p[name+'__'+d][i]=int((z if cap==None else z['by_cap'][str(cap)])['correct'])
  if 'template_id' in z:T[d,i]=z['template_id']
add('base',R/'baselines/results/qwen3-0.6b.jsonl',[G,M])
for file in (R/'icml_v2').glob('*/*/students/*.jsonl'):
 if re.fullmatch(r'(e5_fixed_64|e5_kl_prop|e5_sparse_topkl|c006_cov_.*pct)_s[012]',file.stem) and file.parents[1].name!='e21_s1s2':add(file.stem,file,[G,M])
for file in (R/'icml_v3').glob('C*/*/students/*_s?.jsonl'):
 if file.stem.startswith(('wave57','wave58','c026','wave59')):add(file.stem,file,[G,M])
for file in (R/'icml_v4').glob('C036*/*/predictions/*.jsonl'):
 add(file.stem,file)
for file in (R/'icml_v4').glob('C037*/*/predictions/*.jsonl'):
 for t in [512,1024,2048,4096]:add('cap'+str(t)+'_'+file.stem,file,cap=t)
for file in (R/'icml_v4').glob('C038*/*/students/*_s?.jsonl'):add(file.stem,file,[G,M])
for file in (R/'icml_v5').rglob('*.jsonl'):
 if 'secondary' in file.parts and file.stem=='llama32_1b_base':continue
 add(file.stem,file)
out={}
for key,y in p.items():
 d=key.split('__')[-1];ids=sorted(i for t,i in ref if t==d)
 assert set(ids)==set(y),key
 out[key]=np.array([y[i] for i in ids],dtype='i1')
 if d=='gsm_plus_600':out['cluster']=np.unique([T[d,i] for i in ids],return_inverse=True)[1]
 if d=='orca_math_500':out['dedup']=np.array([i!='orca-4952' for i in ids])
 if d in ['gsm_hard_400','aqua_rat_test_num']:
  norm=lambda v:' '.join(v.lower().split())
  prev={norm(q) for (t,i),q in ref.items() if t in (G,'aqua_num_500')}
  out['keep__'+d]=np.array([norm(ref[d,i]) not in prev for i in ids])
import csv
near={r['id'] for r in csv.DictReader(open('analysis/C050_review/near.csv',encoding='utf8'))}
out['strict']=out['keep__gsm_hard_400'] & np.array([i not in near for i in sorted(i for t,i in ref if t=='gsm_hard_400')])
assert out['strict'].sum()==198
np.savez_compressed(o/'outcomes.npz',**out)
print(len(out))

