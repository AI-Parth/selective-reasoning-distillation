from pathlib import Path
import json,numpy as np
V=Path('../../../results/icml_v3')
a=np.load('data/outcomes.npz');b=np.load('data/extended.npz')
print('common',len(set(a)&set(b)),[k for k in set(a)&set(b) if not np.array_equal(a[k],b[k])]);print([k for k in b if not np.isfinite(b[k]).all()][:10])
for p in V.glob('C024*/**/predictions/e5*_s1.jsonl'):
 print(p.stem,[(z['cond'],z['correct']) for z in map(json.loads,p.open()) if z['problem_id']=='chain-1-0'])
for name in ['e5_kl_prop','e5_sparse_topkl']:
 for c in ['D','E','omit','equiv']:
  print(name,c,[b['prefix_'+name+'_s'+s+'__gsm_'+c].sum() for s in '12'])
print('missed',[(k,b[k]) for k in b if k.endswith('suffix_check')])
