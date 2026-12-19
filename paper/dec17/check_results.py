from pathlib import Path
import numpy as np
a=np.load(Path(__file__).with_name('outcomes.npz'))
def ci(x):
 v=x.mean(0);n=len(v);rng=np.random.default_rng(141217)
 a=np.concatenate([rng.choice(v,(200,n)).mean(1) for _ in range(50)])
 return np.round(100*np.array([v.mean(),*np.quantile(a,[.025,.975])]),3)

def get(arm,ds):
 prefix='wave57_' if arm in ['spread','cluster','random'] else 'c026_'
 return np.stack([a[f'{prefix}{arm}_s{s}_{ds}'] for s in range(3)])
for ds in ['gsm8k','math500_l1-3']:
 for left,right in [('strong_8','strong_0'),('strong_8','mod_8'),('strong_8','rand_8'),('strong_4','strong_0'),('strong_8','strong_4'),('strong_16','strong_0'),('spread','cluster')]:
  d=get(left,ds)-get(right,ds)
  print(ds,left,right,ci(d))
  if ds=='gsm8k':print('repair and retention',d[:,a['base']==0].sum(),d[:,a['base']==1].sum())
 def gap(t):return a[f'c006_cov_100pct_s0_{ds}_{t}']-a[f'c006_cov_75pct_s0_{ds}_{t}']
 print(ds,'change in gap',ci((gap(4096)-gap(1024))[None,:]))

