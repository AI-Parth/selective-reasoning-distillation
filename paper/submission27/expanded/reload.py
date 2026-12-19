from pathlib import Path
import numpy as np,json
R=Path('../../../results');V=R/'icml_v2';W=R/'icml_v3'
out={k:np.array(v,dtype=float) if v.dtype==object else v for k,v in np.load('data/extended.npz',allow_pickle=True).items()}
for line in next(V.glob('E21*/e21_s1s2_v2/*.log')).open(encoding='utf8'):
 if 'fix_flip' in line and 'c006_cov_' in line:
  name,rec=json.loads(line.strip().lstrip(','))['data'].split(' ',1);t=json.loads(rec);out[name+'__local']=np.array([t[n] for n in ['fix_flip','fix_noflip','keep_agree','agree_all']])
np.savez_compressed('data/extended.npz',**out)
print(out['fork_redraw'].sum(0));print([x for x in out if 'transfer_' in x and 'amc23' in x][:5]);print([(k,v.shape) for k,v in out.items() if k.startswith('e13b_prosp_low_32')])

