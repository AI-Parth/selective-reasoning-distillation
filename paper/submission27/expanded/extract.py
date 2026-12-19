from pathlib import Path
import numpy as np,json,csv
R=Path('../../../results');V=R/'icml_v2';W=R/'icml_v3'
out={};refs={}
def ingest(tag,p):
 d={}
 for z in map(json.loads,p.open(encoding='utf8')):
  if 'cond' in z:
   ds=z['cohort']+'_'+z['cond']; i=(str(z['problem_id']),str(z.get('pos','')))
   if z['cohort']=='chain':ds+=str(z['depth'])
   if i in d.get(ds,{}):i=i+(len(d[ds]),)
   d.setdefault(ds,{})[i]=int(z['correct'])
  else:
   ds=z['ds'];i=str(z['id'])
   if ds not in ['gsm8k','math500_l1-3','svamp','gsm8k_dev','transfer_dev','calc_mawps','gsm_symbolic_500','multiarith','amc23']:continue
   assert refs.setdefault((ds,i),z['question'])==z['question'],(ds,i,p)
   assert i not in d.get(ds,{}),p
   d.setdefault(ds,{})[i]=int(z['correct'])
   if 'finish' in z:d.setdefault(ds+'_stops',{})[i]=int(z['finish']=='length')
 for ds,rows in d.items():
  k=tag+p.stem+'__'+ds
  ids=sorted(rows)
  assert refs.setdefault((tag,ds,'ids'),ids)==ids,k
  assert k not in out,k
  out[k]=np.array([rows[i] for i in ids],dtype='i1')
for pat in ['E1_*','E1C*','E4B*','E10*','E11*','E12*','E15_*','E16*','E22*','E24*','E25*','C021*']:
 for p in V.glob(pat+'/**/students/*_s?.jsonl'):ingest('',p)
for dr,pat,tag in [(V,'E19*','fork_'),(W,'C024*','prefix_'),(W,'C027*','transfer_'),(W,'C033*','cont_')]:
 for p in dr.glob(pat+'/**/'+('students' if tag=='cont_' else 'predictions')+'/*.jsonl'): ingest(tag,p)
for p in V.glob('E24*/**/e24_cov_*_s?.json'):
 x=json.loads(p.read_text())
 assert len(x['records'])==5
 for rec in x['records']: assert rec['param_sha256_unchanged']
 for j,key in enumerate(['corr_vs_pres_fail_aligned','corr_vs_pres_corr_teacher','corr_vs_pres_corr_parent','pres_teacher_vs_pres_parent']):
  a=[r['pairs'][key] for r in x['records']]
  out[p.stem+'__cos'+str(j)]=np.array([[r['primary_global_cos'],r['norm_a'],r['norm_b'],r['mb_neg_cos_frac']]+[r['by_layer']['layer_'+str(i).zfill(2)]['cos'] for i in range(28)] for r in a])
for p in V.glob('E5*/**/students/*_s0.jsonl'):ingest('',p)
np.savez_compressed('data/extended.npz',**out)
print(len(out))
for k in sorted(out):
 if k.endswith('__gsm8k'): print(k.split('__')[0],round(100*out[k].mean(),2),round(100*out[k.replace('gsm8k','math500_l1-3')].mean(),2) if k.replace('gsm8k','math500_l1-3') in out else '-')

