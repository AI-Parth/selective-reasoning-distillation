from pathlib import Path
import numpy as np,json,zipfile
root=Path('paper/dec17')
exec((root/'recount.py').read_text(encoding='utf-8-sig').split('for group,arms')[0])
arr={'base':base.astype('i1')}
for code in ['C025','C026','C028','C029']:
 for p in R.glob(code+'*/*/'+('predictions' if code=='C029' else 'students')+'/*.jsonl'):
  if 'prefix' in p.name:continue
  for cap in ([512,1024,2048,4096] if code=='C029' else [None]):
   for ds,v in series(p,cap).items():
    arr[p.stem+'_'+ds+('_'+str(cap) if cap else '')]=v.astype('i1')
np.savez_compressed(root/'outcomes.npz',**arr)
with zipfile.ZipFile(root/'ICML_Dec17_source.zip','w',compression=8) as z:
 for n in ['paper.md','paper.tex','build.py','recount.py','recount.txt','outcomes.npz','check_results.py','README.md']:z.write(root/n,n)
 for name in ['analysis/C022_review/recount.py','analysis/C022_review/results.txt','wave3/mask_audit.json','wave3/archive_check.json']:z.write(name)
 for name in ['c024_verified_stats.json','c026_3seed_verified_stats.json','c027_verified_stats.json','c029_verified_stats.json','c030_validation_mismatch.json']:
  z.write(next(R.rglob(name)),'summaries/'+name)
with zipfile.ZipFile(root/'ICML_Dec17_source.zip') as z:assert z.testzip() is None

