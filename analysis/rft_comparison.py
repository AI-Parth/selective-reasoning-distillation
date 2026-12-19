"""Order-based sensitivity analysis. Both scripts call branch.load_sets and restore GSM8K then MATH order."""
import json,numpy as np
from scipy.stats import binomtest
from pathlib import Path
def compare():
    a,b=[json.loads(Path('results/'+f).read_text()) for f in ['mixed_summary.json','rft_summary.json']]
    out={}
    for ds,sl in [('gsm8k',slice(0,1319)),('math500_l1-3',slice(1319,1557))]:
        for kind in b['configs']:
            def get(r):
                cfg=r['configs'][kind][ds]
                v=np.array(r['items'][kind][sl],int)
                assert len(v)==cfg['n'] and abs(v.mean()-cfg['acc'])<.000051
                return v,round(cfg['base_tokens']+cfg['extra_tokens'],1)
            x,n=get(a)
            y,m=get(b)
            w,l=int(sum(y>x)),int(sum(x>y))
            out[ds+'_'+kind]=dict(before=x.mean(),after=y.mean(),tokens=[n,m],wins=w,losses=l,p=binomtest(w,l+w).pvalue if w+l else 1.)
    Path('results/rft_comparison.json').write_text(json.dumps(out,indent=2))
    for k,v in out.items():print(k,round(v['p'],4),v['wins'],v['losses'],v['tokens'])
if __name__=='__main__':compare()
