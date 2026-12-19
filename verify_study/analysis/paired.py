import numpy as np,json
from pathlib import Path
from scipy.stats import binomtest
z=np.load('results/accuracy.npz')
out={}
for ds in np.unique(z['ds']):
    m=z['correct'][:,z['ds']==ds]
    base,dense,e,r,E,R,f,n=m
    report=dict(accuracy=dict(zip(z['models'],m.mean(1).tolist())))
    for name,d in [('short',e-r),('long',E-R),('interaction',E-R-e+r),('dense_gap',E-dense),('fork',f-base),('flip_vs_control',f-n)]:
        rng=np.random.default_rng(41)
        bs=[rng.choice(d,len(d)).mean()*100 for _ in range(5000)]
        v=dict(pp=100*d.mean(),ci=np.percentile(bs,[2.5,97.5]).tolist())
        if name!='interaction':
            v['p']=binomtest(int(sum(d>0)),int(sum(d!=0))).pvalue
        report[name]=v
    out[ds]=report
Path('results/paired.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
