import json,hashlib, re, numpy as np
from pathlib import Path
V=Path("results/icml_v6")
def get(s):return json.loads(next(V.glob(s)).read_text(encoding="utf8"))
import csv
O=Path(__file__).parent
a=dict(np.load(O/'grades.npz'))
cache=O/'references.npz'
if not cache.exists():
    v=np.load('analysis/review_response/review_inputs.npz')
    np.savez_compressed(cache,**{k:v[k] for k in v.files if k.startswith(('greedy__','draws__'))})
rev=np.load(cache)
rng=np.random.default_rng(414112)
def write(name,arr):
    with (O/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(arr[0]));w.writeheader();w.writerows(arr)
def sig(x):
    x=x[x!=0];v,n=np.unique(np.round(np.abs(x),13),return_counts=True)
    obs=abs(x.sum());r=np.zeros(200000)
    for w,m in zip(v,n):r+=w*(2*rng.binomial(m,.5,size=len(r))-m)
    return (1+np.sum(abs(r)>=obs-1e-9))/(1+len(r))
def ci(z):return '/'.join('%.3f'%v for v in np.percentile(z,[2.5,97.5]))
def summarize(name,mat,base,p=None,src=None):
    x=100*mat.mean(0);n=len(x)
    b=base.astype(bool);f=x[~b].mean();k=x[b].mean()
    assert abs(x.mean()-f*(1-b.mean())-k*b.mean())<1e-7
    ws=np.where(b,-1/b.sum(),1/(~b).sum())
    d=dict(cohort=ds,contrast=name,pp=x.mean(),R=f,K=k,D=f-k,p=sig(x/n),pD=sig(x*ws),
           paired_pp=' '.join('%.3f'%t for t in (100*mat.mean(1))),base_correct=b.sum(),n=n)
    if len(mat)==6:
        av=mat.reshape(3,2,-1).mean((1,2))*100
        d.update(archive_pp=' '.join('%.3f'%v for v in av),archive_sd=av.std(ddof=1),leave_out=' '.join('%.3f'%v for v in (av.sum()-av)/2))
    if p is not None:d['softD']=np.average(x,weights=1-p)-np.average(x,weights=p)
    if src is not None:
        subsets=[np.flatnonzero(src==i) for i in np.unique(src)]
        d['macro']=np.mean([x[g].mean() for g in subsets])
        d['macro_p']=sig(np.concatenate([x[g]/len(g)/len(subsets) for g in subsets]))
        d['source_pp']=' '.join('%.3f'%x[g].mean() for g in subsets)
        d['paired_macro']=' '.join('%.3f'%j for j in np.mean([100*mat[:,g].mean(1) for g in subsets],axis=0))
    else:subsets=[np.arange(n)]
    samp=[]
    for _ in range(20):
        z=[rng.choice(g,(600,len(g))) for g in subsets];idx=np.hstack(z)
        xx=x[idx];bb=b[idx];t=xx.sum(1);s=bb.sum(1);h=(bb*xx).sum(1)
        r=(t-h)/(n-s);q=h/s
        c={'pp_ci':t/n,'R_ci':r,'K_ci':q,'D_ci':r-q}
        if p is not None:
            u=p[idx];w=u.sum(1);j=(xx*u).sum(1);c['softD_ci']=(t-j)/(n-w)-j/w
        if src is not None:c['macro_ci']=np.mean([x[g].mean(1) for g in z],axis=0)
        samp.append(c)
    for key in samp[0]:d[key]=ci(np.concatenate([e[key] for e in samp]))
    return d
def stack(reg,ds,pre=''):
    keys=sorted(k for k in a if re.fullmatch(pre+reg+'__'+ds,k))
    assert keys,reg
    return np.vstack([a[k] for k in keys])
def arms(ds,pre=''):
    return {**{t:stack('c051_'+t+'_.*',ds,pre) for t in ('ABCD' if pre else 'ABCDE')},
            **{t:stack('c052_arch[123]_'+t+'8_s.*',ds,pre) for t in ['Strong','Random','Aligned']}}
results=[];churn=[]
pairs=[('B','A'),('C','B'),('C','D'),('Strong','Random'),('Strong','Aligned'),('Random','Aligned')]
for ds in ('gsm8k','math500_l1-3'):
    b=a['base__'+ds];assert np.array_equal(b,rev['greedy__'+ds])
    p=rev['draws__'+ds].mean(1)
    m=arms(ds)
    for h,l in pairs+[('E','C'),('E','D'),('D','A')]:
        n=min(len(m[h]),len(m[l]));y=m[h][:n];z=m[l][:n]
        results.append(summarize(h+'-'+l,y-z,b,p))
        for group,ix in [('all',b>=0),('wrong',b==0),('correct',b==1)]:
            same=lambda v: 100*np.mean([v[i,ix]!=v[j,ix] for i in range(n) for j in range(i) if n!=6 or i//2==j//2])
            churn.append(dict(ds=ds,pair=h+'-'+l,group=group,cross=100*np.mean(y[:,ix]!=z[:,ix]),same_first=same(y),same_second=same(z),wins=int((y[:,ix]>z[:,ix]).sum()),losses=int((y[:,ix]<z[:,ix]).sum())))
    r=stack('rand_lora.*',ds)
    results.append(summarize('noise-base',r-b,b,p))
    print(ds,'rand churn',100*np.mean(r!=b))
    for mode in ['static','refresh']:
        for t in ['Strong','Random']:m[t+mode]=stack('c054_'+t+'8_'+mode+'_s.',ds)
    s,r,u,v=[m[k] for k in ('Strongstatic','Randomstatic','Strongrefresh','Randomrefresh')]
    for name,t in [('S-static minus R-static',s-r),('S-refresh minus R-refresh',u-v),('S refresh effect',u-s),('R refresh effect',v-r),('refresh interaction',(u-v)-(s-r))]:
        results.append(summarize(name,t,b))
    results.append(summarize('thinking S-R',stack('c055_think_Strong.*',ds)-stack('c055_think_Random.*',ds),a['c055_think_base__'+ds]))
ds='external';sets=['minervamath_test','mmlu_pro_math_test','mmlu_pro_physics_test']
ar=[arms(g,'c056_') for g in sets]
b=np.concatenate([a['c056_base__'+g] for g in sets]);src=np.repeat([0,1,2],[270,400,300])
for h,l in pairs:
    z=np.hstack([w[h]-w[l] for w in ar])
    results.append(summarize(h+'-'+l,z,b,src=src))
    for j,sub in enumerate(sets):
        ds=sub;results.append(summarize(h+'-'+l,z[:,src==j],b[src==j]))
    ds='external'
prim=[(results[i],'p') for i in range(3)]
for family in [prim,[(results[3],'p'),(results[3],'pD')]]:
    v=0
    for j,(row,k) in enumerate(sorted(family,key=lambda x:x[0][x[1]])):
        v=max(v,row[k]*(len(family)-j));row[k+'_Holm']=min(1,v)
keys=list(dict.fromkeys(k for r in results for k in r))
write('effects.csv',[{k:round(r[k],7) if isinstance(r.get(k),float) else r.get(k,'') for k in keys} for r in results])
write('churn.csv',churn)
for r in results:
    if r['cohort'] in ('gsm8k','external','math500_l1-3'):
        print(r['cohort'],r['contrast'],*(round(r[k],4) if isinstance(r[k],float) else r[k] for k in ['pp','pp_ci','p','R','K','D','D_ci','pD','softD','macro','macro_ci','macro_p','source_pp','paired_pp'] if k in r))

