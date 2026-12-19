"""Question-level recount for Which Tokens Should a Student Revisit?"""
from pathlib import Path
import numpy as np
data = dict(np.load(Path(__file__).with_name('outcomes.npz'), allow_pickle=False))
rng = np.random.default_rng(711)
N = 10000
g,m = 'gsm8k','math500_l1-3'
first = ['orca_math_500','aqua_num_500','aimo_amc']
follow = ['aqua_rat_test_num','theoremqa_test_num','aime_24_25_test']
shift = ['gsm_hard_400']
pairs = [('c026_strong_8','c026_strong_0'),('wave58_notch','wave58_retain'),('e5_kl_prop','e5_sparse_topkl')]
def run(name,ds):
    return np.array([data[f'{name}_s{i}__{ds}'] for i in range(3)],float)
def delta(pair,ds):
    return np.subtract(*[run(x,ds) for x in pair]).mean(axis=0)
def boot(v):
    # Sampling frequencies of unique differences is equivalent to resampling rows.
    u,c = np.unique(v,return_counts=True)
    return (rng.multinomial(len(v),c/c.sum(),N)*u).sum(axis=1)/len(v)
def report(name,v,b=None):
    if b is None: b=boot(v)
    print(f'{name:<32} {100*np.mean(v):7.2f}  {np.percentile(b*100,[2.5,97.5]).round(2)}')
def conditional(label,v,base):
    r,k=v[base==0],v[base==1]
    print(label,'n wrong/correct',len(r),len(k),'R K',np.round([100*r.mean(),100*k.mean()],3))
    report('D or difference of D',r.mean()-k.mean(),boot(r)-boot(k))
def filtered(d):
    return data.get('keep__'+d,slice(None))
if __name__=='__main__':
    print('Percent correct by seed, mean, MATH mean and (when available) repairs/regressions')
    for key in sorted(data):
        if not key.endswith('_s0__gsm8k'): continue
        label=key.split('_s0__')[0]
        if label+'_s2__gsm8k' not in data: continue
        y=run(label,g)
        b=data['llama32_1b_base__gsm8k' if 'llama' in label else 'base__gsm8k']
        counts='' if label.startswith(('cap','wave59')) else ((y*(1-b)).sum(axis=1),((1-y)*b).sum(axis=1))
        print(label,(100*y.mean(axis=1)).round(2),round(100*y.mean(),2),round(100*run(label,m).mean(),2),counts)
    print('Changes in percentage points with pointwise bootstrap intervals')
    for d in [g,m]:
        print(d)
        for p in pairs+[('e5_kl_prop','e5_fixed_64'),('e5_fixed_64','e5_sparse_topkl'),('c048_late_strong8','c048_early_strong8'),('wave58_notch','c048_notch_onehot'),('c026_strong_8','c026_rand_8'),('c026_strong_8','c026_mod_8'),('c006_cov_25pct','c006_cov_0pct'),('c006_cov_100pct','c006_cov_75pct')]:
            report(' vs '.join(p),delta(p,d))
        for cap in (512,1024,2048,4096):
            for p in pairs[:2]:
                report(str(cap)+' '+p[0],delta(['cap'+str(cap)+'_'+a for a in p],d))
        f1,f2,f3,f4=[run(k.split('_s0__')[0],d).mean(0) for k in sorted(data) if k.startswith('c045') and k.endswith('_s0__gsm8k')]
        report('strong for moderate',(f3+f4-f1-f2)/2)
        report('aligned for moderate',(f2+f4-f1-f3)/2)
        report('factorial interaction',f4-f3-f2+f1)
        for control in ['strong_0','rand_8']:
            v=delta(['c043_llama32_strong_8','c043_llama32_'+control],d)
            report('Llama vs '+control,v)
            if d==g:conditional('Llama',v,data['llama32_1b_base__gsm8k'])
        for lab,v in [('Eight',delta(pairs[0],d)),('Spans',delta(pairs[2],d)),('Interaction',delta(pairs[0],d)-delta(pairs[2],d))]:
            conditional(lab,v,data['base__'+d])
    for domains in [first,follow,shift]:
        for filt in ([False] if domains==first else [False,True]):
            print(domains,'exact match exclusions',filt)
            vs=[]
            for p in pairs:
                arr=[delta(p,d)[filtered(d) if filt else slice(None)] for d in domains]
                print(p,[len(x) for x in arr],np.round([100*x.mean() for x in arr],2))
                report('macro',[x.mean() for x in arr],np.mean([boot(x) for x in arr],axis=0))
                vs.append(np.concatenate(arr))
                report('pooled',vs[-1])
            if domains==follow and filt:
                b=np.concatenate([data['base_qwen3_06b__'+d][filtered(d)] for d in domains])
                for label,v in [('Eight',vs[0]),('Spans',vs[2]),('Interaction',vs[0]-vs[2])]:
                    conditional(label,v,b)

    for p in pairs:
        report('GSM-Hard stricter '+p[0],delta(p,shift[0])[data['strict']])
    pvals=[]
    for control in ['strong_0','rand_8']:
        v=np.rint(3*delta(['c043_llama32_strong_8','c043_llama32_'+control],g)).astype(int)
        # Under random independent signs, the number of positive terms per magnitude is binomial.
        sim=sum(j*(2*rng.binomial(n,.5,100000)-n) for j,n in enumerate(np.bincount(abs(v))) if j)
        pvals.append((1+(abs(sim)>=abs(v.sum())).sum())/100001)
    order=np.argsort(pvals)
    print('Llama Holm adjusted vs aligned, vs random',np.maximum.accumulate(np.sort(pvals)*[2,1])[np.argsort(order)])

    for d in follow:
        arr=[delta(pairs[2],ds)[filtered(ds)] for ds in follow if ds!=d]
        report('Span macro excluding '+d,[x.mean() for x in arr],np.mean([boot(x) for x in arr],axis=0))
    for p in pairs:
        arr=[delta(p,ds)[data['dedup'] if ds=='orca_math_500' else slice(None)] for ds in first]
        report('Initial dedup pooled '+p[0],np.concatenate(arr))

    for prefix,baseline in [('c026_','base'),('c043_llama32_','llama32_1b_base')]:
        change = run(prefix+'strong_8',g)-run(prefix+'strong_0',g)
        for b in (0,1):
            u=change[:,data[baseline+'__'+g]==b]
            print(prefix,'base',b,'wins', (u>0).sum(1),'losses',(u<0).sum(1),'net',u.sum(1),'total flipped',abs(u).sum())

