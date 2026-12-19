"""Run with Python 3 and NumPy. Question rows are paired, not treated as independent per seed."""
from pathlib import Path
import numpy as np
data=dict(np.load(Path(__file__).with_name('review_inputs.npz'),allow_pickle=False))
def q(a): return np.round(100*np.asarray(a),2)
def fmt(a):return ' '.join('%+.2f'%x for x in q(a))
def boot(v,seed=29):
    rng=np.random.default_rng(seed)
    u,n=np.unique(v,return_counts=True)
    return rng.multinomial(len(v),n/n.sum(),size=10000)@u/len(v)
def ci(v):return fmt(np.quantile(v,[.025,.975]))
def pergroup(v,b):
    return np.array([v[b==0].mean(),v[b==1].mean()])
def spread(v,b):
    return np.average(v,weights=1-b)-np.average(v,weights=b)
def weighted(v,b):
    return np.array([np.average(v,weights=1-b),np.average(v,weights=b)])
pairs=[
 ('Span vs Global','e5_kl_prop','e5_sparse_topkl'),
 ('WindowTop64 vs Global','c006_cov_0pct','e5_sparse_topkl'),
 ('WindowTop64 vs Fixed64','c006_cov_0pct','e5_fixed_64'),
 ('Span vs WindowTop64','e5_kl_prop','c006_cov_0pct'),
 ('Reserve16 vs WindowTop64','c006_cov_25pct','c006_cov_0pct'),
 ('Eight vs aligned','c026_strong_8','c026_strong_0'),
 ('Eight vs random','c026_strong_8','c026_rand_8'),
 ('Eight vs Reserve56*','c026_strong_8','c006_cov_87_5pct'),
 ('Llama eight vs aligned','c043_llama32_strong_8','c043_llama32_strong_0'),
 ('Llama eight vs random','c043_llama32_strong_8','c043_llama32_rand_8'),
 ('TwoBand vs Reserve32','wave58_notch','wave58_retain')]
for ds in ['gsm8k','math500_l1-3']:
    print('\n',ds)
    def get(k):return data[k+'__'+ds].astype(float)
    draws=get('draws'); greedy=get('greedy');prob=draws.mean(1)
    print('n, baseline %, sampling %, self repair, retention, churn',len(prob),q([greedy.mean(),prob.mean(),*pergroup(prob,greedy),abs(draws-greedy[:,None]).mean()]))
    print('accuracy change | paired question CI | seed changes | 3-seed t sensitivity | greedy R K | sampled R K')
    for label,a,b in pairs:
        X,Y=get(a),get(b)
        v=X-Y;u=v.mean(0);seeds=v.mean(1);avg=u.mean();h=4.30265273*seeds.std(ddof=1)/np.sqrt(3)
        base=get('llama') if a.startswith('c043') else greedy
        sample='-' if a.startswith('c043') else fmt(weighted(u,prob))
        print(label,fmt([avg]),ci(boot(u)),fmt(seeds),fmt([avg-h,avg+h]),fmt(pergroup(u,base)),sample)
        if ds=='gsm8k' and label in ('Eight vs aligned','Eight vs random','Span vs Global','Llama eight vs aligned','TwoBand vs Reserve32','WindowTop64 vs Fixed64'):
            for group in (0,1):
                x,y=X[:,base==group],Y[:,base==group]
                within=lambda z: np.mean(abs(z-np.roll(z,1,axis=0)))
                print('group',group,'paired churn / same arm A / same arm B / all cross',fmt([abs(x-y).mean(),within(x),within(y),abs(x[:,None,:]-y[None,:,:]).mean()]))
            if not a.startswith('c043'):
                print('D by each sampled reference',fmt([spread(u,r) for r in draws.T]))
                print('D for greedy, sampled',fmt([spread(u,base),spread(u,prob)]))
                lo=prob<=.25; hi=prob>=.75; mid=~(lo|hi)
                print('counts and deltas low, mid, high',[(int(z.sum()),round(100*u[z].mean(),2)) for z in [lo,mid,hi]])
                print('extreme groups D CI', ci(boot(u[lo],1)-boot(u[hi],2)))
print('\nMask checks')
B=2013*64
lp=data['lp'];lens=data['lengths'];starts=data['starts'];ofs=np.r_[0,lens.cumsum()[:-1]]
ii=ofs[:,None]+starts[:,None]+np.arange(256);w=lp[ii];assert w.shape==(2013,256)
def pooled(x):
    v=x.ravel()
    sel=np.zeros(len(v),bool);sel[np.argpartition(v,B)[:B]]=True
    return sel.reshape(x.shape)
G=pooled(lp);W=pooled(w);L=np.zeros(w.shape,bool);np.put_along_axis(L,np.argsort(w,axis=1,kind='stable')[:,:64],True,axis=1)
tr=np.repeat(np.arange(len(w)),lens)
for name,arr,cnt in [('Global',lp[G],np.bincount(tr[G],minlength=2013)),('PooledWindow',w[W],W.sum(1)),('WindowTop64',w[L],L.sum(1))]:
 print(name,'min median max; bin fractions strong/moderate/aligned',np.percentile(cnt,[0,50,100]),q(np.bincount(np.digitize(arr,np.log([.1,.5])),minlength=3)/B))
print('global outside', B-G[ii].sum(), 'shared G-W, W-L', (G[ii]&W).sum(),(W&L).sum())
def at(a,n):return a[np.rint(np.linspace(0,len(a)-1,n)).astype(int)]
matches=[];ties=0
for x in w.astype(float):
 s=np.where(x<np.log(.1))[0];a=np.where(x>=np.log(.5))[0]
 if min(len(s),256-len(s)-len(a))<8 or len(a)<64:continue
 strong=set(at(a,56))|set(s[np.argsort(x[s],kind='stable')[:8]])
 r=set(at(a,56))
 for j in np.argsort(x,kind='stable'):
    if len(r)==64:break
    r.add(j)
 matches.append(len(r&strong))
print('Reserve56 vs Strong8 eligible, identical masks, min overlap',len(matches),matches.count(64),min(matches))
assert len(matches)==1950 and min(matches)==64
print('\nStratum differences and paired uncertainty on GSM8K')
ds='gsm8k'
for label,a,b in pairs:
    v=get(a)-get(b);u=v.mean(0);base=get('llama') if a.startswith('c043') else get('greedy')
    R,K=pergroup(u,base)
    print(label,'R, K, D, CI(D), D per seed',fmt([R,K,R-K]),ci(boot(u[base==0],90)-boot(u[base==1],91)),fmt([spread(row,base) for row in v]))
    if not a.startswith('c043'):
        prob=get('draws').mean(1)
        rng=np.random.default_rng(18)
        arr=[]
        for _ in range(100):
            i=rng.integers(len(u),size=(100,len(u)))
            z=prob[i];x=u[i]
            arr.extend(np.average(x,1,1-z)-np.average(x,1,z))
        print('sample-weighted D and interval',fmt([spread(u,prob)]),ci(arr))
print('draw count, max, median',get('draws').shape)

