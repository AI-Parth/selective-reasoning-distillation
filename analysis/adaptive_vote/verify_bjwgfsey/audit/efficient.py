"""Question-independent randomized horizon with exact execution at each horizon."""
from bounds import lock
from replay import *
def main():
    res=[]
    for ds in 'GMS':
        for key in (['fresh'] if ds=='S' else ['mix','fresh','regroup']):
            xs=[r[key] for r in D.values() if r['ds']==ds]
            P=run(np.array(xs));Z=P['M2']
            C=Z[:,2].mean();low=0
            for j in range(1,17):
                L=np.array([lock(x,j) for x in xs])
                cost=L[:,2].mean()
                if cost>=C:break
                low=cost
            assert j>1 and low<C<=cost
            w=(C-low)/(cost-low)
            F=(1-w)*P['V'+str(j-1)][:,0]+w*L[:,0]
            d=Z[:,0]-F
            rng=np.random.default_rng(53)
            est=np.concatenate([d[rng.integers(len(F),size=(200,len(F)))].mean(1) for _ in range(50)])
            l,h=np.percentile(100*est,[2.5,97.5])
            res.append(dict(task=ds,stream=key,lower=j-1,upper=j,weight=round(float(w),6),tokenlow=rnd(low),tokenhigh=rnd(cost),target=rnd(C),acc=pct(F),delta=pct(d),lo=rnd(l),hi=rnd(h)))
    export('efficient',res)
if __name__=='__main__':main()
