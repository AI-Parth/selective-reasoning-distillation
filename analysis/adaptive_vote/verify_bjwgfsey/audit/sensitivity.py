"""Assess invalid keys, censoring and mixed answer groups."""
from bounds import lock
from replay import *
def main():
    rows=[];diff=[]
    for ds in 'GM':
        R=[r for r in D.values() if r['ds']==ds]
        for key in ['mix','regroup','boxed','fresh']:
            for ignore in [False,True]:
                xs=np.array([r[key] for r in R])
                if ignore:xs[:,:,0][xs[:,:,2]==1024]=0
                m=run(xs)['M2'];z=np.array([lock(x,8) for x in xs])
                if not ignore:old=m
                diff.append(compare(dict(task=ds,stream=key,drop=ignore,base='exact8'),m,z))
                if ignore:diff.append(compare(dict(task=ds,stream=key,drop=ignore,base='all'),m,old))
                idx=np.argmax(xs[:,:,0]==m[:,3,None],axis=1)
                atcap=xs[np.arange(len(R)),idx,2]==1024
                atcap &= m[:,3]!=0
                rows.append(dict(task=ds,stream=key,ignore1024=ignore,null=int((xs[:,:,0]==0).sum()),hits=int(m[:,0].sum()),acc=pct(m[:,0]),draws=rnd(m[:,1].mean()),tokens=rnd(m[:,2].mean()),exactacc=pct(z[:,0]),exactcost=rnd(z[:,2].mean()),saving=rnd(100*(1-m[:,2].sum()/z[:,2].sum())),capped=int(atcap.sum()),cappedok=int(m[atcap,0].sum()),empty=int((m[:,3]==0).sum())))
    export('sensitivity',rows);export('censor_tests',diff)
if __name__=='__main__':main()
