"""Earliest plurality certificate for an adversarial suffix, and batch costs."""
from controls import scalar
from replay import *
from collections import Counter
def lock(x,h):
    counts=Counter();first={}
    for j,(a,y,t) in enumerate(x[:h],1):
        if a:counts[a]+=1;first.setdefault(a,j)
        if not counts:continue
        w=counts.most_common(1)[0][0]
        r=max([0]+[counts[z]+int(first[z]<first[w]) for z in counts if z!=w])
        if counts[w]>=h-j+r:break
    ans=scalar(x,'V'+str(j))
    ref=scalar(x,'V'+str(h))
    assert ans[0]==ref[0] and ans[3]==ref[3]
    return ans
def main():
    results=[];batch=[]
    for ds in 'GMS':
        for s in (['fresh'] if ds=='S' else ['mix','fresh','base','gsm','regroup']):
            xs=[r[s] for r in D.values() if r['ds']==ds]
            R=run(np.array(xs));D2=R['M2']
            for h in (4,8,16):
                L=np.array([lock(x,h) for x in xs]);V=R['V'+str(h)]
                results.append(dict(task=ds,stream=s,cap=h,acc=pct(L[:,0]),draws=rnd(L[:,1].mean()),tokens=rnd(L[:,2].mean()),
                                    savings=pct([1-L[:,2].sum()/V[:,2].sum()]),
                                    **compare(dict(),D2,L)))
            for k in (1,2,4,8,16):
                rounds=(D2[:,1]+k-1)//k
                tot=np.array(xs)[:,:,2].cumsum(1)[np.arange(len(xs)),rounds*k-1]
                batch.append(dict(task=ds,stream=s,width=k,rounds=rnd(rounds.mean()),draws=rnd(rounds.mean()*k),tokens=rnd(tot.mean()),saved_vs8=rnd(100*(1-tot.sum()/R['V8'][:,2].sum()))))
    export('bounds',results);export('batch',batch)
if __name__=='__main__':main()
