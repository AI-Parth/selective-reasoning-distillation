"""Rebuild tables from per-candidate observations. Python 3.12, NumPy."""
import json,gzip,csv,math
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
D=json.load(gzip.open(here/'observations.json.gz','rt'))
def export(name,rows):
    with (here/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def pct(x):return round(100*np.mean(x),3)
def rnd(x):return round(float(x),3)
def run(X,short=False):
    # Deal with ties by maximizing count, then first appearance. Nulls never vote.
    a,y,t=X.transpose(2,0,1)
    n=len(X);i=np.arange(n)
    count=np.zeros((n,17),np.int32)
    first=np.full((n,17),16,np.int32)
    winners=[];lead=[];top=[]
    for j,k in enumerate(a.T):
        count[i,k]+=1
        count[:,0]=0
        first[i,k]=np.minimum(j,first[i,k])
        # Keep running top two counts, including ties, as each vote arrives.
        if not j:
            win=k.copy();runner=np.zeros(n,np.int32)
        else:
            v=count[i,k];old=count[i,win]
            swap=(v>old)|((v==old)&(first[i,k]<first[i,win]))
            runner=np.where(swap,old,np.where(k!=win,np.maximum(v,runner),runner))
            win=np.where(swap,k,win)
        top.append(count[i,win])
        lead.append(top[-1]-runner)
        winners.append(win.copy())
    win=np.array(winners).T
    first[:,0]=0
    correct=y[i[:,None],first[i[:,None],win]]*(win!=0)
    total=t.cumsum(1);L=np.array(lead).T
    stops={'M2':(L>=2,16),'M2-8':(L>=2,8),'M3':(L>=3,16),'Repeat':(np.array(top).T>=2,16)}
    if not short:stops.update({'M2-4':(L>=2,4),'Safe':(L>np.arange(15,-1,-1),16)})
    ret={}
    for p in ([4,8,16] if short else range(1,17)):
        ret['V'+str(p)]=np.stack([correct[:,p-1],np.full(n,p),total[:,p-1],win[:,p-1]],1)
    for key,(ok,m) in stops.items():
        z=np.where(ok.any(1),np.minimum(ok.argmax(1),m-1),m-1)
        ret[key]=np.stack([correct[i,z],z+1,total[i,z],win[i,z]],1)
    return ret
def exact(w,l):
    m=w+l
    return min(1,2*sum(math.comb(m,j) for j in range(min(w,l)+1))/2**m)
def compare(tag,A,B):
    d=A[:,0]-B[:,0];w=int((d>0).sum());l=int((d<0).sum())
    rng=np.random.default_rng(700)
    pairs=np.column_stack([d,A[:,2],B[:,2]])
    means=np.concatenate([pairs[rng.integers(len(d),size=(250,len(d)))].mean(1) for _ in range(40)])
    lo,hi=np.percentile(100*means[:,0],[2.5,97.5])
    kl,kh=np.percentile(100*(1-means[:,1]/means[:,2]),[2.5,97.5])
    return dict(**tag,wins=w,losses=l,delta=pct(d),low=rnd(lo),high=rnd(hi),p=exact(w,l),
                saved=rnd(100*(1-A[:,2].sum()/B[:,2].sum())),slo=rnd(kl),shi=rnd(kh))
def main():
    summary=[];diff=[];strata=[];control=[];quality=[];orders=[];tails=[]
    for ds in 'GMS':
        items=[r for r in D.values() if r['ds']==ds]
        n=len(items);full={}
        for stream in (['base','gsm','mix','regroup','fresh'] if ds!='S' else ['fresh']):
            tag=dict(task=ds,stream=stream)
            X=np.array([r[stream] for r in items],dtype=np.int32)
            R=run(X);full[stream]=R
            assert np.array_equal(R['Safe'][:,[0,3]],R['V16'][:,[0,3]])
            if stream+'0' in items[0]:
                for s in [stream+'0']+(['1.7','4','8'] if stream=='mix' else []):
                    R[s]=np.array([[r[s][0],1,r[s][1],-1] for r in items])
            for k,A in R.items():
                summary.append(dict(**tag,rule=k,n=n,hits=int(A[:,0].sum()),acc=pct(A[:,0]),draws=rnd(A[:,1].mean()),tokens=rnd(A[:,2].mean())))
            if stream not in ['mix','fresh','regroup']:continue
            A=R['M2']
            quality.append(dict(**tag,null=int((X[:,:,0]==0).sum()),null_hit=int(((X[:,:,0]==0)&(X[:,:,1]==1)).sum()),
                mixed=sum(any(len(set(row[row[:,0]==a,1]))>1 for a in set(row[:,0]) if a) for row in X),
                available=int(((X[:,:,1]>0)&(X[:,:,0]!=0)).any(1).sum()),m2_vs_full=int((A[:,3]!=R['V16'][:,3]).sum())))
            if stream=='regroup':
                diff.append(compare(dict(**tag,a='M2',b='mix:M2'),A,full['mix']['M2']))
                continue
            for a,b in [('M2',k) for k in ['V1','V4','V8','V16','M2-8','Repeat','M3']+(['mix0','1.7'] if stream=='mix' else [])]+[('M2-8','V8'),('M2-8','V4'),('M3','V16'),('Repeat','V4')]:
                diff.append(compare(dict(**tag,a=a,b=b),R[a],R[b]))
            for label,mask in [('2',A[:,1]==2),('3-4',(A[:,1]>2)&(A[:,1]<=4)),('5-8',(A[:,1]>4)&(A[:,1]<=8)),('9-16',A[:,1]>8),('16',A[:,1]==16)]:
                B=A[mask];v=R['V16'][mask];d=v[:,0]-B[:,0]
                strata.append(dict(**tag,bin=label,n=len(B),share=pct(mask),cost=rnd(100*B[:,2].sum()/A[:,2].sum()),hits=int(B[:,0].sum()),acc=pct(B[:,0]),v16win=int((d>0).sum()),v16loss=int((d<0).sum()),null=pct((X[mask,:8,0]==0).any(1)),len1024=pct((X[mask,:8,2]==1024).any(1))))
            # Hold the initial four or eight responses fixed. Vary the decision to continue.
            for m in [4,8]:
                j=A[:,1]>m;B=R['M2-'+str(m)]
                for label,h in [('all',j),('null',j&(X[:,:m,0]==0).any(1)),('clean',j&~(X[:,:m,0]==0).any(1))]:
                    d=(A[:,0]-B[:,0])[h]
                    tails.append(dict(**tag,cap=m,group=label,n=int(h.sum()),early=int(B[h,0].sum()),late=int(A[h,0].sum()),win=int((d>0).sum()),loss=int((d<0).sum()),extra=int((A[h,2]-B[h,2]).sum()),firstlen=rnd(X[h,:m,2].mean()) if h.any() else ''))
            F=np.stack([R['V'+str(j)] for j in range(1,17)],1)
            for p in ['M2','M2-8','Repeat','M3']:
                B=R[p];weights=np.bincount(B[:,1],minlength=17)[1:]/n
                ctr=(F.mean(0)*weights[:,None]).sum(0)
                control.append(dict(**tag,rule=p,acc=pct(B[:,0]),random=rnd(100*ctr[0]),gain=rnd(100*(B[:,0].mean()-ctr[0])),tokens=rnd(B[:,2].mean()),random_tokens=rnd(ctr[2]),premium=rnd(100*(B[:,2].mean()/ctr[2]-1))))
            rng=np.random.default_rng(1301)
            draws={}
            for q in range(32):
                ix=rng.random((16*n,16)).argsort(axis=1)
                P=run(X[np.arange(16*n)[:,None]%n,ix],True)
                for k,C in P.items():
                    draws.setdefault(k,[]).extend(C.reshape(16,n,4).mean(1))
            for k,r in draws.items():
                Y=np.array(r);z=Y[:,0]*100
                orders.append(dict(**tag,rule=k,mean=rnd(z.mean()),lo=rnd(np.percentile(z,2.5)),hi=rnd(np.percentile(z,97.5)),over=int((z>=80).sum()),tokens=rnd(Y[:,2].mean()),draws=rnd(Y[:,1].mean())))
        if ds!='S':
            for p in ['M2','V16','V4','greedy']:
                diff.append(compare(dict(task=ds,stream='mix',a=p,b='gsm:'+p),full['mix']['mix0' if p=='greedy' else p],full['gsm']['gsm0' if p=='greedy' else p]))
    for name,rows in zip(['policies','paired','strata','shuffle','quality','permutations','tails'],[summary,diff,strata,control,quality,orders,tails]):export(name,rows)
if __name__=='__main__':main()

