"""Independent scalar checks, fixed-budget interpolation and alternative rules."""
from replay import *
from collections import Counter
def scalar(x,p):
    c=Counter();tokens=0;fst={}
    for j,(a,ok,t) in enumerate(x,1):
        tokens+=t
        if a:c[a]+=1;fst.setdefault(a,ok)
        u,v=([z for k,z in c.most_common(2)]+[0,0])[:2]
        if p=='Beta':
            # Tail probability under Beta(u+1,v+1) at 1/2, via the binomial identity.
            d=u+v+1
            if sum(math.comb(d,m) for m in range(u+1))>0.95*2**d:break
        elif p=='W4':
            if j%4==0 and a and all(b[0]==a for b in x[j-4:j]):
                return [fst[a],j,tokens,a]
        elif p=='Repeat':
            if u>=2:break
        elif p=='Safe':
            if u-v>16-j:break
        elif p.startswith('M'):
            if u-v>=int(p[1]) or j==int((p+'-16').split('-')[1]):break
        elif j==int(p[1:]):break
    k=c.most_common(1)[0][0] if c else 0
    return [fst.get(k,0),j,tokens,k]
def main():
    methods=[];matched=[];length=[];moves=[];test=0
    for ds in 'GMS':
        for s in (['fresh'] if ds=='S' else ['mix','fresh','regroup','base','gsm']):
            xs=[r[s] for r in D.values() if r['ds']==ds]
            P=run(np.array(xs))
            for key in list(P)+['Beta','W4']:
                b=np.array([scalar(x,key) for x in xs])
                if key in P:
                    assert np.array_equal(P[key],b),(ds,s,key)
                    test+=len(xs)
                else:P[key]=b
            tag=dict(task=ds,stream=s)
            assert np.array_equal(P['M2-4'][:,[0,3]],P['V4'][:,[0,3]])
            for k in ['Beta','W4','Repeat','M2-4','M2-8','M2','M3','Safe']:
                b=P[k];d=P['M2'][:,0]-b[:,0]
                methods.append(dict(**tag,rule=k,acc=pct(b[:,0]),tokens=rnd(b[:,2].mean()),draws=rnd(b[:,1].mean()),m2win=int((d>0).sum()),m2loss=int((d<0).sum())))
            for k in ['M2','Repeat','M2-8','M3']:
                b=P[k]
                C=np.array([P['V'+str(i)][:,2].mean() for i in range(1,17)])
                t=b[:,2].mean();j=int(np.searchsorted(C,t))
                w=(t-C[j-1])/(C[j]-C[j-1])
                f=(1-w)*P['V'+str(j)][:,0]+w*P['V'+str(j+1)][:,0]
                delta=b[:,0]-f
                # Question bootstrap with the interpolation weight held fixed.
                rng=np.random.default_rng(53)
                est=np.concatenate([delta[rng.integers(len(f),size=(200,len(f)))].mean(1) for _ in range(50)])
                lo,hi=np.percentile(100*est,[2.5,97.5])
                matched.append(dict(**tag,rule=k,tokens=rnd(t),lower=j,upper=j+1,weight=round(float(w),5),fixed=pct(f),gain=pct(delta),lo=rnd(lo),hi=rnd(hi)))
            for j,k in [('M2-4','M2-8'),('M2-8','M2'),('M2','V16')]:
                a,b=P[j],P[k];d=b[:,0]-a[:,0]
                moves.append(dict(**tag,start=j,end=k,extra=int((b[:,2]-a[:,2]).sum()),changes=int((a[:,3]!=b[:,3]).sum()),win=int((d>0).sum()),loss=int((d<0).sum())))
            b=P['M2']
            for h in [False,True]:
                mask=(np.array(xs)[:,:8,2]==1024).any(1)==h
                mask &= b[:,1]>8
                a=P['M2-8'];d=(b[:,0]-a[:,0])[mask]
                length.append(dict(**tag,has1024=h,n=int(mask.sum()),win=int((d>0).sum()),loss=int((d<0).sum()),extra=int((b[mask,2]-a[mask,2]).sum())))
    for name,rows in [('alternatives',methods),('matched',matched),('transitions',moves),('length',length)]:export(name,rows)
    print('Matched scalar/vector policy decisions:',test)
if __name__=='__main__':main()
