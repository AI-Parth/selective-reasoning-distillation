"""Inspect changes in stopping time, parser sensitivity and group-conditioned costs."""
from bounds import lock
from replay import *
def main():
    group=[];parser=[];models=[]
    for ds in 'GM':
        rr=[r for r in D.values() if r['ds']==ds]
        for s in ['mix','regroup','fresh']:
            xs=[r[s] for r in rr];z=np.array(xs)
            A=run(z)['M2'];L=np.array([lock(x,8) for x in xs])
            if s=='mix':old=A
            if s=='regroup':
                for kind,h in [('earlier',A[:,1]<old[:,1]),('later',A[:,1]>old[:,1]),('same',A[:,1]==old[:,1])]:
                    d=A[h,0]-old[h,0]
                    parser.append(dict(task=ds,stop=kind,n=int(h.sum()),delta=int((A[h,2]-old[h,2]).sum()),won=int((d>0).sum()),lost=int((d<0).sum())))
            for tag,h in [('2',A[:,1]==2),('3-8',(A[:,1]>2)&(A[:,1]<=8)),('9-16',A[:,1]>8)]:
                d=A[h,0]-L[h,0]
                group.append(dict(task=ds,stream=s,stop=tag,n=int(h.sum()),contribution=rnd((L[h,2]-A[h,2]).sum()/len(rr)),won=int((d>0).sum()),lost=int((d<0).sum())))
            if s=='mix':
                for name in ['1.7','4','8']:
                    B=np.array([[r[name][0],1,r[name][1],-1] for r in rr])
                    models.append(compare(dict(task=ds,larger=name),A,B))
    export('cost_split',group);export('parser',parser);export('scale',models)
if __name__=='__main__':main()
