"""Independent exhaustive checks on a finite alphabet, including missing answers."""
from itertools import product
from bounds import lock
from replay import *
from controls import scalar
def test():
    seq=list(product(range(4),repeat=8));answers={}
    for y in seq:
        r=[[a,j%2,1] for j,a in enumerate(y)]
        w=scalar(r,'V8')[3]
        for j in range(9):answers.setdefault(y[:j],set()).add(w)
    for y in seq:
        r=[[a,j%2,1] for j,a in enumerate(y)]
        t=lock(r,8)[1]
        assert t==min(j for j in range(9) if len(answers[y[:j]])==1)
        assert scalar(r,'M2-4')[3]==scalar(r,'V4')[3]
    for key in ['mix','fresh','regroup','boxed','base','gsm']:
        xs=[r[key] for r in D.values() if key in r]
        A=run(np.array(xs))['M2']
        assert (A==np.array([scalar(x,'M2') for x in xs])).all()
        for x in xs:
            assert all(0<=k<=16 and y in [0,1] and 0<t<=1024 for k,y,t in x)
    for ds,a,b in [('G',1080,1095),('M',194,193)]:
        for s,v in [('mix',a),('fresh',b)]:
            x=np.array([r[s] for r in D.values() if r['ds']==ds])
            assert run(x)['M2'][:,0].sum()==v
    print(len(seq),'ordered streams passed. All observed M2 decisions and headline counts checked.')
if __name__=='__main__':test()
