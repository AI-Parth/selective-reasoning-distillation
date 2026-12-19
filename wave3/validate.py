import runpy,json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
stats={}
def module(prefix):
    return runpy.run_path(str(next((root/'seed0').glob(prefix+'*/run.py'))))
for seed in range(3):
    d=root/f'seed{seed}'
    for job,data in json.loads((d/'manifest.json').read_text()).items():
        for file,k in [('run.py','sha256'),('kernel-metadata.json','meta')]:
            assert hashlib.sha256((d/job/file).read_bytes()).hexdigest()==data[k]
        m=json.loads((d/job/'kernel-metadata.json').read_text())
        assert m['is_private'] and m['id']==data['id']
        runpy.run_path(str(d/job/'run.py'))
a=module('56')
for p in ['E14_shared_prefix_execution/e14_main/gsm_cohort.json','E19_execution_replication/e19_s0/e19_gsm_cohort.json']:
    data=json.loads((root.parent/'results/icml_v2'/p).read_text(encoding='utf8'))
    for item in data:
        a['variants'](item['d_prefix_text'],item['e_prefix_text'])
    print(p,len(data))
syn=list(a['synthetic']());assert len({r[0] for r in syn})==192
for pid,q,g,d,e,dep in syn:
    _,n,b=a['variants'](d,e)
    assert n+sum(int(v.split(' ')[1]) for v in q.split(': ')[1].split('.')[0].split(', '))==int(g)
for big in [False,True]:
    base='kaggle/e4b_ds/pkg/q17b_' if big else 'results/scoring/rollouts/'
    p=str(root.parent)+'/'+base
    rows=[json.loads(l) for l in open(p+'student.jsonl',encoding='utf8')]
    off=np.load(p+'student_lp.npz')['offsets']
    t=np.load(p+'teacher_lp.npz'); lp=t['tok_lp'].astype(float)
    mod=module('59' if big else '57')
    elig=mod['get_eligible'](rows,off,lp)
    assert len(elig)==(1073 if big else 2013)
    store={}
    for arm in (['retain','swap'] if big else ['spread','cluster','random','retain','swap','notch','zero','half','uniform16','adaptive','carry']):
        items,_,_,sha,st=mod['design'](rows,off,lp,arm,elig)
        print(base,arm,st,flush=True)
        stats[base+arm]=dict(st,sha=sha)
        store[arm]=items
    for ix,(i,p0,L,start,end) in enumerate(elig):
        def pos(k):return set(np.flatnonzero(store[k][ix][1])+start)
        def fixed(k,c):return {j for j in pos(k) if lp[j]<np.log(c)}
        assert fixed('retain',.1)==fixed('swap',.1) and len(pos('retain')-pos('swap'))<=4
        if not big:
            assert all(fixed(k,.5)==fixed('uniform16',.5) for k in ['spread','cluster','random','adaptive','carry'])
            assert fixed('notch',.5)==fixed('notch',.1)
    if not big:
        mod=module('60')
        _,extra,_,sha=mod['build_e22_masks'](rows,off,lp,'aligned_teacher')
        print('target mask',sha)
        assert sha=='04127abc87ab1dc8'
        ids=t['top_ids'];lps=t['top_lps'].astype(np.float32)
        for mode in ['onehot','permute','soft']:
            u,v=ids.copy(),lps.copy()
            assert mod['targets'](u,v,off,extra,mode)==64416
            assert np.array_equal(u[:,0],ids[:,0])
            if mode=='permute':assert np.array_equal(v,lps) and np.any(u!=ids)
            if mode=='onehot':assert np.sum(v[:,1]==-1e4)==64416
    del rows,store
(root/'mask_audit.json').write_text(json.dumps(stats,indent=2))
print('PASS')

