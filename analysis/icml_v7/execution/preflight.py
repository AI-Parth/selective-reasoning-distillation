from pathlib import Path
import json,os,sys,math,hashlib,runpy
import numpy as np
O=Path(__file__).resolve().parent
def load(folder):
    p=O/folder
    meta=json.loads((p/'kernel-metadata.json').read_text())
    assert meta['is_private'] and meta['kernel_type']=='notebook'
    nb=json.loads((p/meta['code_file']).read_text())
    assert len(nb['cells'])==4 and len({c['id'] for c in nb['cells']})==4
    for c in nb['cells'][1:]:compile(''.join(c['source']),'cell','exec')
    src=''.join(nb['cells'][2]['source'])
    env={}
    exec(src.split('(root/')[0],env)
    assert (p/'worker.py').read_text()==env['worker']
    os.environ.update(json.loads('{}'))
    os.environ['PAIR_SEED']=folder[-1] if 'C058' in folder else '0'
    os.environ['C052_ARCHIVE_ID']=folder[-1] if 'C057' in folder else '1'
    return runpy.run_path(str(p/'worker.py'))
if __name__=='__main__':
    workers={p.parent.name:load(p.parent.name) for p in O.glob('*/*.ipynb')}
    assert len(workers)==9
    print('compiled and imported all nine notebooks in CPU test mode')
    arc=Path('kaggle/aryad07_rollouts_ds/gsm8k')
    rows=[json.loads(x) for x in (arc/'student.jsonl').open(encoding='utf8')]
    off=np.load(arc/'student_lp.npz')['offsets']
    lp=np.load(arc/'teacher_lp.npz')['tok_lp'].astype('f4')
    for seed in [0,1,2]:
        w=workers['C058_pair_'+str(seed)]
        assert w['SEEDS']==[seed]
        for arm in ['Strong8','Random8']:
            tag=f'r1_s{seed}'
            full=w['build_masks'](rows,off,lp,arm,tag)[0]
            static=w['build_masks'](rows,off,lp,arm,tag,1500)[0]
            masks=dict(full)
            assert all(np.array_equal(masks[i],m) for i,m in static)
            for phase,items,first,n in [(1,full,0,78),(2,static,78,60)]:
                blocks=w['blocked'](items,rows,seed+phase-1)
                assert len(blocks)==n
                log=[dict(update=j+1,labels=sum(int(m.sum()) for _,m in batch),lr=2e-4*math.cos(math.pi*j/276)**2) for j,batch in enumerate(blocks,first)]
                w['check_lr'](log,first,n)
                log[-1]['lr']=0
                try:w['check_lr'](log,first,n)
                except AssertionError:pass
                else:raise ValueError('Zero LR not caught')
        print('seed',seed,'both static policies preserve exact first-round masks and 78/60 blocks of 1600 targets')
    keep=[i for i,r in enumerate(rows) if r['split']=='A' and not r['correct']]
    subset=[rows[i] for i in keep]
    lps=np.concatenate([lp[off[i]:off[i+1]] for i in keep])
    offsets=np.cumsum([0]+[len(r['gen_ids']) for r in subset])
    for k in range(1,4):
        w=workers[f'C057_rebuild_{k}']
        assert w['ARCHIVE_ID']==k
        for arm in w['ARMS']:
            items,stats=w['build_c052_masks'](subset,offsets,lps,arm)
            assert len(items)==1950 and all(m.sum()==64 for _,m in items)
    for arm in ['Strong8','Random8']:
        items,_,n=workers['C059_train']['build_masks'](subset,offsets,lps,arm)
        assert n==1950 and all(m.sum()==64 for _,m in items)
    print('all reconstruction and thinking selectors pass historical archive tests')
    from types import SimpleNamespace
    class Tok:
        def decode(self,ids,**kw):
            assert len(ids)==2048
            return 'unfinished'
    w=workers['C059_long']
    r=w['record'](SimpleNamespace(token_ids=list(range(2200)),text='chain</think>4',finish_reason='stop'),{'answer':'4'},Tok(),SimpleNamespace(grade=lambda a,b:a==b))
    assert not r['2048']['correct'] and r['2048']['truncated'] and r['4096']['strict'] and not r['4096']['truncated']
    print('nested cap and closure test passed')
    import ratings
    assert ratings.kappa([0,1],[0,1])['kappa']==1.0 and ratings.kappa([0,0],[0,0])['kappa'] is None
    print('kappa edge cases passed')
