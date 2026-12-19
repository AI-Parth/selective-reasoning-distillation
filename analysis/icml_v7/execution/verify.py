"""Post-download CPU verification. Give the parent containing job folders named like the notebooks."""
import csv,json,math,sys,hashlib,collections
from pathlib import Path
import numpy as np
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(l) for l in p.open(encoding='utf-8-sig')]
def check_folder(p):
    for rel,h in read(p/'complete.json')['files'].items():
        f=(p/rel).resolve()
        assert p.resolve() in f.parents and sha(f)==h,f
    return read(p/'run_manifest.json')['revisions']
def validate_steps(p,start,n):
    hist=read(p/'steps.json');masks=lines(p/'positions.jsonl')
    assert len(hist)==n and len(masks)==n*25
    rows={int(r['row']):r for r in masks}
    assert len(rows)==len(masks) and all(len(set(r['positions']))==64 for r in masks)
    seen=[]
    for j,r in enumerate(hist,start):
        assert r['labels']==1600 and r['update']==j+1 and r['lr']>0 and len(r['rows'])==25
        assert abs(r['lr']-1e-4*(1+math.cos(math.pi*j/138)))<1e-12
        assert all(math.isfinite(r[k]) for k in ('loss','norm'))
        seen.extend(r['rows'])
    assert sorted(seen)==sorted(rows)
    return rows
def contrast(x,b):
    d=np.mean(np.atleast_2d(x),axis=0)*100
    a=float(b.mean());dr=float(d[~b].mean());dk=float(d[b].mean())
    assert abs(d.mean()-(1-a)*dr-a*dk)<1e-9
    rng=np.random.default_rng(5876)
    bs=np.concatenate([d[rng.integers(len(d),size=(500,len(d)))].mean(1) for _ in range(24)])
    sims=np.zeros(100000)
    mag,n=np.unique(abs(d[d!=0]),return_counts=True)
    for m,k in zip(mag,n):sims+=m*(2*rng.binomial(k,.5,len(sims))-k)
    return dict(pp=float(d.mean()),ci95=np.percentile(bs,[2.5,97.5]).tolist(),question_p=float((1+(abs(sims)>=abs(d.sum())-1e-9).sum())/100001),deltaR=dr,deltaK=dk,D=dr-dk,paired_pp=(np.atleast_2d(x).mean(1)*100).tolist())
def audit(folder):
    root=Path(folder)
    old=Path('results/icml_v6')
    base=lines(Path('results/baselines/results/qwen3-0.6b.jsonl'))
    out={'revisions':{},'datasets':{},'reconstructions':{},'absent':[]}
    for p in sorted(Path(__file__).parent.glob('*/*.ipynb')):
        name=p.stem
        if (root/name/'complete.json').exists():out['revisions'][name]=check_folder(root/name)
        else:out['absent'].append(name)
    assert len(set(json.dumps(r,sort_keys=True) for r in out['revisions'].values()))<=1,'Different model revisions across runs'
    def load(p):
        items=lines(p); m={x['id']:x for x in items}
        assert len(m)==len(items)==len(base)==1557
        for x in base:
            v=m[x['id']]
            assert (x['question'],x['ds'],x['answer'])==(v['question'],v['ds'],v['answer'])
            if 'correct' in v:
                assert type(v['correct']) is bool and len(v['gen_ids'])==v['n_tokens']<=1024
            else:
                assert len(v['gen_ids'])==v['4096']['tokens']<=4096
                assert v['2048']['tokens']==min(2048,len(v['gen_ids']))
                if len(v['gen_ids'])<=2048:assert v['2048']==v['4096']
        return m
    refresh={};think={};sets={}
    for seed in range(3):
        tag='C058_pair_'+str(seed)
        if tag not in out['revisions']:continue
        p=root/tag;w=p/'c058_work'
        for arm in ['Strong8','Random8']:
            pre=w/f'r1_{arm}_s{seed}'
            assert (pre/'r1_ckpt.pt').is_file()
            positions=validate_steps(pre,0,78)
            for mode in ('static','refresh'):
                name=f'c058_{arm}_{mode}_s{seed}'
                post=w/'final_adapters'/name
                assert (post/'adapter.pt').exists()
                mm=validate_steps(post,78,60)
                if mode=='static':assert all(positions[i]==v for i,v in mm.items())
                refresh[seed,arm,mode]=load(p/'students'/(name+'.jsonl'))
    if 'C059_long' in out['revisions']:
        for arm in ['Strong8','Random8','base']:
            p=root/'C059_long'/'c059_eval'
            if arm!='base' and 'C059_train' in out['revisions']:
                assert sha(root/'C059_train'/'c059_adapters'/('c059_'+arm+'_s0')/'adapter.pt')==(p/(arm+'_source.sha256')).read_text().strip()
            think[arm]=load(p/(arm+'.jsonl'))
    for j in [1,2,3]:
        tag=f'C057_rebuild_{j}'
        if tag not in out['revisions']:continue
        p=root/tag/f'c057_rebuild_arch{j}';runs=read(next(old.glob(f'C052*/arch{j}/*_summary.json')))['runs']
        new=read(p/'reconstruction.json'); x=lines(p/'student.jsonl')
        seq=[(r['id'],hashlib.sha256(np.asarray(r['gen_ids'],dtype='<i4').tobytes()).hexdigest()) for r in x]
        sets[j]=set(seq)
        matches={r['arm']:r['mask_stats']['pos_mask_sha256']==new[r['arm']]['pos_mask_sha256'] for r in runs}
        out['reconstructions'][tag]=dict(original_mask_matches=matches,within_duplicates=len(seq)-len(sets[j]),new_reconstruction=True)
    out['rebuilt_intersections']={str((i,j)):len(a&b) for i,a in sets.items() for j,b in sets.items() if i<j}
    for ds in ['gsm8k','math500_l1-3']:
        rr=[x for x in base if x['ds']==ds];ids=[x['id'] for x in rr];b=np.array([x['correct'] for x in rr],bool)
        results=out['datasets'][ds]={}
        seeds=sorted({k[0] for k in refresh})
        results['seeds']=seeds;results['full_refresh']=len(seeds)==3
        if seeds:
            def Y(arm,mode):return np.array([[int(refresh[s,arm,mode][i]['correct']) for i in ids] for s in seeds])
            u,v,x,y=[Y(k,m) for m in ['static','refresh'] for k in ['Strong8','Random8']]
            results['refresh']={k:contrast(t,b) for k,t in {'primary_interaction':(x-y)-(u-v),'static':u-v,'refresh':x-y,'strong_change':x-u,'random_change':y-v}.items()}
            results['accuracy']={k:float(z.mean()) for k,z in zip(['strong_static','random_static','strong_refresh','random_refresh'],[u,v,x,y])}
        if think:
            results['thinking']={}
            for cap in ('2048','4096'):
                z={k:np.array([int(v[i][cap]['correct']) for i in ids]) for k,v in think.items()}
                results['thinking'][cap]={'strong_minus_random':contrast(z['Strong8']-z['Random8'],z['base'].astype(bool)),
                    'rates':{k:{f:float(np.mean([v[i][cap][f] for i in ids])) for f in ['correct','strict','truncated','closed','tokens']} for k,v in think.items()}}
            results['paired_cap_gain']={k:contrast(np.array([int(v[i]['4096']['correct'])-int(v[i]['2048']['correct']) for i in ids]),np.array([think['base'][i]['2048']['correct'] for i in ids],bool)) for k,v in think.items()}
            def capvec(model,cap,field='correct'):
                return np.array([int(think[model][i][str(cap)][field]) for i in ids])
            g0=capvec('Strong8',2048)-capvec('Random8',2048)
            g1=capvec('Strong8',4096)-capvec('Random8',4096)
            results['cap_interaction']=contrast(g1-g0,capvec('base',2048).astype(bool))
            results['cap_checks']={}
            for k in think:
                lo=capvec(k,2048);hi=capvec(k,4096);hit=capvec(k,2048,'truncated').astype(bool)
                r={'truncated_prefix':int(hit.sum()),'recovered_after_truncation':int(((hi>lo)&hit).sum()),
                   'lost_after_truncation':int(((hi<lo)&hit).sum()),'gap_to_base_pp':float(100*(hi-capvec('base',4096)).mean())}
                tag='base' if k=='base' else k+'_s0'
                prev=next((p for p in old.rglob('c055_think_'+tag+'.jsonl') if 'v1_timeout' not in p.parts),None)
                if prev:
                    original={x['id']:x for x in lines(prev) if x['ds']==ds}
                    r['prefix_exact_vs_v6']=sum(original[i]['gen_ids']==think[k][i]['gen_ids'][:2048] for i in ids)
                results['cap_checks'][k]=r
    g=out['datasets']['gsm8k']
    if g['full_refresh'] and 'cap_interaction' in g:
        q={'C058':g['refresh']['primary_interaction']['question_p'],'C059':g['cap_interaction']['question_p']}
        lo,hi=sorted(q,key=q.get)
        out['primary_holm']={lo:min(1,2*q[lo]),hi:min(1,max(2*q[lo],q[hi]))}
    return out
if __name__=='__main__':
    summary=audit(sys.argv[1])
    if not summary['revisions']:raise SystemExit('No completed job directories. No report written.')
    with Path(sys.argv[2]).open('x',encoding='utf8') as f:json.dump(summary,f,indent=2,allow_nan=False)
