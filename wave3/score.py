"""Offline paired scoring. Input is one downloaded Kaggle working directory."""
import json,re,sys,math
from pathlib import Path
import numpy as np
def records(p):
    return [json.loads(line) for line in p.read_text(encoding='utf8').splitlines() if line]
def compare(a,b):
    assert a.keys()==b.keys() and a
    keys=sorted(a)
    d=np.array([float(a[k])-float(b[k]) for k in keys])
    rng=np.random.default_rng(731)
    boot=np.concatenate([rng.choice(d,(100,len(d))).mean(1) for _ in range(50)])
    r=dict(n=len(d),delta_pp=100*d.mean(),ci95_pp=(100*np.quantile(boot,[.025,.975])).tolist())
    if all(v in (0,1) for v in list(a.values())+list(b.values())):
        w,l=int(sum(d>0)),int(sum(d<0))
        r.update(wins=w,losses=l,p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l)))
    return r
def nums(t):
    return [float(n) for n in re.findall(r'\d+(?:\.\d+)?',re.sub(r'(?<=\d),(?=\d{3}\b)','',t))]
def extract(rows):
    m={};gold={}
    for r in rows:
        depth=r['depth'];k=r['cond'];i=r['problem_id'];g='gsm' if not depth else 'depth'+str(depth)
        assert (i,k) not in gold
        gold[i,k]=(r['gold'],r['prefix'],r['question'])
        for field in ['correct','suffix_correct']:
            m.setdefault(f'{g}/{k}/{field}',{})[i]=int(r[field])
        for l in [250,None]:
            values=nums(r['suffix_text'][:l])
            for v in ['true_value','wrong_value']:
                m.setdefault(f'{g}/{k}/{v}/{l}',{})[i]=int(r[v] in values)
        m.setdefault(f'{g}/{k}/length_stop',{})[i]=int(r.get('finish',r.get('finish_reason'))=='length')
    for depth,n in [('gsm',587),('depth1',48),('depth3',48),('depth6',48),('depth9',48)]:
        for k in ['D','E','omit','equiv']:
            x=m[f'{depth}/{k}/correct']
            assert len(x)==n and x.keys()==m[f'{depth}/D/correct'].keys()
        for k in ['E','omit','equiv']:
            m[f'{depth}/D_minus_{k}']={i:m[f'{depth}/D/correct'][i]-m[f'{depth}/{k}/correct'][i] for i in x}
    return m,gold
def analyze(root):
    summ=json.loads((root/'wave3_summary.json').read_text())
    job=summ['experiment_id']; outputs={};ref=None
    if '56-prefix' in job:
        files=sorted((root/'predictions').glob('*.jsonl'));assert len(files)==8
    else:
        files=[root/'students'/(r['name']+'.prefix.jsonl') for r in summ['runs']]
        assert len(files)==len(next(jobmeta['arms'] for jobmeta in json.loads((Path(__file__).parent/('seed'+job.split('-s')[-1])/'manifest.json').read_text()).values() if jobmeta['id'].endswith(job)))
    for p in files:
        name=p.name.split('.')[0]; m,gold=extract(records(p))
        if '56-prefix' not in job:
            log=json.loads((root/'adapters'/name/'train_log.json').read_text())
            big='59-band' in job
            assert log['steps']==(155 if big else 167) and log['n_supervised_tokens']==(68672 if big else 128832)
            if '60-target' in job: assert log['pos_mask_sha256']=='04127abc87ab1dc8'
            for r in records(p.with_name(name+'.jsonl')):
                i=r['id'];ds=r['ds']
                assert (ds,i) not in gold
                gold[ds,i]=r['answer'],r['question']
                m.setdefault(ds,{})[i]=int(r['correct'])
            assert len(m['gsm8k'])==1319 and len(m['math500_l1-3'])==238
        if ref is not None:assert ref==gold
        ref=gold;outputs[name]=m
    contrasts={}
    if '56-prefix' in job:
        pairs=[('e5_kl_prop_s'+s,'e5_sparse_topkl_s'+s) for s in '12']+[('c006_cov_50pct_s0','c006_cov_0pct_s0'),('e1a_error_256_s1','e1a_error_32_s1')]
    else:
        names=list(outputs)
        if '61-timing' in job:names.sort(key=lambda x:'_zero_' not in x)
        pairs=[(a,names[0]) for a in names[1:]]
        if '61-timing' in job:pairs.append(tuple(next(x for x in names if k in x) for k in ['early','late']))
    for a,b in pairs:
        contrasts[a+' minus '+b]={k:compare(v,outputs[b][k]) for k,v in outputs[a].items() if '/' not in k or k.startswith('gsm/') or 'D_minus' in k}
    return dict(job=job,means={a:{k:np.mean(list(v.values())) for k,v in m.items()} for a,m in outputs.items()},paired=contrasts)
if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2))

