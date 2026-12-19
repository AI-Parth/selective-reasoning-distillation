"""Across-seed matched question comparisons. Use downloaded working directories."""
import json,sys
from pathlib import Path
from score import records,compare
def diff(root,a,b,metric):
    info=json.loads((root/'wave3_summary.json').read_text())
    names={r['arm']:r['name'] for r in info['runs']}
    def values(arm):
        p=root/'students'/names[arm]
        if metric=='sensitivity':
            rows=records(p.with_suffix('.prefix.jsonl'))
            t={(r['problem_id'],r['cond']):int(r['correct']) for r in rows if not r['depth']}
            v={i:t[i,'D']-t[i,'E'] for i,k in t if k=='D'}
            assert len(v)==587
        else:
            v={r['id']:int(r['correct']) for r in records(p.with_suffix('.jsonl')) if r['ds']==metric}
            assert len(v)==(1319 if metric=='gsm8k' else 238)
        return v
    x,y=values(a),values(b)
    assert x.keys()==y.keys()
    return {i:x[i]-y[i] for i in x}
if __name__=='__main__':
    job,a,b=sys.argv[1:4];other=sys.argv[4] if len(sys.argv)>4 else None
    out={}
    for metric in ['gsm8k','math500_l1-3','sensitivity']:
        ds=[]
        for seed in range(3):
            def get(k):
                path=next((Path(__file__).parent/'downloads').glob(f'small-model-w3-{k}-*-s{seed}'))
                assert (path/'paired.json').is_file()
                return diff(path,a,b,metric)
            z=get(job)
            if other:
                w=get(other);assert z.keys()==w.keys()
                z={i:z[i]-w[i] for i in z}
            ds.append(z)
        v={i:sum(d[i] for d in ds)/3 for i in ds[0]}
        out[metric]=dict(seeds_pp=[100*sum(d.values())/len(d) for d in ds],paired=compare(v,dict.fromkeys(v,0)))
    print(json.dumps(out,indent=2))

