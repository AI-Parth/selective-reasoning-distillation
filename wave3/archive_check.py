"""Reproduce E14 number mentions and the E14/E19 prefix interactions."""
from score import records,nums,compare
from pathlib import Path
import json
root=Path(__file__).resolve().parent.parent/'results/icml_v2'
result={}
for seed in range(3):
    d=root/('E19_execution_replication/e19_s0' if seed else 'E14_shared_prefix_execution/e14_main')
    pred=[{(r['problem_id'],r['cond'][0]):r for r in records(d/'predictions'/f'e5_{a}_s{seed}.jsonl') if r['cond'] in ['D_correct_step','E_incorrect_step']} for a in ['sparse_topkl','kl_prop']]
    ids=sorted(i for i,k in pred[0] if k=='D')
    assert len(ids)==(587 if seed else 512)
    sens=[{i:int(m[i,'D']['correct'])-int(m[i,'E']['correct']) for i in ids} for m in pred]
    result['proportional_minus_sparse_D_minus_E_s'+str(seed)]=compare(sens[1],sens[0])
    if seed:continue
    data={}
    for r in json.loads((d/'gsm_cohort.json').read_text(encoding='utf8')):
        a,b=nums(r['d_prefix_text']),nums(r['e_prefix_text'])
        j,=[h for h,(x,y) in enumerate(zip(a,b)) if x!=y]
        prev=[x for x in a[:j] if x not in (a[j],b[j])]
        data[r['problem_id']]=dict(D=a[j],E=b[j],prior=prev[-1] if prev else None)
    for k in ['D','E']:
        for limit in [250,None]:
            for mode in ['supplied','prior','prior_only']:
                groups=[]
                for m in pred:
                    v={}
                    for i in ids:
                        old=data[i]['prior']
                        if mode!='supplied' and old is None:continue
                        hits=nums(m[i,k]['suffix_text'][:limit])
                        current=data[i][k] in hits
                        v[i]=int(current if mode=='supplied' else old in hits and (mode=='prior' or not current))
                    groups.append(v)
                result[f'{k}_{limit}_{mode}']=dict(sparse=sum(groups[0].values()),proportional=sum(groups[1].values()),proportional_minus_sparse=compare(groups[1],groups[0]))
print(json.dumps(result,indent=2))

