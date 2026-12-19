"""Additional offline diagnostics. Run after accuracy_replay_dec14.py from project root."""
from pathlib import Path
import collections,json,numpy as np
d=Path('results/icml_v2')
out=d/'accuracy_replay_dec14'
def read(f):return [json.loads(l) for l in f.open(encoding='utf8')]
def arr(f):
 a=sorted(read(f),key=lambda x:(x['ds'],x['id']))
 assert [(x['ds'],x['id']) for x in a]==ids
 return np.array([[int(x['correct']),int(x['finish']=='length')] for x in a])
r=read(out/'per_question.jsonl')
ids=sorted((x['ds'],x['id']) for x in r)
base=arr(Path('results/students_eval/students/base_qwen3-0.6b.jsonl'))
mixed=arr(Path('results/students_eval/students/c0mix_r32_e3.jsonl'))
M={f.stem:arr(f) for g in ['E10*','E1_*','E5_*','E15*'] for f in d.glob(g+'/**/students/*.jsonl') if 'qwen' not in f.name}
a=json.load(open('results/offline_vote/c0mix_r32_e3_cache.json',encoding='utf8'))
cache={x['id']:x['s'] for x in a}
report={}
for ds in ['gsm8k','math500_l1-3']:
 idx=np.array([k==ds for k,i in ids])
 e=collections.Counter()
 for x in r:
  if x['ds']!=ds or x['methods']['E7'][0]:continue
  cand=cache[x['id']]
  support=sum(s['ok'] for s in cand)
  c=collections.Counter(s['a'] for s in cand if s['a'] is not None)
  rank=next((i for i,(key,n) in enumerate(c.most_common(),1) if any(s['a']==key and s['ok'] for s in cand)),0)
  e['correct_support_'+str(min(4,support))]+=1
  e['rank_'+str(min(4,rank))]+=1
 print(ds,e)
 stats={}
 for arm in ['e5_kl_prop','e5_sparse_topkl','e5_fixed_64','error_32','error_256','random_256']:
  x=np.array([M[f'{arm}_s{s}'][idx] for s in range(3)])
  good=x[:,:,0];wrong=1-good;trunc=x[:,:,1];b=base[idx,0];mix=mixed[idx,0]
  stats[arm]=dict(zip(['correct','regressions_vs_base','repairs_vs_base','truncated_wrong','wrong_nontruncated','unanimous_correct_mixed_wrong','unanimous_wrong_mixed_correct'],[round(float(z),2) for z in (good.sum()/3,(wrong*b).sum()/3,(good*(1-b)).sum()/3,(trunc*wrong).sum()/3,((1-trunc)*wrong).sum()/3,(good.prod(0)*(1-mix)).sum(),(wrong.prod(0)*mix).sum())]))
  print(arm,*stats[arm].values())
 report[ds]={'selector_error_bins_4_means_4plus':dict(e),'three_seed_means_and_unanimous_counts':stats}
(out/'diagnostics.json').write_text(json.dumps(report,indent=2),encoding='utf8')

