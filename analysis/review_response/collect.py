from pathlib import Path
import numpy as np,json,math
root=Path('paper/submission27/expanded/data')
out=Path('analysis/review_response')
g='gsm8k';m='math500_l1-3'
p=Path('results/branch/branch')
cache=json.load(open('results/offline_vote/base_cache.json',encoding='utf8'))
src={x['id']:x for x in json.load((p/'sc_samples.json').open(encoding='utf8'))}
orig={x['id']:x for x in json.load((p/'base_test.json').open(encoding='utf8'))}
base={x['id']:x for x in map(json.loads,open('results/baselines/results/qwen3-0.6b.jsonl',encoding='utf8'))}
data=dict(np.load(root/'outcomes.npz'))
for k,v in np.load(root/'extended.npz').items():
 if k in data:assert np.array_equal(data[k],v)
 data[k]=v
res={}
for d in [g,m]:
 rows=sorted([x for x in cache if x['ds']==d],key=lambda x:x['id'])
 base0=data['base__'+d]
 print(d,len(rows),sum(t['greedy_ok']!=u for t,u in zip(rows,base0)))
 assert len({x['id'] for x in rows})==len(base0)
 for t in rows:
  i=t['id']; assert orig[i]['question']==base[i]['question'] and orig[i]['answer']==base[i]['answer']
  assert [z['t'] for z in t['s']]==src[i]['texts'] and [z['n'] for z in t['s']]==src[i]['ntok']
 res['draws__'+d]=np.array([[s['ok'] for s in t['s']] for t in rows],dtype=np.int8)
 res['greedy__'+d]=base0
 for n in ['e5_kl_prop','e5_sparse_topkl','e5_fixed_64','c006_cov_0pct','c006_cov_25pct','c006_cov_87_5pct','c026_strong_8','c026_strong_0','c026_rand_8','c043_llama32_strong_8','c043_llama32_strong_0','c043_llama32_rand_8','wave58_notch','wave58_retain']:
  res[n+'__'+d]=np.stack([data[n+'_s'+str(s)+'__'+d] for s in range(3)])
 res['llama__'+d]=data['llama32_1b_base__'+d]
path=Path('results/scoring/rollouts')
off=np.load(path/'student_lp.npz')['offsets'];lp=np.load(path/'teacher_lp.npz')['tok_lp'].astype(np.float32)
win=[]; full=[]; idx=[]
for i,t in enumerate(map(json.loads,(path/'student.jsonl').open(encoding='utf8'))):
 if t['split']!='A' or t['correct']:continue
 x=lp[off[i]:off[i+1]];s=np.flatnonzero(x<math.log(.1))
 if len(s)==0 or len(x)-s[0]<256:continue
 win.append(x[s[0]:s[0]+256]);full.append(x);idx.append(s[0])
assert len(win)==2013
res['lengths']=np.array(list(map(len,full)));res['starts']=np.array(idx)
res['lp']=np.concatenate(full)
np.savez_compressed(out/'review_inputs.npz',**res)
print('grade+mask inputs assembled')
