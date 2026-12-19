"""Optional local extraction of historical aggregates from the original project."""
from pathlib import Path
import json,csv,re
from collections import Counter
P=Path(__file__).resolve().parent
R=P.parents[1]/'results'
def load(p):return json.loads((R/p).read_text(encoding='utf8'))
def norm(s):return re.sub(r'\s+',' ',s.casefold().strip())
questions={norm(r['question']) for r in load('d1mix/d1mix/base_test.json')}
hist={}
for ds in ['gsm8k','math']:
    p=R.parent/'kaggle'/'pd0706_rollouts_ds'/ds/'student.jsonl'
    q=set();tr=held=n=0
    for line in p.open(encoding='utf8'):
        r=json.loads(line)
        if r['split']=='A':
            q.add(norm(r['question']));tr+=1;n+=len(r['gen_ids'])
        else:held+=1
    hist[ds]=dict(train=len(q),rollouts=tr,heldout_rollouts=held,tokens=n,normalized_matches=len(q&questions))
L=load('students/c0mix_r32_e3/train_log.json')
hist['fit']={k:L[k] for k in ['n_train_items','n_supervised_tokens','trainable_params']}
hist['fit']['args']={k:v for k,v in L['args'].items() if k not in ['rollouts','cf','out','device','name']}
hist['fit']['last']=L['val'][-1]['step']
assert L['n_supervised_tokens']==sum(hist[d]['tokens'] for d in ['gsm8k','math'])
for folder in ['branch/branch','d1/d1']:
    d=load(folder+'/results.json')['configs']
    hist[folder.split('/')[0]]={k:d[k] for k in ['SC_n4','SC_n8','F1|G0|q0.05|K4','F1|G1|q0.05|K4']}
d=load('offline_vote/results.json')['c0mix_r32_e3']
hist['offline']={k:d[k] for k in ['adaptive_m2','adaptive_m3','adaptive_m4','adaptive_m5','reconv_n8_H256','reconv_n16_H256']}
hist['confidence']=load('offline_vote/conf.json')['c0mix_r32_e3']['diag']
hist['weighted']=[r for r in csv.DictReader((R/'icml_v2/accuracy_replay_dec14/policies.csv').open(encoding='utf-8-sig')) if (r['method'],r['reference']) in [('E7','SC16'),('certifiedE7','E7')]]
run=next((R/'icml_v2/E6_adaptive_inference').rglob('c0mix_06b_adaptive_sc_m2.jsonl'))
items=[json.loads(s) for s in run.read_text('utf8').splitlines()]
for ds in sorted({r['dataset'] for r in items}):
    y=[r for r in items if r['dataset']==ds]
    hist['seed1_'+ds]=dict(n=len(y),correct=sum(r['correct'] for r in y),tokens=sum(r['generated_token_count'] for r in y)/len(y))
(P/'historical.json').write_text(json.dumps(hist,indent=2),'utf8')
