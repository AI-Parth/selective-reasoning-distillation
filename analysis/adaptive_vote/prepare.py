"""Local-only archive conversion. The released observations are its output."""
import json, re, hashlib, gzip
from pathlib import Path
from collections import Counter
out=Path(__file__).resolve().parent
root=out.parents[1]/'results'
def read(p):
    f=root/p
    hashes[str(p)]=hashlib.sha256(f.read_bytes()).hexdigest()
    if f.suffix=='.jsonl':return [json.loads(s) for s in f.read_text('utf8').splitlines()]
    return json.loads(f.read_text('utf8'))
hashes={}
def fallback(t,box_only=False):
    idx=t.rfind("\\boxed{")
    if idx!=-1:
        d=0
        for j in range(idx+7,len(t)):
            if t[j]=='{':d+=1
            if t[j]=='}':
                if not d:return t[idx+7:j].strip().replace(',','').replace('$','').strip() or None
                d-=1
    if box_only:return None
    nums=re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?",t[-200:])
    return nums[-1].replace(',','') if nums else None
def encode(xs):
    groups={}
    assert len(xs)==16
    return [[0 if a is None else groups.setdefault(a,len(groups)+1),int(y),n] for a,y,n in xs]
def index(l):
    d={r['id']:r for r in l}
    assert len(l)==len(d)
    return d
ref=index(read("d1mix/d1mix/base_test.json"))
raw=index(read("d1mix/d1mix/sc_samples.json"))
D={k:dict(ds={'gsm8k':'G','math500_l1-3':'M'}[r['ds']]) for k,r in ref.items()}
for name,key in [('base','base'),('gsm','c0_r32_e3'),('mix','c0mix_r32_e3')]:
    data=index(read('offline_vote/'+key+'_cache.json'))
    assert data.keys()==D.keys()
    for k,r in data.items():
        assert ref[k]['ds']==r['ds']
        D[k][name+'0']=[int(r['greedy_ok']),r['greedy_n']]
        D[k][name]=encode([(s['a'],s['ok'],s['n']) for s in r['s']])
        if name=='mix':
            assert r['greedy_ok']==ref[k]['correct'] and r['greedy_n']==len(ref[k]['gen'])
            assert raw[k]['texts']==[s['t'] for s in r['s']] and raw[k]['ntok']==[s['n'] for s in r['s']]
            D[k]['boxed']=encode([(fallback(s['t'],True),s['ok'],s['n']) for s in r['s']])
            D[k]['regroup']=encode([(fallback(s['t']),s['ok'],s['n']) for s in r['s']])
for tag in ['1.7','4','8']:
    data=index(read(f'baselines/results/qwen3-{tag}b.jsonl'))
    for k in D:
        assert ref[k]['question']==data[k]['question'] and ref[k]['answer']==data[k]['answer']
        D[k][tag]=[int(data[k]['correct']),data[k]['n_tokens']]
data=read('icml_v2/answer_selection/c005_fresh/test_c0mix16.json')
assert data['seed_base']==3001
for k,r in index(data['records']).items():
    if k not in D:
        assert r['ds']=='svamp'
        D[k]=dict(ds='S')
    else:
        assert ref[k]['ds']==r['ds'] and str(r['gold'])==str(ref[k]['answer']),(k,r['gold'],ref[k]['answer'])
    D[k]['fresh']=encode([(s['ans'],s['correct'],s['n_tok']) for s in r['cands']])
assert all('fresh' in r for r in D.values())
print(Counter(r['ds'] for r in D.values()))
with gzip.open(out/'observations.json.gz','wt') as f: json.dump(D,f,separators=(',',':'))
(out/'inputs.json').write_text(json.dumps(hashes,indent=2))
