import json,hashlib, re, numpy as np
from pathlib import Path
V=Path("results/icml_v6")
def get(s):return json.loads(next(V.glob(s)).read_text(encoding="utf8"))
import csv,zipfile,collections,xml.etree.ElementTree as ET
from collections import Counter
import pyarrow.parquet as pq
O=Path(__file__).parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):return [json.loads(l) for l in p.open(encoding='utf8')]
def write(name,arr):
    with (O/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(arr[0]));w.writeheader();w.writerows(arr)
paths=sorted(V.rglob('*.jsonl'))
for p in paths:
    if 'v1_timeout' in p.parts:assert sha(p)==sha(next(f for f in paths if f.name==p.name and f!=p))
print('Timeout mirrors',len(paths)-90)
paths=[p for p in paths if 'v1_timeout' not in p.parts]
assert len(set(p.stem for p in paths))==len(paths)==90
manifest=get('final_audit/ARTIFACT*')['key_artifacts']
fingerprints={p.relative_to(V).as_posix():sha(p) for p in V.rglob('*') if p.is_file()}
write('sha256.csv',[{'path':k,'sha256':v} for k,v in sorted(fingerprints.items())])
print('files',len(fingerprints),'manifest entries',len(manifest),'discrepancies',[(x['rel_path'],x['sha256_16']) for x in manifest if fingerprints.get(x['rel_path'],'')[:16]!=x['sha256_16']])
adapters=[]
for p in V.rglob('*.zip'):
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        adapters.extend([Path(k).parent.name for k in z.namelist() if k.endswith('adapter.pt')])
print('adapters',len(adapters),len(set(adapters)),set(adapters)-set(p.stem for p in paths))
for p in V.rglob('*.svg'):ET.parse(p)
bench=get('C056*/*benchmarks*')
assert hashlib.sha256(json.dumps([x['id'] for x in bench]).encode()).hexdigest()[:16]==get('C056*/*manifest*')['suite_sha256']
parq={str(x['question_id']):x for x in pq.read_table(next(V.rglob('*.parquet'))).to_pylist()}
for x in bench:
    if x['answer_type']=='mc_letter':
        orig=parq[x['id'].split('-')[-1]]
        assert x['question'].split('\nOptions:')[0]==orig['question'].strip() and x['answer']==orig['answer']
        assert all(chr(j+65)+') '+v.strip() in x['question'] for j,v in enumerate(orig['options']))
print('source rows verified 700')
by_ds={}
base=Path('results/baselines/results/qwen3-0.6b.jsonl')
refs={x['id']:x for x in rows(base)+bench}
for x in refs.values():by_ds.setdefault(x['ds'],[]).append(x['id'])
for ds in by_ds:by_ds[ds].sort()
print('cohorts',{k:len(v) for k,v in by_ds.items()})
assert sorted(map(len,by_ds.values()))==[238,270,300,400,1319]
def parse_mc(t):
    i=t.rfind('\\boxed{')
    if i>=0:
        z=t[i+7:];d=1
        for j,c in enumerate(z):
            d+=int(c=='{')-int(c=='}')
            if d==0:
                s=re.sub(r'\\(?:text|textbf|mathrm|mathbf|operatorname)\{([^}]*)\}',r'\1',z[:j]).strip().strip('$').strip()
                a=re.match(r'\(?([a-j])\)?(?:[.):\s]|$)',s,re.I) or re.search(r'\b(?:option|choice|answer)\s*\(?([a-j])\)?\b',s,re.I)
                if a:return a[1].upper()
                break
    a=re.findall(r'(?:answer|correct\s+option)\s*(?:is|:)\s*(?:\*\*)?\(?([a-j])\)?(?:\*\*)?(?:[.)\s,]|$)',t[-300:],re.I)
    return a[-1].upper() if a else None
sums={}
for p in V.rglob('*summary.json'):
    a=json.loads(p.read_text())
    for r in a.get('runs',a.get('models',[])):sums[r.get('model',r.get('name'))]=r['by_ds']
out={};stats=[]; issues=Counter(); n=0; nmc=0
for p in [base]+paths:
    tag='base' if p==base else p.stem
    rr=rows(p);table={x['id']:x for x in rr}
    assert len(rr)==len(table)==(970 if tag.startswith('c056') else 1557)
    for x in rr:
        ref=refs[x['id']]
        assert all(ref[k]==x[k] for k in ('ds','answer')) and type(x['correct'])==bool
        if 'question' in x:assert x['question']==ref['question']
        if p!=base:
            n+=1
            if len(x.get('gen_ids',[]))!=x['n_tokens']:issues['token_count']+=1
            if x['n_tokens']>(2048 if tag.startswith('c055') else 1024):issues['limit']+=1
            if x.get('answer_type')=='mc_letter':
                nmc+=1;answer=parse_mc(x['output'])
                if answer!=x['pred_letter'] or (answer==x['answer'])!=x['correct']:issues['mc']+=1
        if 'has_close_think' in x and x['has_close_think']!=('</think>' in x['output']):issues['think']+=1
    for ds,ids in by_ds.items():
        if ids[0] not in table:continue
        items=[table[i] for i in ids];y=np.array([int(x['correct']) for x in items])
        trunc=np.array([int(x['finish']=='length') for x in items])
        out[tag+'__'+ds]=y;out['trunc_'+tag+'__'+ds]=trunc
        stats.append(dict(model=tag,ds=ds,n=len(y),correct=y.sum(),accuracy_pct=y.mean()*100,truncated=trunc.sum(),correct_truncated=trunc@y,mean_length=np.mean([x['n_tokens'] for x in items]),think_closed=sum(x.get('has_close_think',0) for x in items)))
        if tag in sums:
            s=sums[tag][ds]
            if s['n']!=len(y) or abs(s['acc']-y.mean())>.00005001 or s['truncated']!=trunc.sum():issues['summary']+=1;print(tag,ds,s,stats[-1])
        elif p!=base and 'c055' not in tag:issues['missing_summary']+=1
print('predictions',n,'mc',nmc,'summary model count',len(sums),issues)
write('models.csv',stats)
for ds,ids in by_ds.items():out['ids__'+ds]=ids
np.savez_compressed(O/'grades.npz',**out)

