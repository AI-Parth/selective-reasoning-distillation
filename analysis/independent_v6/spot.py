"""Regrade a fixed sample of open answers. Set PYTHONPATH for local math_verify dependencies as needed."""
import csv, json, random,logging,sys
from pathlib import Path
import math_verify as m
from importlib.metadata import version
logging.disable(logging.CRITICAL)
print("math_verify",version("math_verify"),flush=True)
def check(x,think):
    t=x['output']
    if think:
        if '</think>' in t:t=t.split('</think>')[-1].strip()
        elif '\\boxed{' not in t:return False
    g=m.parse('$'+str(x['answer'])+'$',parsing_timeout=0)
    y=m.parse(t,parsing_timeout=0)
    return bool(y) and bool(m.verify(g,y,timeout_seconds=0))
rng=random.Random(98641)
with Path(__file__).with_name('sample_regrade.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['model','ds','id','saved','regrade'])
    for p in sorted(Path('results/icml_v6').rglob('*.jsonl')):
        if 'v1_timeout' in p.parts:continue
        by={}
        for l in p.open(encoding='utf8'):
            x=json.loads(l)
            if x.get('answer_type')!='mc_letter':by.setdefault(x['ds'],[]).append(x)
        for ds,items in by.items():
            for x in rng.sample(items,32):
                try:z=int(check(x,'c055' in p.stem))
                except Exception:z=-1
                w.writerow([p.stem,ds,x['id'],int(x['correct']),z])
        f.flush()
print('complete')
