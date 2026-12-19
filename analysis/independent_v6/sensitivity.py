import json,hashlib, re, numpy as np
from pathlib import Path
V=Path("results/icml_v6")
def get(s):return json.loads(next(V.glob(s)).read_text(encoding="utf8"))
import csv,sys
sys.stdout.reconfigure(encoding='utf8')
O=Path(__file__).parent
a=dict(np.load(O/'grades.npz'))
rng=np.random.default_rng(1842)
def grab(pattern):
    return np.stack([a[k] for k in sorted(a) if re.fullmatch(pattern+'__gsm8k',k)])
b=a['base__gsm8k'];n=len(b)
def crossed(d,k,t):
    # Give each paired archive, shared optimizer seed, and test item one resampling dimension
    z=d.reshape(k,t,-1)*100;acc=[];dd=[]
    for _ in range(40):
        H=300
        aw=rng.multinomial(k,[1/k]*k,size=H)/k
        sw=rng.multinomial(t,[1/t]*t,size=H)/t
        u=np.einsum('ij,ik,jkl->il',aw,sw,z)
        i=rng.integers(n,size=(H,n))
        y=np.take_along_axis(u,i,1);w=b[i]
        acc.extend(y.mean(1))
        dd.extend((y*(1-w)).sum(1)/(1-w).sum(1)-(y*w).sum(1)/w.sum(1))
    return np.round(np.percentile([acc,dd],[2.5,97.5],axis=1),3)
A,B,C,D=[grab('c051_'+c+'_.*') for c in 'ABCD']
S,R=[grab('c052_arch._'+k+'8_s.*') for k in ['Strong','Random']]
for key,m in [('B-A',B-A),('C-B',C-B),('C-D',C-D),('S-R',S-R)]:
    print(key,'crossed (columns accuracy,D)',crossed(m,3,2) if len(m)==6 else crossed(m,1,5))
for key in ['base','Random8_s0','Strong8_s0']:
    p=next(p for p in V.rglob('c055_think_'+key+'.jsonl') if 'v1_timeout' not in p.parts)
    rr=[x for line in p.open(encoding='utf8') if (x:=json.loads(line))['ds']=='gsm8k']
    print(key,'correct with close, without, closed',sum(x['correct'] and x['has_close_think'] for x in rr),sum(x['correct'] and not x['has_close_think'] for x in rr),sum(x['has_close_think'] for x in rr))
r=get('C054*/*summary*')['runs']
for key in ['Strong8','Random8']:
    for mode in ['static','refresh']:
        part=[x for x in r if (x['arm'],x['mode'])==(key,mode)]
        print(key,mode,'r2',[(x['r2_steps'],x['r2_labels']) for x in part])
        assert all(x['r1_steps']==81 and x['n_r2_traces']==1500 and x['nonfinite_losses']==0 for x in part)
        for x in part:assert len(set(y['r1_sha'] for y in r if y['arm']==key and y['seed']==x['seed']))==1
print('hours',sum(x['wall_s'] for x in get('COMPUTE*')['measured_runs'])/3600)
html=next(V.rglob('*.html')).read_text(encoding='utf8')
print('blinding flags',[s for s in ['Random8','Strong8','sampled_from_arms','teacher_prob_student_tok'] if s in html])
print('all IDs in html',all(x['item_id'] in html for x in get('C053*/*ITEMS.json')))
print('SVG checks')
import xml.etree.ElementTree as ET
for f in V.rglob('*.svg'):
    root=ET.parse(f).getroot()
    print(f.name,root.attrib.get('width'),root.attrib.get('height'),[e.text for e in root.iter() if e.tag.endswith('text')][:2])

