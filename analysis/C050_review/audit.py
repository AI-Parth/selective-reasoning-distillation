from pathlib import Path
import numpy as np,json,csv,hashlib,re,math,collections,xml.etree.ElementTree as ET,ast,io
R=Path('results/icml_v5'); A=R/'final_audit'; O=Path('analysis/C050_review')
def one(g):
 p,=R.glob(g);return p
def txt(p):return p.read_text(encoding='utf-8-sig')
def js(p):return json.loads(txt(p))
def rows(p):return [json.loads(x) for x in p.open(encoding="utf-8-sig")]
def norm(q):return ' '.join(q.lower().split())
def say(*args):print(*args,flush=True)
files=[p for p in R.rglob('*') if p.is_file()]
with (O/'inventory.csv').open('w',encoding='utf8',newline='') as f:
 w=csv.writer(f);w.writerow(['file','bytes','sha256','parse'])
 for p in sorted(files):
  t=txt(p); status='ok'
  try:
   assert t.strip()
   if p.suffix=='.json':js(p)
   if p.suffix=='.csv':
    a=list(csv.reader(io.StringIO(t)));assert len(set(map(len,a)))==1
   if p.suffix=='.svg':ET.parse(p)
   if p.suffix=='.py':ast.parse(t)
  except Exception as ex:status=str(type(ex));say('FORMAT',p,ex)
  w.writerow([p,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),status])
say('files',len(files),'audit',len(list(A.glob('[0-9]*'))),'identical SVGs',sum(p.read_bytes()==(A/'figures'/p.name).read_bytes() for p in (R/'figures').glob('*.svg')))
for path in list(js(one('final_audit/24*')).values())[1:]+[v['Artifact_Path'] for v in csv.DictReader(txt(one('final_audit/01*')).splitlines())]:
 if not Path(path).exists():say('broken ref',path)
D={};ref={};meta={};mask=collections.defaultdict(set);summary=0;total=0;dur=0
G='gsm8k';M='math500_l1-3';S='svamp'
for p in R.glob('C*/*/*summary.json'):
 s=js(p);dur+=s['wall_s']
 for r in s['runs']+([s['base']] if 'base' in s else []):
  name=r.get('name',r.get('model'));meta[name]=r['by_ds']
  if 'seed' in r:
   assert name.endswith('_s'+str(r['seed'])) and r['n_supervised_tokens']==64*r['n_train_items']
   mask[name[:-3]].add(r.get('pos_mask_sha256',r.get('mask_sha256')))
say('wall h',dur/3600,'mask changes',[(k,len(v)) for k,v in mask.items() if len(v)!=1])
def read(p,alias=None):
 global summary,total
 a=collections.defaultdict(dict)
 for z in rows(p):
  ds=z['ds'];i=z['id'];k=(ds,i)
  if ds.endswith('dev'):continue
  q=(z['question'],str(z['answer']))
  if ref.setdefault(k,q)!=q:raise ValueError((p,k))
  assert i not in a[ds] and isinstance(z['correct'],bool)
  a[ds][i]=(int(z['correct']),int(z['finish']=='length'),z['n_tokens'])
  if not alias: total+=1
 for ds,t in a.items():
  y=np.array([t[k] for k in sorted(t)]).T
  if alias is None:
   stats=meta[p.stem][ds]
   if len(t)!=stats['n'] or abs(y[0].mean()-stats['acc'])>.000051 or y[1].sum()!=stats['truncated'] or abs(y[2].mean()-stats['mean_tokens'])>.051:say('MISMATCH',p.stem,ds,stats,y.mean(1))
   summary+=1
  if (alias or p.stem,ds) in D:assert np.array_equal(D[alias or p.stem,ds],y[0])
  D[alias or p.stem,ds]=y[0]
for p in sorted(R.rglob('*.jsonl')):read(p)
say('rows',total,'dataset summaries',summary,'unique models',len(meta))
read(Path('results/baselines/results/qwen3-0.6b.jsonl'),'base')
for i in range(3):
 for nm in ['c026_strong_0','c026_strong_8','wave58_notch','wave58_retain']:
  read(next(Path('results/icml_v3').glob('C*/*/students/'+nm+'_s'+str(i)+'.jsonl')),nm+'_s'+str(i))
for k in sorted({a[:-3] for a,ds in D if ds==G and a.endswith('_s0')}):
 say('scores',k,*[round(100*np.mean([D[k+'_s'+str(i),ds] for i in range(3)]),3) for ds in [G,M,S] if (k+'_s0',ds) in D])
rng=np.random.default_rng(1812)
def ci(v):return np.round(100*np.percentile(v,[2.5,97.5]),2)
def boot(v):
 vals,counts=np.unique(v,return_counts=True)
 return rng.multinomial(len(v),counts/len(v),size=10000)@vals/len(v)
def x(n,ds=G):return np.stack([D[n+'_s'+str(i),ds] for i in range(3)])
def report(tag,d,b):
 z=d.mean(0);r=z[b==0];k=z[b==1];a=boot(z)
 if not len(k) or not len(r):say(tag,'empty stratum');return a
 u,v=boot(r),boot(k)
 say(tag,'seeds',np.round(d.mean(1)*100,2),'delta',round(z.mean()*100,3),ci(a),'R,K,D',np.round(100*np.array([r.mean(),k.mean(),r.mean()-k.mean()]),2),ci(u-v),'p',round(2*min(np.mean(a<=0),np.mean(a>=0)),5))
 return a
ll='c043_llama32_';L='llama32_1b_base';T='c048_late_strong8';N='wave58_notch'
for ds in [G,M,S]:
 for a,b in [('strong_8','strong_0'),('strong_8','rand_8'),('notch','retain')]:
  report('llama '+ds+' '+a+'-'+b,x(ll+a,ds)-x(ll+b,ds),D[L,ds])
for ds in [G,M]:
 for a,b in [('tip_cov32','tip_soft_or'),('dial_opd_cov32','dial_opd'),('entropy_cov32','student_entropy')]:
  report(ds+a,x('c044_'+a,ds)-x('c044_'+b,ds),D['base',ds])
 for a,b in [(T,'c048_early_strong8'),(T,'c026_strong_8'),(T,'c026_strong_0'),(N,'c048_notch_onehot')]+[(N,'c044_'+i) for i in ['uniform_rand','dial_opd_cov32','student_entropy']]:
  report(ds+a+'-'+b,x(a,ds)-x(b,ds),D['base',ds])
 f,g,h,j=[x(k[:-3],ds) for k in sorted(meta) if k.startswith('c045') and k.endswith('_s0')]
 for tag,d in [('strong',(h+j-f-g)/2),('align',(g+j-f-h)/2),('inter',j-h-g+f)]:report(ds+tag,d,D['base',ds])

# External tests. Estimate difference in conditional effects using identical draws across arms.
ext=js(one('C046*/*/c046_benchmarks.json'))
prior=js(next(Path('results/icml_v4').glob('C036*/primary/c036_benchmarks.json')))
prior+=js(next(Path('results/icml_v3').glob('C027*/*/c027_benchmarks.json')))
prior+=[dict(question=q) for (d,i),(q,a) in ref.items() if d in [G,M,S]]
over={norm(z['question']) for z in prior}
say('unique',len(set(norm(z['question']) for z in ext)),'overlap',collections.Counter(z['ds'] for z in ext if norm(z['question']) in over))
vis=re.compile(r'\b(figure|diagram|drawing|drawn|picture|illustrated|shown|graph below|image|sketch|as depicted)\b',re.I)
say('visual cues',collections.Counter(z['ds'] for z in ext if vis.search(z['question'])))
for z in [z for z in ext if z['ds'].startswith('theorem') and vis.search(z['question'])][:3]:say('example',z['id'],ascii(z['question'][:105]))
names=['aqua_rat_test_num','theoremqa_test_num','aime_24_25_test','gsm_hard_400']
for mode in ['original','no_prior','no_prior_no_visual']:
 vv=[];strata=[]
 for ds in names:
  ids=sorted(i for t,i in ref if t==ds)
  use=np.array([mode=='original' or (norm(ref[ds,i][0]) not in over and (mode=='no_prior' or not vis.search(ref[ds,i][0]))) for i in ids])
  b=D['base_qwen3_06b',ds][use]
  P=x('c026_strong_8',ds)-x('c026_strong_0',ds)
  E=x('e5_kl_prop',ds)-x('e5_sparse_topkl',ds)
  N0=x('wave58_notch',ds)-x('wave58_retain',ds)
  y=np.array([P,N0,E,P-E])[:,:,use].mean(1)
  vv.append(y);strata.append(b)
  if mode=='original':
   say(ds,len(b),b.sum(),'P,N,E',np.round(y[:3].mean(1)*100,2),'I',100*(y[-1,b==0].mean()-y[-1,b==1].mean()))
  if ds==names[-1]:continue
 for n,inds in [('official',[0,1,2]),('shift',[3])]:
  if mode=='no_prior_no_visual' and n=='shift':continue
  b=np.concatenate([strata[i] for i in inds])
  y=np.hstack([vv[i] for i in inds])
  for j in range(3):
   mb=np.mean([boot(vv[i][j]) for i in inds],0)
   say(mode,n,j,'macro',round(np.mean([vv[i][j].mean() for i in inds])*100,2),ci(mb),'pooled',round(y[j].mean()*100,2))
  for j in [0,2,3]:
   r=y[j,b==0];k=y[j,b==1]
   say(mode,n,j,'R K D pooled',np.round(100*np.array([r.mean(),k.mean(),r.mean()-k.mean()]),2),ci(boot(r)-boot(k)))
  g=[vv[i][-1,strata[i]==0] for i in inds];h=[vv[i][-1,strata[i]==1] for i in inds]
  say('equal benchmark interaction',100*np.mean([r.mean()-k.mean() for r,k in zip(g,h)]),ci(np.mean([boot(r)-boot(k) for r,k in zip(g,h)],0)))
# Check late-vs-early differential across datasets
dsdiff=[(x(T,ds)-x('c048_early_strong8',ds)).mean(0) for ds in [G,M]]
say('GSM vs MATH position contrast',100*(dsdiff[0].mean()-dsdiff[1].mean()),ci(boot(dsdiff[0])-boot(dsdiff[1])))

for ds in names:
 for src in [G,M,S,'C036','C027']:
  a={norm(q):ans for (d,i),(q,ans) in ref.items() if d==src} if src in [G,M,S] else {norm(z['question']):str(z['answer']) for z in js(next(Path('results').glob('icml_v*/'+src+'*/*/'+src.lower()+'_benchmarks.json')))}
  pairs=[(a[norm(q)],ans) for (d,i),(q,ans) in ref.items() if d==ds and norm(q) in a]
  if pairs:say('match',ds,src,len(pairs),'answers differ',sum(l!=r for l,r in pairs))

for p in Path('results/icml_v2').glob('*/*/students/e5_*_s?.jsonl'):
 if p.stem.startswith(('e5_kl_prop_s','e5_sparse_topkl_s')):read(p,p.stem)
for ds in (G,M):
 d=x('c026_strong_8',ds)-x('c026_strong_0',ds)-x('e5_kl_prop',ds)+x('e5_sparse_topkl',ds)
 report('retrospective I '+ds,d,D['base',ds])
for p in Path('results/icml_v4').glob('C036*/*/predictions/*.jsonl'):read(p,p.stem)
for ds0 in [['orca_math_500','aqua_num_500','aimo_amc'],['gsm_plus_600']]:
 ix0=[(d,i) for d in ds0 for i in sorted(i for t,i in ref if t==d)]
 use=np.array([i!='orca-4952' for d,i in ix0])
 def series(name):return np.hstack([x(name,d) for d in ds0])[:,use]
 base=np.concatenate([D['base_qwen3_06b',d] for d in ds0])[use]
 d=series('c026_strong_8')-series('c026_strong_0')-series('e5_kl_prop')+series('e5_sparse_topkl')
 say('C036',ds0,len(base),'I by seed',100*(d[:,base==0].mean(1)-d[:,base==1].mean(1)))
# Holm within two preregistered Llama accuracy tests, paired sign flips over questions
ps=[]
for a in ['strong_0','rand_8']:
 d=x(ll+'strong_8')-x(ll+a);e=d.sum(0)
 sim=sum((2*rng.binomial((np.abs(e)==i).sum(),.5,100000)-(np.abs(e)==i).sum())*i for i in [1,2,3])
 ps.append((1+(np.abs(sim)>=abs(e.sum())).sum())/100001)
 def mc(z):
  n=int(np.count_nonzero(z));r=min(sum(z>0),sum(z<0))
  return min(1.,2*sum(math.comb(n,k) for k in range(r+1))/2**n)
 say('llama exact paired p',a,[round(mc(z),5) for z in d])
say('randomization raw p',ps,'holm',np.maximum.accumulate(np.sort(ps)*[2,1])[np.argsort(np.argsort(ps))])
# Verify package content, restore review kit from original records
import random
orig=one('C049*/human*/*csv')
old=list(csv.DictReader(io.StringIO(txt(orig))))
say('original continuations',sum(bool(z['continuation']) for z in old))
src=Path('analysis/c049_grading_and_qualitative_audit.py')
ns={}
tree=ast.parse(txt(src))
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef)) and getattr(n,'name','')!='main'],type_ignores=[]),'parser','exec'),ns)
say('unit tests',len(ns['run_parser_unit_tests']()))
a=rows(next(Path('results/icml_v3').glob('C024*/*/*sample_60.jsonl')))
k={x['item_id']:x for x in rows(next(Path('results/icml_v3').glob('C024*/*/*key_60.jsonl')))}
random.Random(20261218).shuffle(a)
kit=O/'review';kit.mkdir(exist_ok=True)
key=[];blind=[]
for i,z in enumerate(a):
 t=k[z['item_id']];assert t['problem_id']==z['problem_id'] and t['cond']==z['cond']
 sides=list('AB');random.Random(i+700).shuffle(sides)
 for j,side in enumerate(sides):
  text=z['continuation_'+side];assert text.strip()
  supplied=z['true_value'] if z['cond']=='D' else z['wrong_value']
  auto=ns['non_circular_classify']({'continuation':text,'supplied_number':supplied})['non_circular_behavior']
  bid=f'Q{i+1:02d}-'+('AB'[j])
  key.append(dict(id=bid,original=z['item_id'],source_side=side,condition=t['cond'],model=t['model_'+side],auto=auto))
  blind.append(dict(id=bid,question=z['question'],prefix=z['prefix'],continuation=text,label='',notes=''))
with (kit/'blind.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(blind[0]));w.writeheader();w.writerows(blind)
assert len(set(x['id'] for x in blind))==120
(O/'key.json').write_text(json.dumps(key,indent=1),encoding='utf8')
say('corrected proxy counts',collections.Counter((r['condition'],r['model'],r['auto']) for r in key))
fig=O/'figures';fig.mkdir(exist_ok=True)
subs=['Archived global selection and proportional spans','Three-seed mean by reserved aligned positions','Adding four or eight strong labels improves GSM8K accuracy','Four retrospective and two follow-up comparisons. External effects use pooled rows.','Eight strong labels improve accuracy relative to aligned and random controls','Matched offline selection rules on GSM8K','No clear main effects or interaction within this grid','Position in the trajectory and target distribution on GSM8K','Original 784 rows before overlap removal. Equal weight per benchmark.','Macro and pooled estimates use different benchmark weights','Nested greedy decoding caps on GSM8K','Sensitivity to supplied steps differs between policies','Selected controls with inconclusive accuracy contrasts','Gradient conflict is a diagnostic measure']
for p,sub in zip(sorted((R/'figures').glob('*.svg')),subs):
 t=txt(p).replace(' & ',' &amp; ')
 t=re.sub('(<text [^>]*class="sub">).*?</text>',lambda m:m[1]+sub+'</text>',t)
 ET.fromstring(t);(fig/p.name).write_text(t,encoding='utf8')
(O/'table.tex').write_text(txt(one('final_audit/17*')).replace('Cross-Family & Double-Dissociation Summary','Selected cross-family and position comparisons').replace('C046 Off-Test Macro','C046 original macro'),encoding='utf8')

for ds in (G,M):
 def mixed(n):
  q={z['id']:z for z in rows(next(Path('results/icml_v2').glob('E18*/*/predictions/'+n+'_s0.jsonl'))) if z['ds']==ds}
  a=x(n,ds).copy();a[0]=[q[i]['correct'] for i in sorted(q)]
  say('seed zero mixed',ds,n,collections.Counter(z['max_tokens'] for z in q.values()))
  return a
 y=x('c026_strong_8',ds)-x('c026_strong_0',ds)-mixed('e5_kl_prop')+mixed('e5_sparse_topkl')
 b=D['base',ds]
 say('mixed interaction',ds,100*(y[:,b==0].mean()-y[:,b==1].mean()))
for p in R.glob('C*/*/*.log'):
 assert 'traceback (most recent call last)' not in txt(p).lower()
for name in ['strong_8','strong_0']:
 p=next(R.parent.glob('icml_v3/C026*/*/students/c026_'+name+'_s0.jsonl'))
 for z in rows(p):
  if z['id']=='gsm8k-1198':say('grade check',name,z['answer'],z['correct'],ascii(z['output'][-140:]))

# Corrected figure 4 and sensitivity chart. All rows are estimates from this recount.
def forest(out,title,sub,rows,lo,hi,tick,footer):
 H=144+len(rows)*48
 xx=lambda v:300+(v-lo)*430/(hi-lo)
 l=[f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{H}" viewBox="0 0 980 {H}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#162b44"><text x="20" y="32" font-size="23" font-weight="bold">{title}</text><text x="20" y="58" font-size="15">{sub}</text>']
 for t in range(lo,hi+1,tick):
  col='#37556d' if t==0 else '#d5e0e6'
  l.append(f'<path d="M{xx(t)} 75 V{H-55}" stroke="{col}"/><text x="{xx(t)}" y="{H-35}" text-anchor="middle" font-size="14">{t}</text>')
 for i,(name,m,a,c) in enumerate(rows):
  y=98+48*i
  l.append(f'<text x="20" y="{y+5}" font-size="16">{name}</text><path d="M{xx(a)} {y} H{xx(c)}" stroke="#08786d" stroke-width="3"/><circle cx="{xx(m)}" cy="{y}" r="6" fill="#08786d"/><text x="766" y="{y+5}" font-size="16">{m:+.2f} [{a:.2f}, {c:.2f}]</text>')
 l.append(f'<text x="20" y="{H-10}" font-size="13">{footer}</text></g></svg>')
 out.write_text('\n'.join(l),encoding='utf8');ET.parse(out)
forest(next(fig.glob('fig04*')),'Difference in repair versus retention effects','Eight strong labels vs zero, minus proportional spans vs global surprise. Percentage points with 95% intervals.',[('GSM8K',18.65,13.16,24.11),('MATH levels 1–3',15.65,3.06,28.16),('C036 non-GSM, pooled',14.45,9.40,19.70),('C036 GSM-Plus',17.09,8.95,25.10),('C046 non-GSM, 757 rows',11.78,4.75,18.75),('C046 GSM-Hard, 309 rows',30.53,19.84,41.46)],0,45,5,'C036 uses archived intervals. C046 excludes identified exact repeats. Intervals condition on the three training seeds.')
forest(O/'position.svg','Later labels help on GSM8K and hurt on MATH','Mean difference in accuracy, percentage points. Later minus earlier strong positions within a solution.',[('GSM8K, 1,319 questions',2.78,1.21,4.35),('MATH levels 1–3, 238 questions',-4.06,-7.56,-.56),('Difference between tasks',6.84,3,10.65)],-8,12,4,'Exploratory comparison at 1,024 tokens. Paired question bootstrap within each task, conditional on three seeds.')
for p in fig.glob('*.svg'):
 t=txt(p).replace('Timing &amp; Target-Source Mechanistic Interventions','Label position and target source').replace('Strictly Official-Test-Only Generalization','External evaluation before removing repeated questions').replace('704.','704.')
 p.write_text(t,encoding='utf8');ET.parse(p)
# Alternate GSM8K grader. Accept only the last simple boxed numeric literal. Keep original grades for other formats.
from decimal import Decimal
def alt(p):
 a=[]
 for z in rows(p):
  if z['ds']!=G:continue
  g=int(z['correct']);r=g
  m=re.findall(r'\\boxed\s*\{([^{}]*)\}',z['output'])
  if m:
   lit=re.sub(r'[\\$%,\s]','',m[-1])
   if re.fullmatch(r'[-+]?\d+(?:\.\d+)?',lit):r=int(Decimal(lit)==Decimal(str(z['answer']).replace(',','')))
  a.append(r-g)
 return sum(a)
for k in [ll+'strong_0',ll+'strong_8',ll+'rand_8','c048_early_strong8',T,'c048_notch_onehot']:
 say('alternate grade net changes',k,[alt(one(f'C*/*/students/{k}_s{i}.jsonl')) for i in range(3)])

qtrain={z['id']:z for z in rows(Path('results/scoring/rollouts/student.jsonl'))}
say('actual Qwen split',collections.Counter(t['split'] for t in qtrain.values()),'first 4000',collections.Counter(z['split'] for i,z in qtrain.items() if int(i.split('-')[-1])<4000))
e8=js(next(R.parent.glob('icml_v2/E8*/*/benchmarks.json')))
say('E8 sets',collections.Counter(z['ds'] for z in e8))
extended=prior+e8+list(qtrain.values())
def gram(s):
 t=re.findall(r'\w+',s.lower());return set(zip(t,t[1:],t[2:],t[3:],t[4:]))
index=collections.defaultdict(list);corpus=list(set(norm(z['question']) for z in extended))
for i,q in enumerate(corpus):
 for g in gram(q):index[g].append(i)
short=[]
for z in ext:
 q=norm(z['question']);a=gram(q)
 matches=collections.Counter(i for g in a for i in index[g])
 if q in over:continue
 for i,k in matches.most_common():
  if k<.8*len(a):break
  sim=k/len(a|gram(corpus[i]))
  if sim>=.8:short.append([z['ds'],z['id'],round(sim,3),q,corpus[i]]);break
say('additional exact',collections.Counter(z['ds'] for z in ext if norm(z['question']) not in over and norm(z['question']) in corpus))
say('additional near including exact',collections.Counter(t[0] for t in short))
with (O/'near.csv').open('w',encoding='utf8',newline='') as f:
 w=csv.writer(f);w.writerow(['dataset','id','similarity','current','prior']);w.writerows(short)

ds=names[-1];keep=np.array([norm(ref[ds,i][0]) not in over and i not in {v[1] for v in short} for i in sorted(i for t,i in ref if t==ds)])
b=D['base_qwen3_06b',ds][keep]
say('hard stricter',len(b),b.sum())
d=(x('c026_strong_8',ds)-x('c026_strong_0',ds))[:,keep]
e=(x('e5_kl_prop',ds)-x('e5_sparse_topkl',ds))[:,keep]
for name,arr in [('strong',d),('notch',(x('wave58_notch',ds)-x('wave58_retain',ds))[:,keep]),('span',e),('I',d-e)]:report('strict '+name,arr,b)

