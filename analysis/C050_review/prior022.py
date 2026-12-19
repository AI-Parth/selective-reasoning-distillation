"""Run from Research root. Python 3.11+, numpy. No network or training."""
from pathlib import Path
import numpy as np,json,math,re
from collections import Counter
R=Path('results/icml_v2')
Path('analysis/C022_review').mkdir(exist_ok=True)
files={p.stem:p for p in R.glob('*/*/students/*.jsonl') if 'failed_logs' not in p.parts and p.parent.parent.name!='e21_s1s2'}
files.update(base=Path('results/baselines/results/qwen3-0.6b.jsonl'),large=Path('results/baselines/results/qwen3-1.7b.jsonl'))
files['llama32_1b_base']=R/'E25_generalization/e25_llama32_ms/students/llama32_1b_base.jsonl'
G='gsm8k';M='math500_l1-3';V='svamp'
data={};refs={};meta={}
def load(name):
    if name in data:return
    raw={}
    for line in files[name].open(encoding='utf8'):
        r=json.loads(line); ds=r['ds'];i=r['id']
        if ds not in (G,M,V,'gsm8k_dev'):continue
        assert i not in raw.get(ds,{})
        key=ds,i
        if key not in refs:refs[key]=(r['question'],str(r['answer']))
        assert refs[key]==(r['question'],str(r['answer'])),(name,key)
        assert i not in raw.setdefault(ds,{})
        raw[ds][i]=(int(r['correct']),int(r['finish']=='length'),r['n_tokens'])
    data[name]={}
    for ds,t in raw.items():
        assert set(t)=={i for d,i in refs if d==ds}
        assert len(t)=={G:1319,M:238,V:300,'gsm8k_dev':256}[ds]
        data[name][ds]=np.array([t[k] for k in sorted(t)]).T
    meta[name]=str(files[name])
def get(key,ds=G,seeds=(0,1,2),col=0):
    names=[key+str(i) for i in seeds] if key.endswith('_s') else [key]
    for n in names:load(n)
    return np.stack([data[n][ds][col] for n in names])
rng=np.random.default_rng(161226)
def ci(d):
    z=d.mean(0);n=len(z)
    vals=np.concatenate([rng.choice(z,(100,n)).mean(1) for _ in range(50)])
    return [round(float(v)*100,3) for v in (z.mean(),*np.quantile(vals,[.025,.975]))]
def exact(d):
    w,l=int((d==1).sum()),int((d==-1).sum())
    return [w,l,round(min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l)),7)]
def pp(a):return np.round(a.mean(1)*100,2).tolist()
def contrast(tag,a,b):
    d=a-b;stats[tag]=dict(seed_pp=pp(d),paired=ci(d),discordance=[exact(x) for x in d])
    print(tag,pp(d),stats[tag]['paired'])
    return d
stats={}
base=get('base')
def c(k):return 'c006_cov_'+str(k)+'pct_s'
lev=[0,'12_5',25,50,75,'87_5',100]
for k in lev:
    a=get(c(k));t=get(c(k),col=1)
    print(k,pp(a),'math',pp(get(c(k),M)), 'repair,loss,trunc',((a-base)==1).sum(1),((a-base)==-1).sum(1),t.sum(1))
    stats[str(k)]=dict(gsm=pp(a),math=pp(get(c(k),M)),trunc=t.sum(1).tolist(),repair=((a-base)==1).sum(1).tolist(),loss=((a-base)==-1).sum(1).tolist())
for hi,lo in [(25,0),(50,0),(75,0),(75,25),(100,75),(100,50),(100,0),('87_5',75),(100,'87_5')]:
    d=contrast(f'{hi}-{lo}',get(c(hi)),get(c(lo)))
    contrast(f'{hi}-{lo} M',get(c(hi),M),get(c(lo),M))
    clean=(get(c(hi),col=1)+get(c(lo),col=1)==0)
    print('conditional pp retained/repaired',ci(d[:,base[0]==1]),ci(d[:,base[0]==0]),'clean net/total',int((clean*d).sum()),int(d.sum()))
for family in ['q17b','llama32']:
    for h in [25,50]:
        k='e25_'+family+'_cov_'
        for ds in [G,M,V]:
            seeds=[1,2] if family=='llama32' and (ds==M or h==25) else [0,1,2]
            d=contrast(f'{family} {h} {ds}',get(k+str(h)+'pct_s',ds,seeds),get(k+'0pct_s',ds,seeds))
            if ds==G and family=='q17b':
                z=d-get(c(h))+get(c(0))
                print('interaction large-small',pp(z),ci(z),'replication only',ci(z[1:]))
                stats['interaction'+str(h)]=dict(all=ci(z),rep=ci(z[1:]),seeds=pp(z))
                b=get('large')[0]
                print('conditional',ci(d[:,b==1]),ci(d[:,b==0]))
for a,b in [('aligned_parent','aligned_teacher'),('aligned_teacher','random_posmatched')]:
    for ds in [G,M]:
        contrast(a+'-'+b+ds,get('e22_'+a+'_s',ds),get('e22_'+b+'_s',ds))
for ds in [G,M]:
    contrast('projection '+ds,get('c020_pcgrad_cov50_s',ds,[0,1]),get('c020_std_cov50_s',ds,[0,1]))
    for k in ['adapt_disagree_density','adapt_pres_risk','random_var_matched']:
        contrast(k+ds,get('c021_'+k+'_s0',ds),get('c021_fixed_26_matched_s0',ds))
    for k in ['targeted_discordant_paired','uniform_cont','same_mask_teacher_only','error_focused']:
        contrast(k+ds,get('e23_'+k+'_s0',ds),get('e23_unchanged_parent',ds))
    contrast('same mask '+ds,get('e23_targeted_discordant_paired_s0',ds),get('e23_same_mask_teacher_only_s0',ds))
q={r['question']:r['split'] for r in map(json.loads,open('results/scoring/rollouts/student.jsonl',encoding='utf8'))}
print('E23 dev splits',Counter(q.get(v[0]) for k,v in refs.items() if k[0]=='gsm8k_dev'))
print('files',len(meta))
Path('analysis/C050_review/paired.json').write_text(json.dumps(dict(results=stats,files=meta),indent=2))

def gap(a,b):
    x,y=a.mean(0),b.mean(0)
    z=np.concatenate([rng.choice(x,(100,len(x))).mean(1)-rng.choice(y,(100,len(y))).mean(1) for _ in range(50)])
    return [round(float(v)*100,3) for v in (x.mean()-y.mean(),*np.quantile(z,[.025,.975]))]
for h,l in [(100,0),(100,75),(100,'87_5'),(75,0),(25,0)]:
    d=get(c(h))-get(c(l));m=get(c(h),M)-get(c(l),M)
    print(h,l,'MATH minus GSM8K',gap(m,d),'retention minus repair',gap(d[:,base[0]==1],d[:,base[0]==0]))
    print('net repairs, retention',d[:,base[0]==0].sum(),d[:,base[0]==1].sum())
for h,l in [(25,0),(50,0),(75,0),(100,75)]:
    x=get(c(h))-get(c(l));print(h,l,'seeds unanimous positive,negative',sum(x.sum(0)==3),sum(x.sum(0)==-3))
for k in ['targeted_discordant_paired','uniform_cont','same_mask_teacher_only','error_focused']:
    key='e23_'+k+'_s0'
    print('dev',k,[(z,len(idx:= [i for i in sorted(i for ds,i in refs if ds=='gsm8k_dev') if q[refs['gsm8k_dev',i][0]]==z]),int(get(key,'gsm8k_dev')[0,[q[refs['gsm8k_dev',i][0]]==z for i in sorted(i for ds,i in refs if ds=='gsm8k_dev')]].sum())) for z in 'AB'])
for name in ['q17b','llama32']:
    k='e25_'+name+'_cov_'
    print(name,pp(get(k+'0pct_s',M,[1,2])),pp(get(k+'50pct_s',M,[1,2])))
print('LL MATH base',pp(get('llama32_1b_base',M)))
for k in lev:
    z=get(c(k)); b=get(c(k),M)
    print('acc',k,round(z.mean()*100,3),round(b.mean()*100,3),'worst seed',round(z.mean(1).min()*100,3))

for h,l in [(100,75),(100,0),(25,0)]:
    z=get(c(h),M)-get(c(l),M)
    stopped=(get(c(h),M,col=1)+get(c(l),M,col=1))==0
    print('MATH',h,l,'net',z.sum(),'clean',z[stopped].sum(),'trunc',get(c(h),M,col=1).sum(),get(c(l),M,col=1).sum())
    for ds in [G,M]:
        print('both normal',ds,ci((get(c(h),ds)-get(c(l),ds))*((get(c(h),ds,col=1)+get(c(l),ds,col=1))==0)))
for ds in [G,M,V]:
    d=get('e25_llama32_cov_50pct_s',ds,[1,2])
    print('llama vs base',ds,ci(d-get('llama32_1b_base',ds)),ci(get('e25_llama32_cov_0pct_s',ds,[1,2])-get('llama32_1b_base',ds)))
for k in [0,50]:
    av=[]
    for s in range(3):
        p=next(R.glob(f'E24_gradient_conflict/e24_s*/e24_cov_{k}pct_s{s}.json'))
        rr=json.loads(p.read_text())['records']
        assert all(v['param_sha256_unchanged'] for v in rr)
        cp=[v['pairs']['corr_vs_pres_corr_parent'] for v in rr]
        print(k,s,'negative of 28',[(v['step'],sum(x['cos']<0 for x in y['by_layer'].values())) for v,y in zip(rr,cp)],'last',cp[-1]['mb_neg_cos_frac'])
        av.append([rr[-1]['pairs'][t]['primary_global_cos'] for t in ['corr_vs_pres_fail_aligned','corr_vs_pres_corr_teacher','corr_vs_pres_corr_parent']]+[cp[-1]['norm_b']])
    print('avg',k,np.mean(av,0))
print('archive files',len(meta))

for k in ['sparse_topkl','kl_prop','fixed_64','random_alloc']:
    x=get('e5_'+k+'_s')
    print(k,'repairs, losses',((x-base)==1).sum(1),((x-base)==-1).sum(1))
    contrast('16 slots minus '+k,get(c(25)),x)
a=get('e5_kl_prop_s')-get('e5_sparse_topkl_s')
print('E5 recovery',ci(a),'retention/repair',ci(a[:,base[0]==1]),ci(a[:,base[0]==0]))
print('E5 correct negative loss components',a[:,base[0]==1].sum(),a[:,base[0]==0].sum())
r=R/'E21_upper_coverage'
fork=json.loads((r/'e21_s0/adapters/fork_eval.json').read_text())
for line in next((r/'e21_s1s2_v2').glob('*.log')).open(encoding='utf8'):
    if 'fix_flip' in line and 'c006_cov_' in line:
        t=json.loads(line.strip().lstrip(','))
        name,rec=t['data'].split(' ',1);fork[name]=json.loads(rec)
for k in [75,'87_5',100]:
    print(k,'fix,keep,all',np.mean([[fork[c(k)+str(s)][q] for q in ['fix_flip','keep_agree','agree_all']] for s in range(3)],axis=0))
raw={int(r['id'].split('-')[-1]):(r['question'],r['split']) for r in map(json.loads,open('results/scoring/rollouts/student.jsonl',encoding='utf8'))}
assert all(raw[int(i.split('-')[-1])][0]==v[0] for (d,i),v in refs.items() if d=='gsm8k_dev')
print('E23 mining pool',Counter(raw[i][1] for i in range(2000)))
print('E23 unique text crossovers',len({raw[i][0] for i in range(2000)}&{raw[i][0] for i in range(2000,2256)}))
print('E23 mine vs test',len({raw[i][0] for i in range(2000)}&{v[0] for (ds,i),v in refs.items() if ds==G}))
print('files total',len(meta))
Path('analysis/C050_review/paired.json').write_text(json.dumps(dict(results=stats,files=meta),indent=2))


