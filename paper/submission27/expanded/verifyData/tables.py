"""Recompute supplementary tables from paired binary outcomes and recorded probe summaries."""
from verify import *
import csv
root=Path(__file__).parent
data.update(dict(np.load(root/'extended.npz',allow_pickle=False)))
out=[]
def tab(name,heads,rows):
    h=heads.split('|')
    lines=[r'\begin{tabular*}{0.97\linewidth}{@{\extracolsep{\fill}}l'+'r'*(len(h)-1)+r'@{}}',r'\toprule',' & '.join(h)+r'\\',r'\midrule']
    for row in rows:
        if not row: lines.append(r'\midrule');continue
        assert len(row)==len(h),(name,row)
        lines.append(' & '.join(str(x) for x in row)+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular*}'])
    out.append('\\newcommand{\\'+name+'}{%\n'+'\n'.join(lines)+'%\n}')
def f(x):return '%.2f'%(100*x)
def ci(x):return '$[%.2f,%.2f]$'%tuple(np.percentile(100*boot(x),[2.5,97.5]))
def yy(n,d=g,seeds='012'):return np.stack([data[n+'_s'+s+'__'+d] for s in seeds]).astype(float)
def summary(nm,arms,seeds='012'):
    rows=[]
    for k,n in arms:
        y=yy(n,g,seeds); a=yy(n,m,seeds)
        rows.append([k,*map(f,y.mean(1)),f(y.mean()),f(a.mean())])
    tab(nm,'Policy|'+''.join('Seed '+s+'|' for s in seeds)+'GSM8K|MATH',rows)
def single(nm,arms):
    rows=[]
    for k,n in arms:
        y=yy(n,g,'0')[0];a=yy(n,m,'0')[0];b=data['base__'+g]
        rows.append([k,f(y.mean()),f(a.mean()),int(y@(1-b)),int((1-y)@b),data[n+'_s0__gsm8k_stops'].sum()])
    tab(nm,'Policy|GSM8K|MATH|Repairs|Losses|Limit',rows)
def contrasts(nm,arms):
    rows=[]
    for k,a,b,s in arms:
        x,y=[(yy(a,d,s)-yy(b,d,s)).mean(0) for d in [g,m]]
        rows.append([k,f(x.mean()),ci(x),f(y.mean()),ci(y)])
    tab(nm,'Difference|GSM8K|95\\% interval|MATH|95\\% interval',rows)
h=[(a+' '+w,n+'_'+w) for a,n in [('First strong','error'),('Random','random')] for w in ['32','256']]
summary('Horizon',h)
summary('Matched',[(model+' '+k,'e4b_qwen'+t+'_'+n) for model,t in [('0.6B','06b'),('1.7B','17b')] for k,n in h])
contrasts('LongShort',[(k+' 256 vs. 32',n+'_256',n+'_32','012') for k,n in [('First strong','error'),('Random','random'),('0.6B matched','e4b_qwen06b_error'),('1.7B matched','e4b_qwen17b_error')]])
single('Offsets',[(a,'e11_'+b) for a,b in zip(['First strong, 32','Offset 64, 32','Random start, 32','Matched start, 32','Maximum divergence, 32','First strong, 256','Matched start, 256','Uniform, 256'],['off_0_w32','off_64_w32','random_same_rollout_w32','pos_matched_random_w32','max_divergence_w32','off_0_w256','pos_matched_random_w256','uniform_w256'])])
single('Direction',[(a,'dir_'+b+'_w32') for a,b in zip(['Before','After','Symmetric','Random'],['pre','post','sym','rand'])])
single('Reg',[(r'$\lambda='+str(i/10)+'$','e12_err32_lam'+str(i//10)+'p'+str(i%10)) for i in [0,1,3,10]])
alloc=list(zip(['Global','Fixed 64','Random allocation','Persistence','Learned score','Span'],['e5_'+x for x in ['sparse_topkl','fixed_64','random_alloc','heuristic_disagreement_persistence','cgd_learned_cf','kl_prop']]))
summary('Alloc',alloc)
def trans(nm,arms):
    b=data['base__'+g]; rows=[]
    for k,n in arms:
        y=run(n,g);r=y@(1-b);l=(1-y)@b
        rows.append([k,int(sum(r)),int(sum(l)),f(r.mean()/472),f(1-l.mean()/847),f(y.mean()),f(run(n,m).mean())])
    tab(nm,'Policy|Repairs|Losses|$R$|$K$|GSM8K|MATH',rows)
trans('AllocTrans',alloc)
single('Fragment',[(a,'e15_'+b) for a,b in zip(['Random blocks','Random isolated','Surprise blocks','Surprise isolated'],['random_contiguous','random_isolated','highnll_contiguous','highnll_isolated'])])
single('Hybrid',[('Full','e16_hybrid_full'),('No continuation','e16_ablate_no_continuation'),('No uniform component','e16_ablate_no_uniform')])
single('Adaptive',[(a,'c021_'+b) for a,b in zip(['Fixed 26','Random counts','Preservation risk','Disagreement density'],['fixed_26_matched','random_var_matched','adapt_pres_risk','adapt_disagree_density'])])
cov=list(zip(['Reserve '+str(j) for j in (0,8,16,32,48,56,64)],['c006_cov_'+v+'pct' for v in ['0','12_5','25','50','75','87_5','100']]))
trans('CovAll',cov);summary('CovSeeds',cov)
contrasts('Adjacent',[(cov[i][0]+' vs. '+cov[i-1][0][8:],cov[i][1],cov[i-1][1],'012') for i in range(1,7)])
dose=[('Aligned','c026_strong_0'),('Strong 4','c026_strong_4'),('Strong 8','c026_strong_8'),('Up to 16','c026_strong_16'),('Moderate','c026_mod_8'),('Random','c026_rand_8'),('Early','c048_early_strong8'),('Late','c048_late_strong8')]
trans('Dose',dose)
rows=[]
for name,n in [('Qwen','c026_'),('Llama','c043_llama32_')]:
    base=data[('base' if name=='Qwen' else 'llama32_1b_base')+'__gsm8k']
    v=run(n+'strong_8',g)-run(n+'strong_0',g)
    for i,t in enumerate(v):
        u=t[base==0];w=t[base==1]
        rows.append([name+' '+str(i),int(u.sum()),int(w.sum()),f(u.mean()),f(w.mean()),f(u.mean()-w.mean()),f(t.mean())])
tab('BySeed','Student and seed|Net repairs|Net kept|$\\Delta R$|$\\Delta K$|$D$|$\\Delta A$',rows)
summary('Selectors',[(k,'c044_'+n) for k,n in zip(['Uniform','Margin','Entropy','Entropy with 32','TIP proxy','TIP proxy with 32','DIAL proxy','DIAL proxy with 32'],['uniform_rand','teacher_margin','student_entropy','entropy_cov32','tip_soft_or','tip_cov32','dial_opd','dial_opd_cov32'])])
summary('Bands',[(l+' '+a,p+'_'+b) for l,p in [('0.6B','wave58'),('1.7B','wave59'),('Llama','c043_llama32')] for a,b in [('Reserve32','retain'),('TwoBand','notch'),('Swap','swap')] if p!='c043_llama32' or b!='swap'])
summary('Spacing',[(a,'wave57_'+a) for a in ('cluster','spread','random')]+[(str(a)+' strong, '+str(b)+' aligned','c045_F%d_s%d_a%d_m%d'%(i,a,b,64-a-b)) for i,(a,b) in enumerate([(4,42),(4,52),(10,42),(10,52)],1)])
targets=[(k,'e22_'+n) for k,n in zip(['Aligned teacher','Aligned parent','Random matched'],['aligned_teacher','aligned_parent','random_posmatched'])]
summary('Targets',targets)
contrasts('TargetCI',[('Parent vs. teacher',targets[1][1],targets[0][1],'012'),('Teacher vs. random',targets[0][1],targets[2][1],'012'),('Soft vs. one-hot','wave58_notch','c048_notch_onehot','012'),('Spread vs. cluster','wave57_spread','wave57_cluster','012')])
rows=[]
for nm,p in [('0.6B','c006'),('1.7B','e25_q17b'),('Llama','e25_llama32')]:
    for c in (25,50):
        for d,ds in [(g,'GSM8K'),(m,'MATH'),('svamp','SVAMP')]:
            if nm=='0.6B' and d=='svamp':continue
            s='12' if nm=='Llama' and (d==m or c==25) else '012'
            v=yy(p+'_cov_'+str(c)+'pct',d,s)-yy(p+'_cov_0pct',d,s)
            rows.append([nm,str(16 if c==25 else 32),ds,*(['---'] if s=='12' else []),*map(f,v.mean(1)),f(v.mean()),ci(v.mean(0))])
tab('CoverageScale','Model|Slots|Task|Seed 0|Seed 1|Seed 2|Mean|95\\% interval',rows)


tab('Local','Policy|Successful|Unsuccessful|Keep|Overall|GSM8K',[[k,*map(f,run(n,'local').mean(0)),f(run(n,g).mean())] for k,n in alloc+cov])
rows=[]
for a in ['retro_low','retro_high','prosp_low','prosp_med','prosp_high']:
 u='e13b_'+a
 y=yy(u+'_256',g,'0')[0]-yy(u+'_32',g,'0')[0]
 rows.append([a.replace('_',' '),*[f(yy(u+'_'+i,g,'0').mean()) for i in ['32','256']],f(y.mean()),ci(y),f(yy(u+'_256',m,'0').mean()-yy(u+'_32',m,'0').mean())])
tab('Predict','Stratum|32|256|Change|95\\% interval|MATH change',rows)
rows=[]
for j,s in enumerate(['Failed, teacher','Correct, teacher','Correct, parent','Teacher vs. parent']):
 for n in [0,50]:
  a=run('e24_cov_'+str(n)+'pct','cos'+str(j)).mean(0)
  rows.append([s,n*64//100,*['%.3f'%x for x in a[:,0]],'%.3f'%a[-1,2]])
tab('Gradient','Probe|Slots|0|10|50|150|167|Final norm',rows)
rows=[]
for j,s in enumerate(['Failed, teacher','Correct, teacher','Correct, parent']):
 for n in [0,50]:
  v=run('e24_cov_'+str(n)+'pct','cos'+str(j))[:,-1,:]
  rows.append([s,n*64//100,*['%.3f'%x for x in v[:,0]],*[int((x<0).sum()) for x in v[:,4:]]])
tab('Layers','Probe|Slots|Cos. 0|Cos. 1|Cos. 2|Neg. 0|Neg. 1|Neg. 2',rows)
rows=[]
for n in ['std','pcgrad']:
 for s in '01':
  a='c020_'+n+'_cov50';l=yy(a,'log',s)[0]
  rows.append(['Joint' if n=='std' else 'Projected',s,int(l[0]),'%.1f'%l[1],int(l[2]) if n!='std' else '---',f(yy(a,g,s).mean()),f(yy(a,m,s).mean())])
tab('Projection','Update|Seed|Steps|Seconds|Projected|GSM8K|MATH',rows)
fmodels=[('Span 1','e5_kl_prop','1'),('Global 1','e5_sparse_topkl','1'),('Span 2','e5_kl_prop','2'),('Global 2','e5_sparse_topkl','2'),('Reserve 0','c006_cov_0pct','0'),('Reserve 32','c006_cov_50pct','0'),('Short span','e1a_error_32','1'),('Long span','e1a_error_256','1')]
tab('Free','Model|Free|Correct step|Wrong step|Neutral',[[k,*[f(yy('fork_'+n,'gsm8k_fresh_576plus_'+d,s).mean()) for d in ['A_free','D_correct_step','E_incorrect_step']],f(yy('fork_'+n,'split_b_distinct_neutral_N_neutral_distinct',s).mean())] for k,n,s in fmodels])
def pref(n,s,d='gsm_',e=''):return np.array([yy('prefix_'+n,d+t+e,s).mean(0) for t in ['D','E','omit','equiv']])
tab('Prefix','Model|Correct|Wrong|Omit|Equivalent',[[k,*map(f,pref(n,s).mean(1))] for k,n,s in fmodels])
rows=[]
for i in ['1','3','6','9']:
 for k,n,s in fmodels[:2]:
  a=pref(n,'12','chain_',i)
  rows.append([k.split()[0],i,*map(f,a.mean(1))])
tab('Chains','Policy|Depth|Correct|Wrong|Omit|Equivalent',rows)
v=pref('e5_kl_prop','12')-pref('e5_sparse_topkl','12')
tab('StepDiff','Contrast|Change|95\\% interval',[[k,f(x.mean()),ci(x)] for k,x in zip(['Correct minus wrong','Correct minus omission','Wrong minus omission','Equivalent minus correct'],[v[0]-v[1],v[0]-v[2],v[1]-v[2],v[3]-v[0]])])
pp=[(alloc[-1][1],alloc[0][1]),(cov[2][1],cov[0][1]),(cov[3][1],cov[0][1]),(cov[-1][1],cov[4][1])]
rows=[]
for k,d in [('Symbolic','gsm_symbolic_500'),('MultiArith','multiarith'),('Calc-MAWPS','calc_mawps'),('AMC','amc23')]:
 for i,(a,b) in enumerate(pp):
  s='0' if i==3 else '012'
  v=yy('transfer_'+a,d,s)-yy('transfer_'+b,d,s)
  rows.append([k,len(v[0]),['Spans','16 vs. 0','32 vs. 0','64 vs. 48'][i],*map(f,v.mean(1)),*(['---','---'] if i==3 else []),f(v.mean(0).mean()),ci(v.mean(0))])
tab('EarlyTransfer','Task|$n$|Pair|Seed 0|Seed 1|Seed 2|Mean|95\\% interval',rows)
rows=[]
for ds,d in [('GSM-Plus','gsm_plus_600'),('Orca','orca_math_500'),('AQuA initial','aqua_num_500'),('AMC','aimo_amc'),('AQuA filtered',follow[0]),('TheoremQA',follow[1]),('AIME',follow[2]),('Hard filtered',shift[0])]:
 b=data['base_qwen3_06b__'+d][filtered(d)]
 for p,lab in zip([pairs[0],pairs[2]],['Eight','Spans']):
  a=delta(p,d)[filtered(d)]
  rows.append([ds,lab,len(b)-b.sum(),b.sum(),f(a[b==0].mean()),f(a[b==1].mean()),f(a.mean())])
tab('Disagg','Source|Contrast|Missed|Solved|$\\Delta R$|$\\Delta K$|$\\Delta A$',rows)
rows=[]
for k,d in [('GSM8K',g),('MATH',m)]:
 for cap in (512,1024,2048,4096):
  a,b,c,e=[run('cap%d_'%cap+n,d).mean() for p in pairs[:2] for n in p]
  rows.append([k,cap,*map(f,[a,b,a-b,c,e,c-e])])
tab('CapsAll','Task|Cap|Strong|Aligned|Eight|TwoBand|Reserve32|Bands',rows)
rows=[]
for k,n in zip(['Parent','Uniform','Error focused','Targeted','Teacher only'],['unchanged_parent','uniform_cont_s0','error_focused_s0','targeted_discordant_paired_s0','same_mask_teacher_only_s0']):
 a=[data['cont_e23_'+n+'__'+d].astype(float) for d in ['gsm8k_dev','transfer_dev',g,m]]
 b=a[2]-data['cont_e23_unchanged_parent__gsm8k']
 rows.append([k,*[f(t.mean()) for t in a],(b>0).sum(),(b<0).sum()])
tab('Continuation','Arm|Dev|Transfer dev|GSM8K|MATH|Wins|Losses',rows)
vs=np.loadtxt(root/'validation.csv',delimiter=',',skiprows=1)
def rank(v):return np.array([(v<x).sum()+.5*(v==x).sum() for x in v])
rows=[]
for label,index,sign in [('Loss',1,-1),('Agreement',2,1)]:
 regret=[]
 for i in np.unique(vs[:,0]):
  a=vs[vs[:,0]==i];regret.append(a[:,3].max()-a[(sign*a[:,index]).argmax(),3])
 rows.append([label,'%.3f'%np.corrcoef(rank(vs[:,index]*sign),rank(vs[:,3]))[0,1],sum(x==0 for x in regret),'%.3f'%np.mean(regret),'%.3f'%np.median(regret),'%.2f'%max(regret)])
tab('Validation','Criterion|Rank correlation|Hits|Mean loss|Median loss|Worst loss',rows)
rows=[]
for label,(u,w) in [('Eight',pairs[0]),('Spans',pairs[2]),('Bands',pairs[1]),('Llama eight',('c043_llama32_strong_8','c043_llama32_strong_0')),('Late vs. early',('c048_late_strong8','c048_early_strong8')),('Reserve 16 vs. 0',(cov[2][1],cov[0][1])),('Reserve 64 vs. 48',(cov[-1][1],cov[4][1]))]:
 v=run(u,g)-run(w,g)
 rows.append([label,*[f(np.delete(v,i,axis=0).mean()) for i in range(3)],int((v.min(0)>0).sum()),int((v.max(0)<0).sum()),int(((v.min(0)<0)&(v.max(0)>0)).sum())])
tab('Stress','Comparison|Omit 0|Omit 1|Omit 2|All wins|All losses|Both',rows)
(root/'tables.tex').write_text('\n'.join(out),encoding='ascii')
print(len(out),'tables generated.')


rows=[]
for label,ds in [('GSM8K',g),('MATH',m)]:
 for p,title in zip(pairs[:2],['Eight','Bands']):
  for lo,hi in [(512,1024),(1024,4096)]:
   a,b=[run('cap%d_'%hi+x,ds)-run('cap%d_'%lo+x,ds) for x in p]
   v=(a-b).mean(0)
   rows.append([label,title,'%d--%d'%(lo,hi),f(a.mean()),f(b.mean()),f(v.mean()),ci(v)])
tab('CapChange','Task|Pair|Caps|First|Second|Difference|95\\% interval',rows)
rows=[]
for p,lab in zip(pairs,['Eight','Bands','Spans']):
 d='gsm_plus_600'
 a=np.subtract(*[run(n,d) for n in p])
 v=a.mean(0);idx=data['cluster'];n=idx.max()+1
 counts=np.bincount(idx);sums=np.bincount(idx,weights=v)
 samples=[]
 for _ in range(50):
  z=rng.integers(n,size=(200,n))
  samples.extend(sums[z].sum(1)/counts[z].sum(1))
 rows.append([lab,*map(f,a.mean(1)),f(v.mean()),'$[%.2f,%.2f]$'%tuple(np.percentile(np.array(samples)*100,[2.5,97.5]))])
tab('Clustered','GSM-Plus|Seed 0|Seed 1|Seed 2|Mean|Cluster interval',rows)
rows=[]
for p,label in zip(pairs,['Eight','Bands','Spans']):
 a=[delta(p,d)[filtered(d)] for d in follow]
 rows.append([label,f(np.concatenate(a).mean()),f(np.mean([x.mean() for x in a])),*[f(np.mean([v.mean() for i,v in enumerate(a) if i!=j])) for j in range(3)]])
tab('LeaveTask','Pair|Pooled|Macro|No AQuA|No TheoremQA|No AIME',rows)
rows=[]
for t,n in [('Qwen eight',pairs[0]),('Llama eight',('c043_llama32_strong_8','c043_llama32_strong_0')),('Spans',pairs[2]),('Bands',pairs[1])]:
 v=delta(n,g)
 b=data['llama32_1b_base__gsm8k' if t.startswith('Llama') else 'base__gsm8k']
 r=v[b==0].mean();k=v[b==1].mean()
 rows.append([t,f(r),f(k),*[f(r*(1-w)+k*w) for w in [.25,.5,.75,.9]],f(v.mean())])
tab('Reweight','Comparison|$\\Delta R$|$\\Delta K$|25\\%|50\\%|75\\%|90\\%|Observed',rows)
(root/'tables.tex').write_text('\n'.join(out).replace('-0.00 ','0.00 '),encoding='ascii')
print(len(out),'tables in total.')

