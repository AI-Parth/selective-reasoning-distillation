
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

