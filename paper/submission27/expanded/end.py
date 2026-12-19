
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

