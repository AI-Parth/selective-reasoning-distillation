import numpy as np,json,math,collections
from pathlib import Path
d=Path('results/scoring/rollouts')
off=np.load(d/'student_lp.npz')['offsets'];lp=np.load(d/'teacher_lp.npz')['tok_lp'].astype(np.float32)
sel=[];wins=[];ids=[];lens=[]
for i,l in enumerate((d/'student.jsonl').open(encoding='utf8')):
 r=json.loads(l);a,b=off[i:i+2];v=lp[a:b]
 if r['split']!='A' or r['correct']:continue
 j=np.flatnonzero(v<math.log(.1))
 if len(j)==0 or len(v)-j[0]<256:continue
 sel.append(v);wins.append(np.arange(len(v))-j[0]);ids.append(r['id']);lens.append(len(v))
f=np.concatenate(sel);m=np.argpartition(f,len(sel)*64)[:len(sel)*64];win=np.concatenate(wins)[m];w=np.bincount(np.repeat(np.arange(len(sel)),lens)[m],minlength=len(sel))
print(len(ids),len(set(ids)),len(f),sum(w==0),np.percentile(w,[0,10,25,50,75,90,100]),len(m),sum(win<0),sum(win>=256),sum(win<256),np.bincount((np.exp(f[m])>=.1).astype(int)))
print('rollouts',np.percentile(lens,[0,25,50,75,100]),'correlation',np.corrcoef(lens,w)[0,1])

