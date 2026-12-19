from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as f
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from reportlab.lib.colors import HexColor as H
import os
os.chdir(Path(__file__).resolve().parent)
for k,n in zip('rstb',['georgia','georgiab','calibri','calibrib']):
 f.registerFont(TTFont(k,'C:/Windows/Fonts/'+n+'.ttf'))
c=Canvas('ICML_Dec17.pdf',pagesize=(612,792))
c.setTitle('Which Tokens Should a Student Revisit?')
ink='#162941';green='#006e68';mute='#405b70'
def txt(x,y,s,k='r',z=10,col=ink,right=False):
 c.setFont(k,z);c.setFillColor(H(col));(c.drawRightString if right else c.drawString)(x,y,s)
def rule(y):
 c.setStrokeColor(H('#9eb7bd'));c.setLineWidth(.6);c.line(54,y,558,y)
def esc(s):
 return s.replace('%',r'\%').replace('−','$-$').replace('≥',r'$\geq$').replace('≤',r'$\leq$').replace('<','$<$')
tex=[r'\documentclass[11pt]{article}\usepackage[margin=1in]{geometry}\usepackage{booktabs,graphicx}\begin{document}']
for i,page in enumerate(Path('paper.md').read_text(encoding='utf-8-sig').split('\n---\n'),1):
 blocks=[q for q in page.splitlines() if q]
 table=False
 for j,q in enumerate(blocks):
  if q.startswith('|'):
   row=q.strip('|').split('|')
   if not table:tex.append(r'\begin{center}\resizebox{\linewidth}{!}{\begin{tabular}{l'+'r'*(len(row)-1)+r'}\toprule')
   tex.append(' & '.join(map(esc,row))+r'\\'+('' if table else r'\midrule'));table=True
  else:
   if table:tex.append(r'\bottomrule\end{tabular}}\end{center}');table=False
   if q.startswith('# '):tex.append(r'\title{'+esc(q[2:])+r'}\author{Anonymous}\date{}\maketitle')
   elif q.startswith('## '):tex.append(r'\section*{'+esc(q[3:])+'}')
   elif q.startswith('### '):tex.append(r'\subsection*{'+esc(q[4:])+'}')
   elif q.startswith('>'):tex.append(r'{\small '+esc(q[1:])+r'\par}')
   else:tex.append(esc(q)+'\n')
 def layout(z,draw=False):
  y=738;tab=False
  for j,q in enumerate(blocks):
   if q.startswith('|'):
    row=q.strip('|').split('|');sz=10.2
    if not tab:
     w=[max(f.stringWidth(t,'b',sz) for t in col) for col in zip(*[l.strip('|').split('|') for l in blocks[j:j+next((m for m,t in enumerate(blocks[j:]) if not t.startswith('|')),100)]])]
     pad=(504-sum(w))/len(w);assert pad>3
     count=0
    y-=18
    if draw:
     c.setFillColor(H(ink if not tab else '#eaf3f3' if count%2 else '#f7f9fb'));c.rect(54,y-4,504,18,fill=1,stroke=0)
     x=54
     for h,t in enumerate(row):
      txt(x+pad/2+(w[h] if h else 0),y+1.5,t,'b' if not tab or not h else 't',sz,ink if tab else '#ffffff',h>0);x+=w[h]+pad
    tab=True;count+=1;continue
   if tab:y-=10;tab=False
   k,size,color,step,after='r',z,ink,z*1.36,8
   if q.startswith('# '):q=q[2:];k,size,color,step,after='s',22,ink,27,2
   elif q.startswith('## '):q=q[3:];k,size,color,step,after='b',17 if i==1 else 19,green,22,10
   elif q.startswith('### '):q=q[4:];k,size,color,step,after='b',13.2,ink,17,4
   elif q.startswith('>'):q=q[1:].strip();k,size,color,step,after='t',9.5,mute,11.6,1 if q.startswith('[') else 9
   for line in simpleSplit(q,k,size,504):
    y-=step
    if draw:txt(54,y,line,k,size,color)
   y-=after
  if i==4:
   if draw:
    txt(54,y-12,'GSM8K difference in percentage points   /   paired 95% intervals','b',10,green)
    ax=lambda x:260+44*x
    for v in range(-1,6):
     c.setStrokeColor(H(mute if v==0 else '#d9e4e4'));c.setLineWidth(.6);c.line(ax(v),y-20,ax(v),y-82);txt(ax(v)-3,y-94,str(v),'t',9,mute)
    for a,(label,u,v,w) in enumerate([('8 strong vs. aligned',1.67,3.18,4.70),('8 strong vs. random',.58,2.07,3.61),('8 strong vs. moderate',.18,1.64,3.13),('8 strong vs. 4 strong',-.48,.76,2.02)]):
     h=y-28-a*15;txt(54,h-3,label,'t',10);c.setStrokeColor(H(green));c.setLineWidth(1.5);c.line(ax(u),h,ax(w),h);c.setFillColor(H(green));c.circle(ax(v),h,3,stroke=0,fill=1);txt(558,h-3,'+%.2f'%v,'b',10,green,True)
   y-=100
  return y
 z=11.6
 while layout(z)<48:z-=.05
 txt(54,759,'DISTILLATION     /     REPAIR AND RETENTION','b',9,green);txt(558,759,'ANONYMOUS RESEARCH DRAFT','b',9,mute,True);rule(750)
 print(i,z,layout(z,True));rule(43);txt(54,26,'17 DECEMBER 2026     /     WORKING MANUSCRIPT','b',9,mute);txt(558,26,str(i).zfill(2)+'     /     07','b',9,green,True);c.showPage()
tex.append(r'\end{document}')
Path('paper.tex').write_text('\n'.join(tex),encoding='utf8');c.save()
