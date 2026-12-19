"""Vector figures, generated directly from the exported tables."""
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from pathlib import Path
import csv,math
P=Path(__file__).resolve().parent
def data(f):return list(csv.DictReader(open(P/(f+'.csv'))))
def lookup(f,*keys):return {tuple(r[k] for k in keys):r for r in data(f)}
def setup(f,w,h):
    global c
    c=Canvas(str(P/'paper'/(f+'.pdf')),pagesize=(w,h),invariant=1)
    c.setTitle(f);c.setAuthor('Anonymous');c.setLineCap(1)
ink='#1D3346';sea='#006E72';blue='#50759A';red='#B44121';gray='#526574';grid='#D6DFE5';pale='#C1D5E1'
def label(x,y,s,z=11,col=ink,align='l',b=False):
    c.setFont('Helvetica-Bold' if b else 'Helvetica',z);c.setFillColor(HexColor(col))
    {'l':c.drawString,'c':c.drawCentredString,'r':c.drawRightString}[align](x,y,str(s))
def line(x,y,u,v,col=grid,w=.8):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,y,u,v)
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,y,w,h,stroke=0,fill=1)
def dot(x,y,col,r=3):
    c.setFillColor(HexColor(col));c.circle(x,y,r,fill=1,stroke=0)
def diamond(x,y,col,r=4):
    p=c.beginPath();p.moveTo(x,y+r);p.lineTo(x+r,y);p.lineTo(x,y-r);p.lineTo(x-r,y);p.close()
    c.setFillColor(HexColor(col));c.drawPath(p,fill=1,stroke=0)
B=lookup('bounds','task','stream','cap');D=lookup('policies','task','stream','rule')
tasks=[('G','mix','GSM8K   A'),('G','fresh','GSM8K   B'),('M','mix','MATH    A'),('M','fresh','MATH    B')]
setup('savings',340,202)
label(1,188,'Tokens saved by the two-vote rule (%)',12,b=True)
dot(6,170,blue);label(14,166,'vs. full eight',11,blue)
diamond(120,170,red);label(129,166,'vs. exact early exit at eight',11,red)
X=lambda a:78+(a+15)*3.45
for i in [-10,0,10,20,30,40,50]:
    line(X(i),20,X(i),154,ink if i==0 else grid)
    label(X(i),5,i,10,gray,'c')
E=lookup('paired','task','stream','a','b')
for i,(ds,s,name) in enumerate(tasks):
    y=138-33*i
    label(1,y-4,name,10.6,ink,b=True)
    for j,r in enumerate([E[ds,s,'M2','V8'],B[ds,s,'8']]):
        m,l,h=[X(float(r[k])) for k in ('saved','slo','shi')];v=y+5-j*10;col=[blue,red][j]
        line(l,v,h,v,col,1.5);line(l,v-2,l,v+2,col);line(h,v-2,h,v+2,col)
        (diamond if j else dot)(m,v,col,3.5)
c.save()
setup('costs',680,228)
for j,ds in enumerate('GM'):
    x=35+j*344
    label(x,212,['GSM8K','MATH-500 levels 1-3'][j],13,ink,b=True)
    m=[5600,8600][j];X=lambda a:x+280*a/m;Y=lambda a:35+(a-73)*14.3
    for y in [74,76,78,80,82,84]:
        label(x-5,Y(y)-3,str(y),10,gray,'r');line(x,Y(y),X(m),Y(y))
    for a in range(0,m,1000 if not j else 2000):
        label(X(a),20,f'{a:,}',10,gray,'c');line(X(a),34,X(a),31,gray)
    label(x+140,3,'Generated tokens per question',11,ink,'c')
    line(x,34,X(m),34,gray)
    seq=[]
    for k in range(1,17):
        r=D[ds,'mix','V'+str(k)]
        u,v=X(float(r['tokens'])),Y(float(r['acc']))
        if seq:line(*seq[-1],u,v,blue,1.1)
        seq.append((u,v));dot(u,v,blue,2.7)
        if k in (4,8,16):label(u+(11 if k==4 else 0),v-13,'V'+str(k),10,blue,'c')
    for key,txt,dx,dy,col in [('Repeat','Repeat',-40,11,gray),('M2','Lead 2',-8,20,red),('M3','Lead 3',6,8,sea)]:
        r=D[ds,'mix',key];u,v=X(float(r['tokens'])),Y(float(r['acc']))
        diamond(u,v,col,4.5)
        line(u,v+4,u+dx+4,v+dy-2,col,.65)
        label(u+dx,v+dy,txt,10.6,col,b=True)
    c.saveState();c.translate(x-25,115);c.rotate(90);label(0,0,'Accuracy (%)',10,gray,'c');c.restoreState()
c.save()
setup('tail',340,193)
S=lookup('strata','task','stream','bin')
for i,(g,col) in enumerate(zip(['2','3-4','5-8','9-16'],[pale,blue,sea,red])):
    box(2+82*i,177,11,9,col);label(18+82*i,177,g+' draws',10.4,ink)
for i,(d,s,name) in enumerate(tasks):
    y=156-i*41
    label(1,y-11,name,10,ink,b=True)
    for j,t in enumerate(['share','cost']):
        v=y-j*16
        label(104,v-4,['Items','Tokens'][j],10,gray,'r')
        x=110
        for k,(g,col) in enumerate(zip(['2','3-4','5-8','9-16'],[pale,blue,sea,red])):
            val=float(S[d,s,g][t]);w=val*2.28
            box(x,v-7,w-.65,14,col)
            if k in [0,3]:label(x+w/2,v-3.6,str(round(val))+'%',9.1 if w>20 else 8.2,ink if not k else '#ffffff','c',True)
            x+=w
c.save()
setup('batching',340,185)
R=lookup('batch','task','stream','width')
Y=lambda y:24+(y+30)*1.72
X=lambda x:38+86*x
for y in [-20,0,20,40]:
    label(26,Y(y)-3,y,10,gray,'r');line(32,Y(y),319,Y(y),ink if y==0 else grid)
for i,k in enumerate(['1','2','4','8']):label(X(i),10,k,11,gray,'c')
for i,(d,s,name) in enumerate(tasks):
    col=(sea,red)[i//2];prev=None
    for j,k in enumerate(['1','2','4','8']):
        x,y=X(j),Y(float(R[d,s,k]['saved_vs8']))
        if prev:
            if i%2:c.setDash(3,3)
            line(*prev,x,y,col,1.4);c.setDash()
        (diamond if i%2 else dot)(x,y,col,3.4)
        prev=x,y
label(2,173,'Savings vs. full eight (%)',11,ink,b=True)
label(170,173,'GSM8K',11,sea,b=True);label(245,173,'MATH',11,red,b=True)
label(151,0,'Samples launched together',10,gray,'c')
c.save()

