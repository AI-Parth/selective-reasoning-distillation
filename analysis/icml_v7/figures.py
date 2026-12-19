from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
d=Path(__file__).parent/'paper';d.mkdir(exist_ok=True)
navy='#162E46';gray='#566B7D';green='#00726D';rust='#AD4427';light='#D3DEE4'
def start(n,h,w=340):
    global c
    c=canvas.Canvas(str(d/(n+'.pdf')),pagesize=(w,h),invariant=True)
    c.setAuthor('Anonymous');c.setTitle(n.replace('-',' '))
def label(x,y,s,sz=11,color=navy,b=False,align='left'):
    c.setFillColor(HexColor(color));c.setFont('Helvetica-Bold' if b else 'Helvetica',sz)
    {'left':c.drawString,'center':c.drawCentredString,'right':c.drawRightString}[align](x,y,str(s))
def ln(x,y,z,v,color=light,w=.8):
    c.setStrokeColor(HexColor(color));c.setLineWidth(w);c.line(x,y,z,v)
def dot(x,y,r=3,col=green):
    c.setFillColor(HexColor(col));c.circle(x,y,r,fill=1,stroke=0)
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,y,w,h,fill=1,stroke=0)
def forest(name,rows,lo,hi,step,title='Accuracy change (pp)'):
    h=len(rows)*24+54
    start(name,h)
    def X(v):return 105+(v-lo)*136/(hi-lo)
    label(3,h-13,'Comparison',10.8,navy,True)
    label(173,h-13,title,10.4,navy,True,'center')
    label(337,h-13,'Estimate [95% CI]',10.5,navy,True,'right')
    for v in range(lo,hi+1,step):
        ln(X(v),21,X(v),h-20,gray if v==0 else light,1.1 if v==0 else .55)
        label(X(v),6,str(v),10,gray,False,'center')
    for i,(key,est,l,r) in enumerate(rows):
        y=h-34-24*i
        color=green if l>0 else rust if r<0 else navy
        label(3,y-3.5,key,10.8,navy)
        ln(X(l),y,X(r),y,color,1.6)
        for x in [X(l),X(r)]:ln(x,y-3,x,y+3,color,1)
        dot(X(est),y,3.5,color)
        label(337,y-3.4,f'{est:+.2f} [{l:.2f}, {r:.2f}]',10.1,color,False,'right')
    c.save()
forest('fig1-allocation',[('Window vs. full',9.46,7.96,11.01),('Quota vs. pool',3.90,2.78,5.02),('Rank vs. first 64',.32,-1.09,1.74),('Span vs. rank',.08,-1.52,1.67)],-3,12,3)
start('fig2-archives',146)
x=lambda v:88+v*36
for i in range(7):
    ln(x(i),23,x(i),120);label(x(i),8,str(i),10,gray,False,'center')
for j,(v,w) in enumerate([(4.625,2.957),(1.668,1.820),(2.502,5.231)]):
    y=100-j*29
    label(3,y-4,'Archive '+str(j+1),11,navy,True)
    ln(x(v),y+3,x(w),y-3,gray,1.2)
    dot(x(v),y+3,3.9,green);rect(x(w)-3.4,y-6.4,6.8,6.8,rust)
    label(337,y-4,f'{(v+w)/2:+.2f}',11,navy,True,'right')
dot(9,134,3.8,green);label(17,130,'Seed 11',10.5)
rect(66,130,7,7,rust);label(79,130,'Seed 29',10.5)
label(213,130,'Strong8 minus Random8 (pp)',10,navy,True,'center')
label(337,130,'Mean',10,navy,True,'right');c.save()
forest('fig3-external',[('Window vs. full',3.08,1.59,4.59),('Quota vs. pool',.75,-.68,2.16),('Rank vs. first 64',-1.11,-2.89,.70),('Strong vs. random',.79,-.28,1.88),('Strong vs. aligned',1.17,-.01,2.34)],-4,6,2,'Macro change (pp)')
forest('fig4-refresh',[('Static advantage',2.15,.71,3.61),('Refresh advantage',.73,-.51,2.),('Interaction',-1.42,-3.08,.20)],-4,4,2)
start('fig5-thinking',130)
label(2,113,'One fitted seed',11,navy,True)
for x,t,col in [(104,'Correct',green),(222,'At token cap',rust)]:
    label(x,113,t,11,col,True)
for j,(n,a,b) in enumerate([('Base',65.58,26.61),('Strong8',31.39,70.81),('Random8',35.86,65.50)]):
    y=86-j*31
    label(2,y-4,n,11.5,navy)
    for x,v,col in [(104,a,green),(222,b,rust)]:
        rect(x,y-4,76,8,'#E7EDF0');rect(x,y-4,.76*v,8,col)
        label(x+114,y-4,f'{v:.1f}%',11,col,True,'right')
c.save()
forest('fig6-reference',[('Noise, greedy',20.86,18.24,23.52),('Noise, sampled',-.04,-1.76,1.66),('Eight, greedy',5.02,2.56,7.52),('Eight, sampled',4.50,2.88,6.09)],-5,25,5,'Repair gap (pp)')
