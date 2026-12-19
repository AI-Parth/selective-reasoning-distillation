import re,fitz,html
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph,Table,TableStyle,Image,Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor as col
for k,f in [('Body','georgia'),('BodyI','georgiai'),('BodyB','georgiab'),('Head','calibrib'),('Sans','calibri')]:
    pdfmetrics.registerFont(TTFont(k,'C:/Windows/Fonts/'+f+'.ttf'))
pdfmetrics.registerFontFamily('Body',normal='Body',italic='BodyI',bold='BodyB',boldItalic='BodyB')
s=Path('paper/study.tex').read_text().split(r'\begin{document}')[1].split(r'\end{document}')[0]
s=s.replace('at fixed density count','at a fixed number of targets')
s=s.replace('[4pt]','')
s=re.sub(r'\\\[.*?\\\]',lambda m: 'Δ(π)  =  (1/N)  Σᵢ  Σⱼ  (πᵢⱼ − 1/4) yᵢⱼ' if 'Delta' in m[0] else '(|B ∖ A|,   |A ∖ B|,   |A ∩ B| / max(1, |A ∪ B|))',s,flags=re.S)
s=s.replace('ᵢ','i').replace('ⱼ','j').replace('∖',' − ').replace('∩',' intersect ').replace('∪',' union ')
s=s.replace(r'\bibliography{study}', '\n'.join(['[1] Hu et al. Low-Rank Adaptation of Large Language Models. ICLR, 2022. arXiv 2106.09685.','[2] Wang et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR, 2023.','[3] Lin et al. Critical Tokens Matter. Token-Level Contrastive Estimation Enhances LLM’s Reasoning Capability. arXiv 2411.19943, 2024.','[4] Agarwal et al. On-Policy Distillation of Language Models. Learning from Self-Generated Mistakes. ICLR, 2024. arXiv 2306.13649.','[5] Liang et al. ADWIN. Adaptive Windows for Horizon-Aware On-Policy Distillation. arXiv 2605.28396, 2026.']))
def clean(t):
    t=re.sub(r'\\citep\{(.*?)\}',lambda m:'['+str(['hu2022lora','wang2023sc','lin2024criticaltokens','agarwal2024gkd','liang2026adwin'].index(m[1])+1)+']',t)
    for a,b in [(r'\max','max'),(r'\times',' × '),('^{-4}','⁻⁴'),('_{ij}','ij'),(r'\pi','π'),(r'\%','%'),('$',''),('---','—'),('--','–'),(r'\emph{',''),('}','')]:t=t.replace(a,b)
    return html.escape(t)
navy='#173F71'
teal='#087770'
c=Canvas('paper/ForkStudy.pdf',pagesize=(612,792))
c.setTitle('When Does a Token Correction Help?')
c.setAuthor('Anonymous authors')
sec=0
for pg,page in enumerate(s.split(r'\newpage'),1):
    title=re.search(r'\\pagehead\{(.*?)\}',page)[1]
    c.setFillColor(col(teal));c.setFont('Head',10);c.drawString(52,752,'REASONING AND DISTILLATION')
    c.setFillColor(col(navy));c.drawRightString(560,752,title.upper());c.setStrokeColor(col('#b4c7d2'));c.line(52,742,560,742)
    c.line(52,47,560,47);c.setFont('Sans',9);c.drawString(52,31,'Anonymous research manuscript     /     December 2026');c.drawRightString(560,31,str(pg)+'   /   6')
    start=sec
    if pg==6:page=page.replace(r'\bibliographystyle{plainnat}',r'\section*{References}')
    for sz in [11,10.8,10.6,10.4,10.2,10,9.8,9.6,9.4]:
        obs=[];sec=start
        def para(t,font='Body',size=sz,ink='#1C2A37',gap=8,lead=1.35):
            obs.extend([Paragraph(t,ParagraphStyle('t',fontName=font,fontSize=size,leading=size*lead,textColor=col(ink))),Spacer(1,gap)])
        if pg==1:
            para('When Does a Token Correction Help?','Head',26,navy,1,1.1)
            para('Choosing and Learning from Reasoning Forks','Sans',17,teal,8)
        tbl=None
        for l in page.splitlines():
            l=l.strip()
            if not l or l.startswith((r'\pagehead','{', 'Choosing and',r'\bibliographystyle')):continue
            if l.startswith(r'\begin{tabular}'):tbl=[];continue
            if l.startswith(r'\end{tabular}'):
                widths={3:[146,68,78,113,103],4:[136,100,58,68,74,72],5:[80,125,82,67,86,68]}[pg]
                if pg==5:tbl[0]=['Decoder','Training','GSM8K %','Tokens','MATH %','Tokens']
                table=Table(tbl,colWidths=widths,rowHeights=sz*1.83)
                table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Sans'),('FONTNAME',(0,0),(-1,0),'Head'),('FONTSIZE',(0,0),(-1,-1),sz),('ALIGN',(1 if pg!=5 else 2,0),(-1,-1),'RIGHT'),('BACKGROUND',(0,0),(-1,0),col(navy)),('TEXTCOLOR',(0,0),(-1,0),col('#ffffff')),('ROWBACKGROUNDS',(0,1),(-1,-1),[col('#eef4f7'),col('#ffffff')]),('LINEBELOW',(0,-1),(-1,-1),.6,col(teal)),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
                obs.extend([table,Spacer(1,12)]);tbl=None;continue
            if tbl is not None:
                if '&' in l and 'multicolumn' not in l:tbl.append([html.unescape(clean(v.strip())) for v in l.rstrip('\\').split('&')])
                continue
            if l.startswith(r'\section'):
                sec+=int('*' not in l)
                para(('' if '*' in l else str(sec)+'    ')+l.split('{')[1][:-1],'Head',16,navy,5,1.15);continue
            if l.startswith(r'\centering'):obs.append(Image('paper/figs/selection.png',488,161.65));continue
            if l.startswith(r'\caption'):para('Figure 1. '+clean(l[9:-1]),'Sans',10,'#365066',9,1.18);continue
            if l.startswith(r'\head'):
                h,b=l[6:].split('}',1)
                para('<font color="#087770"><b>'+clean(h)+'</b></font> '+clean(b));continue
            if l.startswith('\\'):continue
            if l.startswith(('Δ','(|')):para(clean(l),'Head',13,navy);continue
            if l.startswith('['):para(clean(l),'Sans',11,'#263E54',8);continue
            para(clean(l))
        height=sum(o.wrap(508,740)[1] for o in obs)
        if height<674: break
    print(pg,sz,height)
    assert height<680
    y=727
    for o in obs:
        w,h=o.wrap(508,740);y-=h;o.drawOn(c,52+(508-w)/2,y)
    c.showPage()
c.save()
doc=fitz.open('paper/ForkStudy.pdf')
for i,p in enumerate(doc):
    text=p.get_text()
    print(i+1,text.count('�'),[l for l in text.splitlines() if '\\' in l])
    p.get_pixmap(matrix=fitz.Matrix(.62,.62)).save(f'preview{i}.png')

