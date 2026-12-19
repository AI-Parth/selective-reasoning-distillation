import pymupdf as f
from PIL import Image
from pathlib import Path
P=Path(__file__).resolve().parent/'paper'
doc=f.open(P/'main.pdf')
sheet=Image.new('RGB',(3*310,((len(doc)+2)//3)*400),'#eeeeee')
for i,p in enumerate(doc):
    t=p.get_text().splitlines()
    print(i+1,len(t),t[1][:55],t[-2][:48])
    pm=p.get_pixmap(matrix=f.Matrix(.495,.495))
    im=Image.frombytes('RGB',(pm.width,pm.height),pm.samples)
    sheet.paste(im,(i%3*310,i//3*400))
sheet.save(P/'sheet.png')
