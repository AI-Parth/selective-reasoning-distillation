from pathlib import Path
from PIL import Image
from pypdf import PdfReader
d=Path(__file__).parent
r=PdfReader(d/'main.pdf')
s=Image.new("RGB",(4*300,3*389),"#dddddd")
for j,page in enumerate(r.pages):
 t=page.extract_text()
 print(j+1,len(t),t[60:108].replace('\n',' '),t[-55:].replace('\n',' '),[a for a in ['Conclusion','AI Disclosure','Impact Statement','??','Missing'] if a in t])
 for ff in page['/Resources']['/Font'].get_object().values():
  f=ff.get_object()
  assert f['/Subtype']=='/Type1' and '/FontFile' in f['/FontDescriptor'],f
 s.paste(Image.open(d/('p-%02d.png'%(j+1))).resize((299,388)),(j%4*300,j//4*389))
s.save(d/'sheet.png')
