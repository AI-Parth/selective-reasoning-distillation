from pypdf import PdfReader
r=PdfReader('main.pdf')
print(r.metadata.title,r.metadata.author)
for i,p in enumerate(r.pages):
 t=p.extract_text()[220:].strip().replace('\n',' ')
 print(i+1,len(t),t[55:94],t[-32:], [k for k in ['Conclusion','AI Disclosure','??','Missing','Parth','Kharagpur'] if k in t])
 for obj in p['/Resources']['/Font'].get_object().values():
  u=obj.get_object();assert u['/Subtype']=='/Type1' and '/FontFile' in u['/FontDescriptor']

