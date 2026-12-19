from pathlib import Path
import zipfile,shutil,hashlib,json,re,sys,pymupdf
O=Path(__file__).parent
d=O/'paper';e=O/'execution'
def package(path,ls):
    with zipfile.ZipFile(O/path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f,name in ls:z.write(f,name)
    with zipfile.ZipFile(O/path) as z:
        assert z.testzip() is None
        print(path,len(z.namelist()),(O/path).stat().st_size)
        return z.namelist()
src=[(x,x.name) for x in sorted(d.iterdir()) if x.suffix in ['.tex','.bib','.bst','.sty'] or (x.suffix=='.pdf' and x.name.startswith('fig'))]
lst=package('ICML2027_Revised_Source.zip',src)
assert 'main.tex' in lst and len([x for x in lst if x.endswith('.pdf')])==6
ver=O/'build_check'
ver.mkdir(exist_ok=True)
with zipfile.ZipFile(O/'ICML2027_Revised_Source.zip') as z:z.extractall(ver)
doc=pymupdf.open(d/'main.pdf')
assert len(doc)==34 and 'Conclusion' in doc[7].get_text() and 'AI Disclosure' in doc[7].get_text()
assert doc.metadata['author']=='Anonymous Authors'
for p in doc:
    s=p.get_text()
    assert '??' not in s and 'D:\\Research' not in s and 'Parth Asati' not in s and len(s)>1200
    p.get_pixmap(matrix=pymupdf.Matrix(.65,.65))
shutil.copy2(d/'main.pdf',O/'ICML2027_Revised.pdf')
assert not any(k in (d/'main.log').read_text(encoding='utf8',errors='replace') for k in ['Overfull','undefined references','undefined citations','multiply defined'])
shutil.copy2(O/'tests.txt',e/'CPU_TESTS.txt')
shutil.copy2(e/'GEMINI_C057_C060.md',Path('GEMINI_C057_C060.md'))
f=[(x,str(x.relative_to(e)).replace('\\','/')) for x in sorted(e.rglob('*')) if x.is_file() and x.suffix in ['.py','.ipynb','.json','.md','.txt'] and '__pycache__' not in x.parts]
assert len([n for _,n in f if n.endswith('.ipynb')])==9
assert all(json.loads(x.read_text())['is_private'] for x,n in f if n.endswith('kernel-metadata.json'))
package('ICML_C057_C060_Execution.zip',f)
for role in 'AB':
    a=O/('ICML_Rater_'+role+'.html')
    s=a.read_text(encoding='utf8')
    assert 'C060_'+role+'.json' in s and not any(m in s for m in ('sampled_from_arms','Strong8','Random8','HIDDEN_KEY','teacher_prob_student_tok'))
print('all package checks passed')
