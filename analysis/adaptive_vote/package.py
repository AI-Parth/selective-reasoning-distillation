from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import shutil,json,hashlib,tempfile
P=Path(__file__).resolve().parent
S=P/'paper'
Z=P/'deliverables'
Z.mkdir(exist_ok=True)
shutil.copyfile(S/'main.pdf',Z/'Adaptive_Self_Consistency_ICML.pdf')
src=[q for q in S.iterdir() if q.suffix in ['.sty','.tex','.bib','.bst','.bbl','.pdf'] and q.name!='main.pdf']
with ZipFile(Z/'Adaptive_Self_Consistency_Source.zip','w',ZIP_DEFLATED) as z:
    for q in sorted(src):z.write(q,q.name)
    z.writestr('README.md',"""# Anonymous manuscript

Use main.tex as the root document with pdfLaTeX and BibTeX. This archive includes the ICML 2027 review style, vector figures, bibliography inputs and the built main.bbl.

    pdflatex main.tex
    bibtex main
    pdflatex main.tex
    pdflatex main.tex

The anonymous draft contains an impact statement and a disclosure of AI assistance. Author review of disclosures, citations, benchmark permissions and venue requirements is still needed before submission. The separate replay package regenerates the numerical comparisons and figures.
""")
(P/'requirements.txt').write_text('numpy==2.5.4\nreportlab==5.1.0\n','utf8')
checks=list(P.glob('*.csv'))+[p for p in src if p.suffix=='.pdf']+[P/'observations.json.gz',P/'historical.json',P/'inputs.json']
digest={q.relative_to(P).as_posix():hashlib.sha256(q.read_bytes()).hexdigest() for q in checks}
(P/'checksums.json').write_text(json.dumps(digest,indent=2),'utf8')
with ZipFile(Z/'Adaptive_Self_Consistency_Replay.zip','w',ZIP_DEFLATED) as z:
    for q in sorted(checks+[P/(n+'.py') for n in ['run_all','validate','replay','controls','bounds','efficient','sensitivity','diagnostics','figures']]+[P/'README.md',P/'requirements.txt',P/'checksums.json']):
        z.write(q,q.relative_to(P).as_posix())
tmp=Path(tempfile.mkdtemp(dir=P,prefix='verify_'))
for q in sorted(Z.glob('*.zip')):
    with ZipFile(q) as z:
        assert z.testzip() is None
        z.extractall(tmp/('tex' if 'Source' in q.name else 'audit'))
print(tmp.name)
