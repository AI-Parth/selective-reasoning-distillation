"""Regenerate all analytic CSVs and four figures in the current package."""
from pathlib import Path
import subprocess,sys,hashlib,json
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    (P/'paper').mkdir(exist_ok=True)
    for name in ['validate','replay','controls','bounds','diagnostics','efficient','sensitivity','figures']:
        print('Running',name,flush=True)
        subprocess.run([sys.executable,'-X','utf8',str(P/(name+'.py'))],cwd=P,check=True)
    refs=json.loads((P/'checksums.json').read_text())
    changed=[f for f,h in refs.items() if sha(P/f)!=h]
    print('Files differing from reference hashes:',changed)
    if changed:
        raise SystemExit('Inspect numerical, package-version or platform differences before use.')
