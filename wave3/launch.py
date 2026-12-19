"""Default is an offline dry run. Submit one job at a time after Gemini finishes."""
import argparse,hashlib,json,shutil,subprocess,os,sys
from pathlib import Path
base=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('job',nargs='?',default='all')
p.add_argument('--seed',type=int,choices=range(3),default=0)
p.add_argument('--action',choices=['plan','push','status','download'],default='plan')
p.add_argument('--gemini-finished',action='store_true')
args=p.parse_args()
folder=base/f'seed{args.seed}'
jobs=json.loads((folder/'manifest.json').read_text())
sel=[k for k in jobs if args.job=='all' or k.split('-')[0]==args.job]
if not sel or (args.action!='plan' and len(sel)!=1):sys.exit('Choose one job number for live operations.')
for k in sel:
    j=jobs[k];d=folder/k;m=json.loads((d/'kernel-metadata.json').read_text())
    if m['id']!=j['id'] or m['is_private'] is not True:sys.exit('Metadata mismatch')
    if set(x.name for x in d.iterdir())!={'run.py','kernel-metadata.json'}:sys.exit('Unexpected upload contents')
    for f,h in [('run.py','sha256'),('kernel-metadata.json','meta')]:
        if hashlib.sha256((d/f).read_bytes()).hexdigest()!=j[h]:sys.exit('File changed '+f)
    print(k,j['id'],j['arms'] or '8 existing adapters',flush=True)
    if args.action=='plan':continue
    cli=shutil.which('kaggle')
    if not cli:sys.exit('Kaggle CLI unavailable')
    owner=j['id'].split('/')[0]
    if args.action=='push':
        if not args.gemini_finished:sys.exit('Held until Gemini finishes')
        account=os.environ.get('KAGGLE_USERNAME')
        config=Path(os.environ.get('KAGGLE_CONFIG_DIR',Path.home()/'.kaggle'))/'kaggle.json'
        if not account and config.is_file():account=json.loads(config.read_text()).get('username')
        if account!=owner:sys.exit('Use the authorized Kaggle profile named in the private metadata.')
        ledger=base/'submissions';ledger.mkdir(exist_ok=True)
        lock=ledger/(j['id'].split('/')[1]+'.json')
        with lock.open('x') as f:json.dump(dict(j,state='attempted'),f)
        subprocess.run([cli,'kernels','push','-p',str(d),'--accelerator','NvidiaTeslaT4'],check=True)
        lock.write_text(json.dumps(dict(j,state='submitted')))
    elif args.action=='status':subprocess.run([cli,'kernels','status',j['id']],check=True)
    else:
        out=base/'downloads'/j['id'].split('/')[1];out.mkdir(parents=True,exist_ok=False)
        subprocess.run([cli,'kernels','output',j['id'],'-p',str(out)],check=True)
        result=subprocess.check_output([sys.executable,str(base/'score.py'),str(out)])
        if not j['id'].endswith(json.loads(result)['job']):sys.exit('Downloaded job ID mismatch')
        (out/'paired.json').write_bytes(result)

