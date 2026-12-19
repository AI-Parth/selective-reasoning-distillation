import sys,json,collections
from pathlib import Path
k={t['id']:t for t in json.loads(Path(__file__).with_name('key.json').read_text())}
r=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
assert len(r)==len(k)==120 and {t['id'] for t in r}==set(k)
v=[(t['label'],k[t['id']]['auto']) for t in r if t['label']]
n=len(v)
if n:
 a,b=map(collections.Counter,zip(*v));o=sum(x==y for x,y in v)/n;e=sum(a[x]*b[x] for x in a)/n**2
 print('Rated',n,'of 120. Observed agreement',o,'kappa including ambiguous', (o-e)/(1-e) if e<1 else 'undefined')
 print(collections.Counter((k[t['id']]['condition'],k[t['id']]['model'],t['label']) for t in r if t['label']))
else:print('No ratings yet.')

