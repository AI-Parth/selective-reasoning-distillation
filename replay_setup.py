from pathlib import Path
import json, numpy as np
p=Path('analysis/routing.py')
s=p.read_text()
a=s.index('    truth=y.reshape')
b=s.index('    ent=np.array')
c=s.index('    assert np.isfinite')
s=s[:a]+s[b:c]+'''    np.savez_compressed('results/routing_features.npz',X=X,Y=Y,x=x,y=y,entropy=ent)
    evaluate(X,Y,x,y,ent)

def evaluate(X,Y,x,y,ent):
    a=range(len(Y)//4)
    b=range(len(y)//4)
'''+s[a:b]+s[c:]
s=s.replace("    np.savez_compressed('results/routing_features.npz',X=X,Y=Y,x=x,y=y,entropy=ent)\n    print","    print").replace("if __name__=='__main__':main()", """if __name__=='__main__':
    import sys
    if '--replay' in sys.argv:
        z=np.load('results/routing_features.npz')
        evaluate(z['X'],z['Y'],z['x'],z['y'],z['entropy'])
    else: main()""")
s=s.replace('    for key in [\'entropy\'',"""    hits['first']=truth[:,0]
    for key in ['first','entropy'""")
p.write_text(s)
models='base_qwen3-0.6b c0_all c1_errwin c1_randwin c1_errwin256 c1_randwin256 n1_cfflip n1_cfnoflip'.split()
data=[]
for model in models:
    items=[json.loads(l) for l in Path('results/students_eval/students/'+model+'.jsonl').read_text(encoding='utf8').splitlines()]
    m={(r['ds'],r['id']):int(r['correct']) for r in items}
    if not data: keys=sorted(m)
    assert len(keys)==len(items)==len(m)==1557 and keys==sorted(m)
    data.append([m[k] for k in keys])
np.savez_compressed('results/accuracy.npz',models=models,ds=[k[0] for k in keys],correct=data)
