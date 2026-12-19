from pathlib import Path
p=Path('analysis/routing.py')
s=p.read_text().replace('from scipy.stats import binomtest','').replace('    for i,c in enumerate(cs):',"""    meta=np.load('results/probes/probes/meta.npz')
    idx=meta['cfpos']
    gate=dict(zip(zip(meta['row'][idx],meta['pos'][idx]),meta['entropy'][idx]))
    for i,c in enumerate(cs):""").replace("h['ent_orig'][i,0]","gate.get((c['row'],c['pos']),np.nan)")
s=s.replace('    def assess(scores):','    hits={}\n    def assess(scores,name):').replace('        gain=hit-random','        hits[name]=hit\n        gain=hit-random').replace("out['entropy']=assess(np.array([q[3] for g in b for q in g]))","ent=np.array([q[3] for g in b for q in g])\n    assert np.isfinite(ent).all()\n    out['entropy']=assess(ent,'entropy')").replace('assess(model.decision_function(x[:,j]))','assess(model.decision_function(x[:,j]),str(k))').replace('    print(json.dumps(out))',"""    for key in ['entropy','0','4','16','32']:
        d=hits['8']-hits[key]
        out['8_minus_'+key]=dict(delta=d.mean(),ci=ci(d))
    print(json.dumps(out))""")
p.write_text(s)
