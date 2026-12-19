from pathlib import Path
p=Path('analysis/routing.py')
s=p.read_text().replace("    hits={}","    hits={}\n    weights={}").replace("        hits[name]=hit","        hits[name]=hit\n        weights[name]=best/best.sum(1,keepdims=True)").replace('    print(json.dumps(out))',"""    names=['0','4','8','16','32']
    w=np.stack([weights[k]-.25 for k in names])
    obs=np.array([out[k]['gain'] for k in names])
    rng=np.random.default_rng(123)
    null=[]
    for _ in range(200):
        perm=rng.random((100,*truth.shape)).argsort(2)
        yp=np.take_along_axis(truth[None],perm,axis=2)
        null.extend(np.einsum('ijk,ljk->il',yp,w).max(1)/len(b))
    out['maxT_p']={k:float((1+sum(np.array(null)>=v-1e-12))/(1+len(null))) for k,v in zip(names,obs)}
    np.savez_compressed('results/routing_features.npz',X=X,Y=Y,x=x,y=y,entropy=ent)
    print(json.dumps(out))""")
p.write_text(s)
