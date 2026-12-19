"""Offline, one completion per failed greedy rollout. Run at project root."""
import json,re
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer


def read(f):
    return [json.loads(l) for l in open(f,encoding='utf8')]
def ci(x):
    rng=np.random.default_rng(720)
    return np.round(np.percentile([rng.choice(x,(250,len(x))).mean(1) for _ in range(20)],[2.5,97.5]),5).tolist()
def main():
    rows=read('results/scoring/rollouts/student.jsonl')
    cs=read('results/horizon/continuations.jsonl')
    tok=Tokenizer.from_file(str(next((Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots').glob('*/tokenizer.json'))))
    h=np.load('results/horizon/horizon.npz')
    data={}
    answer=re.compile(r'\\boxed|final answer|answer\s*(?:is|:)|####|<\|im_end\|>',re.I)
    num=re.compile(r'-?\d+(?:\.\d+)?')
    meta=np.load('results/probes/probes/meta.npz')
    idx=meta['cfpos']
    gate=dict(zip(zip(meta['row'][idx],meta['pos'][idx]),meta['entropy'][idx]))
    for i,c in enumerate(cs):
        r=rows[c['row']]
        assert r['split']==c['split'] and not r['correct'] and r['sample']=='greedy'
        assert (h['row'][i],h['pos'][i],h['flip'][i])==(c['row'],c['pos'],c['flip'])
        u,v=[tok.encode(c[a],add_special_tokens=False).ids for a in ('orig','sub')]
        if min(len(u),len(v))!=33 or max(len(u),len(v))!=33 or answer.search(c['orig']) or answer.search(c['sub']):continue
        if u!=r['gen_ids'][c['pos']:c['pos']+33] or min(h['len_sub'][i],h['len_orig'][i])<33:continue
        feat=[]
        for k in [0,4,8,16,32]:
            a,b=[set(num.findall(tok.decode(t[:k+1]))) for t in (u,v)]
            feat.append([len(b-a),len(a-b),len(a&b)/max(1,len(a|b))])
        data.setdefault((r['split'],r['id']),[]).append((c['pos'],c['flip'],feat,gate.get((c['row'],c['pos']),np.nan)))
    sets=[[sorted(g) for (sp,_),g in data.items() if sp==s and len(g)==4] for s in 'AB']
    assert not ({i for sp,i in data if sp=='A'} & {i for sp,i in data if sp=='B'})
    a,b=sets
    def unpack(g):
        flat=[x for group in g for x in group]
        return np.array([x[2] for x in flat]),np.array([x[1] for x in flat],int)
    X,Y=unpack(a)
    x,y=unpack(b)
    ent=np.array([q[3] for g in b for q in g])
    np.savez_compressed('results/routing_features.npz',X=X,Y=Y,x=x,y=y,entropy=ent)
    evaluate(X,Y,x,y,ent)

def evaluate(X,Y,x,y,ent):
    a=range(len(Y)//4)
    b=range(len(y)//4)
    truth=y.reshape(-1,4)
    random=truth.mean(1)
    out=dict(train=len(a),test=len(b),random=random.mean(),first=truth[:,0].mean(),oracle=truth.max(1).mean(),mixed=int(((random>0)&(random<1)).sum()))
    hits={}
    weights={}
    def assess(scores,name):
        scores=scores.reshape(-1,4)
        best=scores==scores.max(1,keepdims=True)
        hit=(best*truth).sum(1)/best.sum(1)
        hits[name]=hit
        weights[name]=best/best.sum(1,keepdims=True)
        gain=hit-random
        pair=(truth[:,:,None]>truth[:,None,:])
        diff=scores[:,:,None]-scores[:,None,:]
        auc=(pair*((diff>0)+.5*(diff==0))).sum((1,2))/np.maximum(1,pair.sum((1,2)))
        auc=auc[pair.any((1,2))]
        return dict(hit=hit.mean(),gain=gain.mean(),ci=ci(gain),within=auc.mean(),within_ci=ci(auc),pooled=roc_auc_score(y,scores.ravel()))
    assert np.isfinite(ent).all()
    out['entropy']=assess(ent,'entropy')
    for j,k in enumerate([0,4,8,16,32]):
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=2000))
        model.fit(X[:,j],Y)
        out[str(k)]=assess(model.decision_function(x[:,j]),str(k))
    hits['first']=truth[:,0]
    for key in ['first','entropy','0','4','16','32']:
        d=hits['8']-hits[key]
        out['8_minus_'+key]=dict(delta=d.mean(),ci=ci(d))
    names=['0','4','8','16','32']
    w=np.stack([weights[k]-.25 for k in names])
    obs=np.array([out[k]['gain'] for k in names])
    rng=np.random.default_rng(123)
    null=[]
    for _ in range(200):
        perm=rng.random((100,*truth.shape)).argsort(2)
        yp=np.take_along_axis(truth[None],perm,axis=2)
        null.extend(np.einsum('ijk,ljk->il',yp,w).max(1)/len(b))
    out['maxT_p']={k:float((1+sum(np.array(null)>=v-1e-12))/(1+len(null))) for k,v in zip(names,obs)}
    print(json.dumps(out))
    Path('results/routing.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    import sys
    if '--replay' in sys.argv:
        z=np.load('results/routing_features.npz')
        evaluate(z['X'],z['Y'],z['x'],z['y'],z['entropy'])
    else: main()
