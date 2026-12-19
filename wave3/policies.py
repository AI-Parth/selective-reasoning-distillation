import numpy as np, hashlib, math, json
from pathlib import Path
A=math.log(.5)
S=math.log(.1)
def select(x,arm,tokens=None):
    rank=np.argsort(x,kind='stable')
    aligned=np.flatnonzero(x>=A)
    assert len(aligned)>=64
    def floor(k):
        pick=set(aligned[np.rint(np.linspace(0,len(aligned)-1,k)).astype(int)])
        for j in rank:
            if len(pick)==64: break
            pick.add(j)
        return np.array(sorted(pick))
    if arm in ('zero','half','uniform16'):
        return floor({'zero':0,'half':32,'uniform16':16}[arm])
    if arm in ('swap','retain','notch'):
        b=floor(32)
        if arm=='notch':
            core=rank[x[rank]<S][:64]
            return np.sort(np.r_[core,aligned[np.rint(np.linspace(0,len(aligned)-1,64-len(core))).astype(int)]])
        if arm=='retain': return b
        # replace up to four moderate positions by nearest unused aligned neighbors
        free=set(aligned)-set(b); changed=0
        for ix,j in enumerate(b):
            if S<=x[j]<A:
                choices=[q for q in (j-1,j+1,j-2,j+2) if q in free and q//32==j//32]
                if choices:
                    b[ix]=choices[0];free.remove(choices[0]);changed+=1
                    if changed==4: break
        return np.sort(b)
    b=floor(16)
    fixed=b[x[b]<A]
    if arm in ('adaptive','carry'):
        bonus=np.zeros(256,dtype=int)
        if arm=='carry':
            # Qwen3 digits 0..9 are IDs 15..24. Mark later occurrences of integer strings.
            seen=set();i=0
            while i<256:
                if not 15<=tokens[i]<=24:
                    i+=1;continue
                j=i+1
                while j<256 and 15<=tokens[j]<=24:j+=1
                key=tuple(tokens[i:j])
                if key in seen:bonus[i]=8
                seen.add(key);i=j
        # Sum of distances to nearest label, greedy exact marginal gain.
        grid=np.arange(256);dist=np.abs(grid[:,None]-grid)
        cur=dist[fixed].min(0); chosen=list(fixed)
        eligible=x>=A
        for _ in range(64-len(fixed)):
            gain=np.maximum(cur-dist,0).sum(1)+bonus;gain[~eligible]=-1
            j=gain.argmax();chosen.append(j);eligible[j]=False;cur=np.minimum(cur,dist[j])
        return np.array(sorted(chosen))
    assert arm in ('spread','cluster','random')
    # Fixed counts in each position quartile and teacher surprise bin. Pin endpoints.
    pool=aligned[(aligned>0)&(aligned<255)]
    keys=np.arange(256)//64*10+np.digitize(-x,[.001,.02,.15,.4])
    chosen=set(b[(x[b]<A)|(b==0)|(b==255)])
    rng=np.random.default_rng(int(hashlib.sha256(x.tobytes()).hexdigest()[:12],16))
    for k in np.unique(keys[pool]):
        cand=pool[keys[pool]==k]
        n=int(np.sum(keys[b]==k)-sum(keys[j]==k for j in chosen))
        if not n: continue
        if arm=='random':chosen.update(rng.choice(cand,n,replace=False))
        elif arm=='cluster':chosen.update(sorted(cand,key=lambda j:abs(j-(k//10*64+31.5)))[:n])
        else:
            d=np.min(abs(cand[:,None]-np.array(sorted(chosen))),axis=1)
            for _ in range(n):
                j=cand[d.argmax()];chosen.add(j);d=np.minimum(d,abs(cand-j))
    return np.array(sorted(chosen))
def design(rows,off,lp,arm,eligible,out=None):
    full=[];metrics=[];digest=hashlib.sha256();spec=[]
    for i,p,L,a,b in eligible:
        x=lp[a+p:a+p+256].astype(float)
        j=select(x,arm,rows[i]['gen_ids'][p:p+256])
        assert len(set(j))==64 and 0<=min(j)<=max(j)<256
        m=np.zeros(L,bool);m[p+j]=True;full.append((i,m))
        digest.update(np.r_[i,p,j].astype('<i4').tobytes())
        spec.append([int(i),int(p),j.tolist()])
        metrics.append([max(np.diff(np.r_[-1,j,256]))-1,abs(np.arange(256)[:,None]-j).min(1).mean(),-x[j].mean(),sum(x[j]<S),sum((x[j]>=S)&(x[j]<A)),sum(x[j]>=A)])
    stats=dict(zip(['gap','distance','nll','strong','moderate','aligned'],np.mean(metrics,axis=0).tolist()))
    if out:
        Path(str(out)+'.json').write_text(json.dumps(dict(stats=stats,mask=spec)))
    return full,[],0,digest.hexdigest(),stats
def targets(ids,lps,off,extras,arm):
    idx=np.concatenate([off[i]+np.flatnonzero(m) for i,m in extras])
    if arm=='onehot': lps[idx,0]=0;lps[idx,1:]=-1e4
    elif arm=='permute':ids[idx,1:]=ids[idx,1:][:,::-1]
    else:assert arm=='soft'
    return len(idx)

