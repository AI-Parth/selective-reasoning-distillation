import re,random
def variants(d,e):
    # Preserve all text except the changed numeral. Omission removes final line.
    def parts(z):return re.split(r'(\d+)',z)
    u,v=parts(d),parts(e)
    diff=[i for i,(a,b) in enumerate(zip(u,v)) if a!=b]
    assert len(u)==len(v) and len(diff)==1 and diff[0]%2
    j=diff[0];n=int(u[j]);bad=int(v[j])
    u[j]=f'({n-1} + 1)'
    return {'D':d,'E':e,'omit':'\n'.join(d.rstrip('\n').split('\n')[:-1])+'\n','equiv':''.join(u)},n,bad
def synthetic():
    rng=random.Random(14473)
    for depth in [1,3,6,9]:
        for i in range(48):
            x,y=rng.randint(11,79),rng.randint(12,59)
            z=x+y;ops=[rng.randint(1,18) for _ in range(depth)]
            q=f'Start with {x} plus {y}. Then perform these additions in order: '+', '.join('add '+str(k) for k in ops)+'. What is the final total?'
            yield f'chain-{depth}-{i}',q,str(z+sum(ops)),f'{x} + {y} = {z}\n',f'{x} + {y} = {z-3}\n',depth
def probes(tok,B):
    from datasets import load_dataset
    gs=[]
    for i,r in enumerate(load_dataset('openai/gsm8k','main',split='test')):
        d,e,meta=parse_and_verify_gsm8k_step(r['question'],r['answer'])
        if d:gs.append((f'gsm8k-test-{i}',r['question'],meta['gold_answer'],d,e,0))
    gs.sort(key=lambda t:sha256_key(t[0]))
    assert len(gs[576:])==587, ('GSM cohort drift',len(gs))
    for pid,q,gold,d,e,depth in gs[576:]+list(synthetic()):
        pref,n,bad=variants(d,e)
        prompt=tok.apply_chat_template([{'role':'user','content':q+B.INSTR}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        for k,s in pref.items():
            meta=dict(cohort='chain' if depth else 'gsm',cond=k,problem_id=pid,gold=str(gold),depth=depth,true_value=n,wrong_value=bad,prefix=s,question=q)
            yield meta,tok.encode(prompt+s,add_special_tokens=False),s
def measure(name,llm,tok,B,work):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    jobs=list(probes(tok,B))
    out=llm.generate([TokensPrompt(prompt_token_ids=t) for _,t,_ in jobs],SamplingParams(temperature=0.0,max_tokens=1024))
    assert len(out)==len(jobs)
    with (work/(name+'.prefix.jsonl')).open('w',encoding='utf8') as f:
        for (meta,_,s),r in zip(jobs,out):
            o=r.outputs[0]
            print(json.dumps(dict(meta,model=name,suffix_text=o.text,finish=o.finish_reason,n_tokens=len(o.token_ids),correct=bool(B.grade(meta['gold'],s+o.text)),suffix_correct=bool(B.grade(meta['gold'],o.text)))),file=f)

