from pathlib import Path
import re,json,hashlib,sys
here=Path(__file__).resolve().parent
K=here.parent/'kaggle'
seed=int(sys.argv[1]) if len(sys.argv)>1 else 0
assert seed in [0,1,2]
jobs={'56-prefix':[], '57-spacing':['spread','cluster','random'], '58-band-small':['retain','swap','notch'],'59-band-large':['retain','swap'],'60-target':['soft','onehot','permute'],'61-timing':['early','late','interleave','warm','zero'],'62-distance':['uniform16','adaptive','carry']}
def read(n):
    base=next(K.glob(str(n)+'_*'))
    meta=json.loads((base/'kernel-metadata.json').read_text(encoding='utf-8-sig'))
    return (base/meta['code_file']).read_text(encoding='utf-8-sig'),meta
def cut(s,a,b,v):
    i=s.index(a);return s[:i]+v+s[s.index(b,i):]
def sub(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
e19,_=read(40)
lib='import ast, operator, re\n'+e19[e19.index('_OPS ='):e19.index('def find_inputs')]+(here/'probes.py').read_text()+'\n'+(here/'policies.py').read_text()+'\n'
manifest={}
for job,arms in jobs.items():
    big=job.startswith('59');prefix=not arms
    if prefix and seed:continue
    src,m=read(40 if prefix else 46 if big else 44)
    tag='w3-'+job+'-s'+str(seed)
    slug='small-model-'+tag
    m.update(id=m['id'].split('/')[0]+'/'+slug,title=slug,code_file='run.py',is_private=True)
    src=src[src.index('import ast' if prefix else 'import hashlib'):]
    src=re.sub('EXPERIMENT_ID = .*',f'EXPERIMENT_ID = "{tag}"',src)
    if prefix:
        src=src.replace('def find_inputs()', (here/'probes.py').read_text()+'\ndef find_inputs()')
        src=cut(src,'    jobs = []','    t0 = time.time()', '    jobs = list(probes(tok,B))\n')
        src=sub(src,'rec = {**meta,','rec = {**meta, "suffix_text":txt, "suffix_correct":bool(B.grade(meta["gold"],txt)),')
        src=src.replace('    for (meta, toks','    assert len(outs)==len(jobs)\n    for (meta, toks')
        src=src.replace('e19_summary.json','wave3_summary.json').replace('E19 COMPLETE','W3 COMPLETE')
        src=src.replace('"n_neutral_distinct": len(neut_sel)','"synthetic_questions":192')
    else:
        src=lib+src
        src=re.sub(r'    seed = int\(os.getenv.*',f'    seed = {seed}',src)
        src=src.replace('e25_q17b_summary.json','wave3_summary.json').replace('e22_summary.json','wave3_summary.json')
        src=src.replace('name = f"e25_q17b_', 'name = f"wave59_').replace('name = f"e22_',f'name = f"wave{job[:2]}_')
        src=src.replace('    shutil.rmtree(merged, ignore_errors=True)','    measure(name,llm,tok,B,out_dir)\n    shutil.rmtree(merged, ignore_errors=True)')
        if big:
            src=sub(src,'arms = list(ARM_ORD_COUNT.keys())','arms = '+repr(arms))
            src=sub(src,'items, sh, mask_sha = build_coverage_masks(rows, off, tok_lp, arm)','items, _, sh, mask_sha, stats = design(rows,off,tok_lp,arm,get_eligible(rows,off,tok_lp),Path("/kaggle/working")/name)')
        else:
            src=re.sub(r'ARMS = .*','ARMS = '+repr(arms),src)
            if job.startswith('60'):
                src=sub(src,'assert arm in ARMS','assert arm == "aligned_teacher"')
                src=sub(src,'build_e22_masks(rows, off, tok_lp, arm, seed=seed)','build_e22_masks(rows, off, tok_lp, "aligned_teacher", seed=seed)\n    edited=targets(top_ids,top_lps,off,extra_items,arm)\n    assert edited==64416')
                src=sub(src,'h_tgt.update(top_ids','h_tgt.update(top_lps[off[i]+ps].astype(np.float32).tobytes())\n        h_tgt.update(top_ids')
            else:
                src=sub(src,'items, extra_items, sh, pos_sha = build_e22_masks(rows, off, tok_lp, arm, seed=seed)', '''eligible=get_eligible(rows,off,tok_lp)
    phase=arm in ('early','late','interleave')
    initial='zero' if phase or arm=='warm' else arm
    items,extra_items,sh,pos_sha,stats=design(rows,off,tok_lp,initial,eligible,Path('/kaggle/working')/name)
    if phase:
        alt,_,_,alt_sha,_=design(rows,off,tok_lp,'half',eligible,Path('/kaggle/working')/(name+'_half'))
        # Each example receives one exposure to each mask over two epochs.
        second=dict(alt); first=dict(items)
        epochs=[[(i,(second if ((arm=='early') or (arm=='interleave' and i%2==0)) != bool(ep) else first)[i]) for i,_ in items] for ep in range(2)]
        pos_sha=hashlib.sha256((pos_sha+alt_sha+arm).encode()).hexdigest()
    else: epochs=[items,items]''')
                src=sub(src,'tr.batches(items, rows, 6144, seed + ep)','tr.batches(epochs[ep], rows, 6144, seed + ep)')
                src=sub(src,'    scaler = torch.amp.', '''    if arm=='warm':
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda t:min(1.,(t+1)/15)*.5*(1+math.cos(math.pi*t/total)))
    scaler = torch.amp.''')
                src=src.replace('if step % 100 == 0 or step == total:', 'if step in (1,3,5,10,15,30,100,total):')
        src=src.replace('    n_sup = int(sum','    assert len(items)=='+str(1073 if big else 2013)+' and all(m.sum()==64 for _,m in items)\n    n_sup = int(sum')
        src=src.replace('    total = max(1, len(plan) // accum)','    assert len(plan)%accum==0, "unmatched final accumulation"\n    total = max(1, len(plan) // accum)')
        src=src.replace('scaler.step(opt); scaler.update(); sched.step()', 'before=scaler.get_scale(); scaler.step(opt); scaler.update(); assert scaler.get_scale()>=before, "skipped update"; sched.step()')
        src=src.replace('torch.amp.GradScaler("cuda")','torch.amp.GradScaler("cuda", init_scale=1024.)')
    if job.startswith('62'):
        src=src.replace('    tok = AutoTokenizer.from_pretrained(MODEL_NAME)','    tok = AutoTokenizer.from_pretrained(MODEL_NAME)\n    assert all(tok.encode(str(i),add_special_tokens=False)==[15+i] for i in range(10))')
    src=src.replace('/kaggle/temp/e22_logs','/kaggle/working/w3_logs').replace('/kaggle/temp/e25_logs','/kaggle/working/w3_logs').replace('/kaggle/temp/e19_logs','/kaggle/working/w3_logs')
    compile(src,job,'exec')
    dest=here/f'seed{seed}'/job
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'run.py').write_bytes(src.encode())
    (dest/'kernel-metadata.json').write_bytes(json.dumps(m,indent=2).encode())
    manifest[job]=dict(id=m['id'],arms=arms,sha256=hashlib.sha256(src.encode()).hexdigest(),meta=hashlib.sha256((dest/'kernel-metadata.json').read_bytes()).hexdigest())
(here/f'seed{seed}'/'manifest.json').write_text(json.dumps(manifest,indent=2))

