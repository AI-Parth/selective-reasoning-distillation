from pathlib import Path
import json,re,hashlib,ast,sys,shutil
import numpy as np
root=Path(__file__).parent
out=root/'execution'
out.mkdir(exist_ok=True)
def script(n):
    return next(Path('kaggle').glob(f'{n}_*/*.py')).read_text(encoding='utf-8-sig')
def cut(s,a,b,rep):
    i=s.index(a);j=s.index(b,i)
    return s[:i]+rep+s[j:]
def strip(s):
    return s[s.index('import gc'):] if 'import gc' in s else s
def unique(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

helpers=r'''
def mask_file(path,items,rows):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w") as f:
        for i,m in items:
            ps=np.flatnonzero(m).tolist()
            assert len(ps)==64 and len(m)==len(rows[i]['gen_ids'])
            f.write(json.dumps(dict(row=int(i),problem=rows[i]["id"],sample=rows[i]["sample"],positions=ps))+"\n")
def blocked(items,rows,seed,width=25):
    assert len(items)%width==0
    assert len({int(i) for i,_ in items})==len(items)
    order=sorted(items,key=lambda x:len(rows[x[0]]["prompt_ids"])+len(rows[x[0]]["gen_ids"]))
    batches=[order[j:j+width] for j in range(0,len(order),width)]
    random.Random(seed).shuffle(batches)
    return batches
def check_lr(log,first,count):
    assert len(log)==count
    for i,r in enumerate(log,first):
        expected=1e-4*(1+math.cos(math.pi*i/138))
        assert r["labels"]==1600 and r["update"]==i+1
        assert r["lr"]>0 and abs(r["lr"]-expected)<1e-12
def optimize(plan,model,params,opt,sched,scaler,tr,rows,off,top_ids,top_lps,tok,first,seed):
    import torch
    model.train()
    trace=[]
    for j,block in enumerate(plan):
        micros=tr.batches(block,rows,6144,seed+j)
        assert len(block)==25 and sum(len(m) for m in micros)==25
        lr=float(opt.param_groups[0]['lr'])
        assert lr>0 and sched.last_epoch==first+j
        for retry in range(8):
            opt.zero_grad(set_to_none=True)
            total=0.;labels=0
            for bt in micros:
                n=sum(int(m.sum()) for _,m in bt)
                assert n==64*len(bt)
                with torch.autocast("cuda",dtype=torch.float16):
                    loss,_=tr.kd_loss(model,*tr.make_batch(bt,rows,off,top_ids,top_lps,tok,"lora","cuda:0"))
                assert torch.isfinite(loss).item()
                scaler.scale(loss*(n/1600)).backward()
                total+=float(loss.detach())*n/1600;labels+=n
            assert labels==1600
            scaler.unscale_(opt)
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.0))
            prev=scaler.get_scale()
            scaler.step(opt);scaler.update()
            if scaler.get_scale()<prev:continue
            assert math.isfinite(norm)
            assert int(opt.state[params[0]]['step'].item())==first+j+1
            sched.step()
            trace.append(dict(update=first+j+1,labels=labels,lr=lr,loss=total,norm=norm,overflow_retries=retry,microbatches=len(micros),rows=[int(i) for i,_ in block]))
            break
        else:raise RuntimeError('AMP overflow retry bound')
    check_lr(trace,first,len(plan))
    return trace
'''
s=strip(script(85)).replace('c054','c058').replace('C054','C058').replace('SEEDS = [0, 1, 2]','SEEDS = [int(os.environ["PAIR_SEED"])]')
s=s.replace('/kaggle/temp/c058_work','/kaggle/working/c058_work').replace('WORK_TMP / f"merged_r1_', 'Path("/kaggle/temp") / f"merged_r1_').replace('WORK_TMP / "merged_eval"', 'Path("/kaggle/temp/merged_eval")')
s=s.replace('def paths():',helpers+'\ndef paths():')
s=cut(s,'    accum = 2','    opt = torch.optim', '''    assert n_elig==1950
    plan_r1=blocked(items,rows,seed)
    total_steps=138
''')
s=cut(s,'    step = 0','    ckpt_dir =', '''    history=optimize(plan_r1,model,params,opt,sched,scaler,tr,rows,off,top_ids,top_lps,tok,0,seed)
    step=len(history)
    assert step==78
''')
s=s.replace('    torch.save({','''    mask_file(ckpt_dir/"positions.jsonl",items,rows)
    (ckpt_dir/"steps.json").write_text(json.dumps(history))
    torch.save({
        "amp":scaler.state_dict(),''',1)
s=unique(s,'mask_tag=f"r2_{mode}_s{seed}"','mask_tag=f"r1_s{seed}" if mode=="static" else f"r2_refresh_s{seed}"')
s=cut(s,'    opt.load_state_dict','    peak_mb =', '''    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,138)
    sched.load_state_dict(ckpt["sched"])
    opt.load_state_dict(ckpt["opt"])
    scaler=torch.amp.GradScaler("cuda",init_scale=1024.)
    scaler.load_state_dict(ckpt["amp"])
    assert n_used==n_common==1500 and ckpt['r1_steps']==78
    plan_r2=blocked(items,rows,seed+1)
    t0=time.time()
    history=optimize(plan_r2,model,params,opt,sched,scaler,tr,rows,off,top_ids,top_lps,tok,78,seed+1)
    step=len(history);nonfinite=0
    assert step==60 and sched.last_epoch==138
''')
s=s.replace('    torch.save({"arch": "lora"','''    mask_file(ad_dir/"positions.jsonl",items,rows)
    (ad_dir/"steps.json").write_text(json.dumps(history))
    torch.save({"arch": "lora"''')
s=s.replace('    n_common = min(N_R2_TARGET, min(counts_r2))','    assert min(counts_r2)>=1500, counts_r2\n    n_common=1500')
s=s.replace('    refresh_overhead = {}','''    logs=[json.loads(p.read_text()) for p in WORK_TMP.glob("final_adapters/*/steps.json")]
    assert len(logs)==4 and all([r["lr"] for r in h]==[r["lr"] for r in logs[0]] for h in logs)
    for arm in SELECTORS:
        pre=WORK_TMP/f"r1_{arm}_s{SEEDS[0]}"/"positions.jsonl"
        post=WORK_TMP/"final_adapters"/f"c058_{arm}_static_s{SEEDS[0]}"/"positions.jsonl"
        assert set(post.read_text().splitlines())<=set(pre.read_text().splitlines())
    refresh_overhead = {}''')
s=s.replace('    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)','')
s=s.replace('c058-85-two-round-3s','c058-fixed-25-traces-per-step')
refresh=s
def wrap(s):
    return 'import gc,hashlib,json,math,os,random,shutil,subprocess,sys,time\nfrom pathlib import Path\nimport numpy as np\n'+s
spawn=r'''
def execute(*args,gpu='0'):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,TOKENIZERS_PARALLELISM='false',USE_HUB_KERNELS='0')
    subprocess.run([sys.executable,__file__,*map(str,args)],env=env,check=True)
def mount(name):
    found=[p for p in Path('/kaggle/input').rglob(name) if p.is_dir()]
    assert len(found)==1,found
    return found[0]
'''
t=strip(script(86)).split('def stage_eval(')[0]
t=cut(t,'    # Evaluate frozen','    # Stage 2','')
t=t.replace('EVAL_MAX_TOKENS = 2048','EVAL_MAX_TOKENS = 4096').replace('max_model_len=4096','max_model_len=8192')
t=t.replace('/kaggle/temp/c055_think_data','/kaggle/working/c059_data').replace('/kaggle/temp/c055_adapters','/kaggle/working/c059_adapters')
t=t.replace('    ad_dir.mkdir(parents=True, exist_ok=True)','    ad_dir.mkdir(parents=True, exist_ok=True)\n    mask_file(ad_dir/"positions.jsonl",items,rows)')
t=t.replace('        scaler.scale(loss / div).backward()','        assert torch.isfinite(loss).item()\n        scaler.scale(loss / div).backward()')
t=t.replace('            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)','            before=scaler.get_scale()\n            scaler.step(opt); scaler.update(); assert scaler.get_scale()>=before\n            sched.step(); opt.zero_grad(set_to_none=True)')
t=t.replace('    print("[C055 Dev Audit]"','    assert max(len(o.prompt_token_ids) for o in dev_o)+EVAL_MAX_TOKENS<=8192\n    print("[C055 Dev Audit]"')
t=t+spawn+helpers.split('def blocked')[0]
archive=t.split('def build_masks(')[0]+spawn+r'''
if __name__=='__main__':
    src=str(paths())
    if '--gen' in sys.argv:stage_dev_and_gen(src)
    elif '--score' in sys.argv:stage_score()
    else:
        execute('--gen')
        execute('--score',gpu='0,1')
        assert (DATA_DIR/'teacher_lp.npz').exists()
'''
train=t+r'''
if __name__=='__main__':
    DATA_DIR=mount('c059_data')
    if '--train' in sys.argv:
        arm=sys.argv[2];stage_train(arm,0,'c059_'+arm+'_s0',str(paths()))
    else:
        with ThreadPoolExecutor(2) as pool:
            tasks=[pool.submit(execute,'--train',arm,gpu=str(j)) for j,arm in enumerate(ARMS)]
            for task in tasks:task.result()
        logs=[json.loads(p.read_text()) for p in Path('/kaggle/working/c059_adapters').glob('*/train_log.json')]
        assert len(logs)==2 and len({(r['steps'],r['n_train_items']) for r in logs})==1 and logs[0]['steps']>0
'''
long_eval=t.split('def stage_dev_and_gen(')[0]+spawn+r'''
def record(c,p,tok,B):
    ids=list(c.token_ids)
    assert 0<len(ids)<=4096
    result={**p,"gen_ids":ids,"output":c.text,"finish":c.finish_reason}
    for cap in (2048,4096):
        txt=c.text if len(ids)<=cap else tok.decode(ids[:cap],skip_special_tokens=True)
        closed="</think>" in txt
        result[str(cap)]={"correct":bool(grade_thinking(B,p['answer'],txt)),
            "strict":bool(closed and B.grade(p['answer'],txt.split('</think>')[-1].strip())),
            "closed":closed,"tokens":min(len(ids),cap),
            "truncated":len(ids)>cap or (len(ids)==cap and c.finish_reason=="length")}
    return result
def evaluate(arm):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0,str(paths()))
    import baselines as B,students_lib as SL
    target=MODEL_NAME
    dest=Path('/kaggle/working/c059_eval')
    dest.mkdir(exist_ok=True)
    if arm!='base':
        pt=mount('c059_adapters')/('c059_'+arm+'_s0')/'adapter.pt'
        ad=torch.load(pt,map_location="cpu",weights_only=True)
        (dest/(arm+'_source.sha256')).write_text(hashlib.sha256(pt.read_bytes()).hexdigest())
        m=AutoModelForCausalLM.from_pretrained(MODEL_NAME,dtype=torch.float32)
        SL.build(m,ad['arch'],ad['rank'],ad['alpha'])
        assert not m.load_state_dict(ad['state'],strict=False).unexpected_keys
        plain=AutoModelForCausalLM.from_config(m.config,dtype=torch.float32)
        plain.load_state_dict(SL.merge_to_plain(m),strict=False);plain.tie_weights()
        target='/kaggle/temp/c059_'+arm
        plain.half().save_pretrained(target);AutoTokenizer.from_pretrained(MODEL_NAME).save_pretrained(target)
        del m,plain,ad;gc.collect()
    llm=LLM(model=target,dtype='half',max_model_len=8192,gpu_memory_utilization=.88,seed=0)
    tok=llm.get_tokenizer()
    probs=B.load_problems(None)
    assert len({x['id'] for x in probs})==len(probs)==1557
    with (dest/(arm+'.jsonl')).open('w') as f:
        for start in range(0,len(probs),128):
            batch=probs[start:start+128]
            prompts=[fmt_think(tok,p['question'],B.INSTR) for p in batch]
            assert all(len(tok.encode(q))+4096<=8192 for q in prompts)
            outs=llm.generate(prompts,SamplingParams(temperature=0.,max_tokens=4096))
            assert len(outs)==len(batch)
            for p,o in zip(batch,outs):
                f.write(json.dumps(record(o.outputs[0],p,tok,B))+'\n')
            f.flush()
if __name__=='__main__':
    if '--eval' in sys.argv:evaluate(sys.argv[2])
    else:
        with ThreadPoolExecutor(2) as pool:
            tasks=[pool.submit(execute,'--eval',arm,gpu=str(j)) for j,arm in enumerate(ARMS)]
            for task in tasks:task.result()
        execute('--eval','base')
'''
a=strip(script(81)).split('def train_arm(')[0].replace('/kaggle/temp/c052_arch','/kaggle/working/c057_rebuild_arch')
a+=spawn+helpers.split("def blocked")[0]+r'''
if __name__=="__main__":
    src,roll=paths()
    if "--gen" in sys.argv:stage_generate(str(src),str(roll))
    elif "--score" in sys.argv:stage_score()
    else:
        execute('--gen')
        execute('--score',gpu='0,1')
        sys.path.insert(0,str(src))
        import train_lora as tr
        rows,off,_,_,lp=tr.load_data(str(DATA_DIR))
        info={}
        for arm in ARMS:
            items,stats=build_c052_masks(rows,off,lp,arm)
            mask_file(DATA_DIR/(arm+'_mask.jsonl'),items,rows)
            info[arm]=stats
        (DATA_DIR/'reconstruction.json').write_text(json.dumps(info,indent=2))
'''
def cell(txt,md=False):
    obj={'cell_type':'markdown' if md else 'code','id':hashlib.sha256(txt.encode()).hexdigest()[:12],'metadata':{},'source':txt.splitlines(True)}
    if not md:obj.update(execution_count=None,outputs=[])
    return obj
def notebook(name,src,desc,user='aryad07',dependencies=(),env=None):
    folder=out/name;folder.mkdir(exist_ok=True)
    slug='icml-'+name.lower().replace('_','-')
    py=wrap(src).replace('from_pretrained(MODEL_NAME,','from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"],').replace('from_pretrained(MODEL_NAME)','from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"])')
    py=py.replace('LLM(model=MODEL_NAME,','LLM(model=MODEL_NAME,revision=os.environ["STUDENT_SHA"],').replace('LLM(model=TEACHER_MODEL,','LLM(model=TEACHER_MODEL,revision=os.environ["TEACHER_SHA"],')
    py=py.replace("LLM(model=target,dtype","LLM(model=target,revision=os.environ['STUDENT_SHA'] if arm=='base' else None,dtype")
    compile(py,name,'exec')
    (folder/'worker.py').write_text(py,encoding='utf8')
    setup='''from pathlib import Path
import sys,os,subprocess,json,hashlib,time
from importlib.metadata import version
started=time.time()
root=Path("/kaggle/working")
assert root.is_dir() and Path("/kaggle/input").is_dir()
settings='''+repr(env or {})+'''
os.environ.update(settings)
cards=subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).splitlines()
assert len(cards)==2,cards
subprocess.run([sys.executable,"-m","pip","install","-q","vllm==0.35.0","math-verify[antlr4_13_2]==0.9.0","datasets"],check=True)
from huggingface_hub import HfApi
models={"STUDENT_SHA":"Qwen/Qwen3-0.6B","TEACHER_SHA":"Qwen/Qwen3-8B"}
for k,v in models.items():
    if not os.environ.get(k):os.environ[k]=HfApi().model_info(v).sha
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
meta=dict(gpus=cards,revisions={k:os.environ[k] for k in models},parameters=settings,packages={x:version(x) for x in ["torch","numpy","transformers","datasets","vllm","math-verify"]},inputs={str(p):sha(p) for p in Path("/kaggle/input").rglob("*.py") if p.name in ["train_lora.py","baselines.py","students_lib.py"]})
assert len(meta["inputs"])>=3
(root/"run_manifest.json").write_text(json.dumps(meta,indent=2))
print(meta)'''
    worker="worker = r'''"+py+"'''\ncompile(worker,'worker.py','exec')\n(root/'worker.py').write_text(worker,encoding='utf8')\n"
    end='''subprocess.run([sys.executable,str(root/'worker.py')],check=True,cwd=root)
manifest={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob("*")) if p.is_file() and p.name!="complete.json" and not p.name.startswith(".")}
(root/"complete.json").write_text(json.dumps({"files":manifest,"wall_seconds":time.time()-started},indent=2))
print("Verified worker exit and hashed",len(manifest),"files")'''
    cells=[cell('# '+name+'\n\n'+desc+'\n\nPrivate execution on two T4 GPUs. Run cells in order in a clean session. A missing completion manifest indicates an incomplete job. Keep the worker, inputs, hashes and outputs together.',True),cell(setup),cell(worker),cell(end)]
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'}},'cells':cells}
    for c in cells[1:]:compile(''.join(c['source']),name,'exec')
    tmp={};exec(worker.split('(root/')[0],tmp);assert tmp['worker']==py
    (folder/(name+'.ipynb')).write_text(json.dumps(nb,indent=1),encoding='utf8')
    meta=dict(id=user+'/'+slug,title=slug,code_file=name+'.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[user+'/small-model-rollouts'],kernel_sources=[user+'/icml-'+x.lower().replace('_','-') for x in dependencies],competition_sources=[],model_sources=[])
    (folder/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
for i in [1,2,3]:
    notebook(f'C057_rebuild_{i}',a,'Optional reconstruction of archive '+str(i)+'. Run only if the original inputs cannot be recovered. Regeneration does not establish original provenance.',env={'C052_ARCHIVE_ID':str(i)})
for j in range(3):
    notebook('C058_pair_'+str(j),refresh,'Seed '+str(j)+'. Both selectors branch into static and refreshed conditions. Each optimizer update uses 25 traces and 1,600 labels. The two rounds use 78 and 60 updates.',env={'PAIR_SEED':str(j)})
u='riyaas06'
notebook('C059_archive',archive,'Fallback generation stage. Use Split B for the 4,096-token feasibility check. Save the thinking rollouts and teacher scores.',u)
notebook('C059_train',train,'Train the paired seed-zero adapters on the saved thinking archive. Skip this stage if both authentic adapters are recovered.',u,['C059_archive'])
notebook('C059_long',long_eval,'Evaluate three fixed models with a 4,096-token cap. Score both the full response and its 2,048-token prefix. Retain all items.',u,['C059_train'])
print('Built 9 private notebooks')
