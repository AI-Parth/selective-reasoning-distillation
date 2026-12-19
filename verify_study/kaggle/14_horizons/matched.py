"""Matched supervision sweep. Run --audit locally, otherwise Kaggle T4 x2."""
import sys, os, json, subprocess, random, math, hashlib
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor

def masks(rows,off,lp,span,arm,seed):
    assert arm in ('error','random','prefix') and span in (32,64,128,256)
    offsets=np.rint(np.linspace(0,span-1,32)).astype(int)
    for i,r in enumerate(rows):
        if r['split']!='A' or r['correct']: continue
        a,b=map(int,off[i:i+2])
        strong=np.flatnonzero(lp[a:b]<math.log(.1))
        if not len(strong) or b-a-int(strong[0])<256: continue
        # Same random start across spans. Every anchor can support 256 tokens.
        start={'error':int(strong[0]),'prefix':0,'random':random.Random((seed+1)*10000000+i).randrange(b-a-255)}[arm]
        mask=np.zeros(b-a,bool)
        mask[start+offsets]=True
        yield i,mask

def audit():
    folder=Path('results/scoring/rollouts')
    rows=[json.loads(l) for l in (folder/'student.jsonl').open(encoding='utf8')]
    off=np.load(folder/'student_lp.npz')['offsets']
    lp=np.load(folder/'teacher_lp.npz')['tok_lp'].astype(np.float32)
    assert off[-1]==len(lp)
    ref=None
    stats={}
    for seed in (0,1,2):
        for span in (32,64,128,256):
            for arm in ('error','random','prefix'):
                batch=list(masks(rows,off,lp,span,arm,seed))
                ids=[i for i,m in batch]
                if ref is None: ref=ids
                assert ids==ref and len(ids)>0
                for i,m in batch:
                    t=np.flatnonzero(m)
                    assert m.sum()==32 and t[-1]-t[0]+1==span and len(m)==len(rows[i]['gen_ids'])
                    assert not rows[i]['correct'] and rows[i]['split']=='A'
                stats[f'{seed}_{span}_{arm}']=hashlib.sha256(b''.join(m.tobytes() for i,m in batch)).hexdigest()
    result=dict(rows=len(ref),problems=len({rows[i]['id'] for i in ref}),tokens=32*len(ref),hashes=stats)
    print(str(result)[:90])
    Path('results/mask_audit.json').write_text(json.dumps(result,indent=2))

def paths():
    root=Path('/kaggle/input')
    src=next(root.rglob('baselines.py')).parent
    assert (src/'train_lora.py').exists()
    roll=next(p.parent for p in root.rglob('student.jsonl') if p.parent.name=='gsm8k')
    return src,roll

def train(arm,span,seed,name):
    src,roll=paths()
    sys.path.insert(0,str(src))
    import train_lora as tr
    orig=tr.select
    def choose(rows,off,lp,mode,win,split,s,cf=None):
        if split=='A':
            selected=list(masks(rows,off,lp,span,arm,seed))
            assert selected and all(m.sum()==32 for i,m in selected)
            return selected
        return orig(rows,off,lp,mode,win,split,s,cf)
    tr.select=choose
    sys.argv=['train_lora.py','--rollouts',str(roll),'--mode','errwin','--win',str(span),'--name',name,
        '--arch','lora','--rank','8','--epochs','2','--seed',str(seed),'--precision','fp16amp','--out','/kaggle/working/adapters']
    tr.main()

def run():
    import time
    src,_=paths()
    work=Path('/kaggle/working')
    ev=work/'eval_matched.py'
    ev.write_text(EVAL)
    subprocess.run([sys.executable,'-m','pip','install','-q','vllm','math-verify[antlr4_13_2]'],check=True)
    seed=int(os.getenv('MATCH_SEED','0'))
    def one(task):
        gpu,arm,span=task
        name=f'{arm}_{span}_s{seed}'
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false',USE_HUB_KERNELS='0')
        start=time.time()
        with (work/(name+'.log')).open('w') as f:
            for args in ([__file__,'--train',arm,str(span),str(seed),name],[str(ev),'--merge',name],[str(ev),'--worker',name,'/kaggle/temp/merged/'+name,str(src)]):
                subprocess.run([sys.executable,*args],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        log=json.loads((work/'adapters'/name/'train_log.json').read_text())
        assert 'stopped_early_at_step' not in log
        result=dict(name=name,seconds=round(time.time()-start),tokens=log['n_supervised_tokens'],rows=log['n_train_items'])
        (work/(name+'.json')).write_text(json.dumps(result))
        print(result,flush=True)
        return result
    with ThreadPoolExecutor(2) as pool:
        for span in map(int,os.getenv('MATCH_SPANS','32,256').split(',')):
            jobs=list(pool.map(one,[(0,'error',span),(1,'random',span)]))
            assert jobs[0]['tokens']==jobs[1]['tokens']==32*jobs[0]['rows']==32*jobs[1]['rows']

EVAL='"""Day 3: evaluate Family-C students (tiny trained modules on Qwen3-0.6B) with vLLM, same protocol as 01_baselines.\n\nInput dataset parthasati/small-model-students (uploaded from local): students_lib.py, baselines.py, <name>/adapter.pt\nEach adapter is merged into plain Qwen3 weights (loop students become a deeper standard Qwen3: the looped layers are\nmaterialised as extra layers, so vLLM serves them unchanged) and evaluated greedy, 1024 tokens, GSM8K test +\nMATH-500 L1-3, Math-Verify grading. \'roles\' students need per-line routing and are evaluated locally with HF instead.\nAlso re-evaluates the untouched base model as a protocol check (must match 01_baselines\' qwen3-0.6b).\n\nMODE = "smoke" -> 8 problems per dataset. MODE = "full" -> all.\nOutputs: /kaggle/working/students/<name>.{jsonl,summary.json}, summary.json\n"""\nimport glob\nimport json\nimport re\nimport os\nimport subprocess\nimport sys\nimport time\n\nMODE = "full"\nOUT = "/kaggle/working/students"\nTMP = "/kaggle/temp/merged"\nIN = os.environ.get("STUDENTS_IN", "/kaggle/input/small-model-students")\nGPUS = ["0", "1"]\nONLY = "^errwinmix256_r32_e3$"  # regex on adapter dir name; "" = all\nINCLUDE_BASE = False  # base protocol check (already verified in v1: 64.22/69.33)\n\n\ndef sh(cmd):\n    print("$", cmd, flush=True)\n    subprocess.run(cmd, shell=True, check=False)\n\n\ndef find_in():\n    hits = glob.glob(f"{IN}/**/students_lib.py", recursive=True) or glob.glob("/kaggle/input/**/students_lib.py",\n                                                                               recursive=True)\n    assert hits, "students_lib.py not found in inputs"\n    return os.path.dirname(hits[0])\n\n\ndef merge_all(src):\n    """CPU merge of every lora/loop adapter into a plain HF checkpoint under TMP/<name>."""\n    import torch\n    from transformers import AutoModelForCausalLM, AutoTokenizer\n    sys.path.insert(0, src)\n    import students_lib as SL\n    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")\n    names = []\n    for ap in sorted(glob.glob(f"{src}/**/adapter.pt", recursive=True)):\n        name = os.path.basename(os.path.dirname(ap))\n        if ONLY and not re.search(ONLY, name):\n            continue\n        ad = torch.load(ap, map_location="cpu")\n        if ad["arch"] == "roles":\n            print(f"[skip] {name}: roles arch is evaluated locally", flush=True)\n            continue\n        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32)\n        SL.build(model, ad["arch"], ad["rank"], ad["alpha"])\n        missing = model.load_state_dict(ad["state"], strict=False)\n        bad = [k for k in missing.unexpected_keys]\n        assert not bad, f"{name}: unexpected keys {bad[:5]}"\n        sd = SL.merge_to_plain(model)\n        cfg = model.config\n        plain = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)\n        res = plain.load_state_dict(sd, strict=False)\n        assert not res.unexpected_keys, f"{name}: {res.unexpected_keys[:5]}"\n        assert all(k.startswith("lm_head") for k in res.missing_keys), f"{name}: missing {res.missing_keys[:5]}"\n        plain.tie_weights()\n        d = f"{TMP}/{name}"\n        plain.to(torch.float16).save_pretrained(d)\n        tok.save_pretrained(d)\n        print(f"[merged] {name}: arch {ad[\'arch\']} rank {ad[\'rank\']} layers {cfg.num_hidden_layers}", flush=True)\n        names.append(name)\n        del model, plain\n    return names\n\n\ndef worker(name, path, src):\n    sys.path.insert(0, src)\n    import baselines as B\n    from vllm import LLM, SamplingParams\n    smoke = MODE == "smoke"\n    probs = B.load_problems(8 if smoke else None)\n    t0 = time.time()\n    llm = LLM(model=path, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0,\n              enforce_eager=smoke)\n    tok = llm.get_tokenizer()\n    prompts = [tok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,\n                                       add_generation_prompt=True, enable_thinking=False) for p in probs]\n    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=256 if smoke else 1024))\n    gen_s = time.time() - t0\n    rows = []\n    for p, o in zip(probs, outs):\n        text = o.outputs[0].text\n        rows.append({**p, "output": text, "n_tokens": len(o.outputs[0].token_ids),\n                     "finish": o.outputs[0].finish_reason, "correct": B.grade(p["answer"], text)})\n    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:\n        for r in rows:\n            f.write(json.dumps(r, ensure_ascii=False) + "\\n")\n    summ = {"model": name, "path": path, "mode": MODE, "gen_s": round(gen_s, 1), "by_ds": {}}\n    for ds in sorted({r["ds"] for r in rows}):\n        rs = [r for r in rows if r["ds"] == ds]\n        summ["by_ds"][ds] = {"n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),\n                             "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),\n                             "truncated": sum(r["finish"] == "length" for r in rs)}\n    json.dump(summ, open(f"{OUT}/{name}.summary.json", "w"), indent=2)\n    print(json.dumps(summ, indent=2), flush=True)\n\n\n\nif __name__==\'__main__\':\n    os.makedirs(OUT,exist_ok=True)\n    if sys.argv[1]==\'--merge\':\n        ONLY=\'^\'+re.escape(sys.argv[2])+\'$\'\n        sys.path.insert(0,os.path.dirname(next(iter(glob.glob(\'/kaggle/input/**/baselines.py\',recursive=True)))))\n        assert merge_all(\'/kaggle/working/adapters\')==[sys.argv[2]]\n    else: worker(*sys.argv[2:])\n'
if __name__=='__main__':
    if '--audit' in sys.argv: audit()
    elif '--train' in sys.argv: train(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])
    else: run()
