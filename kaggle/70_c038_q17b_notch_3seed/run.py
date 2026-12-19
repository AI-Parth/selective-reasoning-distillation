import ast, operator, re
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def sha256_key(s):
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()


def safe_eval_arith(expr):
    node = ast.parse(expr.strip(), mode="eval").body
    def _ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS: return _OPS[type(n.op)](_ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS: return _OPS[type(n.op)](_ev(n.left), _ev(n.right))
        raise ValueError("bad node")
    return _ev(node)


def strip_calc_tags(text):
    return re.sub(r"<<[^<>]+>>", "", text)


def parse_and_verify_gsm8k_step(question, full_answer_str):
    if "####" not in full_answer_str: return None, None, "missing_final_marker"
    rationale, gold_raw = full_answer_str.rsplit("####", 1)
    gold_str = gold_raw.strip().replace(",", "")
    try: gold_val = float(gold_str)
    except ValueError: return None, None, "non_numeric_gold"
    lines = [ln.strip() for ln in rationale.strip().splitlines() if ln.strip()]
    if len(lines) < 2: return None, None, "fewer_than_2_lines"
    tag_re = re.compile(r"<<([^<>]+)=([^<>]+)>>")
    verified_lines = []
    for li, ln in enumerate(lines):
        tags = tag_re.findall(ln)
        if not tags: continue
        ok, parsed_vals = True, []
        for expr, val_s in tags:
            try:
                ev = safe_eval_arith(expr.replace(",", ""))
                vv = float(val_s.replace(",", "").strip())
                if abs(ev - vv) > 1e-4: ok = False; break
                parsed_vals.append((expr, val_s.strip(), vv))
            except Exception:
                ok = False; break
        if ok and parsed_vals:
            verified_lines.append((li, ln, parsed_vals))
    if len(verified_lines) < 2: return None, None, "fewer_than_2_verified_steps"
    pick_idx = max(0, (len(verified_lines) // 2) - 1)
    target_line_idx, _, target_vals = verified_lines[pick_idx]
    if target_line_idx >= len(lines) - 1: return None, None, "target_is_last_line"
    _, _, val_num = target_vals[-1]
    if abs(val_num - gold_val) < 1e-6: return None, None, "intermediate_equals_gold"
    if not float(val_num).is_integer() or val_num < 1: return None, None, "non_positive_int_intermediate"
    val_int = int(round(val_num))
    d_lines = [strip_calc_tags(ln) for ln in lines[: target_line_idx + 1]]
    d_prefix = "\n".join(d_lines) + "\n"
    if "\\boxed" in d_prefix or "####" in d_prefix: return None, None, "answer_marker_in_prefix"
    target_clean = d_lines[-1]
    matches = list(re.finditer(rf"(?<!\d){re.escape(str(val_int))}(?!\d)", target_clean))
    if not matches: return None, None, "val_not_found_in_clean_line"
    delta = None
    for cand_d in (2, -2, 3, -3, 1, -1, 4, 5):
        cand_v = val_int + cand_d
        if cand_v >= 1 and abs(cand_v - gold_val) > 1e-6 and len(str(cand_v)) == len(str(val_int)):
            delta = cand_d; break
    if delta is None:
        for cand_d in (2, 3, 1, 5):
            cand_v = val_int + cand_d
            if cand_v >= 1 and abs(cand_v - gold_val) > 1e-6:
                delta = cand_d; break
    if delta is None: return None, None, "no_valid_perturbation"
    m = matches[-1]
    e_last_line = target_clean[: m.start()] + str(val_int + delta) + target_clean[m.end() :]
    e_prefix = "\n".join(d_lines[:-1] + [e_last_line]) + "\n"
    return d_prefix, e_prefix, {"gold_answer": gold_str, "val_correct": val_int, "val_perturbed": val_int + delta}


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


import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "w3-59-band-large-s0"
MODEL_NAME = "Qwen/Qwen3-1.7B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
ARM_ORD_COUNT = {"cov_0pct": 0, "cov_50pct": 32}


def load_q17b_data(q17b_dir: Path):
    rows = [json.loads(l) for l in (q17b_dir / "q17b_student.jsonl").open(encoding="utf-8")]
    s = np.load(q17b_dir / "q17b_student_lp.npz")
    t = np.load(q17b_dir / "q17b_teacher_lp.npz")
    off = s["offsets"]
    assert off[-1] == len(t["tok_lp"]), "q17b teacher/student token count mismatch"
    return rows, off, t["top_ids"], t["top_lps"].astype(np.float32), t["tok_lp"].astype(np.float32)


def get_eligible(rows, off, lp):
    elig = []
    for i, r in enumerate(rows):
        if r.get("split", "A") != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(strong) or L - int(strong[0]) < 256:
            continue
        elig.append((i, int(strong[0]), L, a, b))
    return elig


def build_coverage_masks(rows, off, lp, arm):
    k_ord = ARM_ORD_COUNT[arm]
    elig = get_eligible(rows, off, lp)
    out, shortages = [], 0
    h = hashlib.sha256()
    for i, p0, L, a, b in elig:
        lp_256 = lp[a + p0 : a + p0 + 256].astype(np.float64)
        nll_256 = -lp_256
        ord_pool = np.flatnonzero(lp_256 >= LOG_ALIGNED)
        sel = set()
        if k_ord > 0:
            if len(ord_pool) >= k_ord:
                idxs = np.rint(np.linspace(0, len(ord_pool) - 1, k_ord)).astype(int)
                for ii in idxs:
                    sel.add(int(ord_pool[int(ii)]))
            else:
                shortages += 1
                sel.update(int(x) for x in ord_pool)
                for p in np.argsort(nll_256, kind="stable"):
                    if len(sel) >= k_ord:
                        break
                    sel.add(int(p))
        for p in np.argsort(-nll_256, kind="stable"):
            if len(sel) == 64:
                break
            sel.add(int(p))
        chosen = sorted(sel)
        assert len(chosen) == 64
        h.update(np.array(chosen, dtype=np.int32).tobytes())
        mask = np.zeros(L, dtype=bool)
        mask[[p0 + c for c in chosen]] = True
        out.append((i, mask))
    return out, shortages, h.hexdigest()[:16]


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    q17b = next(root.rglob("q17b_student.jsonl")).parent
    return src, q17b


def train_arm(arm, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, q17b = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = load_q17b_data(q17b)
    items, _, sh, mask_sha, stats = design(rows,off,tok_lp,arm,get_eligible(rows,off,tok_lp),Path("/kaggle/working")/name)
    assert len(items)==1073 and all(m.sum()==64 for _,m in items)
    n_sup = int(sum(int(m.sum()) for _, m in items))

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    accum = 2
    plan = [bt for ep in range(2) for bt in tr.batches(items, rows, 4096, seed + ep)]
    assert len(plan)%accum==0, "unmatched final accumulation"
    total = max(1, len(plan) // accum)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.)

    t0 = time.time()
    step = 0
    model.train()
    for k, bt in enumerate(plan):
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
        scaler.scale(loss / accum).backward()
        if (k + 1) % accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            before=scaler.get_scale(); scaler.step(opt); scaler.update(); assert scaler.get_scale()>=before, "skipped update"; sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0 or step == total:
                print(f"[{name}] step {step}/{total} loss={loss.item():.4f}", flush=True)

    out_dir = Path("/kaggle/working/adapters") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, out_dir / "adapter.pt")
    (out_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "model": MODEL_NAME, "seed": seed, "n_train_items": len(items),
        "shortages": sh, "mask_sha256": mask_sha, "n_supervised_tokens": n_sup,
        "steps": step, "train_s": round(time.time() - t0, 1),
    }, indent=2))


def eval_adapter(name, src):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    ad = torch.load(Path("/kaggle/working/adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = {k: v.to(torch.float16) for k, v in SL.merge_to_plain(model).items()}
    cfg = model.config
    del model
    import gc; gc.collect()
    plain = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    del sd; gc.collect()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_e25") / name
    plain.save_pretrained(merged)
    tok.save_pretrained(merged)
    del plain; gc.collect()

    out_dir = Path("/kaggle/working/students")
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = B.load_problems(None)
    # Add untouched SVAMP (300) transfer evaluation
    sv = load_dataset("ChilleD/SVAMP", split="test")
    for idx, r in enumerate(sv):
        q = f"{r['Body'].strip()} {r['Question'].strip()}"
        ans = str(r["Answer"]).strip()
        if ans.endswith(".0"):
            ans = ans[:-2]
        probs.append({"id": f"svamp-{idx}", "ds": "svamp", "question": q, "answer": ans})

    t0 = time.time()
    llm = LLM(model=str(merged), dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    gen_s = time.time() - t0
    rows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        rows.append({**p, "output": text, "n_tokens": len(o.outputs[0].token_ids),
                     "finish": o.outputs[0].finish_reason, "correct": B.grade(p["answer"], text)})
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"model": name, "gen_s": round(gen_s, 1), "by_ds": {}}
    for ds in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds]
        summ["by_ds"][ds] = {
            "n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "truncated": sum(r["finish"] == "length" for r in rs),
        }
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    measure(name,llm,tok,B,out_dir)
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[E25 q17b eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, _ = paths()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    jobs = [(0, "notch"), (1, "notch"), (2, "notch")]

    def train_one(gpu, seed_i, arm):
        name = f"wave59_{arm}_s{seed_i}"
        logd = Path("/kaggle/working/w3_logs"); logd.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        with (logd / f"{name}_tr.log").open("w") as fo, (logd / f"{name}_tr.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--train", arm, str(seed_i), name], env=env, stdout=fo, stderr=fe, check=True)
        return name, arm, seed_i

    trained = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(jobs), 2):
            pair = jobs[i : i + 2]
            futs = [pool.submit(train_one, gpu, s_i, arm) for gpu, (s_i, arm) in enumerate(pair)]
            trained.extend(f.result() for f in futs)

    completed = []
    logd = Path("/kaggle/working/w3_logs")
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    for name, arm, seed_i in trained:
        st = time.time()
        with (logd / f"{name}_ev.log").open("w") as fo, (logd / f"{name}_ev.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env0, stdout=fo, stderr=fe, check=True)
        tlog = json.loads((work / "adapters" / name / "train_log.json").read_text())
        esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
        completed.append({"name": name, "arm": arm, "seed": seed_i, "eval_s": round(time.time() - st, 1), "train_s": tlog["train_s"],
                          "tokens": tlog["n_supervised_tokens"], "mask_sha256": tlog["mask_sha256"], "by_ds": esumm["by_ds"]})

    summary = {"experiment_id": "c038-70-q17b-notch-3seed", "model": MODEL_NAME, "seeds": [0, 1, 2],
               "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "wave3_summary.json").write_text(json.dumps(summary, indent=2))
    print("E25 Q17B COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
