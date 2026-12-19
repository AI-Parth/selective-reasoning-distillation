import gc,hashlib,json,math,os,random,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import gc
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

EXPERIMENT_ID = "c058-fixed-25-traces-per-step"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_MODEL = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
N_R2_TARGET = 1500
WORK_TMP = Path("/kaggle/working/c058_work")
SEEDS = [int(os.environ["PAIR_SEED"])]
SELECTORS = ["Strong8", "Random8"]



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

def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    return src, roll


def split_a_problems():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    probs = []
    for idx, r in enumerate(ds):
        pid = f"gsm8k-train-{idx}"
        if int(hashlib.md5(pid.encode()).hexdigest(), 16) % 4 != 0:
            probs.append({"id": pid, "split": "A", "question": r["question"], "answer": r["answer"].split("####")[-1].strip()})
    return probs


def build_masks(rows, off, lp, arm, mask_tag="r1", max_n=None):
    elig = []
    for i, r in enumerate(rows):
        if r.get("split", "A") != "A" or r.get("correct", False):
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        s_all = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(s_all) or L - int(s_all[0]) < 256:
            continue
        p0 = int(s_all[0])
        x = lp[a + p0 : a + p0 + 256].astype(np.float64)
        if int((x < LOG_STRONG).sum()) >= 8 and int(((x >= LOG_STRONG) & (x < LOG_ALIGNED)).sum()) >= 8 and int((x >= LOG_ALIGNED).sum()) >= 64:
            elig.append((i, p0, L, a, b))

    if max_n is not None and len(elig) > max_n:
        rng_sub = np.random.default_rng(int(hashlib.sha256(f"sub|{mask_tag}".encode()).hexdigest()[:8], 16))
        pick_idx = sorted(rng_sub.choice(len(elig), size=max_n, replace=False).tolist())
        elig = [elig[k] for k in pick_idx]

    items, h = [], hashlib.sha256()
    for i, p0, L, a, b in elig:
        x = lp[a + p0 : a + p0 + 256].astype(np.float64)
        al = np.flatnonzero(x >= LOG_ALIGNED)
        st = np.flatnonzero(x < LOG_STRONG)
        base56 = set(int(al[int(ii)]) for ii in np.rint(np.linspace(0, len(al) - 1, 56)).astype(int))
        top8 = [int(st[k]) for k in np.argsort(x[st], kind="stable")[:8]]
        if arm == "Strong8":
            chosen = sorted(list(base56) + top8)
        elif arm == "Random8":
            rng = np.random.default_rng(int(hashlib.sha256(f"c058|{mask_tag}|{rows[i]['id']}|{i}".encode()).hexdigest()[:12], 16))
            unused = [p for p in range(256) if p not in base56]
            picked, used = [], set()
            for t in top8:
                bid = t // 32
                cands = [p for p in unused if (p // 32) == bid and p not in used] or [p for p in unused if p not in used]
                ps = int(rng.choice(cands))
                picked.append(ps); used.add(ps)
            chosen = sorted(list(base56) + picked)
        else:
            raise ValueError(arm)
        m = np.zeros(L, dtype=bool)
        m[[p0 + c for c in chosen]] = True
        items.append((i, m))
        h.update(np.r_[i, p0, chosen].astype("<i4").tobytes())
    return items, h.hexdigest()[:16], len(elig)


def stage_train_r1(arm, seed, src, roll):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(roll)
    items, pos_sha, n_elig = build_masks(rows, off, tok_lp, arm, mask_tag=f"r1_s{seed}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"])
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"], dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    assert n_elig==1950
    plan_r1=blocked(items,rows,seed)
    total_steps=138
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    t0 = time.time()
    history=optimize(plan_r1,model,params,opt,sched,scaler,tr,rows,off,top_ids,top_lps,tok,0,seed)
    step=len(history)
    assert step==78
    ckpt_dir = WORK_TMP / f"r1_{arm}_s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    mask_file(ckpt_dir/"positions.jsonl",items,rows)
    (ckpt_dir/"steps.json").write_text(json.dumps(history))
    torch.save({
        "amp":scaler.state_dict(),
        "arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model),
        "opt": opt.state_dict(), "sched": sched.state_dict(), "total_steps": total_steps,
        "r1_steps": step, "r1_sha": pos_sha, "r1_train_s": round(time.time() - t0, 1),
        "r1_n_elig": n_elig, "r1_peak_vram_mb": peak_mb, "r1_archive_tokens": int(off[-1]),
    }, ckpt_dir / "r1_ckpt.pt")
    print(f"[C058 R1] {arm} s{seed}: {step} steps in {time.time()-t0:.1f}s (sha={pos_sha}, vram={peak_mb}MB)", flush=True)


def topk_from(d, k=5):
    pairs = sorted(((v.logprob, tid) for tid, v in d.items()), reverse=True)[:k]
    ids = [tid for _, tid in pairs]; lps = [lp for lp, _ in pairs]
    while len(ids) < k:
        ids.append(ids[-1]); lps.append(-100.0)
    return ids, lps


def stage_refresh_gen(arm, seed, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    t0 = time.time()
    ckpt = torch.load(WORK_TMP / f"r1_{arm}_s{seed}" / "r1_ckpt.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"], dtype=torch.float32)
    SL.build(model, ckpt["arch"], ckpt["rank"], ckpt["alpha"])
    model.load_state_dict(ckpt["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False); plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"])
    merged = Path("/kaggle/temp") / f"merged_r1_{arm}_s{seed}"
    plain.to(torch.float16).save_pretrained(merged); tok.save_pretrained(merged)
    del model, plain; gc.collect()

    probs = split_a_problems()
    llm = LLM(model=str(merged), dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=700 + seed)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in probs]
    failed = []
    n_total_gen = 0
    for gseed in (700 + seed * 10, 701 + seed * 10, 702 + seed * 10):
        outs = llm.generate(prompts, SamplingParams(temperature=0.7, top_p=0.95, max_tokens=768, seed=gseed))
        n_total_gen += len(outs)
        for p, o in zip(probs, outs):
            c = o.outputs[0]
            if not B.grade(p["answer"], c.text) and len(c.token_ids) >= 260:
                failed.append({
                    "id": p["id"], "split": "A", "sample": f"r2_s{gseed}",
                    "prompt_ids": list(o.prompt_token_ids), "gen_ids": list(c.token_ids),
                    "finish": c.finish_reason, "correct": False,
                })
    n_failed_raw = len(failed)
    if len(failed) > 2800:
        rng_cap = np.random.default_rng(7700 + seed)
        pick = sorted(rng_cap.choice(len(failed), size=2800, replace=False).tolist())
        failed = [failed[k] for k in pick]
    rdir = WORK_TMP / f"r2_data_{arm}_s{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    with (rdir / "failed.jsonl").open("w", encoding="utf-8") as f:
        for r in failed:
            f.write(json.dumps(r) + "\n")
    (rdir / "gen_meta.json").write_text(json.dumps({
        "n_total_gen": n_total_gen, "failed_ge_260_raw": n_failed_raw,
        "failed_ge_260_scored": len(failed), "gen_s": round(time.time() - t0, 1),
    }))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[C058 R2 Gen] {arm} s{seed}: {len(failed)}/{n_failed_raw} failed rollouts in {time.time()-t0:.1f}s", flush=True)


def stage_refresh_score(arm, seed):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    t0 = time.time()
    rdir = WORK_TMP / f"r2_data_{arm}_s{seed}"
    rows = [json.loads(l) for l in (rdir / "failed.jsonl").open(encoding="utf-8")]
    llm = LLM(model=TEACHER_MODEL,revision=os.environ["TEACHER_SHA"], dtype="half", tensor_parallel_size=2, max_model_len=2048,
              gpu_memory_utilization=0.90, seed=0, max_logprobs=5)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=5)
    t_ids, t_lps, t_tok_lp = [], [], []
    for i in range(0, len(rows), 512):
        chunk = rows[i : i + 512]
        outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"] + r["gen_ids"]) for r in chunk], sp)
        for r, o in zip(chunk, outs):
            plp = o.prompt_logprobs; start = len(r["prompt_ids"])
            for pos, tid in enumerate(r["gen_ids"]):
                d = plp[start + pos]; ids, lps = topk_from(d, 5)
                t_ids.append(ids); t_lps.append(lps); t_tok_lp.append(d[tid].logprob)
    offsets = np.cumsum([0] + [len(r["gen_ids"]) for r in rows])
    shutil.copy(rdir / "failed.jsonl", rdir / "student.jsonl")
    np.savez_compressed(rdir / "student_lp.npz", offsets=offsets)
    np.savez_compressed(rdir / "teacher_lp.npz", top_ids=np.array(t_ids, np.int32),
                        top_lps=np.array(t_lps, np.float16), tok_lp=np.array(t_tok_lp, np.float16))
    (rdir / "score_meta.json").write_text(json.dumps({"teacher_scored_tokens": len(t_tok_lp), "score_s": round(time.time() - t0, 1)}))
    print(f"[C058 R2 Score] {arm} s{seed}: {len(t_tok_lp)} tokens in {time.time()-t0:.1f}s", flush=True)


def stage_train_r2(arm, mode, seed, n_common, src, roll):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import students_lib as SL
    import train_lora as tr

    name = f"c058_{arm}_{mode}_s{seed}"
    torch.manual_seed(seed + 100); random.seed(seed + 100); np.random.seed(seed + 100)
    data_dir = roll if mode == "static" else str(WORK_TMP / f"r2_data_{arm}_s{seed}")
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(data_dir)
    items, pos_sha, n_used = build_masks(rows, off, tok_lp, arm, mask_tag=f"r1_s{seed}" if mode=="static" else f"r2_refresh_s{seed}", max_n=n_common)

    ckpt = torch.load(WORK_TMP / f"r1_{arm}_s{seed}" / "r1_ckpt.pt", map_location="cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"])
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"], dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, ckpt["arch"], ckpt["rank"], ckpt["alpha"])
    model.load_state_dict(ckpt["state"], strict=False)
    model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,138)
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
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    ad_dir = WORK_TMP / "final_adapters" / name
    ad_dir.mkdir(parents=True, exist_ok=True)
    mask_file(ad_dir/"positions.jsonl",items,rows)
    (ad_dir/"steps.json").write_text(json.dumps(history))
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, ad_dir / "adapter.pt")
    (ad_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "mode": mode, "seed": seed, "n_r2_traces": n_used,
        "r1_steps": ckpt["r1_steps"], "r1_train_s": ckpt["r1_train_s"], "r1_sha": ckpt["r1_sha"],
        "r1_peak_vram_mb": ckpt.get("r1_peak_vram_mb"), "r1_archive_tokens": ckpt.get("r1_archive_tokens"),
        "r2_labels": n_used * 64, "r2_steps": step, "r2_sha": pos_sha, "r2_train_s": round(time.time() - t0, 1),
        "r2_peak_vram_mb": peak_mb, "nonfinite_losses": nonfinite,
    }, indent=2))


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    ad = torch.load(WORK_TMP / "final_adapters" / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"], dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False); plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"])
    merged = Path("/kaggle/temp/merged_eval") / name
    plain.to(torch.float16).save_pretrained(merged); tok.save_pretrained(merged)
    del model, plain; gc.collect()

    out_dir = Path("/kaggle/working/students"); out_dir.mkdir(parents=True, exist_ok=True)
    probs = B.load_problems(None)
    llm = LLM(model=str(merged), dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    rows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        rows.append({**p, "output": text, "gen_ids": list(o.outputs[0].token_ids),
                     "n_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason,
                     "correct": B.grade(p["answer"], text)})
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"model": name, "by_ds": {}}
    for ds in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds]
        summ["by_ds"][ds] = {"n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
                             "truncated": sum(r["finish"] == "length" for r in rs)}
    (WORK_TMP / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[C058 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, roll = paths()

    WORK_TMP.mkdir(parents=True, exist_ok=True)

    # Round 1: train Strong8 & Random8 for seeds 0, 1, 2 (2 concurrent GPUs)
    r1_jobs = [(s, arm) for s in SEEDS for arm in SELECTORS]
    def do_r1(gpu, seed, arm):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        subprocess.run([sys.executable, __file__, "--r1", arm, str(seed), str(src), str(roll)], env=env, check=True)
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(r1_jobs), 2):
            futs = [pool.submit(do_r1, g, s, a) for g, (s, a) in enumerate(r1_jobs[i : i + 2])]
            for f in futs: f.result()

    # Refresh rollout generation (2 concurrent GPUs) & Qwen3-8B TP=2 scoring
    def do_rgen(gpu, seed, arm):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        subprocess.run([sys.executable, __file__, "--rgen", arm, str(seed), str(src)], env=env, check=True)
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(r1_jobs), 2):
            futs = [pool.submit(do_rgen, g, s, a) for g, (s, a) in enumerate(r1_jobs[i : i + 2])]
            for f in futs: f.result()

    env01 = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    for s, a in r1_jobs:
        subprocess.run([sys.executable, __file__, "--rscore", a, str(s)], env=env01, check=True)

    # Determine common feasible R2 trace count <= N_R2_TARGET across all refreshed archives
    sys.path.insert(0, str(src))
    import train_lora as tr
    counts_r2 = []
    for s, a in r1_jobs:
        rs, of, _, _, tlp = tr.load_data(str(WORK_TMP / f"r2_data_{a}_s{s}"))
        _, _, n_el = build_masks(rs, of, tlp, a)
        counts_r2.append(n_el)
    assert min(counts_r2)>=1500, counts_r2
    n_common=1500
    print(f"[C058] Refreshed eligible counts={counts_r2} -> locked common N_R2={n_common}", flush=True)

    # Round 2: Train & Eval all 12 branches (Strong8/Random8 x Static/Refresh x 3 seeds)
    r2_jobs = [(s, a, m) for s in SEEDS for a in SELECTORS for m in ("static", "refresh")]
    def do_r2(gpu, seed, arm, mode):
        name = f"c058_{arm}_{mode}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        subprocess.run([sys.executable, __file__, "--r2", arm, mode, str(seed), str(n_common), str(src), str(roll)], env=env, check=True)
        subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, check=True)
        tlog = json.loads((WORK_TMP / "final_adapters" / name / "train_log.json").read_text())
        esumm = json.loads((WORK_TMP / f"{name}.summary.json").read_text())
        return {**tlog, "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(r2_jobs), 2):
            futs = [pool.submit(do_r2, g, s, a, m) for g, (s, a, m) in enumerate(r2_jobs[i : i + 2])]
            completed.extend(f.result() for f in futs)

    logs=[json.loads(p.read_text()) for p in WORK_TMP.glob("final_adapters/*/steps.json")]
    assert len(logs)==4 and all([r["lr"] for r in h]==[r["lr"] for r in logs[0]] for h in logs)
    for arm in SELECTORS:
        pre=WORK_TMP/f"r1_{arm}_s{SEEDS[0]}"/"positions.jsonl"
        post=WORK_TMP/"final_adapters"/f"c058_{arm}_static_s{SEEDS[0]}"/"positions.jsonl"
        assert set(post.read_text().splitlines())<=set(pre.read_text().splitlines())
    refresh_overhead = {}
    for s, a in r1_jobs:
        rdir = WORK_TMP / f"r2_data_{a}_s{s}"
        gmeta = json.loads((rdir / "gen_meta.json").read_text())
        smeta = json.loads((rdir / "score_meta.json").read_text())
        refresh_overhead[f"{a}_s{s}"] = {**gmeta, **smeta}

    summary = {"experiment_id": EXPERIMENT_ID, "n_common_r2": n_common, "refreshed_elig_counts": counts_r2,
               "refresh_overhead": refresh_overhead, "wall_s": round(time.time() - t0, 1), "runs": completed}
    Path("/kaggle/working/c058_two_round_summary.json").write_text(json.dumps(summary, indent=2))
    print("C058 TWO-ROUND COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--r1" in sys.argv:
        stage_train_r1(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
    elif "--rgen" in sys.argv:
        stage_refresh_gen(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--rscore" in sys.argv:
        stage_refresh_score(sys.argv[2], int(sys.argv[3]))
    elif "--r2" in sys.argv:
        stage_train_r2(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
