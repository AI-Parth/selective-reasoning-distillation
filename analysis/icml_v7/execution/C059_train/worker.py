import gc,hashlib,json,math,os,random,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "c055-86-thinking-mode-3s"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_MODEL = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
DATA_DIR = Path("/kaggle/working/c059_data")
CACHE_DIR = Path("/kaggle/temp/c055_think_cache")
EVAL_MAX_TOKENS = 4096
SEEDS = [0, 1, 2]
ARMS = ["Strong8", "Random8"]
JOBS = [(s, a) for s in SEEDS for a in ARMS]


def paths():
    root = Path("/kaggle/input")
    return next(root.rglob("students_lib.py")).parent


def extract_after_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return ""


def grade_thinking(B, gold: str, text: str):
    if "</think>" in text:
        post = text.split("</think>")[-1].strip()
        return bool(B.grade(gold, post))
    # If truncated inside <think>, only accept an explicit \boxed{...} final answer, never a stray number
    if "\\boxed{" in text:
        return bool(B.grade(gold, text))
    return False


def fmt_think(tok, q: str, instr: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": q + instr}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )


def stage_dev_and_gen(src):
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B

    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("openai/gsm8k", "main", split="train")
    split_a, split_b = [], []
    for idx, r in enumerate(ds):
        pid = f"gsm8k-train-{idx}"
        rec = {"id": pid, "question": r["question"], "answer": r["answer"].split("####")[-1].strip()}
        if int(hashlib.md5(pid.encode()).hexdigest(), 16) % 4 != 0:
            split_a.append({**rec, "split": "A"})
        else:
            split_b.append({**rec, "split": "B"})

    llm = LLM(model=MODEL_NAME,revision=os.environ["STUDENT_SHA"], dtype="half", max_model_len=8192, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()

    # Stage 1: Dev feasibility check on 100 Split-B questions
    dev100 = split_b[:100]
    dev_p = [fmt_think(ltok, p["question"], B.INSTR) for p in dev100]
    dev_o = llm.generate(dev_p, SamplingParams(temperature=0.0, max_tokens=EVAL_MAX_TOKENS))
    n_has_think = sum(1 for o in dev_o if "</think>" in o.outputs[0].text)
    n_trunc = sum(1 for o in dev_o if o.outputs[0].finish_reason == "length")
    dev_acc = float(np.mean([grade_thinking(B, p["answer"], o.outputs[0].text) for p, o in zip(dev100, dev_o)]))
    dev_audit = {
        "n_dev": 100, "eval_max_tokens": EVAL_MAX_TOKENS,
        "has_close_think_pct": round(100.0 * n_has_think / 100.0, 1),
        "truncation_pct": round(100.0 * n_trunc / 100.0, 1),
        "mean_prompt_tokens": round(float(np.mean([len(o.prompt_token_ids) for o in dev_o])), 1),
        "mean_gen_tokens": round(float(np.mean([len(o.outputs[0].token_ids) for o in dev_o])), 1),
        "dev_greedy_acc": round(dev_acc * 100.0, 2),
    }
    (DATA_DIR / "dev_feasibility.json").write_text(json.dumps(dev_audit, indent=2))
    assert max(len(o.prompt_token_ids) for o in dev_o)+EVAL_MAX_TOKENS<=8192
    print("[C055 Dev Audit]", json.dumps(dev_audit), flush=True)

    # Stage 2: Generate thinking-mode failed rollouts on 3,500 Split-A prompts x 2 samples (cap 2,800 scored)
    tr_probs = split_a[:3500]
    tp = [fmt_think(ltok, p["question"], B.INSTR) for p in tr_probs]
    failed = []
    for gs in (551, 552):
        outs = llm.generate(tp, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=1536, seed=gs))
        for p, o in zip(tr_probs, outs):
            c = o.outputs[0]
            if not grade_thinking(B, p["answer"], c.text) and len(c.token_ids) >= 260:
                failed.append({
                    "id": p["id"], "split": "A", "sample": f"think_s{gs}",
                    "prompt_ids": list(o.prompt_token_ids), "gen_ids": list(c.token_ids),
                    "finish": c.finish_reason, "correct": False,
                })
    n_failed_raw = len(failed)
    if len(failed) > 2800:
        rng_cap = np.random.default_rng(5500)
        pick = sorted(rng_cap.choice(len(failed), size=2800, replace=False).tolist())
        failed = [failed[k] for k in pick]
    with (DATA_DIR / "failed.jsonl").open("w", encoding="utf-8") as f:
        for r in failed: f.write(json.dumps(r) + "\n")
    (DATA_DIR / "gen_meta.json").write_text(json.dumps({
        "n_prompts": len(tr_probs), "n_samples_per_prompt": 2,
        "failed_ge_260_raw": n_failed_raw, "failed_ge_260_scored": len(failed),
        "gen_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"[C055 Gen] {len(failed)}/{n_failed_raw} thinking-mode failed rollouts in {time.time()-t0:.1f}s", flush=True)


def topk_from(d, k=5):
    pairs = sorted(((v.logprob, tid) for tid, v in d.items()), reverse=True)[:k]
    ids = [tid for _, tid in pairs]; lps = [lp for lp, _ in pairs]
    while len(ids) < k:
        ids.append(ids[-1]); lps.append(-100.0)
    return ids, lps


def stage_score():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    t0 = time.time()
    rows = [json.loads(l) for l in (DATA_DIR / "failed.jsonl").open(encoding="utf-8")]
    llm = LLM(model=TEACHER_MODEL,revision=os.environ["TEACHER_SHA"], dtype="half", tensor_parallel_size=2, max_model_len=2560,
              gpu_memory_utilization=0.90, seed=0, max_logprobs=5)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=5)
    t_ids, t_lps, t_tok_lp = [], [], []
    for i in range(0, len(rows), 256):
        chunk = rows[i : i + 256]
        outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"] + r["gen_ids"]) for r in chunk], sp)
        for r, o in zip(chunk, outs):
            plp = o.prompt_logprobs; start = len(r["prompt_ids"])
            for pos, tid in enumerate(r["gen_ids"]):
                d = plp[start + pos]; ids, lps = topk_from(d, 5)
                t_ids.append(ids); t_lps.append(lps); t_tok_lp.append(d[tid].logprob)
    offsets = np.cumsum([0] + [len(r["gen_ids"]) for r in rows])
    shutil.copy(DATA_DIR / "failed.jsonl", DATA_DIR / "student.jsonl")
    np.savez_compressed(DATA_DIR / "student_lp.npz", offsets=offsets)
    np.savez_compressed(DATA_DIR / "teacher_lp.npz", top_ids=np.array(t_ids, np.int32),
                        top_lps=np.array(t_lps, np.float16), tok_lp=np.array(t_tok_lp, np.float16))
    (DATA_DIR / "score_meta.json").write_text(json.dumps({
        "teacher_scored_tokens": len(t_tok_lp), "score_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"[C055 Score] Scored {len(t_tok_lp)} tokens in {time.time()-t0:.1f}s", flush=True)


def build_masks(rows, off, lp, arm):
    elig = []
    for i, r in enumerate(rows):
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        s_all = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(s_all) or L - int(s_all[0]) < 256:
            continue
        p0 = int(s_all[0])
        x = lp[a + p0 : a + p0 + 256].astype(np.float64)
        if int((x < LOG_STRONG).sum()) >= 8 and int(((x >= LOG_STRONG) & (x < LOG_ALIGNED)).sum()) >= 8 and int((x >= LOG_ALIGNED).sum()) >= 64:
            elig.append((i, p0, L, a, b))
    items, h = [], hashlib.sha256()
    for i, p0, L, a, b in elig:
        x = lp[a + p0 : a + p0 + 256].astype(np.float64)
        al = np.flatnonzero(x >= LOG_ALIGNED); st = np.flatnonzero(x < LOG_STRONG)
        base56 = set(int(al[int(ii)]) for ii in np.rint(np.linspace(0, len(al) - 1, 56)).astype(int))
        top8 = [int(st[k]) for k in np.argsort(x[st], kind="stable")[:8]]
        if arm == "Strong8":
            chosen = sorted(list(base56) + top8)
        else:
            rng = np.random.default_rng(int(hashlib.sha256(f"c055_rand8|{rows[i]['id']}|{i}".encode()).hexdigest()[:12], 16))
            unused = [p for p in range(256) if p not in base56]
            picked, used = [], set()
            for t in top8:
                bid = t // 32
                cands = [p for p in unused if (p // 32) == bid and p not in used] or [p for p in unused if p not in used]
                ps = int(rng.choice(cands)); picked.append(ps); used.add(ps)
            chosen = sorted(list(base56) + picked)
        m = np.zeros(L, dtype=bool); m[[p0 + c for c in chosen]] = True
        items.append((i, m))
        h.update(np.r_[i, p0, chosen].astype("<i4").tobytes())
    return items, h.hexdigest()[:16], len(elig)


def stage_train(arm, seed, name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(DATA_DIR))
    items, pos_sha, n_el = build_masks(rows, off, tok_lp, arm)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"])
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"], dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0); model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    accum = 2
    plan = [bt for ep in range(2) for bt in tr.batches(items, rows, 4096, seed + ep)]
    total = (len(plan) + accum - 1) // accum
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    t0 = time.time(); step = 0
    model.train()
    for k, bt in enumerate(plan):
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
        div = accum if (k // accum) < (len(plan) // accum) else (len(plan) % accum)
        assert torch.isfinite(loss).item()
        scaler.scale(loss / div).backward()
        if (k + 1) % accum == 0 or (k + 1) == len(plan):
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            before=scaler.get_scale()
            scaler.step(opt); scaler.update(); assert scaler.get_scale()>=before
            sched.step(); opt.zero_grad(set_to_none=True)
            step += 1

    ad_dir = Path("/kaggle/working/c059_adapters") / name
    ad_dir.mkdir(parents=True, exist_ok=True)
    mask_file(ad_dir/"positions.jsonl",items,rows)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, ad_dir / "adapter.pt")
    (ad_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "seed": seed, "n_train_items": n_el, "pos_mask_sha256": pos_sha,
        "steps": step, "train_s": round(time.time() - t0, 1),
    }, indent=2))



def execute(*args,gpu='0'):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,TOKENIZERS_PARALLELISM='false',USE_HUB_KERNELS='0')
    subprocess.run([sys.executable,__file__,*map(str,args)],env=env,check=True)
def mount(name):
    found=[p for p in Path('/kaggle/input').rglob(name) if p.is_dir()]
    assert len(found)==1,found
    return found[0]

def mask_file(path,items,rows):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w") as f:
        for i,m in items:
            ps=np.flatnonzero(m).tolist()
            assert len(ps)==64 and len(m)==len(rows[i]['gen_ids'])
            f.write(json.dumps(dict(row=int(i),problem=rows[i]["id"],sample=rows[i]["sample"],positions=ps))+"\n")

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
