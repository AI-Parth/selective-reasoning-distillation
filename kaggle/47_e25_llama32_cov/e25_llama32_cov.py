"""C012 (E25 Part 2): Non-Qwen Cross-Family Generalization (Llama-3.2-1B-Instruct -> Llama-3.2-3B-Instruct).

Self-contained end-to-end cross-family pipeline on 2x T4:
  1. Verifies exact tokenizer compatibility between student and teacher (Llama-3.2 128k vocab).
  2. Evaluates untouched Llama-3.2-1B-Instruct greedy baseline on GSM8K (1,319) + SVAMP (300).
  3. Generates fresh student rollouts on 2,000 predetermined Split-A GSM8K-train problems (greedy + T=0.7).
  4. Scores failed rollouts with Llama-3.2-3B-Instruct (FP16) to obtain exact tok_lp, top5 ids/lps.
  5. Trains matched cov_0pct (0/64 reserved) vs cov_50pct (32/64 reserved) in parallel on GPU 0 & GPU 1
     with identical eligible cohort, 64 labels/rollout, rank-8 LoRA, 2 epochs, seed 0.
  6. Evaluates both adapters on GSM8K (1,319) + untouched SVAMP (300) and saves all raw predictions.
"""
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

EXPERIMENT_ID = "C012_E25_llama32_1b_coverage"
STUDENT_MODEL = "unsloth/Llama-3.2-1B-Instruct"
TEACHER_MODEL = "unsloth/Llama-3.2-3B-Instruct"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
ARM_ORD_COUNT = {"cov_0pct": 0, "cov_50pct": 32}
DATA_DIR = Path("/kaggle/temp/llama32_rollouts")


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    return src


def fmt_prompt(tok, question: str, instr: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": question + instr}],
        tokenize=False,
        add_generation_prompt=True,
    )


def load_eval_problems(B):
    from datasets import load_dataset
    probs = [p for p in B.load_problems(None) if p["ds"] == "gsm8k"]
    sv = load_dataset("ChilleD/SVAMP", split="test")
    for idx, r in enumerate(sv):
        q = f"{r['Body'].strip()} {r['Question'].strip()}"
        ans = str(r["Answer"]).strip()
        if ans.endswith(".0"):
            ans = ans[:-2]
        probs.append({"id": f"svamp-{idx}", "ds": "svamp", "question": q, "answer": ans})
    return probs


def stage_generate(src):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B

    t0 = time.time()
    s_tok = AutoTokenizer.from_pretrained(STUDENT_MODEL)
    t_tok = AutoTokenizer.from_pretrained(TEACHER_MODEL)
    assert s_tok.get_vocab() == t_tok.get_vocab(), "Student/teacher vocabulary mismatch!"
    assert s_tok.eos_token_id == t_tok.eos_token_id, "EOS token mismatch!"
    print(f"[E25 Llama3.2] Tokenizer compatibility verified: vocab={len(s_tok)}", flush=True)

    llm = LLM(model=STUDENT_MODEL, dtype="half", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    ltok = llm.get_tokenizer()

    # 1. Greedy baseline on GSM8K + SVAMP
    eval_probs = load_eval_problems(B)
    ep = [fmt_prompt(ltok, p["question"], B.INSTR) for p in eval_probs]
    eouts = llm.generate(ep, SamplingParams(temperature=0.0, max_tokens=1024))
    out_dir = Path("/kaggle/working/students")
    out_dir.mkdir(parents=True, exist_ok=True)
    base_rows = []
    for p, o in zip(eval_probs, eouts):
        text = o.outputs[0].text
        base_rows.append({**p, "output": text, "n_tokens": len(o.outputs[0].token_ids),
                          "finish": o.outputs[0].finish_reason, "correct": B.grade(p["answer"], text)})
    with (out_dir / "llama32_1b_base.jsonl").open("w", encoding="utf-8") as f:
        for r in base_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    base_summ = {"model": "llama32_1b_base", "by_ds": {}}
    for ds in sorted({r["ds"] for r in base_rows}):
        rs = [r for r in base_rows if r["ds"] == ds]
        base_summ["by_ds"][ds] = {
            "n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "truncated": sum(r["finish"] == "length" for r in rs),
        }
    (out_dir / "llama32_1b_base.summary.json").write_text(json.dumps(base_summ, indent=2))
    print(f"[E25 Llama3.2] Base eval: {base_summ['by_ds']}", flush=True)

    # 2. Generate Split-A training rollouts (first 2,000 GSM8K train problems, greedy + 1 sampled T=0.7)
    ds_tr = load_dataset("openai/gsm8k", "main", split="train")
    tr_probs = []
    for idx in range(2000):
        r = ds_tr[idx]
        gold = r["answer"].split("####")[-1].strip()
        tr_probs.append({"id": f"gsm8k-tr-{idx}", "question": r["question"], "answer": gold})
    tr_prompts = [fmt_prompt(ltok, p["question"], B.INSTR) for p in tr_probs]
    g_outs = llm.generate(tr_prompts, SamplingParams(temperature=0.0, max_tokens=768))
    s_outs = llm.generate(tr_prompts, SamplingParams(temperature=0.7, top_p=0.95, max_tokens=768, seed=42))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for mode, outs in [("greedy", g_outs), ("sample", s_outs)]:
        for p, o in zip(tr_probs, outs):
            text = o.outputs[0].text
            corr = bool(B.grade(p["answer"], text))
            if not corr and len(o.outputs[0].token_ids) >= 260:
                failed.append({
                    "id": p["id"], "split": "A", "mode": mode, "correct": False,
                    "prompt_ids": list(o.prompt_token_ids),
                    "gen_ids": list(o.outputs[0].token_ids),
                })
    with (DATA_DIR / "failed.jsonl").open("w", encoding="utf-8") as f:
        for r in failed:
            f.write(json.dumps(r) + "\n")
    print(f"[E25 Llama3.2] Generated {len(failed)} failed rollouts (>=260 tok) in {time.time()-t0:.1f}s", flush=True)


def stage_score_shard(shard_idx, n_shards):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(l) for l in (DATA_DIR / "failed.jsonl").open(encoding="utf-8")]
    mine = [(i, rows[i]) for i in range(shard_idx, len(rows), n_shards)]
    tok = AutoTokenizer.from_pretrained(TEACHER_MODEL)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(TEACHER_MODEL, dtype=torch.float16).to("cuda:0")
    model.eval()

    t0 = time.time()
    out_tok_lp, out_top_ids, out_top_lps, out_idx = [], [], [], []
    with torch.no_grad():
        for b0 in range(0, len(mine), 4):
            bt = mine[b0 : b0 + 4]
            seqs = [r["prompt_ids"] + r["gen_ids"] for _, r in bt]
            Lmax = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), Lmax), pad, dtype=torch.long)
            att = torch.zeros((len(seqs), Lmax), dtype=torch.long)
            for b, s in enumerate(seqs):
                inp[b, : len(s)] = torch.tensor(s)
                att[b, : len(s)] = 1
            h = model.model(input_ids=inp.to("cuda:0"), attention_mask=att.to("cuda:0")).last_hidden_state
            for b, (orig_i, r) in enumerate(bt):
                P = len(r["prompt_ids"])
                G = len(r["gen_ids"])
                hs = h[b, P - 1 : P + G - 1]
                lp = torch.log_softmax(model.lm_head(hs).float(), -1)
                gids = torch.tensor(r["gen_ids"], device="cuda:0")
                tlp = lp[torch.arange(G, device="cuda:0"), gids]
                vals, idxs = torch.topk(lp, k=5, dim=-1)
                out_idx.append(orig_i)
                out_tok_lp.append(tlp.cpu().numpy().astype(np.float16))
                out_top_ids.append(idxs.cpu().numpy().astype(np.int32))
                out_top_lps.append(vals.cpu().numpy().astype(np.float16))
    np.savez(
        DATA_DIR / f"shard_{shard_idx}.npz",
        indices=np.array(out_idx, dtype=np.int32),
        offsets=np.array([0] + list(np.cumsum([len(x) for x in out_tok_lp])), dtype=np.int64),
        tok_lp=np.concatenate(out_tok_lp),
        top_ids=np.concatenate(out_top_ids, axis=0),
        top_lps=np.concatenate(out_top_lps, axis=0),
    )
    print(f"[E25 Llama3.2] Scored shard {shard_idx} ({len(mine)} rollouts) in {time.time()-t0:.1f}s", flush=True)


def merge_shards():
    rows = [json.loads(l) for l in (DATA_DIR / "failed.jsonl").open(encoding="utf-8")]
    by_i = {}
    for s in range(2):
        d = np.load(DATA_DIR / f"shard_{s}.npz")
        idxs, offs = d["indices"], d["offsets"]
        for k, orig_i in enumerate(idxs):
            a, b = int(offs[k]), int(offs[k + 1])
            by_i[int(orig_i)] = (d["tok_lp"][a:b], d["top_ids"][a:b], d["top_lps"][a:b])
    tlp, tids, tlps = [], [], []
    offs = [0]
    for i in range(len(rows)):
        a, b, c = by_i[i]
        tlp.append(a); tids.append(b); tlps.append(c)
        offs.append(offs[-1] + len(a))
    np.savez(DATA_DIR / "student_lp.npz", offsets=np.array(offs, dtype=np.int64))
    np.savez(DATA_DIR / "teacher_lp.npz", tok_lp=np.concatenate(tlp),
             top_ids=np.concatenate(tids, axis=0), top_lps=np.concatenate(tlps, axis=0))
    shutil.copy(DATA_DIR / "failed.jsonl", DATA_DIR / "student.jsonl")


def build_coverage_masks(rows, off, lp, arm):
    k_ord = ARM_ORD_COUNT[arm]
    elig = []
    for i, r in enumerate(rows):
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        st = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if len(st) and L - int(st[0]) >= 256:
            elig.append((i, int(st[0]), L, a, b))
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
        m = np.zeros(L, dtype=bool)
        m[[p0 + c for c in chosen]] = True
        out.append((i, m))
    return out, shortages, h.hexdigest()[:16]


def stage_train(arm, seed, name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(DATA_DIR))
    items, sh, mask_sha = build_coverage_masks(rows, off, tok_lp, arm)
    n_sup = int(sum(int(m.sum()) for _, m in items))

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL, dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    accum = 2
    plan = [bt for ep in range(2) for bt in tr.batches(items, rows, 4096, seed + ep)]
    total = max(1, len(plan) // accum)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda")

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
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0 or step == total:
                print(f"[{name}] step {step}/{total} loss={loss.item():.4f}", flush=True)

    out_dir = Path("/kaggle/working/adapters") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, out_dir / "adapter.pt")
    (out_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "model": STUDENT_MODEL, "teacher": TEACHER_MODEL,
        "seed": seed, "n_train_items": len(items), "shortages": sh, "mask_sha256": mask_sha,
        "n_supervised_tokens": n_sup, "steps": step, "train_s": round(time.time() - t0, 1),
    }, indent=2))


def stage_eval(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    ad = torch.load(Path("/kaggle/working/adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL)
    merged = Path("/kaggle/temp/merged_llama32") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain

    out_dir = Path("/kaggle/working/students")
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = load_eval_problems(B)
    t0 = time.time()
    llm = LLM(model=str(merged), dtype="half", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [fmt_prompt(ltok, p["question"], B.INSTR) for p in probs]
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
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[E25 Llama3.2 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src = str(paths())
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    logd = Path("/kaggle/temp/llama32_logs"); logd.mkdir(parents=True, exist_ok=True)

    # 1. Generate baseline + Split-A rollouts on GPU 0
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    subprocess.run([sys.executable, __file__, "--gen", src], env=env0, check=True)

    # 2. Score failed rollouts with 3B teacher in parallel on GPU 0 & GPU 1
    def score_gpu(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        subprocess.run([sys.executable, __file__, "--score", str(gpu), "2"], env=env, check=True)
    with ThreadPoolExecutor(2) as pool:
        futs = [pool.submit(score_gpu, g) for g in range(2)]
        for f in futs:
            f.result()
    merge_shards()

    # 3. Train & eval cov_0pct vs cov_50pct in parallel on GPU 0 & GPU 1
    def run_arm(gpu, arm):
        name = f"e25_llama32_{arm}_s0"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        err_p = logd / f"{name}.err.log"
        with (logd / f"{name}.log").open("w") as fo, err_p.open("w") as fe:
            p1 = subprocess.run([sys.executable, __file__, "--train", arm, "0", name, src], env=env, stdout=fo, stderr=fe)
            if p1.returncode != 0:
                print(f"[{name}] TRAIN FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p1.returncode, p1.args)
            p2 = subprocess.run([sys.executable, __file__, "--eval", name, src], env=env, stdout=fo, stderr=fe)
            if p2.returncode != 0:
                print(f"[{name}] EVAL FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p2.returncode, p2.args)
        tlog = json.loads((Path("/kaggle/working/adapters") / name / "train_log.json").read_text())
        esumm = json.loads((Path("/kaggle/working/students") / f"{name}.summary.json").read_text())
        return {"name": name, "arm": arm, "total_s": round(time.time() - st, 1),
                "n_train_items": tlog["n_train_items"], "shortages": tlog["shortages"],
                "tokens": tlog["n_supervised_tokens"], "mask_sha256": tlog["mask_sha256"], "by_ds": esumm["by_ds"]}

    with ThreadPoolExecutor(2) as pool:
        futs = [pool.submit(run_arm, gpu, arm) for gpu, arm in enumerate(["cov_0pct", "cov_50pct"])]
        completed = [f.result() for f in futs]

    base_summ = json.loads((Path("/kaggle/working/students/llama32_1b_base.summary.json")).read_text())
    summary = {
        "experiment_id": EXPERIMENT_ID, "student": STUDENT_MODEL, "teacher": TEACHER_MODEL,
        "wall_s": round(time.time() - t0, 1), "base": base_summ, "runs": completed,
    }
    (Path("/kaggle/working/e25_llama32_summary.json")).write_text(json.dumps(summary, indent=2))
    print("E25 LLAMA3.2 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--gen" in sys.argv:
        stage_generate(sys.argv[2])
    elif "--score" in sys.argv:
        stage_score_shard(int(sys.argv[2]), int(sys.argv[3]))
    elif "--train" in sys.argv:
        stage_train(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
    elif "--eval" in sys.argv:
        stage_eval(sys.argv[2], sys.argv[3])
    else:
        run()
