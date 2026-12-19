"""E4 Capacity Scaling: Qwen3-1.7B -> Qwen3-8B matched-span supervision test.

Tests the capacity hypothesis (dH_L / dC < 0): does a larger student (1.7B vs 0.6B) need shorter
downstream supervision spans after a strong disagreement?
Pipeline on Kaggle T4 x2:
  1. Generate Qwen3-1.7B rollouts (greedy + 1 sample) across split-A GSM8K train (5,600 problems)
     and split-B (300 problems) in parallel across both T4s.
  2. Teacher-score all failed split-A rollouts + split-B rollouts with Qwen3-8B (vLLM TP=2, prompt_logprobs=5).
  3. Train matched-span rank-8 LoRA (32 positions/rollout, spans 32 & 256, error vs random, 2 epochs, fp16amp)
     on common eligible failed rollouts (>=256 tokens remaining after first strong disagreement).
  4. Evaluate base Qwen3-1.7B and all 4 trained students on full GSM8K test (1,319) + MATH-500 L1-3 (238).
"""
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "E4_capacity_generalization"
RUN_ID = "e4_qwen3_1_7b_to_8b_s0"
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
TEACHER_MODEL = "Qwen/Qwen3-8B"
INSTR = "\n\nSolve the problem step by step. Put the final answer in \\boxed{}."
LOG_STRONG = math.log(0.1)
MAX_NEW = 768
K = 5


def split_of(qid):
    return "A" if int(hashlib.md5(qid.encode()).hexdigest(), 16) % 4 else "B"


def grade(gold, text):
    from math_verify import parse, verify
    try:
        p = parse(text, parsing_timeout=None)
        return bool(p) and bool(verify(parse("$" + str(gold) + "$", parsing_timeout=None), p, timeout_seconds=None))
    except Exception:
        return False


def topk_from(d, k):
    items = sorted(d.items(), key=lambda kv: kv[1].rank if kv[1].rank is not None else 1 << 30)
    items = [kv for kv in items if kv[1].rank is not None and kv[1].rank <= k][:k]
    ids = [t for t, _ in items] + [-1] * (k - len(items))
    lps = [lp.logprob for _, lp in items] + [-1e4] * (k - len(items))
    return ids, lps


def load_eval_problems():
    from datasets import load_dataset
    g = load_dataset("openai/gsm8k", "main", split="test")
    gs = [
        {"ds": "gsm8k", "id": f"gsm8k-{i}", "question": r["question"],
         "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
        for i, r in enumerate(g)
    ]
    m = load_dataset("HuggingFaceH4/MATH-500", split="test")
    ms = [
        {"ds": "math500_l1-3", "id": r["unique_id"], "question": r["problem"],
         "answer": r["answer"], "level": r["level"]}
        for r in m if int(r["level"]) <= 3
    ]
    return gs + ms


def worker_rollouts(shard_idx, n_shards, out_path):
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    ds = load_dataset("openai/gsm8k", "main", split="train")
    probs = [
        {"id": f"gsm8k-train-{i}", "question": r["question"],
         "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
         "split": split_of(f"gsm8k-train-{i}")}
        for i, r in enumerate(ds)
    ]
    # Keep all split A + first 400 split B
    probs_a = [p for p in probs if p["split"] == "A"]
    probs_b = [p for p in probs if p["split"] == "B"][:400]
    all_p = probs_a + probs_b
    my_p = all_p[shard_idx::n_shards]

    llm = LLM(model=STUDENT_MODEL, dtype="half", max_model_len=2048, gpu_memory_utilization=0.88, seed=0)
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": p["question"] + INSTR}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for p in my_p
    ]
    rows = []
    for tag, sp in (
        ("greedy", SamplingParams(temperature=0.0, max_tokens=MAX_NEW, seed=0)),
        ("sample", SamplingParams(temperature=0.7, top_p=0.95, max_tokens=MAX_NEW, seed=1)),
    ):
        outs = llm.generate(prompts, sp)
        for p, o in zip(my_p, outs):
            c = o.outputs[0]
            rows.append({
                **p,
                "sample": tag,
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": list(c.token_ids),
                "finish": c.finish_reason,
                "correct": grade(p["answer"], c.text),
            })
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    acc_g = np.mean([r["correct"] for r in rows if r["sample"] == "greedy"])
    print(f"[rollouts shard {shard_idx}] {len(rows)} rows; greedy={acc_g:.4f}", flush=True)


def worker_teacher_score(roll_dir):
    """Score failed split-A rollouts and all split-B rollouts with Qwen3-8B (vLLM TP=2)."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    roll_dir = Path(roll_dir)
    all_rows = [json.loads(l) for l in (roll_dir / "student_all.jsonl").open(encoding="utf-8")]
    # Keep failed split-A rollouts (for E1A matched-span) + all split-B greedy rollouts (for val/analysis)
    rows = [r for r in all_rows if (r["split"] == "A" and not r["correct"] and len(r["gen_ids"]) > 0)
            or (r["split"] == "B" and r["sample"] == "greedy" and len(r["gen_ids"]) > 0)]
    print(f"[score] scoring {len(rows)} / {len(all_rows)} rollouts with {TEACHER_MODEL}", flush=True)

    llm = LLM(model=TEACHER_MODEL, dtype="half", tensor_parallel_size=2, max_model_len=2048,
              gpu_memory_utilization=0.90, seed=0, max_logprobs=K)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=K)
    t_ids, t_lps, t_tok_lp = [], [], []
    t0 = time.time()
    CH = 512
    for i in range(0, len(rows), CH):
        chunk = rows[i : i + CH]
        outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"] + r["gen_ids"]) for r in chunk], sp)
        for r, o in zip(chunk, outs):
            plp = o.prompt_logprobs
            start = len(r["prompt_ids"])
            for pos, tid in enumerate(r["gen_ids"]):
                d = plp[start + pos]
                ids, lps = topk_from(d, K)
                t_ids.append(ids)
                t_lps.append(lps)
                t_tok_lp.append(d[tid].logprob)
        print(f"[score] {min(i + CH, len(rows))}/{len(rows)} in {time.time() - t0:.0f}s", flush=True)

    offsets = np.cumsum([0] + [len(r["gen_ids"]) for r in rows])
    with (roll_dir / "student.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(roll_dir / "student_lp.npz", offsets=offsets)
    np.savez_compressed(
        roll_dir / "teacher_lp.npz",
        top_ids=np.array(t_ids, np.int32),
        top_lps=np.array(t_lps, np.float16),
        tok_lp=np.array(t_tok_lp, np.float16),
    )
    print(f"[score] saved {len(t_tok_lp)} tokens in {time.time() - t0:.1f}s", flush=True)


def worker_train(roll_dir, arm, span, out_dir, seed=0):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = next(Path("/kaggle/input").rglob("students_lib.py")).parent
    sys.path.insert(0, str(src))
    import students_lib as SL

    roll_dir, out_dir = Path(roll_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (roll_dir / "student.jsonl").open(encoding="utf-8")]
    off = np.load(roll_dir / "student_lp.npz")["offsets"]
    t_npz = np.load(roll_dir / "teacher_lp.npz")
    top_ids = t_npz["top_ids"]
    top_lps = t_npz["top_lps"].astype(np.float32)
    tok_lp = t_npz["tok_lp"].astype(np.float32)

    offsets = np.rint(np.linspace(0, span - 1, 32)).astype(int)
    items = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(tok_lp[a:b] < LOG_STRONG)
        if not len(strong) or L - int(strong[0]) < 256:
            continue
        start = int(strong[0]) if arm == "error" else random.Random((seed + 1) * 10000000 + i).randrange(L - 255)
        m = np.zeros(L, dtype=bool)
        m[start + offsets] = True
        items.append((i, m))

    n_sup = int(sum(m.sum() for _, m in items))
    print(f"[train 1.7B] {arm}_{span}: {len(items)} rollouts, {n_sup} sup tokens/ep", flush=True)

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL)
    model = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL, dtype=torch.float32).to("cuda:0")
    SL.build(model, "lora", 8, 16.0)
    for n, p in model.named_parameters():
        if n.endswith(".A") or n.endswith(".B"):
            p.data = p.data.float()
            p.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    plan = []
    for ep in range(2):
        srt = sorted(items, key=lambda x: len(rows[x[0]]["prompt_ids"]) + len(rows[x[0]]["gen_ids"]))
        bs, cur, cmax = [], [], 0
        for it in srt:
            L = len(rows[it[0]]["prompt_ids"]) + len(rows[it[0]]["gen_ids"])
            if cur and max(cmax, L) * (len(cur) + 1) > 4096:
                bs.append(cur); cur, cmax = [], 0
            cur.append(it); cmax = max(cmax, L)
        if cur:
            bs.append(cur)
        random.Random(seed + ep).shuffle(bs)
        plan.extend(bs)

    accum = 2
    total = max(1, len(plan) // accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) * max(0.0, 1.0 - s / max(1, total))
    )
    t0 = time.time()
    step = 0
    logs = []
    model.train()
    for k, bt in enumerate(plan):
        seqs, sb, st, tids, tlps = [], [], [], [], []
        for b, (i, m) in enumerate(bt):
            r = rows[i]
            P = len(r["prompt_ids"])
            seqs.append(r["prompt_ids"] + r["gen_ids"])
            ps = np.flatnonzero(m)
            sb += [b] * len(ps)
            st += [P + int(p) - 1 for p in ps]
            tids.append(top_ids[off[i] + ps])
            tlps.append(top_lps[off[i] + ps])
        L = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for b, s in enumerate(seqs):
            inp[b, : len(s)] = torch.tensor(s)
            att[b, : len(s)] = 1
        inp, att = inp.to("cuda:0"), att.to("cuda:0")
        sb_t = torch.tensor(sb, device="cuda:0")
        st_t = torch.tensor(st, device="cuda:0")
        tid_t = torch.from_numpy(np.concatenate(tids)).long().to("cuda:0")
        pt_t = torch.softmax(torch.from_numpy(np.concatenate(tlps)).float().to("cuda:0"), -1)
        with torch.autocast("cuda", dtype=torch.float16):
            h = model.model(input_ids=inp, attention_mask=att).last_hidden_state[sb_t, st_t]
            lp = torch.log_softmax(model.lm_head(h).float(), -1)
            loss = -(pt_t * lp.gather(1, tid_t)).sum(-1).mean()
        scaler.scale(loss / accum).backward()
        if (k + 1) % accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == total:
                logs.append({"step": step, "loss": round(float(loss.item()), 4), "s": round(time.time() - t0, 1)})

    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, out_dir / "adapter.pt")
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    merged = Path("/kaggle/temp/merged_q17b") / f"{arm}_{span}"
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    (out_dir / "train_log.json").write_text(json.dumps({
        "arm": arm, "span": span, "n_eligible": len(items), "n_sup_per_ep": n_sup,
        "steps": step, "train_s": round(time.time() - t0, 1), "logs": logs,
    }, indent=2))
    print(f"[train 1.7B] done {arm}_{span} in {time.time() - t0:.1f}s", flush=True)


def worker_eval(model_path, out_prefix):
    from vllm import LLM, SamplingParams
    probs = load_eval_problems()
    t0 = time.time()
    llm = LLM(model=model_path, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": p["question"] + INSTR}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for p in probs
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024, seed=0))
    gen_s = time.time() - t0
    rows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        rows.append({**p, "output": text, "n_tokens": len(o.outputs[0].token_ids),
                     "finish": o.outputs[0].finish_reason, "correct": grade(p["answer"], text)})
    with open(f"{out_prefix}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_ds = {}
    for ds in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds]
        by_ds[ds] = {
            "n": len(rs),
            "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "truncated": sum(r["finish"] == "length" for r in rs),
        }
    summ = {"model": model_path, "gen_s": round(gen_s, 1), "by_ds": by_ds}
    Path(f"{out_prefix}.summary.json").write_text(json.dumps(summ, indent=2))
    print(f"[eval 1.7B] {out_prefix}: {by_ds}", flush=True)


def run_kaggle():
    t0 = time.time()
    work = Path("/kaggle/working")
    rdir = work / "runs" / RUN_ID
    rdir.mkdir(parents=True, exist_ok=True)
    roll_dir = work / "rollouts_q17b"
    roll_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"],
        check=True,
    )
    # 1. Generate 1.7B rollouts in parallel across 2x T4
    s0, s1 = roll_dir / "s0.jsonl", roll_dir / "s1.jsonl"
    with ThreadPoolExecutor(2) as pool:
        f0 = pool.submit(subprocess.run, [sys.executable, __file__, "--rollouts", "0", "2", str(s0)],
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"), check=True)
        f1 = pool.submit(subprocess.run, [sys.executable, __file__, "--rollouts", "1", "2", str(s1)],
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES="1"), check=True)
        f0.result(); f1.result()
    with (roll_dir / "student_all.jsonl").open("w", encoding="utf-8") as out:
        for p in (s0, s1):
            out.write(p.read_text(encoding="utf-8"))
            p.unlink()

    # 2. Score failed split-A + split-B rollouts with Qwen3-8B (TP=2)
    subprocess.run([sys.executable, __file__, "--score", str(roll_dir)], check=True)

    # 3. Train & eval matched-span arms in pairs across 2x T4
    def train_and_eval(gpu, arm, span):
        name = f"{arm}_{span}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        subprocess.run([sys.executable, __file__, "--train", str(roll_dir), arm, str(span), str(rdir / name)], env=env, check=True)
        merged = Path("/kaggle/temp/merged_q17b") / name
        subprocess.run([sys.executable, __file__, "--eval", str(merged), str(rdir / f"{name}_eval")], env=env, check=True)
        shutil.rmtree(merged, ignore_errors=True)

    with ThreadPoolExecutor(2) as pool:
        for pair in ((("error", 32), ("random", 32)), (("error", 256), ("random", 256))):
            futs = [pool.submit(train_and_eval, gpu, arm, span) for gpu, (arm, span) in enumerate(pair)]
            for f in futs:
                f.result()

    summary = {"experiment_id": EXPERIMENT_ID, "run_id": RUN_ID, "wall_s": round(time.time() - t0, 1), "models": {}}
    for p in sorted(rdir.glob("*_eval.summary.json")):
        summary["models"][p.stem.replace("_eval.summary", "")] = json.loads(p.read_text())
    (rdir / "metrics.json").write_text(json.dumps(summary, indent=2))
    (rdir / "config.json").write_text(json.dumps({"student": STUDENT_MODEL, "teacher": TEACHER_MODEL, "seed": 0}, indent=2))
    (rdir / "compute.json").write_text(json.dumps({"wall_clock_seconds": summary["wall_s"], "gpu_hours": round(summary["wall_s"] / 3600.0, 4)}, indent=2))
    (rdir / "environment.json").write_text(json.dumps({"python": platform.python_version()}, indent=2))
    (rdir / "training_log.jsonl").write_text("")
    (rdir / "predictions.jsonl").write_text("")
    (rdir / "stdout.log").write_text("See Kaggle kernel log.\n")
    (rdir / "stderr.log").write_text("")
    (rdir / "run_manifest.json").write_text(json.dumps({"files": sorted(p.name for p in rdir.iterdir())}, indent=2))
    print("E4 QWEN1.7B COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--rollouts" in sys.argv:
        worker_rollouts(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif "--score" in sys.argv:
        worker_teacher_score(sys.argv[2])
    elif "--train" in sys.argv:
        worker_train(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    elif "--eval" in sys.argv:
        worker_eval(sys.argv[2], sys.argv[3])
    else:
        run_kaggle()
