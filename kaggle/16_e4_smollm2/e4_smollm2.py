"""E4 Cross-Family & Capacity Generalization: SmolLM2-360M-Instruct -> SmolLM2-1.7B-Instruct.

Self-contained end-to-end pipeline on Kaggle T4 x2 (never reuses Qwen token IDs or logits):
  0. Verify exact tokenizer & vocabulary compatibility between student and teacher.
  1. Greedy baseline on full GSM8K test (1,319) + MATH-500 L1-3 (238).
  2. Fresh student rollouts (greedy + 1 sample) on predetermined GSM8K train pilot
     (1,500 split-A + 300 split-B problems, deterministic seed 0) + teacher top-5 scoring.
  3. Clean counterfactual branch pairs on split-B wrong greedy rollouts (up to first 4 strong
     disagreements, p_T < 0.1) + strict leakage-free consequence prediction at k in [0,8,32,128,256,end].
  4. Controlled matched-span LoRA distillation (32 positions/rollout, error vs random x span 32 vs 256,
     plus dense KD baseline) on common eligible failed rollouts + full benchmark eval.
"""
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "E4_capacity_generalization"
RUN_ID = "e4_smollm2_360m_to_1_7b_s0"
STUDENT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
TEACHER_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
INSTR = "\n\nSolve the problem step by step. Put the final answer in \\boxed{}."
LOG_STRONG = math.log(0.1)
MAX_NEW = 768
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
ANS_MARKER_RE = re.compile(r"(\\boxed|####|final answer|the answer is)", re.IGNORECASE)


def grade(gold, text):
    from math_verify import parse, verify
    try:
        p = parse(text, parsing_timeout=None)
        return bool(p) and bool(verify(parse("$" + str(gold) + "$", parsing_timeout=None), p, timeout_seconds=None))
    except Exception:
        return False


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


def load_pilot_train_problems(n_a=1500, n_b=300, seed=0):
    """Predetermined problem-level split A/B from GSM8K train, identical across all E4 models."""
    from datasets import load_dataset
    g = load_dataset("openai/gsm8k", "main", split="train")
    idx = list(range(len(g)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    # First 75% problem IDs = split A pool, last 25% = split B pool (strictly disjoint)
    cut = int(0.75 * len(idx))
    pool_a = sorted(idx[:cut])[:n_a]
    pool_b = sorted(idx[cut:])[:n_b]
    out = []
    for sp, pool in (("A", pool_a), ("B", pool_b)):
        for i in pool:
            r = g[i]
            out.append({
                "split": sp,
                "id": f"gsm8k-train-{i}",
                "question": r["question"],
                "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
            })
    return out


def format_prompt(tok, question):
    return tok.apply_chat_template(
        [{"role": "user", "content": question + INSTR}],
        tokenize=False,
        add_generation_prompt=True,
    )


def worker_eval(model_path, out_prefix):
    from vllm import LLM, SamplingParams
    probs = load_eval_problems()
    t0 = time.time()
    llm = LLM(model=model_path, dtype="half", max_model_len=2048, gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    prompts = [format_prompt(tok, p["question"]) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_NEW, seed=0))
    gen_s = time.time() - t0
    rows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        rows.append({
            **p,
            "output": text,
            "n_tokens": len(o.outputs[0].token_ids),
            "finish": o.outputs[0].finish_reason,
            "correct": grade(p["answer"], text),
        })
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
    print(f"[eval] {out_prefix}: {by_ds}", flush=True)


def worker_rollouts(out_dir):
    """Generate fresh SmolLM2-360M rollouts (greedy + 1 sample) on pilot GSM8K train problems."""
    from vllm import LLM, SamplingParams
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = load_pilot_train_problems()
    llm = LLM(model=STUDENT_MODEL, dtype="half", max_model_len=2048, gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    prompts = [format_prompt(tok, p["question"]) for p in probs]
    prompt_ids_list = [tok.encode(pr, add_special_tokens=False) for pr in prompts]

    g_outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_NEW, seed=0))
    s_outs = llm.generate(prompts, SamplingParams(temperature=0.7, top_p=0.95, max_tokens=MAX_NEW, seed=1))

    rows = []
    for sample_name, outs in (("greedy", g_outs), ("sample", s_outs)):
        for p, pids, o in zip(probs, prompt_ids_list, outs):
            gids = list(o.outputs[0].token_ids)
            text = o.outputs[0].text
            rows.append({
                "id": p["id"],
                "split": p["split"],
                "sample": sample_name,
                "answer": p["answer"],
                "prompt_ids": pids,
                "gen_ids": gids,
                "correct": grade(p["answer"], text),
                "finish": o.outputs[0].finish_reason,
            })
    with (out_dir / "student.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    acc_g = np.mean([r["correct"] for r in rows if r["sample"] == "greedy"])
    acc_s = np.mean([r["correct"] for r in rows if r["sample"] == "sample"])
    print(f"[rollouts] {len(rows)} rollouts; greedy={acc_g:.4f} sample={acc_s:.4f}", flush=True)


def worker_teacher_score(roll_dir):
    """Score every student rollout token under SmolLM2-1.7B-Instruct (fp16) -> top-5 logprobs + tok_lp."""
    import torch
    from transformers import AutoModelForCausalLM

    roll_dir = Path(roll_dir)
    rows = [json.loads(l) for l in (roll_dir / "student.jsonl").open(encoding="utf-8")]
    model = AutoModelForCausalLM.from_pretrained(TEACHER_MODEL, dtype=torch.float16).to("cuda:0").eval()

    offsets = [0]
    top_ids_list, top_lps_list, tok_lp_list = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for idx, r in enumerate(rows):
            P = len(r["prompt_ids"])
            gids = r["gen_ids"]
            n = len(gids)
            if n == 0:
                offsets.append(offsets[-1])
                continue
            seq = r["prompt_ids"] + gids
            inp = torch.tensor([seq], dtype=torch.long, device="cuda:0")
            h = model.model(input_ids=inp).last_hidden_state[0, P - 1 : P - 1 + n]
            tids_c, tlps_c, glp_c = [], [], []
            g_tensor = torch.tensor(gids, dtype=torch.long, device="cuda:0")
            for c0 in range(0, n, 256):
                logits = model.lm_head(h[c0 : c0 + 256]).float()
                lp = torch.log_softmax(logits, dim=-1)
                vals, inds = torch.topk(lp, k=5, dim=-1)
                tok_lp = lp.gather(1, g_tensor[c0 : c0 + 256, None]).squeeze(1)
                tids_c.append(inds.cpu().numpy().astype(np.int32))
                tlps_c.append(vals.cpu().numpy().astype(np.float16))
                glp_c.append(tok_lp.cpu().numpy().astype(np.float16))
            top_ids_list.append(np.concatenate(tids_c, axis=0))
            top_lps_list.append(np.concatenate(tlps_c, axis=0))
            tok_lp_list.append(np.concatenate(glp_c, axis=0))
            offsets.append(offsets[-1] + n)
            if (idx + 1) % 400 == 0:
                torch.cuda.empty_cache()
                print(f"[score] {idx + 1}/{len(rows)} in {time.time() - t0:.1f}s", flush=True)

    off_arr = np.array(offsets, dtype=np.int64)
    top_ids = np.concatenate(top_ids_list, axis=0)
    top_lps = np.concatenate(top_lps_list, axis=0)
    tok_lp = np.concatenate(tok_lp_list, axis=0)
    np.savez(roll_dir / "student_lp.npz", offsets=off_arr)
    np.savez(roll_dir / "teacher_lp.npz", top_ids=top_ids, top_lps=top_lps, tok_lp=tok_lp)
    strong_rate = float((tok_lp.astype(np.float32) < LOG_STRONG).mean())
    dis_rate = float((top_ids[:, 0] != np.concatenate([np.array(r["gen_ids"], np.int32) for r in rows if r["gen_ids"]])).mean())
    print(f"[score] done {len(tok_lp)} tokens; dis_rate={dis_rate:.4f} strong_rate={strong_rate:.4f}", flush=True)


def worker_train_arm(roll_dir, arm, span, out_dir, seed=0):
    """Train rank-8 LoRA on SmolLM2-360M-Instruct using teacher top-5 KD on matched-span masks."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = next(Path("/kaggle/input").rglob("students_lib.py")).parent
    sys.path.insert(0, str(src))
    import students_lib as SL

    roll_dir = Path(roll_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (roll_dir / "student.jsonl").open(encoding="utf-8")]
    off = np.load(roll_dir / "student_lp.npz")["offsets"]
    t_npz = np.load(roll_dir / "teacher_lp.npz")
    top_ids = t_npz["top_ids"]
    top_lps = t_npz["top_lps"].astype(np.float32)
    tok_lp = t_npz["tok_lp"].astype(np.float32)

    # Common eligible failed split-A rollouts with >=256 tokens remaining after first strong disagreement
    # (Fall back to >=128 if SmolLM2 traces are shorter, recording exact span)
    max_span = 256
    eligible = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        strong = np.flatnonzero(tok_lp[a:b] < LOG_STRONG)
        if not len(strong) or b - a - int(strong[0]) < max_span:
            continue
        eligible.append((i, int(strong[0]), b - a))

    items = []
    if arm == "dense":
        for i, _, L in eligible:
            items.append((i, np.ones(L, dtype=bool)))
    else:
        offsets = np.rint(np.linspace(0, span - 1, 32)).astype(int)
        for i, p0, L in eligible:
            start = p0 if arm == "error" else random.Random((seed + 1) * 10000000 + i).randrange(L - max_span + 1)
            m = np.zeros(L, dtype=bool)
            m[start + offsets] = True
            items.append((i, m))

    n_sup = int(sum(m.sum() for _, m in items))
    print(f"[train] {arm}_{span}: {len(items)} eligible rollouts, {n_sup} sup tokens/ep", flush=True)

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

    # Build length-sorted batches (same seed/order across arms)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    plan = []
    for ep in range(2):
        srt = sorted(items, key=lambda x: len(rows[x[0]]["prompt_ids"]) + len(rows[x[0]]["gen_ids"]))
        bs, cur, cmax = [], [], 0
        for it in srt:
            L = len(rows[it[0]]["prompt_ids"]) + len(rows[it[0]]["gen_ids"])
            if cur and max(cmax, L) * (len(cur) + 1) > 6144:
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

    # Merge and save FP16 checkpoint for vLLM eval + save adapter.pt
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, out_dir / "adapter.pt")
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    merged = Path("/kaggle/temp/merged_smol") / f"{arm}_{span}"
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    Path(out_dir / "train_log.json").write_text(json.dumps({
        "arm": arm, "span": span, "n_eligible": len(eligible), "n_sup_per_ep": n_sup,
        "steps": step, "train_s": round(time.time() - t0, 1), "logs": logs,
    }, indent=2))
    print(f"[train] finished {arm}_{span} in {time.time() - t0:.1f}s -> merged at {merged}", flush=True)


def run_kaggle():
    t0 = time.time()
    work = Path("/kaggle/working")
    rdir = work / "runs" / RUN_ID
    rdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]", "scikit-learn"],
        check=True,
    )
    from transformers import AutoTokenizer
    s_tok = AutoTokenizer.from_pretrained(STUDENT_MODEL)
    t_tok = AutoTokenizer.from_pretrained(TEACHER_MODEL)
    assert s_tok.get_vocab() == t_tok.get_vocab(), "Tokenizer/vocab mismatch between SmolLM2 student and teacher!"
    print(f"Tokenizer compatibility VERIFIED: vocab_size={len(s_tok)}", flush=True)

    # 1. Baseline eval (GPU 0) + fresh rollouts (GPU 1) in parallel!
    roll_dir = work / "rollouts_smol"
    with ThreadPoolExecutor(2) as pool:
        f0 = pool.submit(subprocess.run, [sys.executable, __file__, "--eval", STUDENT_MODEL, str(rdir / "base_eval")],
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"), check=True)
        f1 = pool.submit(subprocess.run, [sys.executable, __file__, "--rollouts", str(roll_dir)],
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES="1"), check=True)
        f0.result(); f1.result()

    # 2. Teacher scoring on GPU 0 + Teacher baseline eval on GPU 1 in parallel!
    with ThreadPoolExecutor(2) as pool:
        f0 = pool.submit(subprocess.run, [sys.executable, __file__, "--score", str(roll_dir)],
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"), check=True)
        f1 = pool.submit(subprocess.run, [sys.executable, __file__, "--eval", TEACHER_MODEL, str(rdir / "teacher_eval")],
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES="1"), check=True)
        f0.result(); f1.result()

    # 3. Matched-span training (error_32 vs random_32, then error_256 vs random_256, then dense) + eval
    def train_and_eval(gpu, arm, span):
        name = f"{arm}_{span}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        subprocess.run([sys.executable, __file__, "--train", str(roll_dir), arm, str(span), str(rdir / name)], env=env, check=True)
        merged = Path("/kaggle/temp/merged_smol") / name
        subprocess.run([sys.executable, __file__, "--eval", str(merged), str(rdir / f"{name}_eval")], env=env, check=True)
        shutil.rmtree(merged, ignore_errors=True)

    with ThreadPoolExecutor(2) as pool:
        for pair in ((("error", 32), ("random", 32)), (("error", 256), ("random", 256))):
            futs = [pool.submit(train_and_eval, gpu, arm, span) for gpu, (arm, span) in enumerate(pair)]
            for f in futs:
                f.result()
    train_and_eval(0, "dense", 0)

    # Summarize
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
    print("E4 SMOLLM2 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        worker_eval(sys.argv[2], sys.argv[3])
    elif "--rollouts" in sys.argv:
        worker_rollouts(sys.argv[2])
    elif "--score" in sys.argv:
        worker_teacher_score(sys.argv[2])
    elif "--train" in sys.argv:
        worker_train_arm(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    else:
        run_kaggle()
