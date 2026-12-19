"""C052 â€” Fresh-Archive Replication (Archive 1: Independent Sampled-Only Seeds 101 & 1010).

Generates 2 independent stochastic rollouts (T=0.7, top_p=0.95, max_tokens=768, seeds 101 & 1010)
from frozen Qwen3-0.6B on all 5,604 Split-A GSM8K train problems (exact MD5%4!=0 split; NO shared
deterministic greedy half). Scores all failed rollouts (len>=260) with Qwen3-8B (vLLM TP=2,
prompt_logprobs=5), selects common feasible cohort (>=8 strong, >=8 moderate, >=64 aligned in
256-token window from p0), verifies Reserve56 == Strong8 bit-for-bit, and trains/evaluates:
  - Strong8, Random8 (mask seed 1001), Aligned8 x paired optimizer seeds (11, 29) = 6 fits.
Saves all 6 LoRA adapters in c052_archive1_adapters.zip for C056 external evaluation.
"""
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
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ARCHIVE_ID = int(os.environ.get("C052_ARCHIVE_ID", "2"))
GEN_SEEDS = [101, 1010] if ARCHIVE_ID == 1 else ([202, 2020] if ARCHIVE_ID == 2 else [303, 3030])
MASK_SEED = 1001 if ARCHIVE_ID == 1 else (2002 if ARCHIVE_ID == 2 else 3003)
EXPERIMENT_ID = f"c052-archive{ARCHIVE_ID}-s{GEN_SEEDS[0]}"

MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_MODEL = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
DATA_DIR = Path(f"/kaggle/temp/c052_arch{ARCHIVE_ID}")
CACHE_DIR = Path(f"/kaggle/temp/c052_cache{ARCHIVE_ID}")

ARMS = ["Strong8", "Random8", "Aligned8"]
OPT_SEEDS = [11, 29]
JOBS = [(s, arm) for s in OPT_SEEDS for arm in ARMS]


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    orig_roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    return src, orig_roll


def split_a_problems():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    probs = []
    for idx, r in enumerate(ds):
        pid = f"gsm8k-train-{idx}"
        if int(hashlib.md5(pid.encode()).hexdigest(), 16) % 4 != 0:
            gold = r["answer"].split("####")[-1].strip()
            probs.append({"id": pid, "split": "A", "question": r["question"], "answer": gold})
    assert len(probs) == 5604, f"Expected 5604 Split-A problems, got {len(probs)}"
    return probs


def stage_generate(src, orig_roll):
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B

    t0 = time.time()
    probs = split_a_problems()
    llm = LLM(model=MODEL_NAME, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=GEN_SEEDS[0])
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for p in probs]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    total_gen = 0
    total_fail = 0
    for r_i, gseed in enumerate(GEN_SEEDS):
        sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=768, seed=gseed)
        outs = llm.generate(prompts, sp)
        for p, o in zip(probs, outs):
            total_gen += 1
            c = o.outputs[0]
            corr = bool(B.grade(p["answer"], c.text))
            if not corr:
                total_fail += 1
                if len(c.token_ids) >= 260:
                    failed.append({
                        "id": p["id"], "split": "A", "sample": f"sample_s{gseed}",
                        "prompt_ids": list(o.prompt_token_ids),
                        "gen_ids": list(c.token_ids),
                        "finish": c.finish_reason, "correct": False,
                    })

    # Audit overlap against original archive
    orig_rows = [json.loads(l) for l in (Path(orig_roll) / "student.jsonl").open(encoding="utf-8") if l.strip()]
    orig_fail_a = [r for r in orig_rows if r["split"] == "A" and not r["correct"]]
    orig_pids = {r["id"] for r in orig_fail_a}
    orig_seqs = {(r["id"], tuple(r["gen_ids"])) for r in orig_fail_a}
    new_pids = {r["id"] for r in failed}
    new_seq_list = [(r["id"], tuple(r["gen_ids"])) for r in failed]
    dup_within = len(new_seq_list) - len(set(new_seq_list))
    dup_vs_orig = sum(1 for x in new_seq_list if x in orig_seqs)

    with (DATA_DIR / "failed.jsonl").open("w", encoding="utf-8") as f:
        for r in failed:
            f.write(json.dumps(r) + "\n")
    prov = {
        "archive_id": ARCHIVE_ID, "gen_seeds": GEN_SEEDS, "sampling_mix": "sampled_only_2x_T0.7_p0.95",
        "n_split_a_prompts": len(probs), "total_generated": total_gen, "total_failed": total_fail,
        "failed_len_ge_260": len(failed), "unique_failed_prompts": len(new_pids),
        "shared_failed_prompts_vs_orig": len(new_pids & orig_pids),
        "identical_sequences_vs_orig": dup_vs_orig,
        "identical_sequences_within_archive": dup_within,
        "gen_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "archive_provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"[C052 Arch {ARCHIVE_ID}] Generation provenance: {json.dumps(prov)}", flush=True)


def topk_from(d, k=5):
    pairs = sorted(((v.logprob, tid) for tid, v in d.items()), reverse=True)[:k]
    ids = [tid for _, tid in pairs]
    lps = [lp for lp, _ in pairs]
    while len(ids) < k:
        ids.append(ids[-1]); lps.append(-100.0)
    return ids, lps


def stage_score():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.time()
    rows = [json.loads(l) for l in (DATA_DIR / "failed.jsonl").open(encoding="utf-8")]
    print(f"[C052 Arch {ARCHIVE_ID}] Scoring {len(rows)} failed rollouts with {TEACHER_MODEL} (vLLM TP=2)", flush=True)
    llm = LLM(model=TEACHER_MODEL, dtype="half", tensor_parallel_size=2, max_model_len=2048,
              gpu_memory_utilization=0.90, seed=0, max_logprobs=5)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=5)

    t_ids, t_lps, t_tok_lp = [], [], []
    CH = 512
    for i in range(0, len(rows), CH):
        chunk = rows[i : i + CH]
        outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"] + r["gen_ids"]) for r in chunk], sp)
        for r, o in zip(chunk, outs):
            plp = o.prompt_logprobs
            start = len(r["prompt_ids"])
            for pos, tid in enumerate(r["gen_ids"]):
                d = plp[start + pos]
                ids, lps = topk_from(d, 5)
                t_ids.append(ids)
                t_lps.append(lps)
                t_tok_lp.append(d[tid].logprob)
        print(f"[C052 Arch {ARCHIVE_ID}] scored {min(i + CH, len(rows))}/{len(rows)} in {time.time()-t0:.0f}s", flush=True)

    offsets = np.cumsum([0] + [len(r["gen_ids"]) for r in rows])
    shutil.copy(DATA_DIR / "failed.jsonl", DATA_DIR / "student.jsonl")
    np.savez_compressed(DATA_DIR / "student_lp.npz", offsets=offsets)
    np.savez_compressed(
        DATA_DIR / "teacher_lp.npz",
        top_ids=np.array(t_ids, np.int32),
        top_lps=np.array(t_lps, np.float16),
        tok_lp=np.array(t_tok_lp, np.float16),
    )
    print(f"[C052 Arch {ARCHIVE_ID}] Scored {len(t_tok_lp)} tokens in {time.time()-t0:.1f}s", flush=True)


def build_c052_masks(rows, off, lp, arm):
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

    items = []
    h_mask = hashlib.sha256()
    h_anchor = hashlib.sha256()
    fallbacks = 0
    accidental_strong = 0
    reserve56_matches = 0
    n_st = n_md = n_al = 0
    nll_sum = 0.0

    for i, p0, L, a, b in elig:
        x = lp[a + p0 : a + p0 + 256].astype(np.float64)
        aligned = np.flatnonzero(x >= LOG_ALIGNED)
        strong = np.flatnonzero(x < LOG_STRONG)
        base56 = aligned[np.rint(np.linspace(0, len(aligned) - 1, 56)).astype(int)]
        base56_set = set(int(p) for p in base56)
        assert len(base56_set) == 56
        h_anchor.update(np.array(sorted(base56_set), dtype="<i4").tobytes())

        s_order = strong[np.argsort(x[strong], kind="stable")]
        top8_strong = [int(p) for p in s_order[:8]]

        # Verify Reserve56 == Strong8 bit-for-bit on every feasible window
        r56 = set(base56_set)
        for p in np.argsort(x, kind="stable"):
            if len(r56) == 64:
                break
            r56.add(int(p))
        if r56 == (base56_set | set(top8_strong)):
            reserve56_matches += 1

        if arm == "Strong8":
            chosen = sorted(list(base56_set) + top8_strong)
        elif arm == "Aligned8":
            rem_al = [int(p) for p in aligned if int(p) not in base56_set]
            picked = []
            for t in top8_strong:
                bi = min(range(len(rem_al)), key=lambda idx: (abs(rem_al[idx] - t), rem_al[idx]))
                picked.append(rem_al.pop(bi))
            chosen = sorted(list(base56_set) + picked)
        elif arm == "Random8":
            h = hashlib.sha256(f"c052_rand8|{MASK_SEED}|{rows[i]['id']}|{rows[i]['sample']}|{i}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            unused = [int(p) for p in range(256) if int(p) not in base56_set]
            picked, used_ex = [], set()
            for t in top8_strong:
                bid = t // 32
                cands = [p for p in unused if (p // 32) == bid and p not in used_ex]
                if not cands:
                    fallbacks += 1
                    cands = [p for p in unused if p not in used_ex]
                psel = int(rng.choice(cands))
                picked.append(psel)
                used_ex.add(psel)
                if x[psel] < LOG_STRONG:
                    accidental_strong += 1
            chosen = sorted(list(base56_set) + picked)
        else:
            raise ValueError(arm)

        assert len(chosen) == 64 and len(set(chosen)) == 64
        j = np.array(chosen, dtype=int)
        n_st += int((x[j] < LOG_STRONG).sum())
        n_md += int(((x[j] >= LOG_STRONG) & (x[j] < LOG_ALIGNED)).sum())
        n_al += int((x[j] >= LOG_ALIGNED).sum())
        nll_sum += float((-x[j]).sum())
        h_mask.update(np.r_[i, p0, j].astype("<i4").tobytes())
        m = np.zeros(L, dtype=bool)
        m[p0 + j] = True
        items.append((i, m))

    assert reserve56_matches == len(elig), f"Reserve56 != Strong8 on {len(elig)-reserve56_matches} traces!"
    tot = max(len(elig) * 64, 1)
    stats = {
        "n_eligible_traces": len(elig),
        "n_unique_problems": len({rows[i]["id"] for i, *_ in elig}),
        "total_labels_per_epoch": int(tot),
        "reserve56_equals_strong8_all": True,
        "mask_seed": MASK_SEED,
        "anchor56_sha256": h_anchor.hexdigest()[:16],
        "pos_mask_sha256": h_mask.hexdigest()[:16],
        "random_bin_fallbacks": fallbacks,
        "random_accidental_strong_total": accidental_strong,
        "random_accidental_strong_per_trace": round(accidental_strong / max(len(elig), 1), 3),
        "strong_pct": round(100.0 * n_st / tot, 2),
        "moderate_pct": round(100.0 * n_md / tot, 2),
        "aligned_pct": round(100.0 * n_al / tot, 2),
        "mean_nll": round(nll_sum / tot, 4),
    }
    return items, stats


def train_arm(arm, seed, name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(DATA_DIR))
    items, stats = build_c052_masks(rows, off, tok_lp, arm)
    n_sup = int(sum(int(m.sum()) for _, m in items))

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    accum = 2
    plan = [bt for ep in range(2) for bt in tr.batches(items, rows, 6144, seed + ep)]
    # Handle odd final microbatch cleanly & consistently across all arms (same plan length per archive!)
    total = (len(plan) + accum - 1) // accum
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    t0 = time.time()
    step = 0
    nonfinite = 0
    model.train()
    for k, bt in enumerate(plan):
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
        if not torch.isfinite(loss):
            nonfinite += 1
        div = accum if (k // accum) < (len(plan) // accum) else (len(plan) % accum)
        scaler.scale(loss / div).backward()
        if (k + 1) % accum == 0 or (k + 1) == len(plan):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1

    ad_dir = Path("/kaggle/temp/c052_adapters") / name
    ad_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, ad_dir / "adapter.pt")
    (ad_dir / "train_log.json").write_text(json.dumps({
        "name": name, "archive_id": ARCHIVE_ID, "arm": arm, "seed": seed,
        "mask_stats": stats, "n_supervised_tokens": n_sup, "microbatches": len(plan),
        "steps": step, "nonfinite_losses": nonfinite, "train_s": round(time.time() - t0, 1),
    }, indent=2))


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    ad = torch.load(Path("/kaggle/temp/c052_adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_c052") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain; gc.collect()

    out_dir = Path("/kaggle/working/students"); out_dir.mkdir(parents=True, exist_ok=True)
    probs = B.load_problems(None)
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
        rows.append({
            **p, "output": text, "gen_ids": list(o.outputs[0].token_ids),
            "n_tokens": len(o.outputs[0].token_ids),
            "finish": o.outputs[0].finish_reason, "correct": B.grade(p["answer"], text),
        })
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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[C052 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, orig_roll = paths()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)

    # Stage 1: Generate fresh sampled-only rollouts on GPU 0
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    subprocess.run([sys.executable, __file__, "--gen", str(src), str(orig_roll)], env=env0, check=True)

    # Stage 2: Score failed rollouts with Qwen3-8B using vLLM TP=2 across BOTH T4 GPUs
    env01 = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    subprocess.run([sys.executable, __file__, "--score"], env=env01, check=True)

    # Stage 3: Train & Eval all 6 paired fits (2 concurrent GPUs)
    logd = Path("/kaggle/temp/c052_logs"); logd.mkdir(parents=True, exist_ok=True)
    def one(gpu, seed, arm):
        name = f"c052_arch{ARCHIVE_ID}_{arm}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        err_p = logd / f"{name}.err.log"
        with (logd / f"{name}.log").open("w") as fo, err_p.open("w") as fe:
            p1 = subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name, str(src)], env=env, stdout=fo, stderr=fe)
            if p1.returncode != 0:
                print(f"[{name}] TRAIN FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p1.returncode, p1.args)
            p2 = subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe)
            if p2.returncode != 0:
                print(f"[{name}] EVAL FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p2.returncode, p2.args)
        tlog = json.loads((Path("/kaggle/temp/c052_adapters") / name / "train_log.json").read_text())
        esumm = json.loads((CACHE_DIR / f"{name}.summary.json").read_text())
        return {**tlog, "total_s": round(time.time() - st, 1), "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(JOBS), 2):
            pair = JOBS[i : i + 2]
            futs = [pool.submit(one, gpu, s, arm) for gpu, (s, arm) in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    # Zip all 6 LoRA adapters for C056 external evaluation (preserving disk/file limits)
    with zipfile.ZipFile(f"/kaggle/working/c052_arch{ARCHIVE_ID}_adapters.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for c in completed:
            ap = Path("/kaggle/temp/c052_adapters") / c["name"] / "adapter.pt"
            zf.write(ap, arcname=f"{c['name']}/adapter.pt")

    prov = json.loads((DATA_DIR / "archive_provenance.json").read_text())
    summary = {
        "experiment_id": EXPERIMENT_ID, "archive_id": ARCHIVE_ID, "wall_s": round(time.time() - t0, 1),
        "provenance": prov, "runs": completed,
    }
    Path(f"/kaggle/working/c052_arch{ARCHIVE_ID}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"C052 ARCHIVE {ARCHIVE_ID} COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--gen" in sys.argv:
        stage_generate(sys.argv[2], sys.argv[3])
    elif "--score" in sys.argv:
        stage_score()
    elif "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()

