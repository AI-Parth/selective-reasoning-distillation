"""C045 — Controlled 2x2 Factorial Composition Study (Qwen3-0.6B -> 8B, 3 Seeds).

Pre-registered Alt-5 Grid (frozen from pre-training availability audit: 1,421 / 2,013 = 70.6% eligible):
  Common feasible cohort: L - p0 >= 256, Strong >= 10, Moderate >= 18, Aligned >= 52 (0 shortages).
  Total supervised labels/trace: 64 (90,944 labels/epoch, 2 epochs, r=8 LoRA).
  Arms (Moderate fills remainder 64 - S - A):
    - F1_s4_a42_m18:  4 Strong, 42 Aligned, 18 Moderate
    - F2_s4_a52_m8:   4 Strong, 52 Aligned,  8 Moderate
    - F3_s10_a42_m12: 10 Strong, 42 Aligned, 12 Moderate
    - F4_s10_a52_m2:  10 Strong, 52 Aligned,  2 Moderate
Runs all 3 seeds (0, 1, 2) = 12 models on 2x T4 and evaluates full GSM8K (1,319) + MATH L1-3 (238).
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "c045-75-factorial-3seed"
MODEL_NAME = "Qwen/Qwen3-0.6B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
CACHE_DIR = Path("/kaggle/temp/c045_cache")

ARM_SPEC = {
    "F1_s4_a42_m18": (4, 42, 18),
    "F2_s4_a52_m8": (4, 52, 8),
    "F3_s10_a42_m12": (10, 42, 12),
    "F4_s10_a52_m2": (10, 52, 2),
}

JOBS = [(s, arm) for s in (0, 1, 2) for arm in ARM_SPEC.keys()]


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    return src, roll


def get_common_eligible(rows, off, lp):
    elig = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        s_all = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(s_all) or L - int(s_all[0]) < 256:
            continue
        p0 = int(s_all[0])
        x = lp[a + p0 : a + p0 + 256]
        if int((x < LOG_STRONG).sum()) >= 10 and int(((x >= LOG_STRONG) & (x < LOG_ALIGNED)).sum()) >= 18 and int((x >= LOG_ALIGNED).sum()) >= 52:
            elig.append((i, p0, L, a, b))
    return elig


def build_masks(rows, off, lp, arm, elig):
    n_s, n_a, n_m = ARM_SPEC[arm]
    assert n_s + n_a + n_m == 64
    items, metrics = [], []
    digest = hashlib.sha256()
    for i, p0, L, a, b in elig:
        x = lp[a + p0 : a + p0 + 256].astype(np.float64)
        st = np.flatnonzero(x < LOG_STRONG)
        md = np.flatnonzero((x >= LOG_STRONG) & (x < LOG_ALIGNED))
        al = np.flatnonzero(x >= LOG_ALIGNED)

        # Deterministic selection: top-n_s strongest, uniform-n_a aligned, top-n_m highest-NLL moderate
        st_pick = st[np.argsort(x[st], kind="stable")[:n_s]]
        al_pick = al[np.rint(np.linspace(0, len(al) - 1, n_a)).astype(int)]
        md_pick = md[np.argsort(x[md], kind="stable")[:n_m]]
        j = np.sort(np.concatenate([st_pick, al_pick, md_pick])).astype(int)
        assert len(j) == 64 and len(set(j.tolist())) == 64

        m = np.zeros(L, dtype=bool)
        m[p0 + j] = True
        items.append((i, m))
        digest.update(np.r_[i, p0, j].astype("<i4").tobytes())
        metrics.append([
            float(-x[j].mean()),
            int((x[j] < LOG_STRONG).sum()),
            int(((x[j] >= LOG_STRONG) & (x[j] < LOG_ALIGNED)).sum()),
            int((x[j] >= LOG_ALIGNED).sum()),
        ])
    arr = np.mean(metrics, axis=0).tolist()
    stats = {
        "n_traces": len(elig), "mean_nll": round(arr[0], 4),
        "strong": round(arr[1], 2), "moderate": round(arr[2], 2), "aligned": round(arr[3], 2),
    }
    return items, digest.hexdigest()[:16], stats


def train_arm(arm, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, roll = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(roll))
    elig = get_common_eligible(rows, off, tok_lp)
    items, pos_sha, stats = build_masks(rows, off, tok_lp, arm, elig)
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
    total = max(1, len(plan) // accum)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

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

    ad_dir = Path("/kaggle/temp/c045_adapters") / name
    ad_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, ad_dir / "adapter.pt")
    (ad_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "seed": seed, "n_train_items": len(items),
        "pos_mask_sha256": pos_sha, "mask_stats": stats,
        "n_supervised_tokens": n_sup, "steps": step, "train_s": round(time.time() - t0, 1),
    }, indent=2))


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    ad = torch.load(Path("/kaggle/temp/c045_adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_c045") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain; gc.collect()

    out_dir = Path("/kaggle/working/students")
    out_dir.mkdir(parents=True, exist_ok=True)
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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[C045 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, _ = paths()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME); del _m; gc.collect()

    logd = Path("/kaggle/temp/c045_logs"); logd.mkdir(parents=True, exist_ok=True)
    def one(gpu, seed, arm):
        name = f"c045_{arm}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        err_p = logd / f"{name}.err.log"
        with (logd / f"{name}.log").open("w") as fo, err_p.open("w") as fe:
            p1 = subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name], env=env, stdout=fo, stderr=fe)
            if p1.returncode != 0:
                print(f"[{name}] TRAIN FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p1.returncode, p1.args)
            p2 = subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe)
            if p2.returncode != 0:
                print(f"[{name}] EVAL FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p2.returncode, p2.args)
        tlog = json.loads((Path("/kaggle/temp/c045_adapters") / name / "train_log.json").read_text())
        esumm = json.loads((CACHE_DIR / f"{name}.summary.json").read_text())
        return {**tlog, "total_s": round(time.time() - st, 1), "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(JOBS), 2):
            pair = JOBS[i : i + 2]
            futs = [pool.submit(one, gpu, s, arm) for gpu, (s, arm) in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (Path("/kaggle/working/c045_factorial_summary.json")).write_text(json.dumps(summary, indent=2))
    print("C045 FACTORIAL COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
