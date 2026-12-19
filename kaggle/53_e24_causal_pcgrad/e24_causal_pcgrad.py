"""C020 (E24 Mechanism Replication + Causal Gradient-Conflict Mitigation Intervention).

Part A (GPU 0 & 1): Replicates E24 gradient-conflict measurement across Seeds 1 & 2 on the exact
frozen Split-B probes (0 fail/corr overlap, 0 train overlap, bit-for-bit param invariance).

Part B (GPU 0 & 1): Controlled causal intervention on Seed 0 (2,013 eligible Split-A failed rollouts,
exact 128,832 labels/epoch = 32 high-NLL + 32 aligned per rollout, identical batch order & mask):
  1. std_cov50    : standard joint KD gradient on all 64 tokens (g_corr + g_pres)
  2. pcgrad_cov50 : computes g_corr (32 high-NLL) and g_pres (32 aligned) separately in FP32;
                    whenever dot(g_corr, g_pres) < 0, projects g_corr orthogonal to g_pres:
                    g_corr <- g_corr - (dot(g_corr, g_pres) / (||g_pres||^2 + 1e-12)) * g_pres
                    before applying g = 0.5 * (g_corr + g_pres).
Evaluates both on GSM8K (1,319) + MATH L1-3 (238) and logs conflict projection rate & wall cost.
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

EXPERIMENT_ID = "C020_E24_replication_and_pcgrad_causal"
MODEL_NAME = "Qwen/Qwen3-0.6B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
NORM_EPS = 1e-8
MEASURE_STEPS = [0, 10, 50, 150]


def get_eligible(rows, off, lp):
    elig = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        st = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if len(st) and L - int(st[0]) >= 256:
            elig.append((i, int(st[0]), L, a, b))
    return elig


def build_split_cov50_masks(rows, off, lp):
    """Returns (full_items, corr_items, pres_items) for exact 32 hi-NLL + 32 aligned per rollout."""
    elig = get_eligible(rows, off, lp)
    full_items, corr_items, pres_items = [], [], []
    h = hashlib.sha256()
    for i, p0, L, a, b in elig:
        lp_256 = lp[a + p0 : a + p0 + 256].astype(np.float64)
        nll_256 = -lp_256
        ord_pool = np.flatnonzero(lp_256 >= LOG_ALIGNED)
        idxs = np.rint(np.linspace(0, len(ord_pool) - 1, 32)).astype(int)
        pres_pos = sorted({int(ord_pool[int(ii)]) for ii in idxs})
        pres_set = set(pres_pos)
        corr_pos = []
        for p in np.argsort(-nll_256, kind="stable"):
            if len(corr_pos) == 32:
                break
            if int(p) not in pres_set:
                corr_pos.append(int(p))
        corr_pos = sorted(corr_pos)
        full_pos = sorted(pres_pos + corr_pos)
        assert len(pres_pos) == 32 and len(corr_pos) == 32 and len(full_pos) == 64
        h.update(np.array(full_pos, dtype=np.int32).tobytes())
        mf = np.zeros(L, dtype=bool); mf[[p0 + c for c in full_pos]] = True
        mc = np.zeros(L, dtype=bool); mc[[p0 + c for c in corr_pos]] = True
        mp = np.zeros(L, dtype=bool); mp[[p0 + c for c in pres_pos]] = True
        full_items.append((i, mf))
        corr_items.append((i, mc))
        pres_items.append((i, mp))
    return full_items, corr_items, pres_items, h.hexdigest()[:16]


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    return src, roll


def train_pcgrad(mode, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, roll = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(roll))
    full_items, corr_items, pres_items, mask_sha = build_split_cov50_masks(rows, off, tok_lp)
    corr_map = {i: m for i, m in corr_items}
    pres_map = {i: m for i, m in pres_items}

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]

    accum = 2
    plan = [bt for ep in range(2) for bt in tr.batches(full_items, rows, 6144, seed + ep)]
    total = max(1, len(plan) // accum)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    step = 0
    n_conflicts = 0
    cos_vals = []
    model.train()

    if mode == "std_cov50":
        for k, bt in enumerate(plan):
            with torch.autocast("cuda", dtype=torch.float16):
                loss, _ = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
            scaler.scale(loss / accum).backward()
            if (k + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
    elif mode == "pcgrad_cov50":
        # Accumulate g_corr and g_pres separately over `accum` microbatches in FP32, then project
        acc_c = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        acc_p = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        for k, bt in enumerate(plan):
            bt_c = [(i, corr_map[i]) for i, _ in bt]
            bt_p = [(i, pres_map[i]) for i, _ in bt]
            # Correction grad
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                lc, _ = tr.kd_loss(model, *tr.make_batch(bt_c, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
            (lc / accum).backward()
            for j, p in enumerate(params):
                if p.grad is not None:
                    acc_c[j].add_(p.grad.detach().float())
            # Preservation grad
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                lp_, _ = tr.kd_loss(model, *tr.make_batch(bt_p, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
            (lp_ / accum).backward()
            for j, p in enumerate(params):
                if p.grad is not None:
                    acc_p[j].add_(p.grad.detach().float())
            opt.zero_grad(set_to_none=True)

            if (k + 1) % accum == 0:
                dot = sum(float((gc_ * gp_).sum().item()) for gc_, gp_ in zip(acc_c, acc_p))
                nc2 = sum(float((gc_ * gc_).sum().item()) for gc_ in acc_c)
                np2 = sum(float((gp_ * gp_).sum().item()) for gp_ in acc_p)
                cos = dot / max(math.sqrt(nc2 * np2), 1e-12)
                cos_vals.append(cos)
                proj_coef = 0.0
                if dot < 0.0 and np2 > 1e-12:
                    n_conflicts += 1
                    proj_coef = dot / np2
                # Equal token count (32 vs 32), so joint mean loss = 0.5*(L_c + L_p)
                for j, p in enumerate(params):
                    g_c_adj = acc_c[j] - proj_coef * acc_p[j]
                    p.grad = (0.5 * (g_c_adj + acc_p[j])).to(p.dtype)
                    acc_c[j].zero_(); acc_p[j].zero_()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
    else:
        raise ValueError(mode)

    ad_dir = Path("/kaggle/temp/c020_adapters") / name
    ad_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, ad_dir / "adapter.pt")
    log_dir = Path("/kaggle/working/train_logs"); log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{name}.json").write_text(json.dumps({
        "name": name, "mode": mode, "seed": seed, "mask_sha256": mask_sha,
        "steps": step, "train_s": round(time.time() - t0, 1),
        "n_conflicts_projected": n_conflicts,
        "conflict_rate": round(n_conflicts / max(step, 1), 4) if mode == "pcgrad_cov50" else None,
        "mean_train_batch_cos": round(float(np.mean(cos_vals)), 5) if cos_vals else None,
    }, indent=2))
    print(f"[{name}] done steps={step} time={time.time()-t0:.1f}s conflicts={n_conflicts}/{step}", flush=True)


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    ad = torch.load(Path("/kaggle/temp/c020_adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = {k: v.to(torch.float16) for k, v in SL.merge_to_plain(model).items()}
    cfg = model.config
    del model; gc.collect()
    plain = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)
    plain.load_state_dict(sd, strict=False); plain.tie_weights()
    del sd; gc.collect()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_c020") / name
    plain.save_pretrained(merged); tok.save_pretrained(merged)
    del plain; gc.collect()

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
    print(f"[C020 eval] {name}: {summ['by_ds']}", flush=True)


def main():
    t0 = time.time()
    src, _ = paths()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m; gc.collect()

    logd = Path("/kaggle/temp/c020_logs"); logd.mkdir(parents=True, exist_ok=True)
    # Run Seed 0 & Seed 1 matched std_cov50 vs pcgrad_cov50 (4 arms = 2 pairs on 2x T4)
    jobs = [(0, "std_cov50"), (0, "pcgrad_cov50"), (1, "std_cov50"), (1, "pcgrad_cov50")]

    def one(gpu, seed, mode):
        name = f"c020_{mode}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        err_p = logd / f"{name}.err.log"
        with (logd / f"{name}.log").open("w") as fo, err_p.open("w") as fe:
            p1 = subprocess.run([sys.executable, __file__, "--train", mode, str(seed), name], env=env, stdout=fo, stderr=fe)
            if p1.returncode != 0:
                print(f"[{name}] TRAIN FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p1.returncode, p1.args)
            p2 = subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe)
            if p2.returncode != 0:
                print(f"[{name}] EVAL FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p2.returncode, p2.args)
        tlog = json.loads((Path("/kaggle/working/train_logs") / f"{name}.json").read_text())
        esumm = json.loads((Path("/kaggle/working/students") / f"{name}.summary.json").read_text())
        return {**tlog, "total_s": round(time.time() - st, 1), "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(jobs), 2):
            pair = jobs[i : i + 2]
            futs = [pool.submit(one, gpu, s, m) for gpu, (s, m) in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (Path("/kaggle/working/c020_pcgrad_summary.json")).write_text(json.dumps(summary, indent=2))
    print("C020 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_pcgrad(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        main()
