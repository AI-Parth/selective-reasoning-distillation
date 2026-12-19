"""C017 (E25 Multi-Seed): Qwen3-1.7B -> Qwen3-8B Coverage Generalization (Parameterized Batch Runner).

Runs specified (seed, arm) pairs on the verified 1,073 eligible Split-A failed Qwen3-1.7B rollouts
(68,672 labels/epoch, 0 shortages), training 2 arms in parallel on 2x T4 and evaluating sequentially
on GPU 0 with FP16 merge (avoiding 30GB container RAM OOM). Evaluates GSM8K (1,319), MATH L1-3 (238),
and untouched SVAMP (300).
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

EXPERIMENT_ID = "C017_E25_qwen3_1_7b_multiseed"
MODEL_NAME = "Qwen/Qwen3-1.7B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
ARM_ORD_COUNT = {"cov_0pct": 0, "cov_25pct": 16, "cov_50pct": 32}

# Default jobs for s1 kernel; overridden in s2 kernel
JOBS = [
    (0, "cov_25pct"),
    (2, "cov_0pct"),
    (2, "cov_25pct"),
    (2, "cov_50pct"),
]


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
    realized_al = 0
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
        realized_al += int((lp_256[chosen] >= LOG_ALIGNED).sum())
        h.update(np.array(chosen, dtype=np.int32).tobytes())
        mask = np.zeros(L, dtype=bool)
        mask[[p0 + c for c in chosen]] = True
        out.append((i, mask))
    tot = len(elig) * 64
    return out, shortages, h.hexdigest()[:16], round(100.0 * realized_al / max(tot, 1), 2)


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
    items, sh, mask_sha, real_al_pct = build_coverage_masks(rows, off, tok_lp, arm)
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
        "name": name, "arm": arm, "model": MODEL_NAME, "seed": seed, "n_train_items": len(items),
        "shortages": sh, "mask_sha256": mask_sha, "realized_aligned_pct": real_al_pct,
        "n_supervised_tokens": n_sup, "steps": step, "train_s": round(time.time() - t0, 1),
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
    del model; gc.collect()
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
    del _m; gc.collect()

    logd = Path("/kaggle/temp/e25_logs"); logd.mkdir(parents=True, exist_ok=True)

    def train_one(gpu, seed, arm):
        name = f"e25_q17b_{arm}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        err_p = logd / f"{name}_tr.err.log"
        with (logd / f"{name}_tr.log").open("w") as fo, err_p.open("w") as fe:
            p = subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name], env=env, stdout=fo, stderr=fe)
        if p.returncode != 0:
            print(f"[{name}] TRAIN FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
            raise subprocess.CalledProcessError(p.returncode, p.args)
        return name, seed, arm

    trained = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(JOBS), 2):
            pair = JOBS[i : i + 2]
            futs = [pool.submit(train_one, gpu, s, arm) for gpu, (s, arm) in enumerate(pair)]
            trained.extend(f.result() for f in futs)

    completed = []
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    for name, seed, arm in trained:
        st = time.time()
        err_p = logd / f"{name}_ev.err.log"
        with (logd / f"{name}_ev.log").open("w") as fo, err_p.open("w") as fe:
            p = subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env0, stdout=fo, stderr=fe)
        if p.returncode != 0:
            print(f"[{name}] EVAL FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
            raise subprocess.CalledProcessError(p.returncode, p.args)
        tlog = json.loads((work / "adapters" / name / "train_log.json").read_text())
        esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
        completed.append({
            "name": name, "seed": seed, "arm": arm, "train_s": tlog["train_s"],
            "eval_s": round(time.time() - st, 1), "tokens": tlog["n_supervised_tokens"],
            "mask_sha256": tlog["mask_sha256"], "realized_aligned_pct": tlog["realized_aligned_pct"],
            "by_ds": esumm["by_ds"],
        })

    summary = {"experiment_id": EXPERIMENT_ID, "model": MODEL_NAME, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "e25_q17b_ms_summary.json").write_text(json.dumps(summary, indent=2))
    print("E25 Q17B MS COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
