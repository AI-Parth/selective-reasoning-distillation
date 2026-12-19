"""E8 Generalization & Robustness on Unseen Mathematical Reasoning Benchmarks.

Evaluates 6 models across 4 benchmarks (established + separately reported verified perturbations):
  Models:
    1. base_qwen06b   : Base Qwen3-0.6B
    2. c0_all         : Dense GSM8K on-policy distilled Qwen3-0.6B (rank-8)
    3. c0mix_r32_e3   : Dense mixed GSM8K+MATH distilled Qwen3-0.6B (rank-32)
    4. e5_fixed_64_s0 : Fixed 64-tok error-window distilled Qwen3-0.6B (4.5% budget, rank-8)
    5. e5_kl_prop_s0  : Proposed KL-proportional adaptive distilled Qwen3-0.6B (4.5% budget, rank-8)
    6. ref_qwen17b    : Larger model reference Qwen3-1.7B (FP16)

  Benchmarks:
    1. math500_full   : HuggingFaceH4/MATH-500 (500 problems, levels 1-5; also reports L1-3 vs L4-5)
    2. svamp          : ChilleD/SVAMP test split (300 problems)
    3. asdiv          : EleutherAI/asdiv validation/test (numeric-answer problems)
    4. gsm_numperturb : 200 independently verified parametric numerical perturbations (reported separately)
"""
import hashlib
import json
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

EXPERIMENT_ID = "E8_robustness"
BASE_06B = "Qwen/Qwen3-0.6B"
REF_17B = "Qwen/Qwen3-1.7B"


def find_inputs():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    e5_dir = next(root.rglob("e5_kl_prop_s0")).parent
    e1a_dir = next(root.rglob("error_256_s0")).parent
    return src, e5_dir, e1a_dir


def build_verified_perturbations(n=200, seed=42):
    """Deterministically generate 200 multi-step arithmetic word problems with exact Python-verified answers."""
    rng = random.Random(seed)
    names = ["Alice", "Ben", "Clara", "David", "Elena", "Frank", "Grace", "Henry", "Iris", "Jack"]
    items = ["notebooks", "apples", "markers", "books", "pencils", "stickers", "bottles", "tickets"]
    probs = []
    for i in range(n):
        t = i % 5
        nm = names[i % len(names)]
        it = items[(i * 3) % len(items)]
        if t == 0:
            a, b, c = rng.randint(12, 48), rng.randint(3, 9), rng.randint(5, 30)
            ans = a * b - c
            q = f"{nm} buys {b} packs of {it}, with {a} {it} in each pack. After giving away {c} {it}, how many {it} does {nm} have left?"
        elif t == 1:
            p1, p2, k1, k2 = rng.randint(4, 19), rng.randint(3, 15), rng.randint(2, 8), rng.randint(2, 7)
            ans = p1 * k1 + p2 * k2
            q = f"A store sells small {it} for ${p1} each and large {it} for ${p2} each. {nm} buys {k1} small {it} and {k2} large {it}. How many dollars does {nm} spend in total?"
        elif t == 2:
            d = rng.randint(3, 9)
            q_val = rng.randint(6, 25)
            total = d * q_val
            extra = rng.randint(4, 20)
            ans = q_val + extra
            q = f"{nm} has {total} {it} and divides them equally into {d} boxes. Then {nm} adds {extra} more {it} to the first box. How many {it} are in the first box now?"
        elif t == 3:
            rate = rng.randint(15, 65)
            h1, h2 = rng.randint(2, 6), rng.randint(1, 5)
            bonus = rng.randint(10, 50)
            ans = rate * (h1 + h2) + bonus
            q = f"{nm} earns ${rate} per hour. {nm} works {h1} hours on Monday and {h2} hours on Tuesday, plus receives a ${bonus} bonus. What are {nm}'s total earnings in dollars?"
        else:
            start = rng.randint(40, 150)
            pct_idx = rng.choice([10, 20, 25, 50])
            # Ensure exact integer percentage
            mult = 100 // math_gcd(100, pct_idx)
            start = ((start + mult - 1) // mult) * mult
            add = rng.randint(7, 35)
            ans = start - (start * pct_idx // 100) + add
            q = f"{nm} starts with {start} {it}, sells {pct_idx}% of them, and then buys {add} more {it}. How many {it} does {nm} have now?"
        probs.append({
            "ds": "gsm_numperturb",
            "id": f"gsm_numperturb_{i:04d}",
            "question": q,
            "answer": str(ans),
            "level": None,
            "established": False,
        })
    return probs


def math_gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def parse_asdiv_answer(raw):
    s = str(raw).strip()
    # ASDiv answers look like "9 (apples)" or "12.5 (miles)" or "3/4"
    m = re.match(r"^\s*([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", s)
    if not m:
        return None
    val = m.group(1).replace(",", "")
    return val


def load_all_benchmarks():
    from datasets import load_dataset
    probs = []

    # 1. Full MATH-500 (all levels 1-5)
    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    for i, r in enumerate(ds_math):
        probs.append({
            "ds": "math500_full",
            "id": f"math500_{i:04d}",
            "question": r["problem"],
            "answer": str(r["answer"]),
            "level": int(r["level"]),
            "established": True,
        })

    # 2. SVAMP (test split, 300 problems)
    ds_svamp = load_dataset("ChilleD/SVAMP", split="test")
    for i, r in enumerate(ds_svamp):
        q = (str(r["Body"]).strip() + " " + str(r["Question"]).strip()).strip()
        ans = str(r["Answer"]).strip()
        if ans.endswith(".0"):
            ans = ans[:-2]
        probs.append({
            "ds": "svamp",
            "id": f"svamp_{i:04d}",
            "question": q,
            "answer": ans,
            "level": None,
            "established": True,
        })

    # 3. ASDiv (EleutherAI/asdiv validation split, numeric answers)
    try:
        ds_asdiv = load_dataset("EleutherAI/asdiv", split="validation")
        kept = 0
        for i, r in enumerate(ds_asdiv):
            ans = parse_asdiv_answer(r["answer"])
            if ans is None:
                continue
            q = (str(r["body"]).strip() + " " + str(r["question"]).strip()).strip()
            probs.append({
                "ds": "asdiv",
                "id": f"asdiv_{kept:04d}",
                "question": q,
                "answer": ans,
                "level": None,
                "established": True,
            })
            kept += 1
    except Exception as e:
        print(f"[WARN] Could not load EleutherAI/asdiv: {e}", flush=True)

    # 4. Separately reported verified numerical perturbations
    probs.extend(build_verified_perturbations(200, seed=42))

    # Overlap / contamination check against GSM8K train questions
    try:
        gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
        tr_norm = {re.sub(r"\W+", " ", r["question"].lower()).strip() for r in gsm_tr}
        overlap = {}
        for ds in sorted({p["ds"] for p in probs}):
            ps = [p for p in probs if p["ds"] == ds]
            ov = sum(re.sub(r"\W+", " ", p["question"].lower()).strip() in tr_norm for p in ps)
            overlap[ds] = {"n": len(ps), "exact_gsm8k_train_overlap": ov}
    except Exception as e:
        overlap = {"error": str(e)}

    return probs, overlap


def eval_one(name, kind, adapter_path, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    work = Path("/kaggle/working")
    probs = json.loads((work / "benchmarks.json").read_text(encoding="utf-8"))

    merged = None
    if kind == "base":
        model_path = adapter_path
    else:
        ad = torch.load(Path(adapter_path), map_location="cpu")
        model = AutoModelForCausalLM.from_pretrained(BASE_06B, dtype=torch.float32)
        SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
        model.load_state_dict(ad["state"], strict=False)
        sd = SL.merge_to_plain(model)
        plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
        plain.load_state_dict(sd, strict=False)
        plain.tie_weights()
        tok = AutoTokenizer.from_pretrained(BASE_06B)
        merged = Path("/kaggle/temp/merged_e8") / name
        plain.to(torch.float16).save_pretrained(merged)
        tok.save_pretrained(merged)
        del model, plain
        model_path = str(merged)

    t0 = time.time()
    llm = LLM(model=model_path, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    gen_s = time.time() - t0

    out_dir = work / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        rows.append({
            "experiment_id": EXPERIMENT_ID,
            "run_id": name,
            "model_name": name,
            "dataset": p["ds"],
            "problem_id": p["id"],
            "level": p["level"],
            "established": p["established"],
            "gold_answer": p["answer"],
            "output": text,
            "correct": bool(B.grade(p["answer"], text)),
            "generated_token_count": len(o.outputs[0].token_ids),
            "finish_reason": o.outputs[0].finish_reason,
            "truncated": o.outputs[0].finish_reason == "length",
        })
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_ds = {}
    for ds in sorted({r["dataset"] for r in rows}):
        rs = [r for r in rows if r["dataset"] == ds]
        by_ds[ds] = {
            "n": len(rs),
            "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["generated_token_count"] for r in rs) / len(rs), 1),
            "truncated": sum(r["truncated"] for r in rs),
        }
        if ds == "math500_full":
            for label, lvls in [("math500_L1_3", {1, 2, 3}), ("math500_L4_5", {4, 5})]:
                sub = [r for r in rs if r["level"] in lvls]
                by_ds[label] = {
                    "n": len(sub),
                    "acc": round(sum(r["correct"] for r in sub) / len(sub), 4),
                    "mean_tokens": round(sum(r["generated_token_count"] for r in sub) / len(sub), 1),
                    "truncated": sum(r["truncated"] for r in sub),
                }

    summ = {"model": name, "gen_s": round(gen_s, 1), "by_ds": by_ds}
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    if merged is not None:
        shutil.rmtree(merged, ignore_errors=True)
    print(f"[E8] {name} ({gen_s:.1f}s): {by_ds}", flush=True)


def run():
    t0 = time.time()
    src, e5_dir, e1a_dir = find_inputs()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    for m in (BASE_06B, REF_17B):
        AutoTokenizer.from_pretrained(m)
        _m = AutoModelForCausalLM.from_pretrained(m)
        del _m

    probs, overlap = load_all_benchmarks()
    (work / "benchmarks.json").write_text(json.dumps(probs, ensure_ascii=False), encoding="utf-8")
    (work / "contamination_check.json").write_text(json.dumps(overlap, indent=2), encoding="utf-8")
    print(f"[E8] Loaded {len(probs)} total problems; overlap={overlap}", flush=True)

    models = [
        ("base_qwen06b", "base", BASE_06B),
        ("c0_all", "adapter", str(src / "c0_all" / "adapter.pt")),
        ("c0mix_r32_e3", "adapter", str(src / "c0mix_r32_e3" / "adapter.pt")),
        ("e1a_error_32_s0", "adapter", str(e1a_dir / "error_32_s0" / "adapter.pt")),
        ("e1a_error_256_s0", "adapter", str(e1a_dir / "error_256_s0" / "adapter.pt")),
        ("e5_fixed_64_s0", "adapter", str(e5_dir / "e5_fixed_64_s0" / "adapter.pt")),
        ("e5_kl_prop_s0", "adapter", str(e5_dir / "e5_kl_prop_s0" / "adapter.pt")),
        ("e5_sparse_topkl_s0", "adapter", str(e5_dir / "e5_sparse_topkl_s0" / "adapter.pt")),
        ("ref_qwen17b", "base", REF_17B),
    ]

    def worker(gpu, spec):
        name, kind, apath = spec
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        logd = Path("/kaggle/temp/e8_logs"); logd.mkdir(parents=True, exist_ok=True)
        with (logd / f"{name}.log").open("w") as fo, (logd / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--eval", name, kind, apath, str(src)],
                           env=env, stdout=fo, stderr=fe, check=True)
        return json.loads((work / "predictions" / f"{name}.summary.json").read_text())

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(models), 2):
            pair = models[i : i + 2]
            futs = [pool.submit(worker, gpu, spec) for gpu, spec in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "wall_s": round(time.time() - t0, 1),
        "contamination_check": overlap,
        "runs": completed,
    }
    (work / "e8_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("E8 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        eval_one(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        run()
