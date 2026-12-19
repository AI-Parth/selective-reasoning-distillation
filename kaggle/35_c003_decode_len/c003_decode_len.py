"""C003 / E18 Decode-Length Study: 1024 vs 2048 (and conditional 4096) Generated Tokens.

Evaluates 5 matched existing checkpoints with identical prompts and greedy decoding:
  1. e1a_error_32_s0   (E1A short 32-tok span)
  2. e1a_error_256_s0  (E1A long 256-tok span)
  3. e5_sparse_topkl_s0 (E5 global sparse top-NLL)
  4. e5_kl_prop_s0     (E5 disagreement-proportional)
  5. c0mix_r32_e3      (Strongest mixed rank-32 parent)

Benchmarks: MATH-500 L1-3 (238) + GSM8K test (1,319) = 1,557 problems at max_tokens=1024 and 2048
(full independent runs, NOT continuation replay). If any model has >=5 MATH truncations at 2048,
also runs max_tokens=4096 on MATH-500 L1-3.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPERIMENT_ID = "C003_decode_length"
BASE_06B = "Qwen/Qwen3-0.6B"


def find_inputs():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    e5_dir = next(root.rglob("e5_kl_prop_s0")).parent
    e1a_dir = next(root.rglob("error_256_s0")).parent
    return src, e5_dir, e1a_dir


def has_repetition_loop(text):
    tail = text[-400:]
    return bool(re.search(r"(.{15,80})\1{3,}", tail, flags=re.DOTALL))


def eval_model(name, adapter_path, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    ad = torch.load(Path(adapter_path), map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(BASE_06B, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(BASE_06B)
    merged = Path("/kaggle/temp/merged_c003") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain

    work = Path("/kaggle/working")
    out_dir = work / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = B.load_problems(None)
    llm = LLM(model=str(merged), dtype="half", max_model_len=4608, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in probs]

    all_rows = []
    summ = {"model": name, "budgets": {}}

    for budget in (1024, 2048):
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=budget))
        gen_s = time.time() - t0
        by_ds = {}
        for p, o in zip(probs, outs):
            txt = o.outputs[0].text
            rec = {
                "model": name, "max_tokens": budget, "ds": p["ds"], "id": p["id"],
                "gold": p["answer"], "correct": bool(B.grade(p["answer"], txt)),
                "n_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason,
                "truncated": o.outputs[0].finish_reason == "length",
                "repetition_loop": has_repetition_loop(txt),
                "output": txt,
            }
            all_rows.append(rec)
            by_ds.setdefault(p["ds"], []).append(rec)
        summ["budgets"][str(budget)] = {
            "gen_s": round(gen_s, 1),
            "by_ds": {
                ds: {
                    "n": len(rs),
                    "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
                    "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
                    "truncated": sum(r["truncated"] for r in rs),
                    "repetition_loops": sum(r["repetition_loop"] for r in rs),
                }
                for ds, rs in sorted(by_ds.items())
            },
        }
        print(f"[C003] {name} @{budget} ({gen_s:.1f}s): {summ['budgets'][str(budget)]['by_ds']}", flush=True)

    # Conditional 4096 on MATH L1-3 if >= 5 MATH truncations remain at 2048
    math_ds = next(ds for ds in summ["budgets"]["2048"]["by_ds"] if ds != "gsm8k")
    if summ["budgets"]["2048"]["by_ds"][math_ds]["truncated"] >= 5:
        math_idx = [i for i, p in enumerate(probs) if p["ds"] == math_ds]
        m_probs = [probs[i] for i in math_idx]
        m_prompts = [prompts[i] for i in math_idx]
        t0 = time.time()
        outs = llm.generate(m_prompts, SamplingParams(temperature=0.0, max_tokens=4096))
        gen_s = time.time() - t0
        mrs = []
        for p, o in zip(m_probs, outs):
            txt = o.outputs[0].text
            rec = {
                "model": name, "max_tokens": 4096, "ds": p["ds"], "id": p["id"],
                "gold": p["answer"], "correct": bool(B.grade(p["answer"], txt)),
                "n_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason,
                "truncated": o.outputs[0].finish_reason == "length",
                "repetition_loop": has_repetition_loop(txt),
                "output": txt,
            }
            all_rows.append(rec)
            mrs.append(rec)
        summ["budgets"]["4096_math_only"] = {
            "gen_s": round(gen_s, 1),
            "by_ds": {
                math_ds: {
                    "n": len(mrs),
                    "acc": round(sum(r["correct"] for r in mrs) / len(mrs), 4),
                    "mean_tokens": round(sum(r["n_tokens"] for r in mrs) / len(mrs), 1),
                    "truncated": sum(r["truncated"] for r in mrs),
                    "repetition_loops": sum(r["repetition_loop"] for r in mrs),
                }
            },
        }
        print(f"[C003] {name} @4096 MATH ({gen_s:.1f}s): {summ['budgets']['4096_math_only']['by_ds']}", flush=True)

    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    shutil.rmtree(merged, ignore_errors=True)


def run():
    t0 = time.time()
    src, e5_dir, e1a_dir = find_inputs()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(BASE_06B)
    _m = AutoModelForCausalLM.from_pretrained(BASE_06B)
    del _m

    models = [
        ("e1a_error_32_s0", str(e1a_dir / "error_32_s0" / "adapter.pt")),
        ("e1a_error_256_s0", str(e1a_dir / "error_256_s0" / "adapter.pt")),
        ("e5_sparse_topkl_s0", str(e5_dir / "e5_sparse_topkl_s0" / "adapter.pt")),
        ("e5_kl_prop_s0", str(e5_dir / "e5_kl_prop_s0" / "adapter.pt")),
        ("c0mix_r32_e3", str(src / "c0mix_r32_e3" / "adapter.pt")),
    ]

    def worker(gpu, spec):
        name, apath = spec
        logd = Path("/kaggle/temp/c003_logs"); logd.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        with (logd / f"{name}.log").open("w") as fo, (logd / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--eval", name, apath, str(src)],
                           env=env, stdout=fo, stderr=fe, check=True)
        return json.loads((work / "predictions" / f"{name}.summary.json").read_text())

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(models), 2):
            pair = models[i : i + 2]
            futs = [pool.submit(worker, gpu, spec) for gpu, spec in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "c003_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("C003 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        eval_model(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run()
