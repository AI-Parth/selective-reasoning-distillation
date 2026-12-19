"""Day 1 baselines: Qwen3 0.6B / 1.7B / 1.7B-4bit / 4B / 8B on GSM8K test + MATH-500 (levels 1-3).

Runs on Kaggle "GPU T4 x2". Each model runs in its own subprocess so vLLM frees GPU memory cleanly.
Single-GPU models run two at a time (one per T4); the 8B runs alone, split across both T4s.

MODE = "smoke" -> 8 problems per dataset, short generations: checks every code path cheaply.
MODE = "full":  all problems.
Outputs go to /kaggle/working/results (per-sample jsonl, per-model log, summary.json).
"""
import json
import os
import subprocess
import sys
import time

MODE = "full"

OUT = "/kaggle/working/results"
INSTR = "\n\nSolve the problem step by step. Put the final answer in \\boxed{}."

# name -> (hf_id, tensor_parallel, quantization)
MODELS = {
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", 1, None),
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", 1, None),
    "qwen3-1.7b-bnb4": ("Qwen/Qwen3-1.7B", 1, "bitsandbytes"),
    "qwen3-4b": ("Qwen/Qwen3-4B", 1, None),
    "qwen3-8b": ("Qwen/Qwen3-8B", 2, None),
}
# Waves: models in a wave run concurrently, each on its own GPU(s).
WAVES = [
    [("qwen3-0.6b", "0"), ("qwen3-1.7b", "1")],
    [("qwen3-4b", "0"), ("qwen3-1.7b-bnb4", "1")],
    [("qwen3-8b", "0,1")],
]


def load_problems(n_per_ds):
    from datasets import load_dataset

    probs = []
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
    for part in (gs, ms):
        probs += part[:n_per_ds] if n_per_ds else part
    return probs


def grade(gold, text):
    from math_verify import parse, verify

    try:
        g = parse("$" + gold + "$")
        p = parse(text)
        return bool(p) and bool(verify(g, p))
    except Exception:
        return False


def worker(name):
    hf_id, tp, quant = MODELS[name]
    from vllm import LLM, SamplingParams

    smoke = MODE == "smoke"
    probs = load_problems(8 if smoke else None)
    t0 = time.time()
    llm = LLM(
        model=hf_id,
        dtype="half",  # T4 has no bf16
        tensor_parallel_size=tp,
        quantization=quant,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        seed=0,
        enforce_eager=smoke,  # skip CUDA-graph capture in smoke mode
    )
    load_s = time.time() - t0
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": p["question"] + INSTR}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        for p in probs
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=256 if smoke else 1024)
    t1 = time.time()
    outs = llm.generate(prompts, sp)
    gen_s = time.time() - t1

    rows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        rows.append({**p, "output": text, "n_tokens": len(o.outputs[0].token_ids),
                     "finish": o.outputs[0].finish_reason, "correct": grade(p["answer"], text)})
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summ = {"model": name, "hf_id": hf_id, "tp": tp, "quant": quant, "mode": MODE,
            "load_s": round(load_s, 1), "gen_s": round(gen_s, 1),
            "total_out_tokens": sum(r["n_tokens"] for r in rows), "by_ds": {}}
    for ds in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds]
        summ["by_ds"][ds] = {
            "n": len(rs),
            "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "truncated": sum(r["finish"] == "length" for r in rs),
        }
    with open(f"{OUT}/{name}.summary.json", "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2), flush=True)


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    sh("nvidia-smi")
    sh(f"{sys.executable} -m pip install -q vllm bitsandbytes 'math-verify[antlr4_13_2]' 2>&1 | tail -5")
    sh(f"{sys.executable} -c \"import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)\"")
    print(f"install took {time.time() - t0:.0f}s", flush=True)

    script = os.path.abspath(sys.argv[0])
    status = {}
    for wave in WAVES:
        procs = []
        for name, gpus in wave:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, TOKENIZERS_PARALLELISM="false")
            log = open(f"{OUT}/{name}.log", "w")
            print(f"[start] {name} on GPU {gpus}", flush=True)
            procs.append((name, time.time(),
                          subprocess.Popen([sys.executable, script, "--worker", name],
                                           env=env, stdout=log, stderr=subprocess.STDOUT)))
        for name, ts, p in procs:
            rc = p.wait()
            status[name] = {"returncode": rc, "wall_s": round(time.time() - ts, 1)}
            print(f"[done] {name} rc={rc} in {status[name]['wall_s']}s", flush=True)
            if rc != 0:
                sh(f"tail -40 {OUT}/{name}.log")

    summary = {"mode": MODE, "status": status, "models": {}}
    for name in MODELS:
        path = f"{OUT}/{name}.summary.json"
        if os.path.exists(path):
            summary["models"][name] = json.load(open(path))
    summary["total_wall_s"] = round(time.time() - t0, 1)
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== RESULTS ===")
    for name, s in summary["models"].items():
        for ds, d in s["by_ds"].items():
            print(f"{name:18s} {ds:14s} acc={d['acc']:.3f} n={d['n']} "
                  f"tok={d['mean_tokens']} trunc={d['truncated']}")
    print(f"total wall: {summary['total_wall_s']}s")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        main()
