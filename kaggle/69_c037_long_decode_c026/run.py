"""
C029 — Exact Decoding-Horizon Control (Folder 65)
Generates ONE longest greedy trajectory per prompt at max_tokens=4096 (max_model_len=8192)
on MATH-500 L1-3 (238) and GSM8K test (1,319), saving raw gen_token_ids.
Evaluates exact nested trajectory prefixes at caps = [512, 1024, 2048, 4096]
with identical stopping and grading, eliminating independent-decode drift.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPERIMENT_ID = "c037-69-decode-c026"
MODEL_NAME = "Qwen/Qwen3-0.6B"
CAPS = [512, 1024, 2048, 4096]
MODELS = ["c026_strong_0_s0", "c026_strong_0_s1", "c026_strong_0_s2", "c026_strong_8_s0", "c026_strong_8_s1", "c026_strong_8_s2"]


def eval_one(name, adapter_path, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    work = Path("/kaggle/working")
    ad = torch.load(Path(adapter_path), map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_c029") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain

    probs = B.load_problems(None)
    t0 = time.time()
    llm = LLM(model=str(merged), dtype="half", max_model_len=8192, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4096))
    gen_s = time.time() - t0

    out_dir = work / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p, o in zip(probs, outs):
        ids = list(o.outputs[0].token_ids)
        fin4096 = o.outputs[0].finish_reason
        by_cap = {}
        for cap in CAPS:
            sub_ids = ids[:cap]
            txt = tok.decode(sub_ids, skip_special_tokens=True)
            trunc = (len(ids) > cap) or (len(ids) == cap and fin4096 == "length")
            by_cap[str(cap)] = {
                "correct": bool(B.grade(p["answer"], txt)),
                "truncated": bool(trunc),
                "n_tokens": len(sub_ids),
            }
        rows.append({
            **p, "model": name,
            "finish_4096": fin4096,
            "n_tokens_4096": len(ids),
            "gen_token_ids": ids, "prompt_token_ids": list(o.prompt_token_ids),
            "by_cap": by_cap,
        })

    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summ = {"model": name, "gen_s": round(gen_s, 1), "by_ds_cap": {}}
    for ds in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds]
        summ["by_ds_cap"][ds] = {}
        for cap in CAPS:
            ck = str(cap)
            summ["by_ds_cap"][ds][ck] = {
                "n": len(rs),
                "acc": round(sum(r["by_cap"][ck]["correct"] for r in rs) / len(rs), 4),
                "truncated": sum(r["by_cap"][ck]["truncated"] for r in rs),
                "mean_tokens": round(sum(r["by_cap"][ck]["n_tokens"] for r in rs) / len(rs), 1),
            }
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[C029] {name} ({gen_s:.1f}s): {json.dumps(summ['by_ds_cap'])}", flush=True)


def run():
    t0 = time.time()
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME); del _m

    specs = [(name, str(next(root.rglob(f"{name}/adapter.pt")))) for name in MODELS]

    def worker(gpu, spec):
        name, apath = spec
        logd = work / "c029_logs"; logd.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        with (logd / f"{name}.log").open("w") as fo, (logd / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--eval", name, apath, str(src)], env=env, stdout=fo, stderr=fe, check=True)
        return json.loads((work / "predictions" / f"{name}.summary.json").read_text())

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(specs), 2):
            pair = specs[i : i + 2]
            futs = [pool.submit(worker, gpu, sp) for gpu, sp in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "c029_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("C029 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        eval_one(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run()
