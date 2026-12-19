"""Day 3: evaluate Family-C students (tiny trained modules on Qwen3-0.6B) with vLLM, same protocol as 01_baselines.

Input dataset parthasati/small-model-students (uploaded from local): students_lib.py, baselines.py, <name>/adapter.pt
Each adapter is merged into plain Qwen3 weights (loop students become a deeper standard Qwen3: the looped layers are
materialised as extra layers, so vLLM serves them unchanged) and evaluated greedy, 1024 tokens, GSM8K test +
MATH-500 L1-3, Math-Verify grading. 'roles' students need per-line routing and are evaluated locally with HF instead.
Also re-evaluates the untouched base model as a protocol check (must match 01_baselines' qwen3-0.6b).

MODE = "smoke" -> 8 problems per dataset. MODE = "full" -> all.
Outputs: /kaggle/working/students/<name>.{jsonl,summary.json}, summary.json
"""
import glob
import json
import re
import os
import subprocess
import sys
import time

MODE = "full"
OUT = "/kaggle/working/students"
TMP = "/kaggle/tmp/merged"
IN = os.environ.get("STUDENTS_IN", "/kaggle/input/small-model-students")
GPUS = ["0", "1"]
ONLY = "^errwinmix256_r32_e3$"  # regex on adapter dir name; "" = all
INCLUDE_BASE = False  # base protocol check (already verified in v1: 64.22/69.33)


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=False)


def find_in():
    hits = glob.glob(f"{IN}/**/students_lib.py", recursive=True) or glob.glob("/kaggle/input/**/students_lib.py",
                                                                               recursive=True)
    assert hits, "students_lib.py not found in inputs"
    return os.path.dirname(hits[0])


def merge_all(src):
    """CPU merge of every lora/loop adapter into a plain HF checkpoint under TMP/<name>."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import students_lib as SL
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    names = []
    for ap in sorted(glob.glob(f"{src}/**/adapter.pt", recursive=True)):
        name = os.path.basename(os.path.dirname(ap))
        if ONLY and not re.search(ONLY, name):
            continue
        ad = torch.load(ap, map_location="cpu")
        if ad["arch"] == "roles":
            print(f"[skip] {name}: roles arch is evaluated locally", flush=True)
            continue
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32)
        SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
        missing = model.load_state_dict(ad["state"], strict=False)
        bad = [k for k in missing.unexpected_keys]
        assert not bad, f"{name}: unexpected keys {bad[:5]}"
        sd = SL.merge_to_plain(model)
        cfg = model.config
        plain = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        res = plain.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys, f"{name}: {res.unexpected_keys[:5]}"
        assert all(k.startswith("lm_head") for k in res.missing_keys), f"{name}: missing {res.missing_keys[:5]}"
        plain.tie_weights()
        d = f"{TMP}/{name}"
        plain.to(torch.float16).save_pretrained(d)
        tok.save_pretrained(d)
        print(f"[merged] {name}: arch {ad['arch']} rank {ad['rank']} layers {cfg.num_hidden_layers}", flush=True)
        names.append(name)
        del model, plain
    return names


def worker(name, path, src):
    sys.path.insert(0, src)
    import baselines as B
    from vllm import LLM, SamplingParams
    smoke = MODE == "smoke"
    probs = B.load_problems(8 if smoke else None)
    t0 = time.time()
    llm = LLM(model=path, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0,
              enforce_eager=smoke)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=256 if smoke else 1024))
    gen_s = time.time() - t0
    rows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        rows.append({**p, "output": text, "n_tokens": len(o.outputs[0].token_ids),
                     "finish": o.outputs[0].finish_reason, "correct": B.grade(p["answer"], text)})
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"model": name, "path": path, "mode": MODE, "gen_s": round(gen_s, 1), "by_ds": {}}
    for ds in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds]
        summ["by_ds"][ds] = {"n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
                             "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
                             "truncated": sum(r["finish"] == "length" for r in rs)}
    json.dump(summ, open(f"{OUT}/{name}.summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    src = find_in()
    print("inputs:", src, os.listdir(src), flush=True)
    sh(f"{sys.executable} -m pip install -q vllm 'math-verify[antlr4_13_2]' 2>&1 | tail -3")
    t0 = time.time()
    names = merge_all(src)
    print(f"merge took {time.time() - t0:.0f}s", flush=True)
    jobs = [("base_qwen3-0.6b", "Qwen/Qwen3-0.6B")] * INCLUDE_BASE + [(n, f"{TMP}/{n}") for n in names]
    status, script = {}, os.path.abspath(sys.argv[0])
    for k in range(0, len(jobs), len(GPUS)):
        procs = []
        for (name, path), g in zip(jobs[k:k + len(GPUS)], GPUS):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, TOKENIZERS_PARALLELISM="false")
            log = open(f"{OUT}/{name}.log", "w")
            procs.append((name, time.time(), subprocess.Popen(
                [sys.executable, script, "--worker", name, path, src], env=env, stdout=log, stderr=subprocess.STDOUT)))
        for name, ts, p in procs:
            rc = p.wait()
            status[name] = {"returncode": rc, "wall_s": round(time.time() - ts, 1)}
            print(f"[done] {name} rc={rc}", flush=True)
            if rc:
                sh(f"tail -30 {OUT}/{name}.log")
    summ = {"mode": MODE, "status": status, "results": {}}
    for name, _ in jobs:
        f = f"{OUT}/{name}.summary.json"
        if os.path.exists(f):
            summ["results"][name] = json.load(open(f))["by_ds"]
    json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        main()
