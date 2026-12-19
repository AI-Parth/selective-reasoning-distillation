"""D1: best distilled student (C0 family) x test-time compute, same protocol as 05_branching (branch.py imported).

Input dataset parthasati/small-model-students: students_lib.py, branch.py, <name>/adapter.pt.
Stage merge (CPU): merge ADAPTER into a plain Qwen3 fp16 checkpoint (as in 06_eval_students).
Stage s0    (GPU 0): branch.stage_s0 with the merged student: greedy dev+test (+top-3), 16 SC samples per test problem.
Stage main  (vLLM GPU 0, HF entropy scorer GPU 1): G1 thresholds on dev; greedy, SC n2..16, F1 (G1 K2/K4/K8, G0 K4).
No probes (they were trained on base-model hidden states) and no teacher. Per-item correctness saved for paired tests.
"""
import glob
import json
import os
import subprocess
import sys
import time

ADAPTER = "c0_r32_e3"  # set at push time: best C0 by held-out agreement
MODE = "full"
OUT = os.environ.get("D1_OUT", "/kaggle/working/d1")
TMP = os.environ.get("D1_TMP", "/kaggle/tmp/merged")


def find_src():
    hits = glob.glob(os.environ.get("D1_SRC", "/kaggle/input") + "/**/branch.py", recursive=True)
    assert hits, "branch.py not found in inputs"
    return os.path.dirname(hits[0])


def setup():
    src = find_src()
    sys.path.insert(0, src)
    import branch as B
    B.MODE, B.OUT, B.STUDENT = MODE, OUT, f"{TMP}/{ADAPTER}"
    return B


def stage_merge():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = find_src()
    sys.path.insert(0, src)
    import students_lib as SL
    aps = [p for p in glob.glob(f"{src}/**/adapter.pt", recursive=True)
           if os.path.basename(os.path.dirname(p)) == ADAPTER]
    assert aps, f"adapter {ADAPTER} not found"
    ad = torch.load(aps[0], map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    res = model.load_state_dict(ad["state"], strict=False)
    assert not res.unexpected_keys, res.unexpected_keys[:5]
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    res = plain.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys[:5]
    assert all(k.startswith("lm_head") for k in res.missing_keys), res.missing_keys[:5]
    plain.tie_weights()
    plain.to(torch.float16).save_pretrained(f"{TMP}/{ADAPTER}")
    AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B").save_pretrained(f"{TMP}/{ADAPTER}")
    print(f"[merged] {ADAPTER}: arch {ad['arch']} rank {ad['rank']}", flush=True)


def stage_s0():
    setup().stage_s0()


def stage_main():
    import numpy as np
    import torch
    from vllm import LLM
    B = setup()
    base_dev, base = B.jload(f"{OUT}/base_dev.json"), B.jload(f"{OUT}/base_test.json")
    llm = LLM(model=B.STUDENT, dtype="half", max_model_len=2048, gpu_memory_utilization=0.6, seed=0,
              max_logprobs=3, enforce_eager=MODE == "smoke")
    tok = llm.get_tokenizer()
    scorer = B.Scorer("/nonexistent-no-probes", "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    _cache, _orig = {}, scorer.score

    def cached(prompts, gens, bs=16):  # run_f1 re-scores the same test rollouts for every G1 config
        k = (len(gens), sum(len(g) for g in gens))
        if k not in _cache:
            _cache[k] = _orig(prompts, gens, bs)
        return _cache[k]
    scorer.score = cached
    dsc = scorer.score([r["prompt_ids"] for r in base_dev], [r["gen"] for r in base_dev])
    q = 0.05
    tau = float(np.quantile(np.concatenate([d["G1"] for d in dsc]), 1 - q))
    results = {"adapter": ADAPTER, "tau_G1_q0.05": tau, "configs": {}, "items": {}}

    def record(name, finals, extras, fired):
        results["configs"][name] = B.summarize(base, finals, extras, fired)
        results["items"][name] = [int(B.grade(r["answer"], f)) for r, f in zip(base, finals)]
        print(name, json.dumps(results["configs"][name]), flush=True)
        B.jdump(results, f"{OUT}/results.json")

    record("greedy", [r["text"] for r in base], [0] * len(base), [0] * len(base))
    sc = {s["id"]: s for s in B.jload(f"{OUT}/sc_samples.json")}
    for n in (2, 4, 8, 16):
        record(f"SC_n{n}", [B.vote(sc[r["id"]]["texts"][:n]) for r in base],
               [sum(sc[r["id"]]["ntok"][:n]) - len(r["gen"]) for r in base], [1] * len(base))
    for g, K in (("G1", 4), ("G0", 4), ("G1", 2), ("G1", 8)):  # K8 last: a timeout loses only it
        recs = B.run_f1(llm, tok, scorer, base, g, tau, q, K)
        record(f"F1|{g}|q{q}|K{K}", [B.vote(r["texts"]) for r in recs], [r["extra"] for r in recs],
               [int(r["p"] is not None) for r in recs])


def run(stage, gpus):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, TOKENIZERS_PARALLELISM="false")
    with open(f"{OUT}/{stage}.log", "w") as log:
        rc = subprocess.run([sys.executable, os.path.abspath(sys.argv[0]), "--stage", stage], env=env,
                            stdout=log, stderr=subprocess.STDOUT).returncode
    print(stage, "rc", rc, flush=True)
    if rc:
        subprocess.run(f"tail -40 {OUT}/{stage}.log", shell=True)
    return rc


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    t0 = time.time()
    subprocess.run(f"{sys.executable} -m pip install -q vllm 'math-verify[antlr4_13_2]' 2>&1 | tail -3", shell=True)
    status = {"merge": run("merge", "")}
    if status["merge"] == 0:
        status["s0"] = run("s0", "0")
        if status["s0"] == 0:
            status["main"] = run("main", "0,1")
    json.dump({"adapter": ADAPTER, "status": status, "wall_s": round(time.time() - t0, 1)},
              open(f"{OUT}/run.json", "w"))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--stage":
        {"merge": stage_merge, "s0": stage_s0, "main": stage_main}[sys.argv[2]]()
    else:
        main()
