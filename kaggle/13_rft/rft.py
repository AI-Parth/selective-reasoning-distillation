"""13 (N19): shortest-correct self-training of the c0mix student, with a teacher-KD anchor. One kernel, five stages.

  merge   (CPU)      c0mix_r32_e3 adapter -> plain fp16 checkpoint for vLLM
  sample  (GPU 0+1)  4 samples (T=0.7, top-p 0.95, <=1024 tokens) per split-A training problem (GSM8K + MATH L1-3),
                     problems sharded over the two GPUs
  select  (CPU)      local_runs/rft_select.py: shortest correct sample per problem (all correct ones, max 2, if <=2/4
                     were correct), written in train_lora.py's rollout format with a one-hot teacher
  train   (GPU 0)    train_lora.py from the c0mix adapter, 1 epoch, lr 1e-4: self-generated data in full + 50% of the
                     original 8B-KD rollouts (anchor); validation = the usual GSM8K split-B teacher agreement
  eval    (GPU 0+1)  merged new student: greedy + 16 samples per test problem (same protocol/seed as 09_d1mix),
                     test set sharded over two GPUs; writes base_test.json, sc_samples.json, results.json
Inputs: parthasati/small-model-rollouts (gsm8k/, math/ rollouts with 8B top-5), parthasati/small-model-students
        (c0mix_r32_e3/adapter.pt, students_lib.py, branch.py, train_lora.py, rft_select.py)
Out: /kaggle/working/rft/{select/, students/<NAME>/, eval/, *.log, run.json}
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

NAME = "rft_c0mix_r32"
INIT = "c0mix_r32_e3"
K = 4
TRAIN_ARGS = ("--mode all --arch lora --rank 32 --alpha 64 --epochs 1 --lr 1e-4 --precision fp16amp "
              "--src_frac 0.5,0.5,1 --max_hours 4")
SRC = os.environ.get("RFT_SRC", "/kaggle/input")
OUT = os.environ.get("RFT_OUT", "/kaggle/working/rft")
TMP = os.environ.get("RFT_TMP", "/kaggle/tmp/rft")
LIMIT = int(os.environ.get("RFT_LIMIT", "0"))  # smoke: problems per shard


def find(name, beside=None):
    hits = glob.glob(f"{SRC}/**/{name}", recursive=True)
    if beside:
        hits = [h for h in hits if os.path.exists(os.path.join(os.path.dirname(h), beside))]
    assert hits, f"{name} not found under {SRC}"
    return hits[0]


def code_dir():  # students dataset copy (has branch.py beside it) = latest trainer
    return os.path.dirname(find("train_lora.py", beside="branch.py"))


def rollout_dir(sub):
    hits = [os.path.dirname(h) for h in glob.glob(f"{SRC}/**/{sub}/teacher_lp.npz", recursive=True)]
    assert hits, f"{sub} rollouts not found"
    return hits[0]


def merge_to(adapter_path, dst):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, code_dir())
    import students_lib as SL
    ad = torch.load(adapter_path, map_location="cpu")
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
    plain.to(torch.float16).save_pretrained(dst)
    AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B").save_pretrained(dst)
    print(f"[merged] {adapter_path} -> {dst}", flush=True)


def stage_merge():
    aps = [p for p in glob.glob(f"{SRC}/**/adapter.pt", recursive=True)
           if os.path.basename(os.path.dirname(p)) == INIT]
    assert aps, f"{INIT} adapter not found"
    merge_to(aps[0], f"{TMP}/{INIT}")


def train_problems():
    probs, seen = [], set()
    for sub, ds in (("gsm8k", "gsm8k"), ("math", "math")):
        for line in open(f"{rollout_dir(sub)}/student.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["split"] != "A" or r["id"] in seen:
                continue
            seen.add(r["id"])
            probs.append({"id": r["id"], "ds": ds, "answer": r["answer"], "prompt_ids": r["prompt_ids"]})
    return probs


def stage_sample(shard):
    from vllm import LLM, SamplingParams
    probs = train_problems()[int(shard)::2]
    if LIMIT:
        probs = probs[:LIMIT]
    llm = LLM(model=f"{TMP}/{INIT}", dtype="half", max_model_len=2048, gpu_memory_utilization=0.85, seed=0)
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": p["prompt_ids"]} for p in probs],
                        SamplingParams(n=K, temperature=0.7, top_p=0.95, max_tokens=1024, seed=11), use_tqdm=False)
    ntok = 0
    with open(f"{OUT}/samples_{shard}.jsonl", "w", encoding="utf-8") as f:
        for p, o in zip(probs, outs):
            oo = [{"ids": list(c.token_ids), "text": c.text, "finish": c.finish_reason} for c in o.outputs]
            ntok += sum(len(c["ids"]) for c in oo)
            f.write(json.dumps({**p, "outs": oo}) + "\n")
    print(f"[sample {shard}] {len(probs)} problems, {ntok} tokens, {time.time() - t0:.0f}s", flush=True)


def stage_select():
    with open(f"{OUT}/samples.jsonl", "w", encoding="utf-8") as f:
        for s in (0, 1):
            f.write(open(f"{OUT}/samples_{s}.jsonl", encoding="utf-8").read())
    src = code_dir()
    sys.path.insert(0, src)
    import rft_select
    rft_select.main(f"{OUT}/samples.jsonl", f"{OUT}/select", src)


def stage_train():
    src = code_dir()
    proj = f"{TMP}/proj/local_runs"
    os.makedirs(proj, exist_ok=True)
    for f in ("train_lora.py", "students_lib.py"):
        shutil.copy(f"{src}/{f}", f"{proj}/{f}")
    init = [p for p in glob.glob(f"{SRC}/**/adapter.pt", recursive=True)
            if os.path.basename(os.path.dirname(p)) == INIT][0]
    rolls = f"{rollout_dir('gsm8k')},{rollout_dir('math')},{OUT}/select"
    dev = "cuda:0" if not LIMIT else "cpu"
    extra = " --limit 8 --max_steps 2 --val_n 4" if LIMIT else ""
    args = TRAIN_ARGS.replace("fp16amp", "bf16") if LIMIT else TRAIN_ARGS
    cmd = (f"{sys.executable} {proj}/train_lora.py --name {NAME} {args} --init {init} --rollouts {rolls} "
           f"--out {OUT}/students --device {dev}{extra}")
    print(cmd, flush=True)
    rc = subprocess.run(cmd, shell=True).returncode
    assert rc == 0, f"train rc {rc}"


def stage_merge2():
    merge_to(f"{OUT}/students/{NAME}/adapter.pt", f"{TMP}/{NAME}")


def setup_branch():
    sys.path.insert(0, code_dir())
    import branch as B
    B.MODE, B.OUT = ("smoke" if LIMIT else "full"), f"{OUT}/eval"
    return B


def stage_eval(shard):
    from vllm import LLM, SamplingParams
    B = setup_branch()
    _, test = B.load_sets()
    test = test[int(shard)::2]
    llm = LLM(model=f"{TMP}/{NAME}", dtype="half", max_model_len=2048, gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    prompts = [B.chat_ids(tok, p["question"]) for p in test]
    req = [{"prompt_token_ids": p} for p in prompts]
    g = llm.generate(req, SamplingParams(temperature=0.0, max_tokens=B.MAX_NEW), use_tqdm=False)
    base = []
    for p, pr, o in zip(test, prompts, g):
        c = o.outputs[0]
        base.append({**p, "prompt_ids": pr, "gen": list(c.token_ids), "text": c.text,
                     "correct": B.grade(p["answer"], c.text)})
    s = llm.generate(req, SamplingParams(n=B.N_SC, temperature=0.7, top_p=0.95, max_tokens=B.MAX_NEW, seed=3),
                     use_tqdm=False)
    sc = [{"id": p["id"], "texts": [c.text for c in o.outputs], "ntok": [len(c.token_ids) for c in o.outputs]}
          for p, o in zip(test, s)]
    B.jdump(base, f"{OUT}/eval/base_test_{shard}.json")
    B.jdump(sc, f"{OUT}/eval/sc_samples_{shard}.json")


def stage_score():
    B = setup_branch()
    _, test = B.load_sets()
    order = {p["id"]: i for i, p in enumerate(test)}
    base = sorted(B.jload(f"{OUT}/eval/base_test_0.json") + B.jload(f"{OUT}/eval/base_test_1.json"),
                  key=lambda r: order[r["id"]])
    sc_l = B.jload(f"{OUT}/eval/sc_samples_0.json") + B.jload(f"{OUT}/eval/sc_samples_1.json")
    B.jdump(base, f"{OUT}/eval/base_test.json")
    B.jdump(sorted(sc_l, key=lambda s: order[s["id"]]), f"{OUT}/eval/sc_samples.json")
    sc = {s["id"]: s for s in sc_l}
    results = {"adapter": NAME, "configs": {}, "items": {}}

    def record(name, finals, extras):
        results["configs"][name] = B.summarize(base, finals, extras, [int(name != "greedy")] * len(base))
        results["items"][name] = [int(B.grade(r["answer"], f)) for r, f in zip(base, finals)]
        print(name, json.dumps(results["configs"][name]), flush=True)
        B.jdump(results, f"{OUT}/eval/results.json")

    record("greedy", [r["text"] for r in base], [0] * len(base))
    for n in (2, 4, 8, 16):
        record(f"SC_n{n}", [B.vote(sc[r["id"]]["texts"][:n]) for r in base],
               [sum(sc[r["id"]]["ntok"][:n]) - len(r["gen"]) for r in base])


def run(stage, gpus, arg=""):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    log = open(f"{OUT}/{stage}{arg}.log", "w")
    return subprocess.Popen([sys.executable, os.path.abspath(sys.argv[0]), "--stage", stage] + ([arg] if arg else []),
                            env=env, stdout=log, stderr=subprocess.STDOUT)


def run_all(stage, jobs):
    t = time.time()
    rcs = [p.wait() for p in [run(stage, g, a) for g, a in jobs]]
    print(f"{stage} rc {rcs} {time.time() - t:.0f}s", flush=True)
    for g, a in jobs:
        if any(rcs):
            subprocess.run(f"tail -30 {OUT}/{stage}{a}.log", shell=True)
    return not any(rcs)


def main():
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    t0 = time.time()
    subprocess.run(f"{sys.executable} -m pip install -q vllm 'math-verify[antlr4_13_2]' 2>&1 | tail -3", shell=True)
    status = {}
    for stage, jobs in (("merge", [("", "")]), ("sample", [("0", "0"), ("1", "1")]), ("select", [("", "")]),
                        ("train", [("0", "")]), ("merge2", [("", "")]), ("eval", [("0", "0"), ("1", "1")]),
                        ("score", [("", "")])):
        ok = run_all(stage, jobs)
        status[stage] = ok
        json.dump({"status": status, "wall_s": round(time.time() - t0, 1)}, open(f"{OUT}/run.json", "w"))
        if stage == "select" and ok:
            print(open(f"{OUT}/select/select_stats.json").read(), flush=True)
        if stage == "train":
            subprocess.run(f"grep -E 'train items|init from|val@|saved' {OUT}/train.log | tail -12", shell=True)
        if not ok:
            break
    for f in glob.glob(f"{OUT}/samples_*.jsonl"):
        os.remove(f)  # merged copy samples.jsonl is kept


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--stage":
        fn = {"merge": stage_merge, "sample": stage_sample, "select": stage_select, "train": stage_train,
              "merge2": stage_merge2, "eval": stage_eval, "score": stage_score}[sys.argv[2]]
        fn(*sys.argv[3:])
    else:
        main()
