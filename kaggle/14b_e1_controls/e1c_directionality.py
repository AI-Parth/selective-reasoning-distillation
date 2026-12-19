"""E1C Directionality: Pre-disagreement vs Post-disagreement vs Symmetric vs Random same-rollout.

Common eligible cohort: failed split-A rollouts where first strong disagreement p0 satisfies:
  - p0 >= 64 (room for pre-disagreement window of 64 tokens)
  - L - p0 >= 64 (room for post-disagreement window of 64 tokens)
All 4 arms supervise EXACTLY 32 contiguous tokens per rollout (total budget, problem IDs, rollout IDs,
LoRA rank 8, 2 epochs, seed 0 strictly matched):
  - pre_64:  32 tokens ending right before p0: [p0 - 32, p0)
  - post_64: 32 tokens starting at p0:         [p0, p0 + 32)
  - sym_64:  32 tokens centered on p0:         [p0 - 16, p0 + 16)
  - rand_64: 32 contiguous tokens at random start on the same rollout
Also supports `--audit` locally on CPU.
"""
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "E1C_directionality"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_NAME = "Qwen/Qwen3-8B"
WIN = 32
MARGIN = 32


def masks(rows, off, lp, arm, seed=0):
    assert arm in ("pre", "post", "sym", "rand")
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = map(int, off[i : i + 2])
        L = b - a
        strong = np.flatnonzero(lp[a:b] < math.log(0.1))
        valid = [int(p) for p in strong if p >= MARGIN and (L - p) >= MARGIN]
        if not valid:
            continue
        p0 = valid[0]
        if arm == "pre":
            start = p0 - WIN
        elif arm == "post":
            start = p0
        elif arm == "sym":
            start = p0 - (WIN // 2)
        else:
            start = random.Random((seed + 1) * 30000000 + i).randrange(0, L - WIN + 1)
        m = np.zeros(L, dtype=bool)
        m[start : start + WIN] = True
        assert int(m.sum()) == WIN
        yield i, m


def audit():
    folder = Path("results/scoring/rollouts")
    rows = [json.loads(l) for l in (folder / "student.jsonl").open(encoding="utf-8")]
    off = np.load(folder / "student_lp.npz")["offsets"]
    lp = np.load(folder / "teacher_lp.npz")["tok_lp"].astype(np.float32)
    ref = None
    hashes = {}
    for arm in ("pre", "post", "sym", "rand"):
        batch = list(masks(rows, off, lp, arm, seed=0))
        ids = [i for i, _ in batch]
        if ref is None:
            ref = ids
        assert ids == ref and len(ids) > 0
        hashes[arm] = hashlib.sha256(b"".join(m.tobytes() for _, m in batch)).hexdigest()[:16]
    print(json.dumps({
        "rows": len(ref),
        "problems": len({rows[i]["id"] for i in ref}),
        "tokens_per_epoch": WIN * len(ref),
        "hashes": hashes,
    }))


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("baselines.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    cf_hits = list(root.rglob("cf.jsonl"))
    fe_hits = list(root.rglob("fork_eval.py"))
    return src, roll, (cf_hits[0] if cf_hits else None), (fe_hits[0] if fe_hits else None)


def train(arm, seed, name):
    src, roll, _, _ = paths()
    sys.path.insert(0, str(src))
    import train_lora as tr

    orig = tr.select

    def choose(rows, off, lp, mode, win, split, s, cf=None):
        if split == "A":
            selected = list(masks(rows, off, lp, arm, seed))
            assert selected and all(m.sum() == WIN for _, m in selected)
            return selected
        return orig(rows, off, lp, mode, win, split, s, cf)

    tr.select = choose
    sys.argv = [
        "train_lora.py",
        "--rollouts", str(roll),
        "--mode", "errwin",
        "--win", str(WIN),
        "--name", name,
        "--arch", "lora",
        "--rank", "8",
        "--epochs", "2",
        "--seed", str(seed),
        "--precision", "fp16amp",
        "--out", "/kaggle/working/adapters",
    ]
    tr.main()


def run():
    t0 = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"],
        check=True,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    seed = int(os.getenv("E1C_SEED", "0"))
    arms = ("pre", "post", "sym", "rand")

    def one(gpu, arm):
        name = f"dir_{arm}_w{WIN}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        with (work / f"{name}.log").open("w") as f_out, (work / f"{name}.err.log").open("w") as f_err:
            subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name], env=env, stdout=f_out, stderr=f_err, check=True)
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=f_out, stderr=f_err, check=True)
        tlog = json.loads((work / "adapters" / name / "train_log.json").read_text())
        esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
        return {"name": name, "arm": arm, "total_s": round(time.time() - st, 1),
                "tokens": tlog["n_supervised_tokens"], "rows": tlog["n_train_items"], "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for pair in (("pre", "post"), ("sym", "rand")):
            futs = [pool.submit(one, gpu, arm) for gpu, arm in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    if cf_path and fe_path:
        fe_env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=f"{src}:{fe_path.parent}", USE_HUB_KERNELS="0")
        subprocess.run(
            [sys.executable, str(fe_path), "--names", *[c["name"] for c in completed],
             "--rollouts", str(roll), "--cf", str(cf_path), "--students", str(work / "adapters"),
             "--dtype", "fp16", "--device", "cuda:0"],
            env=fe_env, check=True,
        )

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "e1c_summary.json").write_text(json.dumps(summary, indent=2))
    print("E1C COMPLETE:", json.dumps(summary, indent=2), flush=True)


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    ap = Path("/kaggle/working/adapters") / name / "adapter.pt"
    ad = torch.load(ap, map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_e1c") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain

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
            "n": len(rs),
            "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "truncated": sum(r["finish"] == "length" for r in rs),
        }
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    shutil.rmtree(merged, ignore_errors=True)


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    elif "--train" in sys.argv:
        train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
