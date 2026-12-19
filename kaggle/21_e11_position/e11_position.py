"""E11 Position-Controlled Supervision: resolves the mean-position confound (p0=12.39 vs rand=62.92).

Strictly matched 32 supervised positions/rollout, common eligible failed split-A rollouts,
rank-8 LoRA, 2 epochs, seed 0 across:
  - Offsets relative to first strong disagreement: off_0, off_8, off_16, off_32, off_64, off_128
  - Reference anchors:
      1. first_strong (= off_0)
      2. random_same_rollout
      3. pos_matched_random (sampled from empirical distribution of first_strong positions!)
      4. uniform (32 positions spread uniformly across the entire rollout)
      5. first_arith_op (first arithmetic operator token)
      6. first_num_comp (first numeric token after '=')
      7. max_divergence (position of minimum teacher log-prob with >=256 tokens remaining)
      8. max_consequence (strong disagreement with highest cross-fitted consequence score)

Evaluates both 32-token and 256-token spans via E11_ARMS / E11_SPAN env vars (default: decisive
position-control batch: pos_matched_random, off_32, off_64, uniform, max_divergence, first_arith_op
at span 32 & 256). Run `--audit` locally on CPU to verify exact cohort, mean anchor positions, and budgets.
"""
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "E11_position_controlled"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_NAME = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)


def load_id2tok():
    # Works both on Kaggle (HF tokenizer) and locally (cached tokenizer.json)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        return {v: k for k, v in tok.get_vocab().items()}
    except Exception:
        cache = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
        tj = next(cache.rglob("tokenizer.json"))
        data = json.loads(tj.read_text(encoding="utf-8"))
        id2t = {v: k for k, v in data["model"]["vocab"].items()}
        for a in data.get("added_tokens", []):
            id2t[a["id"]] = a["content"]
        return id2t


def find_anchors(rows, off, lp, id2tok, seed=0):
    """Build common eligible cohort where every anchor (including off_128) supports a 256-token span."""
    # First pass: collect eligible rollouts with L >= p0 + 128 + 256 (or >= 384 so all offsets fit)
    elig = []
    p0_pool = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(strong):
            continue
        p0 = int(strong[0])
        if L - (p0 + 128) < 256:
            continue
        # Decode token strings for first_arith_op and first_num_comp (within [0, L-256])
        gids = r["gen_ids"]
        lim = L - 255
        arith_pos = None
        num_comp_pos = None
        seen_eq = False
        for t in range(lim):
            s = id2tok.get(gids[t], "").replace("Ġ", " ").strip()
            if arith_pos is None and s and any(c in s for c in "+-*/=×÷"):
                arith_pos = t
            if "=" in s:
                seen_eq = True
            elif seen_eq and num_comp_pos is None and re.search(r"\d", s):
                num_comp_pos = t
        if arith_pos is None or num_comp_pos is None:
            continue

        # max_divergence within [0, L-256]
        max_div_pos = int(np.argmin(lp[a : a + lim]))
        # max_consequence proxy: among first 4 strong disagreements within [0, L-256], pick the one
        # with highest downstream strong-disagreement persistence + earliness (E2/E9 features)
        cand_s = [int(p) for p in strong[:4] if p < lim]
        best_c, best_sc = p0, -1e9
        for p in cand_s:
            seg = lp[a + p : a + p + 256]
            sc = float((seg[32:] < LOG_STRONG).mean()) - 0.002 * p
            if sc > best_sc:
                best_sc, best_c = sc, p

        p0_pool.append(p0)
        elig.append({
            "row": i, "pid": r["id"], "L": L,
            "off_0": p0, "off_8": p0 + 8, "off_16": p0 + 16,
            "off_32": p0 + 32, "off_64": p0 + 64, "off_128": p0 + 128,
            "first_arith_op": arith_pos,
            "first_num_comp": num_comp_pos,
            "max_divergence": max_div_pos,
            "max_consequence": best_c,
        })

    # Assign random_same_rollout and pos_matched_random (empirical permutation of p0_pool!)
    rng_r = random.Random((seed + 1) * 40000000)
    rng_m = random.Random((seed + 1) * 50000000)
    perm_p0 = list(p0_pool)
    rng_m.shuffle(perm_p0)
    for e, matched_p in zip(elig, perm_p0):
        e["random_same_rollout"] = rng_r.randrange(0, e["L"] - 255)
        e["pos_matched_random"] = min(matched_p, e["L"] - 256)
    return elig


def build_masks(rows, off, lp, arm, span, seed=0):
    id2tok = load_id2tok()
    elig = find_anchors(rows, off, lp, id2tok, seed=seed)
    offsets = np.rint(np.linspace(0, span - 1, 32)).astype(int)
    out = []
    starts = []
    for e in elig:
        m = np.zeros(e["L"], dtype=bool)
        if arm == "uniform":
            picks = np.rint(np.linspace(0, e["L"] - 1, 32)).astype(int)
            m[picks] = True
            starts.append(float(picks.mean()))
        else:
            st = int(e[arm])
            m[st + offsets] = True
            starts.append(float(st))
        assert int(m.sum()) == 32
        out.append((e["row"], m))
    return out, float(np.mean(starts))


def audit():
    folder = Path("results/scoring/rollouts")
    rows = [json.loads(l) for l in (folder / "student.jsonl").open(encoding="utf-8")]
    off = np.load(folder / "student_lp.npz")["offsets"]
    lp = np.load(folder / "teacher_lp.npz")["tok_lp"].astype(np.float32)
    id2tok = load_id2tok()
    elig = find_anchors(rows, off, lp, id2tok, seed=0)
    print(f"E11 Common Eligible Cohort: {len(elig)} rollouts, {len({e['pid'] for e in elig})} problems, {32*len(elig)} sup tokens/ep")
    arms = [
        "off_0", "off_8", "off_16", "off_32", "off_64", "off_128",
        "pos_matched_random", "random_same_rollout", "first_arith_op",
        "first_num_comp", "max_divergence", "max_consequence",
    ]
    for a in arms:
        vals = [e[a] for e in elig]
        print(f"  {a:22s} | mean_pos={np.mean(vals):6.2f} | median={np.median(vals):5.1f}")


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("baselines.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    cf_hits = list(root.rglob("cf.jsonl"))
    fe_hits = list(root.rglob("fork_eval.py"))
    return src, roll, (cf_hits[0] if cf_hits else None), (fe_hits[0] if fe_hits else None)


def train_arm(arm, span, seed, name):
    src, roll, _, _ = paths()
    sys.path.insert(0, str(src))
    import train_lora as tr

    orig = tr.select

    def choose(rows, off, lp, mode, win, split, s, cf=None):
        if split == "A":
            ms, mean_pos = build_masks(rows, off, lp, arm, span, seed)
            print(f"[E11] {name}: mean_anchor_pos={mean_pos:.2f}, rows={len(ms)}", flush=True)
            return ms
        return orig(rows, off, lp, mode, win, split, s, cf)

    tr.select = choose
    sys.argv = [
        "train_lora.py", "--rollouts", str(roll), "--mode", "errwin", "--win", str(span),
        "--name", name, "--arch", "lora", "--rank", "8", "--epochs", "2",
        "--seed", str(seed), "--precision", "fp16amp", "--out", "/kaggle/working/adapters",
    ]
    tr.main()


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    ad = torch.load(Path("/kaggle/working/adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_e11") / name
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
    print(f"[E11 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    seed = int(os.getenv("E11_SEED", "0"))
    # Default decisive batch: tests the exact position confound + key semantic anchors at span 32 & 256
    spec = os.getenv(
        "E11_TASKS",
        "off_0:32,pos_matched_random:32,off_64:32,random_same_rollout:32,off_0:256,pos_matched_random:256,uniform:256,max_divergence:32",
    )
    tasks = [(x.split(":")[0], int(x.split(":")[1])) for x in spec.split(",")]

    def one(gpu, arm, span):
        name = f"e11_{arm}_w{span}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        with (work / f"{name}.log").open("w") as f_out, (work / f"{name}.err.log").open("w") as f_err:
            subprocess.run([sys.executable, __file__, "--train", arm, str(span), str(seed), name], env=env, stdout=f_out, stderr=f_err, check=True)
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=f_out, stderr=f_err, check=True)
        tlog = json.loads((work / "adapters" / name / "train_log.json").read_text())
        esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
        return {"name": name, "arm": arm, "span": span, "total_s": round(time.time() - st, 1),
                "tokens": tlog["n_supervised_tokens"], "rows": tlog["n_train_items"], "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(tasks), 2):
            pair = tasks[i : i + 2]
            futs = [pool.submit(one, gpu, arm, sp) for gpu, (arm, sp) in enumerate(pair)]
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
    (work / "e11_summary.json").write_text(json.dumps(summary, indent=2))
    print("E11 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    elif "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
