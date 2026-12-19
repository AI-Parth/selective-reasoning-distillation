"""E4B Matched Capacity Comparison: Qwen3-0.6B vs Qwen3-1.7B on EXACT common (problem_id, sample) cohort.

Uses the locked 640 common (problem_id, sample) rollouts across 457 common GSM8K split-A problems
(20,480 supervised tokens/epoch, rank-8 LoRA, 2 epochs, identical optimizer steps, batch budget,
seed, and evaluation protocol). Each model uses its OWN rollouts and teacher logits (no cross-model reuse).
Compares error vs random anchors at spans 32 and 256 for BOTH Qwen3-0.6B and Qwen3-1.7B in one kernel
(8 runs = 4 pairs on 2x T4, ~1.2 GPU-h per seed!), enabling direct capacity x span interaction testing.
"""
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

EXPERIMENT_ID = "E4B_matched_capacity"
LOG_STRONG = math.log(0.1)


def find_inputs():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    r06 = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    r17 = next(root.rglob("q17b_student.jsonl")).parent
    cohort = json.loads((r17 / "common_cohort.json").read_text())
    return src, r06, r17, cohort


def load_model_rollouts(model_tag, r06, r17):
    if model_tag == "qwen06b":
        rows = [json.loads(l) for l in (r06 / "student.jsonl").open(encoding="utf-8")]
        off = np.load(r06 / "student_lp.npz")["offsets"]
        t = np.load(r06 / "teacher_lp.npz")
        return "Qwen/Qwen3-0.6B", rows, off, t["top_ids"], t["top_lps"].astype(np.float32), t["tok_lp"].astype(np.float32)
    else:
        rows = [json.loads(l) for l in (r17 / "q17b_student.jsonl").open(encoding="utf-8")]
        off = np.load(r17 / "q17b_student_lp.npz")["offsets"]
        t = np.load(r17 / "q17b_teacher_lp.npz")
        return "Qwen/Qwen3-1.7B", rows, off, t["top_ids"], t["top_lps"].astype(np.float32), t["tok_lp"].astype(np.float32)


def train_and_eval_one(model_tag, arm, span, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src, r06, r17, cohort = find_inputs()
    sys.path.insert(0, str(src))
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    hf_id, rows, off, top_ids, top_lps, tok_lp = load_model_rollouts(model_tag, r06, r17)
    key_to_row = {(r["id"], r["sample"]): i for i, r in enumerate(rows) if r["split"] == "A" and not r["correct"]}
    offsets = np.rint(np.linspace(0, span - 1, 32)).astype(int)

    items = []
    for kobj in cohort["keys"]:
        key = (kobj["id"], kobj["sample"])
        i = key_to_row[key]
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(tok_lp[a:b] < LOG_STRONG)
        assert len(strong) and L - int(strong[0]) >= 256, f"Ineligible {model_tag} {key}"
        start = int(strong[0]) if arm == "error" else random.Random((seed + 1) * 10000000 + hash(key) % 1000000).randrange(L - 255)
        m = np.zeros(L, dtype=bool)
        m[start + offsets] = True
        assert int(m.sum()) == 32
        items.append((i, m))

    assert len(items) == cohort["n_common_rollouts"], f"{len(items)} != {cohort['n_common_rollouts']}"
    n_sup = int(sum(m.sum() for _, m in items))
    out_dir = Path("/kaggle/working/adapters") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[E4B train] {name}: {hf_id}, {len(items)} matched rollouts, {n_sup} sup tok/ep", flush=True)

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.float32).to("cuda:0")
    SL.build(model, "lora", 8, 16.0)
    for n, p in model.named_parameters():
        if n.endswith(".A") or n.endswith(".B"):
            p.data = p.data.float()
            p.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    # Match exact micro-batch count (fixed batch size 4 -> identical optimizer steps across 0.6B and 1.7B!)
    bs_fixed = 4
    plan = []
    for ep in range(2):
        ep_items = list(items)
        random.Random(seed + ep).shuffle(ep_items)
        for j in range(0, len(ep_items), bs_fixed):
            plan.append(ep_items[j : j + bs_fixed])
    accum = 2
    total = max(1, len(plan) // accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) * max(0.0, 1.0 - s / max(1, total))
    )

    t0 = time.time()
    step = 0
    model.train()
    for k, bt in enumerate(plan):
        seqs, sb, st, tids, tlps = [], [], [], [], []
        for b, (i, m) in enumerate(bt):
            r = rows[i]
            P = len(r["prompt_ids"])
            seqs.append(r["prompt_ids"] + r["gen_ids"])
            ps = np.flatnonzero(m)
            sb += [b] * len(ps)
            st += [P + int(p) - 1 for p in ps]
            tids.append(top_ids[off[i] + ps])
            tlps.append(top_lps[off[i] + ps])
        L = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for b, s in enumerate(seqs):
            inp[b, : len(s)] = torch.tensor(s)
            att[b, : len(s)] = 1
        inp, att = inp.to("cuda:0"), att.to("cuda:0")
        sb_t = torch.tensor(sb, device="cuda:0")
        st_t = torch.tensor(st, device="cuda:0")
        tid_t = torch.from_numpy(np.concatenate(tids)).long().to("cuda:0")
        pt_t = torch.softmax(torch.from_numpy(np.concatenate(tlps)).float().to("cuda:0"), -1)
        with torch.autocast("cuda", dtype=torch.float16):
            h = model.model(input_ids=inp, attention_mask=att).last_hidden_state[sb_t, st_t]
            lp = torch.log_softmax(model.lm_head(h).float(), -1)
            loss = -(pt_t * lp.gather(1, tid_t)).sum(-1).mean()
        scaler.scale(loss / accum).backward()
        if (k + 1) % accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1

    train_s = round(time.time() - t0, 1)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, out_dir / "adapter.pt")
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    merged = Path("/kaggle/temp/merged_e4b") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain
    torch.cuda.empty_cache()

    # vLLM eval
    eval_dir = Path("/kaggle/working/students")
    eval_dir.mkdir(parents=True, exist_ok=True)
    probs = B.load_problems(None)
    t1 = time.time()
    llm = LLM(model=str(merged), dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    gen_s = round(time.time() - t1, 1)
    erows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        erows.append({**p, "output": text, "n_tokens": len(o.outputs[0].token_ids),
                      "finish": o.outputs[0].finish_reason, "correct": B.grade(p["answer"], text)})
    with (eval_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in erows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_ds = {}
    for ds in sorted({r["ds"] for r in erows}):
        rs = [r for r in erows if r["ds"] == ds]
        by_ds[ds] = {
            "n": len(rs),
            "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "truncated": sum(r["finish"] == "length" for r in rs),
        }
    res = {"name": name, "model": model_tag, "arm": arm, "span": span, "seed": seed,
           "n_rollouts": len(items), "sup_tokens": n_sup, "opt_steps": step,
           "train_s": train_s, "eval_s": gen_s, "by_ds": by_ds}
    (eval_dir / f"{name}.summary.json").write_text(json.dumps(res, indent=2))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[E4B done] {name}: {by_ds}", flush=True)


def run():
    t0 = time.time()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    for m in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"):
        AutoTokenizer.from_pretrained(m)
        _x = AutoModelForCausalLM.from_pretrained(m)
        del _x

    seed = int(os.getenv("E4B_SEED", "2"))
    # Run matched pairs across both models on 2x T4
    pairs = [
        (("qwen06b", "error", 32), ("qwen17b", "error", 32)),
        (("qwen06b", "error", 256), ("qwen17b", "error", 256)),
        (("qwen06b", "random", 32), ("qwen17b", "random", 32)),
        (("qwen06b", "random", 256), ("qwen17b", "random", 256)),
    ]

    def one(gpu, mtag, arm, span):
        name = f"e4b_{mtag}_{arm}_{span}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        with (work / f"{name}.log").open("w") as f_out, (work / f"{name}.err.log").open("w") as f_err:
            subprocess.run([sys.executable, __file__, "--one", mtag, arm, str(span), str(seed), name],
                           env=env, stdout=f_out, stderr=f_err, check=True)
        return json.loads((work / "students" / f"{name}.summary.json").read_text())

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for left, right in pairs:
            f0 = pool.submit(one, 0, *left)
            f1 = pool.submit(one, 1, *right)
            completed.extend([f0.result(), f1.result()])

    summary = {"experiment_id": EXPERIMENT_ID, "seed": seed, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "e4b_summary.json").write_text(json.dumps(summary, indent=2))
    print("E4B COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--one" in sys.argv:
        train_and_eval_one(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    else:
        run()
