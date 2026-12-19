"""E12 Preservation Regularization: L = L_targeted_KD + lambda * L_preservation.

Tests whether penalizing drift on teacher-aligned tokens (p_T(student_tok) >= 0.5) eliminates the
collateral regressions (C->I) that drive the Local Repair Paradox under localized supervision.
Sweeps lambda in {0.0, 0.1, 0.3, 1.0} on the exact same 32-token error-anchored supervision cohort
(2,013 failed split-A rollouts, 64,416 targeted tokens/epoch, rank-8 LoRA, 2 epochs, seed 0).
Evaluates full GSM8K test (1,319), MATH-500 L1-3 (238), and held-out split-B fork_eval (fix_flip,
keep_agree) so exact C->I and I->C transition matrices can be computed.
"""
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "E12_preservation_regularization"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_NAME = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
LAMBDAS = [0.0, 0.1, 0.3, 1.0]


def get_targeted_items(rows, off, lp):
    items = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(strong) or L - int(strong[0]) < 256:
            continue
        p0 = int(strong[0])
        m = np.zeros(L, dtype=bool)
        m[p0 : p0 + 32] = True
        assert int(m.sum()) == 32
        items.append((i, m))
    return items


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("baselines.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    cf_hits = list(root.rglob("cf.jsonl"))
    fe_hits = list(root.rglob("fork_eval.py"))
    return src, roll, (cf_hits[0] if cf_hits else None), (fe_hits[0] if fe_hits else None)


def train_one(lam, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src, roll, _, _ = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(roll))
    items = get_targeted_items(rows, off, tok_lp)
    val = tr.select(rows, off, tok_lp, "all", 32, "B", seed)
    val = [v for v in val if rows[v[0]]["sample"] == "greedy" and rows[v[0]]["src"] == 0]
    random.Random(1).shuffle(val)
    val = val[:300]

    n_sup = int(sum(m.sum() for _, m in items))
    out_dir = Path("/kaggle/working/adapters") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[E12 train] {name}: lam={lam}, items={len(items)}, targeted_tok={n_sup}", flush=True)

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda:0")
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

    plan = []
    for ep in range(2):
        plan.extend(tr.batches(items, rows, 6144, seed + ep))
    accum = 2
    total = max(1, len(plan) // accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) * max(0.0, 1.0 - s / max(1, total))
    )

    @torch.no_grad()
    def validate():
        model.eval()
        tot_l, tot_a, cnt = 0.0, 0.0, 0
        for bt in tr.batches(val, rows, 6144, 0):
            with torch.autocast("cuda", dtype=torch.float16):
                l, g = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
            tot_l += l.item() * len(bt); tot_a += g.item() * len(bt); cnt += len(bt)
        model.train()
        return tot_l / max(cnt, 1), tot_a / max(cnt, 1)

    t0 = time.time()
    step = 0
    val_log = [{"step": 0, "kd": validate()[0]}]
    rng_p = random.Random(seed + 555)
    model.train()
    for k, bt in enumerate(plan):
        with torch.autocast("cuda", dtype=torch.float16):
            l_tgt, _ = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
            loss = l_tgt
            if lam > 0.0:
                pres_bt = []
                for i, m in bt:
                    a, b = int(off[i]), int(off[i + 1])
                    aligned = np.flatnonzero((~m) & (tok_lp[a:b] >= LOG_ALIGNED))
                    if len(aligned) > 0:
                        picks = rng_p.sample(aligned.tolist(), min(32, len(aligned)))
                        pm = np.zeros(b - a, dtype=bool)
                        pm[picks] = True
                        pres_bt.append((i, pm))
                if pres_bt:
                    l_pres, _ = tr.kd_loss(model, *tr.make_batch(pres_bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
                    loss = l_tgt + lam * l_pres
        scaler.scale(loss / accum).backward()
        if (k + 1) % accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0 or step == total:
                v = validate()
                val_log.append({"step": step, "kd": v[0], "top1_agree": v[1]})
                print(f"[{name}] step {step}/{total} val_agree={v[1]:.4f}", flush=True)

    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, out_dir / "adapter.pt")
    (out_dir / "train_log.json").write_text(json.dumps({
        "name": name, "lambda": lam, "n_train_items": len(items), "n_supervised_tokens": n_sup,
        "steps": step, "train_s": round(time.time() - t0, 1), "val": val_log,
    }, indent=2))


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
    merged = Path("/kaggle/temp/merged_e12") / name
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
    print(f"[E12 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    seed = int(os.getenv("E12_SEED", "0"))

    def one(gpu, lam):
        tag = str(lam).replace(".", "p")
        name = f"e12_err32_lam{tag}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        with (work / f"{name}.log").open("w") as f_out, (work / f"{name}.err.log").open("w") as f_err:
            subprocess.run([sys.executable, __file__, "--train", str(lam), str(seed), name], env=env, stdout=f_out, stderr=f_err, check=True)
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=f_out, stderr=f_err, check=True)
        tlog = json.loads((work / "adapters" / name / "train_log.json").read_text())
        esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
        return {"name": name, "lambda": lam, "total_s": round(time.time() - st, 1),
                "tokens": tlog["n_supervised_tokens"], "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for pair in ((0.0, 0.1), (0.3, 1.0)):
            futs = [pool.submit(one, gpu, lam) for gpu, lam in enumerate(pair)]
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
    (work / "e12_summary.json").write_text(json.dumps(summary, indent=2))
    print("E12 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_one(float(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
