"""C006 Unified E15B / E17 Study: Ordinary-Token Coverage Threshold at Fixed 64 Labels/Rollout.

Holds cohort (2,013 eligible split-A failed rollouts), common 256-token region [p0, p0+256),
total supervised budget (64 labels/rollout = 128,832/epoch), and isolated-token selection constant,
while sweeping the fraction of ordinary/teacher-aligned (p_T >= 0.5) anchor tokens:
  1. cov_0pct    : 64 highest-NLL tokens +  0 ordinary tokens (0.0% ordinary floor)
  2. cov_12_5pct : 56 highest-NLL tokens +  8 ordinary tokens (12.5% ordinary floor)
  3. cov_25pct   : 48 highest-NLL tokens + 16 ordinary tokens (25.0% ordinary floor)
  4. cov_50pct   : 32 highest-NLL tokens + 32 ordinary tokens (50.0% ordinary floor)

Run `--audit` on CPU to inspect exact NLL quantiles, position balance, and mask hashes.
"""
import hashlib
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

EXPERIMENT_ID = "C019_E21_upper_coverage_s1s2"
MODEL_NAME = "Qwen/Qwen3-0.6B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
ARM_ORD_COUNT = {
    "cov_75pct": 48,
    "cov_87_5pct": 56,
    "cov_100pct": 64,
}


def get_eligible(rows, off, lp):
    elig = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(strong) or L - int(strong[0]) < 256:
            continue
        elig.append((i, int(strong[0]), L, a, b))
    return elig


def build_coverage_masks(rows, off, lp, arm, seed=0):
    assert arm in ARM_ORD_COUNT
    k_ord = ARM_ORD_COUNT[arm]
    k_hi = 64 - k_ord
    elig = get_eligible(rows, off, lp)
    out = []
    shortages = 0
    for i, p0, L, a, b in elig:
        lp_256 = lp[a + p0 : a + p0 + 256].astype(np.float64)
        nll_256 = -lp_256
        # Pick k_ord uniformly spaced ordinary (teacher-aligned, lp >= log(0.5)) tokens
        ord_pool = np.flatnonzero(lp_256 >= LOG_ALIGNED)
        sel = set()
        if k_ord > 0:
            if len(ord_pool) >= k_ord:
                idxs = np.rint(np.linspace(0, len(ord_pool) - 1, k_ord)).astype(int)
                for ii in idxs:
                    sel.add(int(ord_pool[int(ii)]))
            else:
                shortages += 1
                sel.update(int(x) for x in ord_pool)
                # Backfill lowest-NLL tokens if aligned pool < k_ord
                low_order = np.argsort(nll_256, kind="stable")
                for p in low_order:
                    if len(sel) >= k_ord:
                        break
                    sel.add(int(p))
        # Fill remaining (64 - len(sel)) with highest-NLL tokens in [0, 256)
        hi_order = np.argsort(-nll_256, kind="stable")
        for p in hi_order:
            if len(sel) == 64:
                break
            sel.add(int(p))
        chosen = sorted(sel)
        assert len(chosen) == 64
        mask = np.zeros(L, dtype=bool)
        mask[[p0 + c for c in chosen]] = True
        out.append((i, mask))
    return out, shortages


def audit():
    roll = Path(r"D:\Research\results\scoring\rollouts")
    rows = [json.loads(l) for l in (roll / "student.jsonl").open(encoding="utf-8")]
    off = np.load(roll / "student_lp.npz")["offsets"]
    lp = np.load(roll / "teacher_lp.npz")["tok_lp"].astype(np.float32)

    diag = {}
    for arm in ARM_ORD_COUNT:
        items, sh = build_coverage_masks(rows, off, lp, arm, seed=0)
        nlls, offs, rels, runs_l, rl_l = [], [], [], [], []
        h = hashlib.sha256()
        for i, m in items:
            a, b = int(off[i]), int(off[i + 1])
            L = b - a
            ps = np.flatnonzero(m)
            h.update(ps.tobytes())
            p0 = int(np.flatnonzero(lp[a:b] < LOG_STRONG)[0])
            nlls.append(-lp[a + ps])
            offs.append(ps - p0)
            rels.append(ps / L)
            breaks = np.where(np.diff(ps) > 1)[0]
            starts = np.r_[0, breaks + 1]
            ends = np.r_[breaks + 1, len(ps)]
            lens = ends - starts
            runs_l.append(len(lens)); rl_l.append(float(lens.mean()))
        an = np.concatenate(nlls)
        diag[arm] = {
            "total_labels": int(sum(int(m.sum()) for _, m in items)),
            "shortages": sh,
            "mask_sha256": h.hexdigest()[:16],
            "mean_nll": round(float(an.mean()), 4),
            "p10_nll": round(float(np.percentile(an, 10)), 4),
            "p50_nll": round(float(np.median(an)), 4),
            "p90_nll": round(float(np.percentile(an, 90)), 4),
            "mean_off256": round(float(np.concatenate(offs).mean()), 2),
            "mean_runs": round(float(np.mean(runs_l)), 2),
            "mean_run_len": round(float(np.mean(rl_l)), 2),
        }
        d = diag[arm]
        print(f"  {arm:12s} | tok={d['total_labels']} | NLL mean={d['mean_nll']:.3f} p10={d['p10_nll']:.3f} p50={d['p50_nll']:.3f} | off={d['mean_off256']:6.2f} | runs={d['mean_runs']:4.1f}x{d['mean_run_len']:3.1f} | sh={sh} | sha={d['mask_sha256']}")
    out_p = Path(r"D:\Research\results\icml_v2\audit_2026_12_14\c006_e15b_e17_audit.json")
    out_p.write_text(json.dumps(diag, indent=2), encoding="utf-8")


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    cf = next(root.rglob("cf.jsonl"), None)
    fe = next(root.rglob("fork_eval.py"), None)
    return src, roll, cf, fe


def train_arm(arm, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, roll, _, _ = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(roll))
    items, sh = build_coverage_masks(rows, off, tok_lp, arm, seed=seed)
    n_sup = int(sum(int(m.sum()) for _, m in items))
    val = tr.select(rows, off, tok_lp, "all", 32, "B", 0)[:300]

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    accum = 2
    plan = [bt for ep in range(2) for bt in tr.batches(items, rows, 6144, seed + ep)]
    total = max(1, len(plan) // accum)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda")

    @torch.no_grad()
    def validate():
        model.eval()
        tl, ta, cnt = 0.0, 0.0, 0
        for bt in tr.batches(val, rows, 6144, 0):
            with torch.autocast("cuda", dtype=torch.float16):
                l, g = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
            tl += l.item() * len(bt); ta += g.item() * len(bt); cnt += len(bt)
        model.train()
        return tl / max(cnt, 1), ta / max(cnt, 1)

    t0 = time.time()
    step = 0
    v0 = validate()
    val_log = [{"step": 0, "kd": v0[0], "top1_agree": v0[1]}]
    model.train()
    for k, bt in enumerate(plan):
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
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

    out_dir = Path("/kaggle/temp/e21_adapters") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, out_dir / "adapter.pt")
    (out_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "seed": seed, "n_train_items": len(items), "shortages": sh,
        "n_supervised_tokens": n_sup, "steps": step, "train_s": round(time.time() - t0, 1), "val": val_log,
    }, indent=2))


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    ad = torch.load(Path("/kaggle/temp/e21_adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_c006") / name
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
            "n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "truncated": sum(r["finish"] == "length" for r in rs),
        }
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[C006 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    jobs = [(1, a) for a in ARM_ORD_COUNT] + [(2, a) for a in ARM_ORD_COUNT]

    def one(gpu, seed, arm):
        name = f"c006_{arm}_s{seed}"
        logd = Path("/kaggle/temp/c006_logs"); logd.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        with (logd / f"{name}.log").open("w") as fo, (logd / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name], env=env, stdout=fo, stderr=fe, check=True)
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe, check=True)
        tlog = json.loads((Path("/kaggle/temp/e21_adapters") / name / "train_log.json").read_text())
        esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
        return {"name": name, "seed": seed, "arm": arm, "total_s": round(time.time() - st, 1),
                "tokens": tlog["n_supervised_tokens"], "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(jobs), 2):
            pair = jobs[i : i + 2]
            futs = [pool.submit(one, gpu, s, arm) for gpu, (s, arm) in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    if cf_path and fe_path:
        fe_env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=f"{src}:{fe_path.parent}", USE_HUB_KERNELS="0")
        subprocess.run(
            [sys.executable, str(fe_path), "--names", *[c["name"] for c in completed],
             "--rollouts", str(roll), "--cf", str(cf_path), "--students", "/kaggle/temp/e21_adapters",
             "--dtype", "fp16", "--device", "cuda:0"],
            env=fe_env, check=True,
        )

    summary = {"experiment_id": EXPERIMENT_ID, "seeds": [1, 2], "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "e21_s1s2_summary.json").write_text(json.dumps(summary, indent=2))
    print("C006 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    elif "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
