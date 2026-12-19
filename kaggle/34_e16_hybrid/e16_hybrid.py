"""E16 Hybrid Supervision (Priority 3, 2026-12-14): Disagreement Anchors + Local Continuation + Uniform Coverage.

All 3 candidates use the EXACT same 2,013 eligible split-A rollouts, common 256-token region [p0, p0+256),
and EXACTLY 64 supervised labels/rollout (128,832 labels/epoch, rank-8 LoRA, 2 epochs, seed 0):
  1. hybrid_full           : 16 high-NLL anchors + 32 following continuation tokens (2 per anchor) + 16 uniform
  2. ablate_no_continuation: 32 high-NLL anchors + 32 uniform (removes continuation blocks at constant 64 labels)
  3. ablate_no_uniform     : 16 high-NLL anchors + 48 following continuation tokens (3 per anchor; removes uniform)

Validation-only selection on Split B (validation KD / top-1 agreement) freezes the single candidate
before reporting held-out test accuracy (all 3 arms are logged for full transparency).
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

EXPERIMENT_ID = "E16_hybrid_supervision"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_NAME = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)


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


def pick_spaced_top_nll(nll_256, k, min_gap, max_pos):
    """Deterministically pick k highest-NLL positions in [0, max_pos] with spacing >= min_gap."""
    order = np.argsort(-nll_256[: max_pos + 1], kind="stable")
    picked = []
    for idx in order:
        p = int(idx)
        if all(abs(p - q) >= min_gap for q in picked):
            picked.append(p)
            if len(picked) == k:
                break
    # Deterministic fallback if spacing was too tight
    if len(picked) < k:
        for idx in order:
            p = int(idx)
            if p not in picked:
                picked.append(p)
                if len(picked) == k:
                    break
    return sorted(picked)


def build_hybrid_masks(rows, off, lp, arm, seed=0):
    assert arm in ("hybrid_full", "ablate_no_continuation", "ablate_no_uniform")
    elig = get_eligible(rows, off, lp)
    out = []
    for i, p0, L, a, b in elig:
        nll_256 = -lp[a + p0 : a + p0 + 256].astype(np.float64)
        sel = set()
        if arm == "hybrid_full":
            anchors = pick_spaced_top_nll(nll_256, 16, min_gap=3, max_pos=253)
            for anc in anchors:
                sel.add(anc)
                sel.add(anc + 1)
                sel.add(anc + 2)
            # Add 16 uniform positions
            unif = np.rint(np.linspace(0, 255, 16)).astype(int).tolist()
            for u in unif:
                sel.add(int(u))
        elif arm == "ablate_no_continuation":
            anchors = pick_spaced_top_nll(nll_256, 32, min_gap=2, max_pos=255)
            sel.update(anchors)
            unif = np.rint(np.linspace(0, 255, 32)).astype(int).tolist()
            for u in unif:
                sel.add(int(u))
        elif arm == "ablate_no_uniform":
            anchors = pick_spaced_top_nll(nll_256, 16, min_gap=4, max_pos=252)
            for anc in anchors:
                sel.add(anc)
                sel.add(anc + 1)
                sel.add(anc + 2)
                sel.add(anc + 3)

        # Deterministic backfill across [0, 256) on uniform grid if deduplication reduced count < 64
        if len(sel) < 64:
            grid = np.rint(np.linspace(0, 255, 256)).astype(int).tolist()
            # Pick missing positions evenly spaced
            missing = [g for g in grid if g not in sel]
            need = 64 - len(sel)
            step_idx = np.rint(np.linspace(0, len(missing) - 1, need)).astype(int)
            for si in step_idx:
                sel.add(missing[int(si)])
            # Final safety pass if rounding collided
            for m in missing:
                if len(sel) == 64:
                    break
                sel.add(m)
        elif len(sel) > 64:
            sel = set(sorted(sel)[:64])

        chosen = sorted(sel)
        assert len(chosen) == 64
        mask = np.zeros(L, dtype=bool)
        mask[[p0 + c for c in chosen]] = True
        assert int(mask.sum()) == 64
        out.append((i, mask))
    return out


def audit():
    roll = Path(r"D:\Research\results\scoring\rollouts")
    rows = [json.loads(l) for l in (roll / "student.jsonl").open(encoding="utf-8")]
    off = np.load(roll / "student_lp.npz")["offsets"]
    lp = np.load(roll / "teacher_lp.npz")["tok_lp"].astype(np.float32)

    diag = {}
    for arm in ("hybrid_full", "ablate_no_continuation", "ablate_no_uniform"):
        items = build_hybrid_masks(rows, off, lp, arm, seed=0)
        nlls, runs_l, rl_l = [], [], []
        h = hashlib.sha256()
        for i, m in items:
            a, b = int(off[i]), int(off[i + 1])
            ps = np.flatnonzero(m)
            h.update(ps.tobytes())
            nlls.append(-lp[a + ps])
            breaks = np.where(np.diff(ps) > 1)[0]
            starts = np.r_[0, breaks + 1]
            ends = np.r_[breaks + 1, len(ps)]
            lens = ends - starts
            runs_l.append(len(lens))
            rl_l.append(float(lens.mean()))
        an = np.concatenate(nlls)
        diag[arm] = {
            "n_rollouts": len(items),
            "total_labels": int(sum(int(m.sum()) for _, m in items)),
            "mask_sha256": h.hexdigest()[:16],
            "mean_nll": round(float(an.mean()), 4),
            "mean_runs": round(float(np.mean(runs_l)), 2),
            "mean_run_len": round(float(np.mean(rl_l)), 2),
        }
        print(f"  {arm:24s} | tok={diag[arm]['total_labels']} | meanNLL={diag[arm]['mean_nll']:.3f} | runs={diag[arm]['mean_runs']:4.1f} x {diag[arm]['mean_run_len']:4.1f} | sha={diag[arm]['mask_sha256']}")
    out_p = Path(r"D:\Research\results\icml_v2\audit_2026_12_14\e16_mask_audit.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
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
    items = build_hybrid_masks(rows, off, tok_lp, arm, seed=seed)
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
                print(f"[{name}] step {step}/{total} val_kd={v[0]:.4f} val_agree={v[1]:.4f}", flush=True)

    out_dir = Path("/kaggle/working/adapters") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, out_dir / "adapter.pt")
    (out_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "seed": seed, "n_train_items": len(items),
        "n_supervised_tokens": n_sup, "steps": step, "train_s": round(time.time() - t0, 1), "val": val_log,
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
    merged = Path("/kaggle/temp/merged_e16") / name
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
    print(f"[E16 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    seed = int(os.getenv("E16_SEED", "0"))
    arms = ["hybrid_full", "ablate_no_continuation", "ablate_no_uniform"]

    def train_one(gpu, arm):
        name = f"e16_{arm}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        with (work / f"{name}.train.log").open("w") as fo, (work / f"{name}.train.err").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name], env=env, stdout=fo, stderr=fe, check=True)
        return json.loads((work / "adapters" / name / "train_log.json").read_text())

    # Train all 3 arms first, select frozen winner strictly by Split-B validation KD loss!
    tlogs = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(arms), 2):
            pair = arms[i : i + 2]
            futs = [pool.submit(train_one, gpu, arm) for gpu, arm in enumerate(pair)]
            tlogs.extend(f.result() for f in futs)

    frozen_winner = min(tlogs, key=lambda x: x["val"][-1]["kd"])["name"]
    print(f"[E16] Validation-only frozen candidate (min Split-B val KD): {frozen_winner}", flush=True)

    # Evaluate all 3 arms for complete reporting (while recording which was frozen pre-test)
    def eval_one(gpu, arm):
        name = f"e16_{arm}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        with (work / f"{name}.eval.log").open("w") as fo, (work / f"{name}.eval.err").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe, check=True)
        return json.loads((work / "students" / f"{name}.summary.json").read_text())

    evals = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(arms), 2):
            pair = arms[i : i + 2]
            futs = [pool.submit(eval_one, gpu, arm) for gpu, arm in enumerate(pair)]
            evals.extend(f.result() for f in futs)

    if cf_path and fe_path:
        fe_env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=f"{src}:{fe_path.parent}", USE_HUB_KERNELS="0")
        subprocess.run(
            [sys.executable, str(fe_path), "--names", *[f"e16_{a}_s{seed}" for a in arms],
             "--rollouts", str(roll), "--cf", str(cf_path), "--students", str(work / "adapters"),
             "--dtype", "fp16", "--device", "cuda:0"],
            env=fe_env, check=True,
        )

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "seed": seed,
        "val_frozen_candidate": frozen_winner,
        "wall_s": round(time.time() - t0, 1),
        "train_logs": tlogs,
        "evals": evals,
    }
    (work / "e16_summary.json").write_text(json.dumps(summary, indent=2))
    print("E16 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    elif "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
