"""E15 Controlled 2 x 2 Factorial: Grouping (Isolated vs Contiguous) x Selection (Random vs High Teacher NLL).

Common eligible cohort: 2,013 failed split-A GSM8K rollouts (1,420 problems), common 256-token
region [p0, p0+256), EXACTLY 64 supervised labels per rollout (128,832 labels/epoch), rank-8 LoRA,
2 epochs, identical initialization, optimizer, batching, loss scaling, and training order.

Four coarse position bins of 64 tokens each: [0,64), [64,128), [128,192), [192,256).
Every cell allocates EXACTLY 16 labels in each of the 4 bins (4 x 16 = 64):
  1. random_isolated    : 16 strictly nonadjacent random positions per bin (64 total, 64 runs of len 1)
  2. random_contiguous  : 1 random 16-token contiguous block per bin (4 separated blocks of 16)
  3. highnll_isolated   : 16 strictly nonadjacent high-NLL positions per bin (greedy/DP max-NLL)
  4. highnll_contiguous : 1 highest-mean-NLL 16-token contiguous block per bin (4 separated blocks of 16)

All random choices use deterministic SHA-256 seeds (no process-dependent Python hash()).
Run `--audit` on CPU to inspect exact balance diagnostics and residual confounds before training.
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

EXPERIMENT_ID = "E15_fragmentation_factorial"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_NAME = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)


def sha256_seed(*parts):
    h = hashlib.sha256("::".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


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


def pick_random_nonadjacent(rng, lo, hi, k):
    """Pick k strictly nonadjacent integers in [lo, hi) using stars-and-bars bijection."""
    n = hi - lo
    # Available slack after reserving (k-1) mandatory 1-step gaps:
    slack = n - (2 * k - 1)
    assert slack >= 0, f"Cannot place {k} nonadjacent in {n}"
    # Choose k positions from [0, k + slack) and shift j-th by j
    raw = sorted(rng.sample(range(k + slack), k))
    return [lo + r + j for j, r in enumerate(raw)]


def pick_highnll_nonadjacent_dp(nll_bin, k):
    """Exact dynamic programming: pick k strictly nonadjacent indices in [0, len(nll_bin)) maximizing sum(nll)."""
    n = len(nll_bin)
    NEG_INF = -1e18
    # dp[j][t] = max sum picking t nonadjacent items from [0..j]
    dp = np.full((n + 1, k + 1), NEG_INF, dtype=np.float64)
    take = np.zeros((n + 1, k + 1), dtype=bool)
    for j in range(n + 1):
        dp[j, 0] = 0.0
    for j in range(1, n + 1):
        val = float(nll_bin[j - 1])
        prev_idx = max(0, j - 2)
        for t in range(1, min(k, (j + 1) // 2) + 1):
            skip = dp[j - 1, t]
            pick = dp[prev_idx, t - 1] + val
            if pick > skip:
                dp[j, t] = pick
                take[j, t] = True
            else:
                dp[j, t] = skip
    # Backtrack
    res = []
    j, t = n, k
    while t > 0:
        if take[j, t]:
            res.append(j - 1)
            j = max(0, j - 2)
            t -= 1
        else:
            j -= 1
    res.reverse()
    assert len(res) == k
    assert all(res[m + 1] - res[m] >= 2 for m in range(k - 1))
    return res


def build_factorial_masks(rows, off, lp, arm, seed=0):
    assert arm in ("random_isolated", "random_contiguous", "highnll_isolated", "highnll_contiguous")
    elig = get_eligible(rows, off, lp)
    out = []
    for i, p0, L, a, b in elig:
        nll_256 = -lp[a + p0 : a + p0 + 256].astype(np.float64)
        mask = np.zeros(L, dtype=bool)
        rng = random.Random(sha256_seed("e15", arm, seed, rows[i]["id"], i))
        chosen = []
        for b_idx in range(4):
            lo = b_idx * 64
            hi = lo + 64
            # Reserve 1-token boundary margin on bin starts (b_idx > 0) so blocks/tokens never touch across bins
            eff_lo = lo + (1 if b_idx > 0 else 0)
            eff_hi = hi
            if arm == "random_contiguous":
                s = rng.randint(eff_lo, eff_hi - 16)
                chosen.extend(range(s, s + 16))
            elif arm == "random_isolated":
                chosen.extend(pick_random_nonadjacent(rng, eff_lo, eff_hi, 16))
            elif arm == "highnll_contiguous":
                best_s, best_v = eff_lo, -1e18
                for s in range(eff_lo, eff_hi - 16 + 1):
                    v = float(nll_256[s : s + 16].sum())
                    if v > best_v:
                        best_v = v
                        best_s = s
                chosen.extend(range(best_s, best_s + 16))
            elif arm == "highnll_isolated":
                rel_picks = pick_highnll_nonadjacent_dp(nll_256[eff_lo:eff_hi], 16)
                chosen.extend(eff_lo + p for p in rel_picks)

        assert len(chosen) == 64 and len(set(chosen)) == 64
        chosen.sort()
        # Verify strict grouping invariants
        diffs = np.diff(chosen)
        if arm.endswith("_isolated"):
            assert (diffs >= 2).all(), f"Adjacent tokens in {arm}!"
        else:
            breaks = np.where(diffs > 1)[0]
            assert len(breaks) == 3, f"Expected 4 separated blocks of 16, got {len(breaks)+1}"
        mask[[p0 + c for c in chosen]] = True
        assert int(mask.sum()) == 64
        out.append((i, mask))
    return out


def audit():
    roll = Path(r"D:\Research\results\scoring\rollouts")
    rows = [json.loads(l) for l in (roll / "student.jsonl").open(encoding="utf-8")]
    off = np.load(roll / "student_lp.npz")["offsets"]
    lp = np.load(roll / "teacher_lp.npz")["tok_lp"].astype(np.float32)

    arms = ["random_isolated", "random_contiguous", "highnll_isolated", "highnll_contiguous"]
    diag = {}
    for arm in arms:
        items = build_factorial_masks(rows, off, lp, arm, seed=0)
        nlls, rels, abs_off, runs_l, rl_l = [], [], [], [], []
        h = hashlib.sha256()
        for i, m in items:
            a, b = int(off[i]), int(off[i + 1])
            L = b - a
            ps = np.flatnonzero(m)
            h.update(ps.tobytes())
            strong = np.flatnonzero(lp[a:b] < LOG_STRONG)
            p0 = int(strong[0])
            nlls.append(-lp[a + ps])
            rels.append(ps / L)
            abs_off.append(ps - p0)
            breaks = np.where(np.diff(ps) > 1)[0]
            starts = np.r_[0, breaks + 1]
            ends = np.r_[breaks + 1, len(ps)]
            lens = ends - starts
            runs_l.append(len(lens))
            rl_l.append(float(lens.mean()))
        an = np.concatenate(nlls)
        ar = np.concatenate(rels)
        ao = np.concatenate(abs_off)
        diag[arm] = {
            "n_rollouts": len(items),
            "total_labels": int(sum(int(m.sum()) for _, m in items)),
            "mask_sha256": h.hexdigest()[:16],
            "mean_nll": round(float(an.mean()), 4),
            "p50_nll": round(float(np.median(an)), 4),
            "p90_nll": round(float(np.percentile(an, 90)), 4),
            "mean_offset_in_256": round(float(ao.mean()), 2),
            "mean_rel_pos": round(float(ar.mean()), 4),
            "mean_runs": round(float(np.mean(runs_l)), 2),
            "mean_run_len": round(float(np.mean(rl_l)), 2),
        }
    out_p = Path(r"D:\Research\results\icml_v2\audit_2026_12_14\e15_balance_diagnostics.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(f"Saved E15 balance diagnostics to {out_p}")
    for arm, d in diag.items():
        print(f"  {arm:20s} | tok={d['total_labels']} | meanNLL={d['mean_nll']:.3f} (p50={d['p50_nll']:.3f}, p90={d['p90_nll']:.3f}) | off256={d['mean_offset_in_256']:6.2f} | rel={d['mean_rel_pos']:.3f} | runs={d['mean_runs']:4.1f} x {d['mean_run_len']:4.1f} | sha={d['mask_sha256']}")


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
    items = build_factorial_masks(rows, off, tok_lp, arm, seed=seed)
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
    val_log = [{"step": 0, "kd": validate()[0]}]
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
    merged = Path("/kaggle/temp/merged_e15") / name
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
    print(f"[E15 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    seed = int(os.getenv("E15_SEED", "0"))
    arms = ["random_isolated", "random_contiguous", "highnll_isolated", "highnll_contiguous"]

    def one(gpu, arm):
        name = f"e15_{arm}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        with (work / f"{name}.log").open("w") as fo, (work / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name], env=env, stdout=fo, stderr=fe, check=True)
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe, check=True)
        tlog = json.loads((work / "adapters" / name / "train_log.json").read_text())
        esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
        return {"name": name, "arm": arm, "total_s": round(time.time() - st, 1),
                "tokens": tlog["n_supervised_tokens"], "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(arms), 2):
            pair = arms[i : i + 2]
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

    summary = {"experiment_id": EXPERIMENT_ID, "seed": seed, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "e15_summary.json").write_text(json.dumps(summary, indent=2))
    print("E15 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    elif "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
