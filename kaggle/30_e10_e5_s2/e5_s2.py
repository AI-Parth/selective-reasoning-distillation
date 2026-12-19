"""E5 Consequence-Guided Distillation (CGD) + E5B Preservation Regularization.

Strictly matched global supervision budget across all arms on the exact same common eligible
failed split-A GSM8K rollouts (2,013 rollouts, 1,420 problems, target budget = 64 tokens/rollout
= 128,832 supervised tokens/epoch, rank-8 LoRA, 2 epochs, seed 0):
  1. fixed_64      : Fixed 64-token contiguous post-disagreement window [p0, p0+64)
  2. random_alloc  : Random span in {8,16,32,64,128,256} budget-matched to 128,832 tokens
  3. kl_prop       : Teacher-student disagreement/KL-proportional span in {8,16,32,64,128,256}
  4. cgd_stability : Consequence-Guided Distillation: allocates span in {8,16,32,64,128,256} by
                     cross-fitted consequence-predictor uncertainty/instability (stops when
                     downstream disagreement/consequence score stabilizes), budget-matched
  5. sparse_topkl  : BinaryOPD/TIP-style global top-disagreement token selection at exact same budget
  6. cgd_pres_0.3  : E5B Preservation Regularization: cgd_stability + 0.3 * L_preservation on
                     teacher-aligned tokens (p_T(student_tok) >= 0.5) to reduce C->I regressions

Run `--audit` locally on CPU to verify exact budget matching before pushing to Kaggle T4 x2.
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

EXPERIMENT_ID = "E5_consequence_distillation"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_NAME = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
CAND_SPANS = [8, 16, 32, 64, 128, 256]
TARGET_AVG = 64
# Learned zero-overlap prospective counterfactual consequence predictor fit strictly on E2 split-A
# (predicts B_late uncertainty AUC over k in [16..256] from prefix <= p0 features; OOS Split-B rho=+0.5052)
LEARNED_CF_WEIGHTS = {
    "mean": [2.393721, 94.653333, 0.031326, 0.824321, -0.609376, -1.608674, 0.055, 0.859167],
    "scale": [1.010222, 22.781787, 0.031316, 0.166922, 2.308606, 2.241265, 0.22798, 0.224906],
    "coef": [-0.007031, -0.011539, -0.032255, 0.012995, -0.002111, -0.00055, 0.00397, -0.007052],
    "intercept": 0.785647,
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


def allocate_spans_to_budget(scores, target_total, cand_spans=CAND_SPANS):
    """Monotonic greedy allocation from cand_spans matching target_total tokens as closely as possible.
    Higher score -> longer span (using quantile binning + exact greedy adjustment).
    """
    n = len(scores)
    order = np.argsort(scores)  # ascending
    # Start everyone at min span (8), then upgrade highest-scoring items step-by-step until budget met
    span_idx = np.zeros(n, dtype=int)
    cur_total = int(n * cand_spans[0])
    # Greedily upgrade in descending score order across levels 0->1->2->3->4->5
    # Priority: items with highest score get upgraded first, proportional to score rank
    # Compute marginal utility per token = score_rank / delta_tokens
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.linspace(0.05, 1.0, n)

    # Repeat upgrades by highest marginal utility (rank^1.5 / delta_tok)
    import heapq
    heap = []
    for idx in range(n):
        d = cand_spans[1] - cand_spans[0]
        heapq.heappush(heap, (-(ranks[idx] ** 3.0) / d, idx, 1))

    while heap and cur_total < target_total:
        neg_u, idx, next_lvl = heapq.heappop(heap)
        if span_idx[idx] != next_lvl - 1:
            continue
        delta = cand_spans[next_lvl] - cand_spans[next_lvl - 1]
        if cur_total + delta <= target_total:
            span_idx[idx] = next_lvl
            cur_total += delta
            if next_lvl + 1 < len(cand_spans):
                d2 = cand_spans[next_lvl + 1] - cand_spans[next_lvl]
                heapq.heappush(heap, (-(ranks[idx] ** 3.0) / d2, idx, next_lvl + 1))

    return np.array([cand_spans[k] for k in span_idx], dtype=int)


def build_arm_masks(rows, off, lp, arm, seed=0, top_lps=None):
    elig = get_eligible(rows, off, lp)
    n = len(elig)
    target_total = n * TARGET_AVG

    if arm == "fixed_64":
        spans = np.full(n, 64, dtype=int)
    elif arm == "random_alloc":
        rng = np.random.default_rng(seed + 101)
        scores = rng.random(n)
        spans = allocate_spans_to_budget(scores, target_total)
    elif arm == "kl_prop":
        # Score = cumulative negative teacher log-prob (disagreement magnitude) over [p0, p0+256)
        scores = np.array([-float(lp[a + p0 : a + p0 + 256].mean()) for _, p0, _, a, _ in elig])
        spans = allocate_spans_to_budget(scores, target_total)
    elif arm in ("heuristic_disagreement_persistence", "heuristic_pres_0.3"):
        # Hand-designed heuristic baseline (NOT a learned counterfactual consequence predictor):
        # late-vs-early disagreement persistence + earliness weight
        scores = []
        for _, p0, L, a, _ in elig:
            seg = lp[a + p0 : a + p0 + 256]
            early_dis = float((seg[:32] < LOG_STRONG).mean())
            late_dis = float((seg[32:] < LOG_STRONG).mean())
            persistence = late_dis / (early_dis + 0.05)
            earliness = 1.0 / (1.0 + p0 / 64.0)
            scores.append(0.5 * persistence + 0.3 * late_dis * 10.0 + 0.2 * earliness)
        spans = allocate_spans_to_budget(np.array(scores), target_total)
    elif arm == "cgd_learned_cf":
        # Actual proposed method: learned counterfactual consequence predictor (fit strictly on E2 split-A)
        prob_ok = {}
        for r in rows:
            prob_ok.setdefault(r["id"], []).append(int(r["correct"]))
        prob_diff = {pid: 1.0 - float(np.mean(v)) for pid, v in prob_ok.items()}
        mu = np.array(LEARNED_CF_WEIGHTS["mean"], dtype=np.float64)
        sc = np.array(LEARNED_CF_WEIGHTS["scale"], dtype=np.float64)
        w = np.array(LEARNED_CF_WEIGHTS["coef"], dtype=np.float64)
        b0 = float(LEARNED_CF_WEIGHTS["intercept"])
        scores = []
        for i, p0, L, a, _ in elig:
            r = rows[i]
            pre_lp = lp[a : a + max(1, p0)]
            t_tok_p = math.exp(max(float(lp[a + p0]), -50.0))
            t_top1_p = math.exp(max(float(top_lps[a + p0, 0]), -50.0)) if top_lps is not None else 0.85
            x = np.array([
                math.log1p(p0), float(len(r["prompt_ids"])), t_tok_p, t_top1_p - t_tok_p,
                float(pre_lp.mean()), float(pre_lp.min()), float((pre_lp < LOG_STRONG).mean()),
                float(prob_diff[r["id"]]),
            ], dtype=np.float64)
            scores.append(float(((x - mu) / sc) @ w + b0))
        spans = allocate_spans_to_budget(np.array(scores), target_total)
    elif arm == "sparse_topkl":
        # Global top-disagreement (lowest teacher tok_lp) token selection across the exact same eligible rollouts
        all_lps = []
        all_refs = []
        for idx_e, (i, _, L, a, b) in enumerate(elig):
            all_lps.append(lp[a:b])
            all_refs.append((idx_e, L))
        flat = np.concatenate(all_lps)
        # Lowest tok_lp = highest teacher-student surprise/KL
        top_idx = np.argpartition(flat, target_total)[:target_total]
        flat_mask = np.zeros(len(flat), dtype=bool)
        flat_mask[top_idx] = True
        out = []
        cur = 0
        for (i, _, L, _, _) in elig:
            m = flat_mask[cur : cur + L]
            cur += L
            if m.any():
                out.append((i, m))
        return out, None
    else:
        raise ValueError(arm)

    out = []
    for (i, p0, L, _, _), w in zip(elig, spans):
        m = np.zeros(L, dtype=bool)
        m[p0 : p0 + int(w)] = True
        out.append((i, m))
    return out, spans


def audit():
    folder = Path("results/scoring/rollouts")
    rows = [json.loads(l) for l in (folder / "student.jsonl").open(encoding="utf-8")]
    off = np.load(folder / "student_lp.npz")["offsets"]
    t_npz = np.load(folder / "teacher_lp.npz")
    lp = t_npz["tok_lp"].astype(np.float32)
    top_lps = t_npz["top_lps"].astype(np.float32)
    for arm in ("fixed_64", "random_alloc", "kl_prop", "heuristic_disagreement_persistence", "cgd_learned_cf", "sparse_topkl"):
        items, spans = build_arm_masks(rows, off, lp, arm, seed=0, top_lps=top_lps)
        tot = int(sum(m.sum() for _, m in items))
        dist = {int(s): int((spans == s).sum()) for s in CAND_SPANS} if spans is not None else "sparse"
        print(f"{arm:34s} | rows={len(items):4d} | sup_tokens={tot:6d} | span_dist={dist}")


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("baselines.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    cf_hits = list(root.rglob("cf.jsonl"))
    fe_hits = list(root.rglob("fork_eval.py"))
    return src, roll, (cf_hits[0] if cf_hits else None), (fe_hits[0] if fe_hits else None)


def train_arm(arm, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src, roll, _, _ = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    pres_lambda = 0.3 if arm == "heuristic_pres_0.3" else 0.0
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(roll))
    items, spans = build_arm_masks(rows, off, tok_lp, arm, seed=seed, top_lps=top_lps)
    val = tr.select(rows, off, tok_lp, "all", 64, "B", seed)
    val = [v for v in val if rows[v[0]]["sample"] == "greedy" and rows[v[0]]["src"] == 0]
    random.Random(1).shuffle(val)
    val = val[:300]

    n_sup = int(sum(m.sum() for _, m in items))
    out_dir = Path("/kaggle/working/adapters") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[E5 train] {name}: {len(items)} items, {n_sup} sup tokens/ep, pres_lambda={pres_lambda}", flush=True)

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
    val_log = []
    v0 = validate()
    val_log.append({"step": 0, "kd": v0[0], "top1_agree": v0[1]})
    rng_pres = random.Random(seed + 777)

    model.train()
    for k, bt in enumerate(plan):
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
            if pres_lambda > 0.0:
                # Sample up to 32 teacher-aligned (p_T >= 0.5) non-masked tokens per rollout in batch
                pres_bt = []
                for i, m in bt:
                    a, b = int(off[i]), int(off[i + 1])
                    aligned = np.flatnonzero((~m) & (tok_lp[a:b] >= LOG_ALIGNED))
                    if len(aligned) > 0:
                        k_pick = min(32, len(aligned))
                        picks = rng_pres.sample(aligned.tolist(), k_pick)
                        pm = np.zeros(b - a, dtype=bool)
                        pm[picks] = True
                        pres_bt.append((i, pm))
                if pres_bt:
                    l_pres, _ = tr.kd_loss(model, *tr.make_batch(pres_bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
                    loss = loss + pres_lambda * l_pres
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
        "name": name, "arm": arm, "n_train_items": len(items), "n_supervised_tokens": n_sup,
        "pres_lambda": pres_lambda, "steps": step, "train_s": round(time.time() - t0, 1), "val": val_log,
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
    merged = Path("/kaggle/temp/merged_e5") / name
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
    print(f"[E5 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    seed = int(os.getenv("E5_SEED", "2"))
    arms = ["fixed_64", "random_alloc", "kl_prop", "heuristic_disagreement_persistence", "cgd_learned_cf", "sparse_topkl"]

    def one(gpu, arm):
        name = f"e5_{arm}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        with (work / f"{name}.log").open("w") as f_out, (work / f"{name}.err.log").open("w") as f_err:
            subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name], env=env, stdout=f_out, stderr=f_err, check=True)
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=f_out, stderr=f_err, check=True)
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

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "e5_summary.json").write_text(json.dumps(summary, indent=2))
    print("E5 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    elif "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
