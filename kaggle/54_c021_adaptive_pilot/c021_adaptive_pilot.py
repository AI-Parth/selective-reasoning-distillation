"""C021: Novel Adaptive Supervision Pilot (Training-Only Adaptive Correction-Preservation Allocation).

Compares 4 equal-budget policies (exact 128,832 labels/epoch = 64 labels/rollout average across
the 2,013 eligible Split-A failed rollouts in [p0, p0+256), 0 shortages):
  1. adapt_disagree_density : Assigns k_ord(i) in {8, 16, 32, 48} inversely to strong-disagreement
                              count d_i = #(p_T < 0.1) in [p0, p0+256) (exact quartiles -> mean k_ord=26.0).
                              Localized mistakes get more preservation; dense mistakes get more correction.
  2. adapt_pres_risk        : Assigns k_ord(i) in {8, 16, 32, 48} proportionally to mean teacher prob
                              mean(p_T) in [p0, p0+256) (exact quartiles -> mean k_ord=26.0).
                              Rollouts with high existing alignment (high regression risk) get more preservation.
  3. random_var_matched     : Deterministic SHA-256 permutation of the EXACT same {8, 16, 32, 48}
                              k_ord(i) multiset across rollouts (isolates adaptive assignment from variance).
  4. fixed_26_matched       : Fixed k_ord=26/64 on every rollout (exact matched mean ordinary count!).

Freezes validation-only selection on Split-B (300 held-out Split-B rollouts) BEFORE reporting test
GSM8K (1,319) + MATH L1-3 (238). Compare against verified fixed 0/64, 16/64, 32/64 from E20!
"""
import gc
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

EXPERIMENT_ID = "C021_adaptive_supervision_pilot"
MODEL_NAME = "Qwen/Qwen3-0.6B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
ARMS = ["adapt_disagree_density", "adapt_pres_risk", "random_var_matched", "fixed_26_matched"]


def get_eligible(rows, off, lp):
    elig = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        st = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if len(st) and L - int(st[0]) >= 256:
            elig.append((i, int(st[0]), L, a, b))
    return elig


def assign_quartile_k_ord(scores: np.ndarray, higher_gets_more_pres: bool) -> list[int]:
    """Deterministic quartile mapping to {8, 16, 32, 48} preserving exact multiset counts."""
    n = len(scores)
    order = np.argsort(scores, kind="stable")
    if not higher_gets_more_pres:
        order = order[::-1]
    # Exact quartile splits
    q1, q2, q3 = n // 4, n // 2, (3 * n) // 4
    k_ords = [0] * n
    for rank, idx in enumerate(order):
        if rank < q1:
            k_ords[int(idx)] = 8
        elif rank < q2:
            k_ords[int(idx)] = 16
        elif rank < q3:
            k_ords[int(idx)] = 32
        else:
            k_ords[int(idx)] = 48
    return k_ords


def build_adaptive_masks(rows, off, lp, arm, seed=0):
    assert arm in ARMS
    elig = get_eligible(rows, off, lp)
    n = len(elig)
    d_counts = np.zeros(n, dtype=np.float64)
    mean_pt = np.zeros(n, dtype=np.float64)
    for j, (i, p0, L, a, b) in enumerate(elig):
        lp_256 = lp[a + p0 : a + p0 + 256].astype(np.float64)
        d_counts[j] = float((lp_256 < LOG_STRONG).sum())
        mean_pt[j] = float(np.exp(np.clip(lp_256, -30.0, 0.0)).mean())

    if arm == "adapt_disagree_density":
        k_ords = assign_quartile_k_ord(d_counts, higher_gets_more_pres=False)
    elif arm == "adapt_pres_risk":
        k_ords = assign_quartile_k_ord(mean_pt, higher_gets_more_pres=True)
    elif arm == "random_var_matched":
        base_k = assign_quartile_k_ord(d_counts, higher_gets_more_pres=False)
        h = hashlib.sha256(f"c021_rand_var|{seed}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
        k_ords = [int(x) for x in rng.permutation(base_k)]
    elif arm == "fixed_26_matched":
        k_ords = [26] * n

    out, shortages, realized_al = [], 0, 0
    h_pos = hashlib.sha256()
    for j, (i, p0, L, a, b) in enumerate(elig):
        k_ord = k_ords[j]
        lp_256 = lp[a + p0 : a + p0 + 256].astype(np.float64)
        nll_256 = -lp_256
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
                for p in np.argsort(nll_256, kind="stable"):
                    if len(sel) >= k_ord:
                        break
                    sel.add(int(p))
        for p in np.argsort(-nll_256, kind="stable"):
            if len(sel) == 64:
                break
            sel.add(int(p))
        chosen = sorted(sel)
        assert len(chosen) == 64
        realized_al += int((lp_256[chosen] >= LOG_ALIGNED).sum())
        h_pos.update(np.array(chosen, dtype=np.int32).tobytes())
        m = np.zeros(L, dtype=bool)
        m[[p0 + c for c in chosen]] = True
        out.append((i, m))

    meta = {
        "shortages": shortages,
        "pos_mask_sha256": h_pos.hexdigest()[:16],
        "mean_k_ord": round(float(np.mean(k_ords)), 3),
        "realized_aligned_pct": round(100.0 * realized_al / (n * 64), 2),
    }
    return out, meta


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    return src, roll


def train_arm(arm, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, roll = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(roll))
    items, meta = build_adaptive_masks(rows, off, tok_lp, arm, seed=seed)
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
        return round(tl / max(cnt, 1), 5), round(ta / max(cnt, 1), 5)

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

    ad_dir = Path("/kaggle/temp/c021_adapters") / name
    ad_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, ad_dir / "adapter.pt")
    log_dir = Path("/kaggle/working/train_logs"); log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{name}.json").write_text(json.dumps({
        "name": name, "arm": arm, "seed": seed, "n_train_items": len(items),
        "n_supervised_tokens": n_sup, "steps": step, "train_s": round(time.time() - t0, 1),
        "final_val_kd": val_log[-1]["kd"], "final_val_agree": val_log[-1]["top1_agree"],
        "val": val_log, **meta,
    }, indent=2))


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    ad = torch.load(Path("/kaggle/temp/c021_adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = {k: v.to(torch.float16) for k, v in SL.merge_to_plain(model).items()}
    cfg = model.config
    del model; gc.collect()
    plain = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)
    plain.load_state_dict(sd, strict=False); plain.tie_weights()
    del sd; gc.collect()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_c021") / name
    plain.save_pretrained(merged); tok.save_pretrained(merged)
    del plain; gc.collect()

    out_dir = Path("/kaggle/working/students"); out_dir.mkdir(parents=True, exist_ok=True)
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
    print(f"[C021 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, _ = paths()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m; gc.collect()

    seed = int(os.getenv("C021_SEED", "0"))
    logd = Path("/kaggle/temp/c021_logs"); logd.mkdir(parents=True, exist_ok=True)

    def one(gpu, arm):
        name = f"c021_{arm}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        err_p = logd / f"{name}.err.log"
        with (logd / f"{name}.log").open("w") as fo, err_p.open("w") as fe:
            p1 = subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name], env=env, stdout=fo, stderr=fe)
            if p1.returncode != 0:
                print(f"[{name}] TRAIN FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p1.returncode, p1.args)
            p2 = subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe)
            if p2.returncode != 0:
                print(f"[{name}] EVAL FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p2.returncode, p2.args)
        tlog = json.loads((Path("/kaggle/working/train_logs") / f"{name}.json").read_text())
        esumm = json.loads((Path("/kaggle/working/students") / f"{name}.summary.json").read_text())
        return {
            "name": name, "arm": arm, "total_s": round(time.time() - st, 1),
            "tokens": tlog["n_supervised_tokens"], "mean_k_ord": tlog["mean_k_ord"],
            "realized_aligned_pct": tlog["realized_aligned_pct"],
            "pos_mask_sha256": tlog["pos_mask_sha256"],
            "final_val_kd": tlog["final_val_kd"], "final_val_agree": tlog["final_val_agree"],
            "by_ds": esumm["by_ds"],
        }

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(ARMS), 2):
            pair = ARMS[i : i + 2]
            futs = [pool.submit(one, gpu, arm) for gpu, arm in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    # Freeze validation winner by lowest Split-B KD loss
    val_winner = min(completed, key=lambda x: x["final_val_kd"])["arm"]
    summary = {"experiment_id": EXPERIMENT_ID, "seed": seed, "wall_s": round(time.time() - t0, 1),
               "val_selected_winner": val_winner, "runs": completed}
    (Path("/kaggle/working/c021_summary.json")).write_text(json.dumps(summary, indent=2))
    print("C021 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
