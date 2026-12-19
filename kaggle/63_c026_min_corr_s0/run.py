"""
C026 — Minimum Corrective Supervision (Folder 63, Seed 0)
Tests how few informative corrective labels (0, 1, 2, 4, 8, 16) out of 64
restore repair capability while preserving high execution reliability.
Common feasible cohort: all Split-A failed rollouts with >=256 tokens from p0,
>=8 strong (p<0.1), >=8 moderate (0.1<=p<0.5), >=64 aligned (p>=0.5) => 1,950 traces.
56 aligned positions are HELD IDENTICALLY FIXED across strong_0..8, mod_8, rand_8.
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

SEED = int(os.environ.get("C026_SEED", "0"))
EXPERIMENT_ID = f"c026-63-min-corr-s{SEED}"
MODEL_NAME = "Qwen/Qwen3-0.6B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
ARMS = ["strong_0", "strong_1", "strong_2", "strong_4", "strong_8", "mod_8", "rand_8", "strong_16"]


def get_common_eligible(rows, off, lp):
    elig = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        s_all = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(s_all) or L - int(s_all[0]) < 256:
            continue
        p0 = int(s_all[0])
        x = lp[a + p0 : a + p0 + 256]
        n_s = int((x < LOG_STRONG).sum())
        n_m = int(((x >= LOG_STRONG) & (x < LOG_ALIGNED)).sum())
        n_a = int((x >= LOG_ALIGNED).sum())
        if n_s >= 8 and n_m >= 8 and n_a >= 64:
            elig.append((i, p0, L, a, b))
    return elig


def det_rng(tag: str, row_idx: int) -> np.random.Generator:
    h = hashlib.sha256(f"{tag}|{row_idx}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def select_c026_mask(x, arm, row_idx):
    """Select 64 positions in [0..255] with 56 aligned positions fixed for 0..8, mod_8, rand_8."""
    aligned = np.flatnonzero(x >= LOG_ALIGNED)
    strong = np.flatnonzero(x < LOG_STRONG)
    moderate = np.flatnonzero((x >= LOG_STRONG) & (x < LOG_ALIGNED))

    # 56 fixed aligned positions evenly spaced across aligned pool
    base56_idx = np.rint(np.linspace(0, len(aligned) - 1, 56)).astype(int)
    base56 = aligned[base56_idx]
    base56_set = set(int(p) for p in base56)
    rem_aligned = np.array([int(p) for p in aligned if int(p) not in base56_set], dtype=int)

    # Top-8 strong disagreements by teacher NLL (stable)
    s_order = strong[np.argsort(x[strong], kind="stable")]
    top8_strong = [int(p) for p in s_order[:8]]

    def nearest_match(targets, pool_arr):
        pool = list(int(p) for p in pool_arr)
        picked = []
        for t in targets:
            best_i = min(range(len(pool)), key=lambda idx: (abs(pool[idx] - t), pool[idx]))
            picked.append(pool.pop(best_i))
        return picked

    shortage = 0
    if arm == "strong_0":
        extra = nearest_match(top8_strong, rem_aligned)
        chosen = sorted(list(base56_set) + extra)
    elif arm in ("strong_1", "strong_2", "strong_4", "strong_8"):
        k = int(arm.split("_")[1])
        s_pick = top8_strong[:k]
        a_fill = nearest_match(top8_strong[k:], rem_aligned)
        chosen = sorted(list(base56_set) + s_pick + a_fill)
    elif arm == "mod_8":
        m_pick = nearest_match(top8_strong, moderate)
        chosen = sorted(list(base56_set) + m_pick)
    elif arm == "rand_8":
        rng = det_rng("c026_rand8", row_idx)
        unused = [int(p) for p in range(256) if int(p) not in base56_set]
        # Position-bin-matched (32-token bins) random sampling
        chosen_ex, used_ex = [], set()
        for t in top8_strong:
            b_id = t // 32
            cands = [p for p in unused if (p // 32) == b_id and p not in used_ex]
            if not cands:
                cands = [p for p in unused if p not in used_ex]
            p_sel = int(rng.choice(cands))
            chosen_ex.append(p_sel)
            used_ex.add(p_sel)
        chosen = sorted(list(base56_set) + chosen_ex)
    elif arm == "strong_16":
        # 48 evenly spaced aligned + up to 16 strong (backfill from remaining aligned if <16 strong)
        base48_idx = np.rint(np.linspace(0, len(aligned) - 1, 48)).astype(int)
        base48_set = set(int(p) for p in aligned[base48_idx])
        k_s = min(16, len(s_order))
        if k_s < 16:
            shortage = 16 - k_s
        s_pick = [int(p) for p in s_order[:k_s]]
        if len(s_pick) < 16:
            rem_a48 = [int(p) for p in aligned if int(p) not in base48_set]
            need = 16 - len(s_pick)
            fill_idx = np.rint(np.linspace(0, len(rem_a48) - 1, need)).astype(int)
            s_pick += [rem_a48[int(ii)] for ii in fill_idx]
        chosen = sorted(list(base48_set) + s_pick)
    else:
        raise ValueError(arm)

    assert len(chosen) == 64 and len(set(chosen)) == 64
    return np.array(chosen, dtype=int), shortage


def build_masks(rows, off, lp, arm, elig):
    items, metrics = [], []
    digest = hashlib.sha256()
    total_shortage = 0
    for i, p0, L, a, b in elig:
        x = lp[a + p0 : a + p0 + 256].astype(np.float64)
        j, sh = select_c026_mask(x, arm, i)
        total_shortage += sh
        m = np.zeros(L, dtype=bool)
        m[p0 + j] = True
        items.append((i, m))
        digest.update(np.r_[i, p0, j].astype("<i4").tobytes())
        gap = int(np.max(np.diff(np.r_[-1, j, 256])) - 1)
        dist = float(np.abs(np.arange(256)[:, None] - j).min(1).mean())
        metrics.append([
            gap, dist, float(-x[j].mean()),
            int((x[j] < LOG_STRONG).sum()),
            int(((x[j] >= LOG_STRONG) & (x[j] < LOG_ALIGNED)).sum()),
            int((x[j] >= LOG_ALIGNED).sum()),
        ])
    stats = dict(zip(["gap", "distance", "nll", "strong", "moderate", "aligned"], np.mean(metrics, axis=0).tolist()))
    stats["shortage_tokens"] = int(total_shortage)
    stats["n_traces"] = len(elig)
    return items, digest.hexdigest()[:16], stats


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
    elig = get_common_eligible(rows, off, tok_lp)
    items, pos_sha, stats = build_masks(rows, off, tok_lp, arm, elig)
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
    assert len(plan) % accum == 0
    total = max(1, len(plan) // accum)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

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
            if step in (50, 100, total):
                v = validate()
                val_log.append({"step": step, "kd": v[0], "top1_agree": v[1]})
                print(f"[{name}] step {step}/{total} val_agree={v[1]:.4f}", flush=True)

    out_dir = Path("/kaggle/working/adapters") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, out_dir / "adapter.pt")
    (out_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "seed": seed, "n_train_items": len(items),
        "pos_mask_sha256": pos_sha, "mask_stats": stats,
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
    merged = Path("/kaggle/temp/merged_c026") / name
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
    print(f"[C026 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME); del _m

    def one(gpu, arm):
        name = f"c026_{arm}_s{SEED}"
        logd = Path("/kaggle/working/c026_logs"); logd.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        with (logd / f"{name}.log").open("w") as fo, (logd / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--train", arm, str(SEED), name], env=env, stdout=fo, stderr=fe, check=True)
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe, check=True)
        tlog = json.loads((work / "adapters" / name / "train_log.json").read_text())
        esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
        return {
            "name": name, "arm": arm, "total_s": round(time.time() - st, 1),
            "tokens": tlog["n_supervised_tokens"], "pos_mask_sha256": tlog["pos_mask_sha256"],
            "mask_stats": tlog["mask_stats"], "by_ds": esumm["by_ds"],
        }

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(ARMS), 2):
            pair = ARMS[i : i + 2]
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

    summary = {"experiment_id": EXPERIMENT_ID, "seed": SEED, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "c026_summary.json").write_text(json.dumps(summary, indent=2))
    print("C026 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
