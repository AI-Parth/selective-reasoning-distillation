"""C044 — Matched Selective-Distillation Baselines & Aligned-Coverage Generality (Qwen3-0.6B -> 8B).

Cohort: 2,013 eligible Split-A failed rollouts (p0-anchored 256-token window, 64 labels/trace = 128,832/epoch).
Stage 1: Exact base-student forward pass (2x T4 sharded) to compute exact student entropy H(P_S)
         and observed student log-prob log p_S(y_t) over the 256-token window.
Stage 2: Train & evaluate 8 matched arms (Seed 0):
  Pure 64-label selectors:
    - uniform_rand
    - student_entropy (exact H(P_S))
    - teacher_margin  (p_T(top1) - p_T(y_t))
    - dial_opd        (exact DIAL-OPD beta=0.5: L(p_S, p_T)^0.5 * |log p_T - log p_S|)
    - tip_soft_or     (TIP Soft-OR: 1 - (1 - rank(H_S)) * (1 - rank(NLL_T)))
  Aligned-coverage generality (+32 uniform aligned p_T >= 0.5 + 32 top selector):
    - entropy_cov32
    - dial_opd_cov32
    - tip_cov32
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

SEED = int(os.environ.get("C044_SEED", "0"))
EXPERIMENT_ID = f"c044-74-selectors-s{SEED}"
MODEL_NAME = "Qwen/Qwen3-0.6B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
CACHE_DIR = Path("/kaggle/temp/c044_cache")

ARMS = [
    "uniform_rand",
    "student_entropy",
    "teacher_margin",
    "dial_opd",
    "tip_soft_or",
    "entropy_cov32",
    "dial_opd_cov32",
    "tip_cov32",
]


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    return src, roll


def get_eligible(rows, off, lp):
    elig = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        s_all = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if len(s_all) and L - int(s_all[0]) >= 256:
            elig.append((i, int(s_all[0]), L, a, b))
    return elig


def stage_student_stats(shard_idx, n_shards):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, roll = paths()
    sys.path.insert(0, str(src))
    import train_lora as tr

    rows, off, _, _, tok_lp = tr.load_data(str(roll))
    elig = get_eligible(rows, off, tok_lp)
    mine = [elig[k] for k in range(shard_idx, len(elig), n_shards)]

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to("cuda:0")
    model.eval()

    out_i, out_ent, out_slp = [], [], []
    with torch.no_grad():
        for b0 in range(0, len(mine), 4):
            bt = mine[b0 : b0 + 4]
            seqs = [rows[i]["prompt_ids"] + rows[i]["gen_ids"][: p0 + 256] for i, p0, _, _, _ in bt]
            Lmax = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), Lmax), pad, dtype=torch.long)
            att = torch.zeros((len(seqs), Lmax), dtype=torch.long)
            for b, s in enumerate(seqs):
                inp[b, : len(s)] = torch.tensor(s)
                att[b, : len(s)] = 1
            h = model.model(input_ids=inp.to("cuda:0"), attention_mask=att.to("cuda:0")).last_hidden_state
            for b, (i, p0, _, _, _) in enumerate(bt):
                P = len(rows[i]["prompt_ids"])
                hs = h[b, P + p0 - 1 : P + p0 + 255]
                lp = torch.log_softmax(model.lm_head(hs).float(), dim=-1)
                p = lp.exp()
                ent = -(p * lp).sum(dim=-1)
                gids = torch.tensor(rows[i]["gen_ids"][p0 : p0 + 256], device="cuda:0")
                slp = lp[torch.arange(256, device="cuda:0"), gids]
                out_i.append(i)
                out_ent.append(ent.cpu().numpy().astype(np.float32))
                out_slp.append(slp.cpu().numpy().astype(np.float32))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_DIR / f"sstats_{shard_idx}.npz",
        row_idx=np.array(out_i, dtype=np.int32),
        ent=np.stack(out_ent, axis=0),
        slp=np.stack(out_slp, axis=0),
    )


def merge_student_stats():
    by_i = {}
    for s in range(2):
        d = np.load(CACHE_DIR / f"sstats_{s}.npz")
        for k, i in enumerate(d["row_idx"]):
            by_i[int(i)] = (d["ent"][k], d["slp"][k])
    keys = sorted(by_i.keys())
    np.savez(
        CACHE_DIR / "student_stats.npz",
        row_idx=np.array(keys, dtype=np.int32),
        ent=np.stack([by_i[k][0] for k in keys], axis=0),
        slp=np.stack([by_i[k][1] for k in keys], axis=0),
    )


def rank_norm(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="stable")
    r = np.empty_like(v, dtype=np.float64)
    r[order] = np.linspace(0.0, 1.0, len(v))
    return r


def dial_score(slp: np.ndarray, tlp: np.ndarray, beta: float = 0.5) -> np.ndarray:
    p = np.clip(np.exp(np.clip(slp, -30.0, 0.0)), 1e-12, 1.0)
    q = np.clip(np.exp(np.clip(tlp, -30.0, 0.0)), 1e-12, 1.0)
    diff_lp = np.log(q) - np.log(p)
    same = np.abs(diff_lp) < 1e-8
    log_mean = np.where(same, 0.5 * (p + q), (q - p) / np.where(same, 1.0, diff_lp))
    log_mean = np.clip(log_mean, 1e-12, 1.0)
    return (log_mean ** beta) * np.abs(diff_lp)


def select_mask(arm, row_idx, tlp, top1_lp, ent, slp):
    nll = -tlp
    aligned = np.flatnonzero(tlp >= LOG_ALIGNED)

    if arm == "uniform_rand":
        h = hashlib.sha256(f"c044_urand|{row_idx}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
        return np.sort(rng.choice(256, size=64, replace=False)).astype(int)

    if arm in ("student_entropy", "entropy_cov32"):
        score = ent
    elif arm == "teacher_margin":
        score = np.exp(np.clip(top1_lp, -30.0, 0.0)) - np.exp(np.clip(tlp, -30.0, 0.0))
    elif arm in ("dial_opd", "dial_opd_cov32"):
        score = dial_score(slp, tlp, beta=0.5)
    elif arm in ("tip_soft_or", "tip_cov32"):
        r_ent = rank_norm(ent)
        r_nll = rank_norm(nll)
        score = 1.0 - (1.0 - r_ent) * (1.0 - r_nll)
    else:
        raise ValueError(arm)

    order = np.argsort(-score, kind="stable")
    if arm.endswith("_cov32"):
        sel = set()
        if len(aligned) >= 32:
            idxs = np.rint(np.linspace(0, len(aligned) - 1, 32)).astype(int)
            sel.update(int(aligned[int(ii)]) for ii in idxs)
        else:
            sel.update(int(p) for p in aligned)
            for p in np.argsort(nll, kind="stable"):
                if len(sel) >= 32:
                    break
                sel.add(int(p))
        for p in order:
            if len(sel) == 64:
                break
            sel.add(int(p))
        chosen = np.array(sorted(sel), dtype=int)
    else:
        chosen = np.sort(order[:64]).astype(int)
    assert len(chosen) == 64
    return chosen


def build_masks(rows, off, tok_lp, top_lps, arm, elig):
    sd = np.load(CACHE_DIR / "student_stats.npz")
    smap = {int(i): (sd["ent"][k].astype(np.float64), sd["slp"][k].astype(np.float64))
            for k, i in enumerate(sd["row_idx"])}
    items, metrics = [], []
    digest = hashlib.sha256()
    for i, p0, L, a, b in elig:
        tlp = tok_lp[a + p0 : a + p0 + 256].astype(np.float64)
        top1_lp = top_lps[a + p0 : a + p0 + 256, 0].astype(np.float64)
        ent, slp = smap[i]
        j = select_mask(arm, i, tlp, top1_lp, ent, slp)
        m = np.zeros(L, dtype=bool)
        m[p0 + j] = True
        items.append((i, m))
        digest.update(np.r_[i, p0, j].astype("<i4").tobytes())
        metrics.append([
            float(-tlp[j].mean()), float(ent[j].mean()),
            int((tlp[j] < LOG_STRONG).sum()),
            int(((tlp[j] >= LOG_STRONG) & (tlp[j] < LOG_ALIGNED)).sum()),
            int((tlp[j] >= LOG_ALIGNED).sum()),
        ])
    arr = np.mean(metrics, axis=0).tolist()
    stats = {
        "n_traces": len(elig), "mean_nll": round(arr[0], 4), "mean_ent": round(arr[1], 4),
        "strong": round(arr[2], 2), "moderate": round(arr[3], 2), "aligned": round(arr[4], 2),
        "realized_aligned_pct": round(100.0 * arr[4] / 64.0, 2),
    }
    return items, digest.hexdigest()[:16], stats


def train_arm(arm, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, roll = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(roll))
    elig = get_eligible(rows, off, tok_lp)
    items, pos_sha, stats = build_masks(rows, off, tok_lp, top_lps, arm, elig)
    n_sup = int(sum(int(m.sum()) for _, m in items))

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
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    t0 = time.time()
    step = 0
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

    ad_dir = Path("/kaggle/temp/c044_adapters") / name
    ad_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, ad_dir / "adapter.pt")
    (ad_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "seed": seed, "n_train_items": len(items),
        "pos_mask_sha256": pos_sha, "mask_stats": stats,
        "n_supervised_tokens": n_sup, "steps": step, "train_s": round(time.time() - t0, 1),
    }, indent=2))


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    ad = torch.load(Path("/kaggle/temp/c044_adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_c044") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain; gc.collect()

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
    (CACHE_DIR / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[C044 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, _ = paths()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME); del _m; gc.collect()

    def sstat_gpu(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        subprocess.run([sys.executable, __file__, "--sstats", str(gpu), "2"], env=env, check=True)
    with ThreadPoolExecutor(2) as pool:
        for f in [pool.submit(sstat_gpu, g) for g in range(2)]:
            f.result()
    merge_student_stats()
    print(f"[C044] Student entropy/logprob cache built in {time.time()-t0:.1f}s", flush=True)

    logd = Path("/kaggle/temp/c044_logs"); logd.mkdir(parents=True, exist_ok=True)
    def one(gpu, arm):
        name = f"c044_{arm}_s{SEED}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        err_p = logd / f"{name}.err.log"
        with (logd / f"{name}.log").open("w") as fo, err_p.open("w") as fe:
            p1 = subprocess.run([sys.executable, __file__, "--train", arm, str(SEED), name], env=env, stdout=fo, stderr=fe)
            if p1.returncode != 0:
                print(f"[{name}] TRAIN FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p1.returncode, p1.args)
            p2 = subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe)
            if p2.returncode != 0:
                print(f"[{name}] EVAL FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p2.returncode, p2.args)
        tlog = json.loads((Path("/kaggle/temp/c044_adapters") / name / "train_log.json").read_text())
        esumm = json.loads((CACHE_DIR / f"{name}.summary.json").read_text())
        return {**tlog, "total_s": round(time.time() - st, 1), "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(ARMS), 2):
            pair = ARMS[i : i + 2]
            futs = [pool.submit(one, gpu, arm) for gpu, arm in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    summary = {"experiment_id": EXPERIMENT_ID, "seed": SEED, "wall_s": round(time.time() - t0, 1), "runs": completed}
    (Path("/kaggle/working/c044_selectors_summary.json")).write_text(json.dumps(summary, indent=2))
    print("C044 SELECTORS COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--sstats" in sys.argv:
        stage_student_stats(int(sys.argv[2]), int(sys.argv[3]))
    elif "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
