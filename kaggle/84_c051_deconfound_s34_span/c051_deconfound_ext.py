"""C051 Extension — Seeds 3 & 4 for A/B/C/D + E_Span (Seeds 0, 1, 2) under identical shared cosine trainer.

Completes 5 paired seeds (0..4) for A_GlobalFull, B_GlobalWindow, C_WindowTop64, D_Fixed64,
plus 3 paired seeds (0..2) for historical E_Span under the EXACT same unified trainer.
"""
import gc
import hashlib
import heapq
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "c051-84-deconfound-s34-span"
MODEL_NAME = "Qwen/Qwen3-0.6B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
CAND_SPANS = [8, 16, 32, 64, 128, 256]
CACHE_DIR = Path("/kaggle/temp/c051_ext_cache")

JOBS = [
    (3, "A_GlobalFull"), (3, "B_GlobalWindow"), (3, "C_WindowTop64"), (3, "D_Fixed64"),
    (4, "A_GlobalFull"), (4, "B_GlobalWindow"), (4, "C_WindowTop64"), (4, "D_Fixed64"),
    (0, "E_Span"), (1, "E_Span"), (2, "E_Span"),
]


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    cf = next(root.rglob("cf.jsonl"), None)
    return src, roll, cf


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


def allocate_spans_to_budget(scores, target_total, cand_spans=CAND_SPANS):
    n = len(scores)
    order = np.argsort(scores, kind="stable")
    span_idx = np.zeros(n, dtype=int)
    cur_total = int(n * cand_spans[0])
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.linspace(0.05, 1.0, n)
    heap = []
    for idx in range(n):
        d = cand_spans[1] - cand_spans[0]
        heapq.heappush(heap, (-(ranks[idx] ** 3.0) / d, idx, 1))
    while heap and cur_total < target_total:
        _, idx, next_lvl = heapq.heappop(heap)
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


def build_c051_masks(rows, off, lp, arm, elig, eos_id=151645):
    n_elig = len(elig)
    budget = n_elig * 64
    chosen_by_k = [[] for _ in range(n_elig)]

    if arm == "A_GlobalFull":
        full_lp, full_ti, full_pos = [], [], []
        for k, (i, p0, L, a, b) in enumerate(elig):
            full_lp.append(lp[a:b].astype(np.float64))
            full_ti.append(np.full(L, k, dtype=np.int32))
            full_pos.append(np.arange(L, dtype=np.int32))
        order = np.lexsort((np.concatenate(full_pos), np.concatenate(full_ti), np.concatenate(full_lp)))
        sel = order[:budget]
        fti, fpos = np.concatenate(full_ti)[sel], np.concatenate(full_pos)[sel]
        for k, p in zip(fti.tolist(), fpos.tolist()):
            chosen_by_k[k].append(p)
        for k in range(n_elig):
            chosen_by_k[k].sort()
    elif arm == "B_GlobalWindow":
        win_lp, win_ti, win_pos = [], [], []
        for k, (i, p0, L, a, b) in enumerate(elig):
            win_lp.append(lp[a + p0 : a + p0 + 256].astype(np.float64))
            win_ti.append(np.full(256, k, dtype=np.int32))
            win_pos.append(np.arange(p0, p0 + 256, dtype=np.int32))
        order = np.lexsort((np.concatenate(win_pos), np.concatenate(win_ti), np.concatenate(win_lp)))
        sel = order[:budget]
        wti, wpos = np.concatenate(win_ti)[sel], np.concatenate(win_pos)[sel]
        for k, p in zip(wti.tolist(), wpos.tolist()):
            chosen_by_k[k].append(p)
        for k in range(n_elig):
            chosen_by_k[k].sort()
    elif arm == "C_WindowTop64":
        for k, (i, p0, L, a, b) in enumerate(elig):
            w = lp[a + p0 : a + p0 + 256].astype(np.float64)
            chosen_by_k[k] = [p0 + int(p) for p in np.sort(np.argsort(w, kind="stable")[:64])]
    elif arm == "D_Fixed64":
        for k, (i, p0, L, a, b) in enumerate(elig):
            chosen_by_k[k] = list(range(p0, p0 + 64))
    elif arm == "E_Span":
        scores = np.array([float((-lp[a + p0 : a + p0 + 256].astype(np.float64)).mean()) for i, p0, L, a, b in elig])
        spans = allocate_spans_to_budget(scores, budget)
        for k, (i, p0, L, a, b) in enumerate(elig):
            chosen_by_k[k] = list(range(p0, p0 + int(spans[k])))
    else:
        raise ValueError(arm)

    items, digest, counts = [], hashlib.sha256(), []
    n_st = n_md = n_al = 0
    for k, (i, p0, L, a, b) in enumerate(elig):
        ps = np.array(chosen_by_k[k], dtype=np.int32)
        m = np.zeros(L, dtype=bool)
        if len(ps):
            m[ps] = True
            vals = lp[a + ps].astype(np.float64)
            n_st += int((vals < LOG_STRONG).sum())
            n_md += int(((vals >= LOG_STRONG) & (vals < LOG_ALIGNED)).sum())
            n_al += int((vals >= LOG_ALIGNED).sum())
        items.append((i, m))
        counts.append(len(ps))
        digest.update(np.r_[i, len(ps), ps].astype("<i4").tobytes())

    tot = sum(counts)
    stats = {
        "total_labels": int(tot), "per_trace_min": int(min(counts)),
        "per_trace_median": float(np.median(counts)), "per_trace_max": int(max(counts)),
        "strong_pct": round(100.0 * n_st / tot, 2), "moderate_pct": round(100.0 * n_md / tot, 2),
        "aligned_pct": round(100.0 * n_al / tot, 2),
    }
    return items, digest.hexdigest()[:16], stats


def eval_cf_imitation(model, rows, off, top_ids, tok, cf_path, device="cuda:0"):
    import torch
    if not cf_path or not Path(cf_path).exists():
        return {}
    cf_rows = [json.loads(l) for l in Path(cf_path).open(encoding="utf-8")]
    by_row = {}
    for c in cf_rows:
        r_idx = int(c["row"])
        if rows[r_idx]["split"] == "B":
            by_row.setdefault(r_idx, []).append((int(c["pos"]), bool(c["flip"])))
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stats = {"flip_true_hit": 0, "flip_true_n": 0, "flip_false_hit": 0, "flip_false_n": 0}
    r_list = sorted(by_row.keys())
    with torch.no_grad():
        for b0 in range(0, len(r_list), 8):
            bt = r_list[b0 : b0 + 8]
            seqs = [rows[r]["prompt_ids"] + rows[r]["gen_ids"] for r in bt]
            Lmax = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), Lmax), pad, dtype=torch.long)
            att = torch.zeros((len(seqs), Lmax), dtype=torch.long)
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.tensor(s); att[bi, : len(s)] = 1
            with torch.autocast("cuda", dtype=torch.float16):
                h = model.model(input_ids=inp.to(device), attention_mask=att.to(device)).last_hidden_state
            for bi, r_idx in enumerate(bt):
                P = len(rows[r_idx]["prompt_ids"])
                positions = by_row[r_idx]
                idxs = torch.tensor([P + p - 1 for p, _ in positions], device=device)
                preds = model.lm_head(h[bi, idxs]).float().argmax(dim=-1).cpu().tolist()
                for pred_id, (p, fl) in zip(preds, positions):
                    hit = int(pred_id == int(top_ids[off[r_idx] + p, 0]))
                    if fl:
                        stats["flip_true_hit"] += hit; stats["flip_true_n"] += 1
                    else:
                        stats["flip_false_hit"] += hit; stats["flip_false_n"] += 1
    return {
        "cf_splitB_flip_true_acc": round(100.0 * stats["flip_true_hit"] / max(stats["flip_true_n"], 1), 2),
        "cf_splitB_flip_false_acc": round(100.0 * stats["flip_false_hit"] / max(stats["flip_false_n"], 1), 2),
    }


def train_arm(arm, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, roll, cf_path = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(roll))
    elig = get_eligible(rows, off, tok_lp)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    items, pos_sha, stats = build_c051_masks(rows, off, tok_lp, arm, elig, eos_id=tok.eos_token_id)
    n_sup = int(sum(int(m.sum()) for _, m in items))

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    accum = 2
    plan = [bt for ep in range(2) for bt in tr.batches(items, rows, 6144, seed + ep)]
    total = len(plan) // accum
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

    cf_metrics = eval_cf_imitation(model, rows, off, top_ids, tok, cf_path, "cuda:0")
    ad_dir = Path("/kaggle/temp/c051_ext_adapters") / name
    ad_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, ad_dir / "adapter.pt")
    (ad_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "seed": seed, "pos_mask_sha256": pos_sha,
        "mask_stats": stats, "n_supervised_tokens": n_sup, "steps": step,
        "cf_imitation": cf_metrics, "train_s": round(time.time() - t0, 1),
    }, indent=2))


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    ad = torch.load(Path("/kaggle/temp/c051_ext_adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_c051_ext") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain; gc.collect()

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
        rows.append({
            **p, "output": text, "gen_ids": list(o.outputs[0].token_ids),
            "n_tokens": len(o.outputs[0].token_ids),
            "finish": o.outputs[0].finish_reason, "correct": B.grade(p["answer"], text),
        })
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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[C051 ext eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, _, _ = paths()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME); del _m; gc.collect()

    logd = Path("/kaggle/temp/c051_ext_logs"); logd.mkdir(parents=True, exist_ok=True)
    def one(gpu, seed, arm):
        name = f"c051_{arm}_s{seed}"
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
        tlog = json.loads((Path("/kaggle/temp/c051_ext_adapters") / name / "train_log.json").read_text())
        esumm = json.loads((CACHE_DIR / f"{name}.summary.json").read_text())
        return {**tlog, "total_s": round(time.time() - st, 1), "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(JOBS), 2):
            pair = JOBS[i : i + 2]
            futs = [pool.submit(one, gpu, s, arm) for gpu, (s, arm) in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    with zipfile.ZipFile("/kaggle/working/c051_s34_span_adapters.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for c in completed:
            ap = Path("/kaggle/temp/c051_ext_adapters") / c["name"] / "adapter.pt"
            zf.write(ap, arcname=f"{c['name']}/adapter.pt")

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1), "runs": completed}
    Path("/kaggle/working/c051_s34_span_summary.json").write_text(json.dumps(summary, indent=2))
    print("C051 S34+SPAN COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
