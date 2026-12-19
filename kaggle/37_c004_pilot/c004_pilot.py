"""C004 Stage 2: Paired Correction & Preservation Training Pilot Starting from c0mix_r32_e3.

Attaches Stage 1 (`parthasati/small-model-c004-data`) containing 512 mixed Split-A train pairs
(1,024 fresh on-policy rollouts from c0mix_r32_e3, scored by BOTH frozen parent and Qwen3-8B)
and 256 strictly disjoint Split-A dev problems.

Compares 5 matched arms (exact 128 labels/pair = 65,536 labels/epoch, identical init, optimizer,
steps, batching, rank-8 LoRA delta on top of merged c0mix_r32_e3, 2 epochs, lr=1e-4):
  1. unchanged_parent    : c0mix_r32_e3 zero-update reference
  2. uniform_cont        : 64 uniform/rollout (128/pair), teacher targets
  3. error_focused       : top 128 teacher-surprise tokens within each pair, teacher targets
  4. paired_corr_pres    : Discordant = 64 post-disagreement on fail (teacher) + 32 ordinary + 32
                           final-step/natural-stop on success (frozen parent); both-correct = 64/rollout
                           (frozen parent); both-failed = 64/rollout (teacher)
  5. paired_teacher_only : EXACT same mask as paired_corr_pres, using teacher targets everywhere
"""
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "C004_paired_corr_pres_pilot"
BASE_06B = "Qwen/Qwen3-0.6B"
LOG_STRONG = math.log(0.1)


def find_inputs():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    c004_dir = next(root.rglob("c004_rollouts.jsonl")).parent
    return src, c004_dir


def unique_uniform(L, k):
    """Return exactly min(L, k) unique sorted indices in [0, L)."""
    if L <= 0 or k <= 0:
        return []
    if L <= k:
        return list(range(L))
    raw = np.rint(np.linspace(0, L - 1, k)).astype(int).tolist()
    sel = set(raw)
    for p in range(L):
        if len(sel) == k:
            break
        sel.add(p)
    return sorted(sel)[:k]


def build_pair_masks(rows, off, t_tok_lp, arm):
    """Return list of (row_idx, mask_bool, target_source_str ['teacher'|'parent']) + audit dict."""
    assert arm in ("uniform_cont", "error_focused", "paired_corr_pres", "paired_teacher_only")
    assert len(rows) % 2 == 0
    items = []
    shortages = 0
    tot_teacher_lbl = 0
    tot_parent_lbl = 0

    for pi in range(0, len(rows), 2):
        r0, r1 = rows[pi], rows[pi + 1]
        assert r0["id"] == r1["id"]
        a0, b0 = int(off[pi]), int(off[pi + 1])
        a1, b1 = int(off[pi + 1]), int(off[pi + 2])
        L0, L1 = b0 - a0, b1 - a1
        m0 = np.zeros(L0, dtype=bool)
        m1 = np.zeros(L1, dtype=bool)
        src0 = src1 = "teacher"

        if arm == "uniform_cont":
            p0s = unique_uniform(L0, 64)
            p1s = unique_uniform(L1, 64)
            m0[p0s] = True; m1[p1s] = True
            if len(p0s) < 64 or len(p1s) < 64: shortages += 1
        elif arm == "error_focused":
            # Rank all positions across the pair by teacher NLL (-tok_lp)
            nll0 = -t_tok_lp[a0:b0].astype(np.float64)
            nll1 = -t_tok_lp[a1:b1].astype(np.float64)
            comb = np.concatenate([nll0, nll1])
            k_pick = min(128, len(comb))
            if k_pick < 128: shortages += 1
            order = np.argsort(-comb, kind="stable")[:k_pick]
            for idx in order:
                if idx < L0: m0[int(idx)] = True
                else: m1[int(idx - L0)] = True
        else:
            # paired_corr_pres or paired_teacher_only (EXACT same mask!)
            c0, c1 = bool(r0["correct"]), bool(r1["correct"])
            if c0 != c1:
                # Discordant pair!
                fail_is_0 = not c0
                Lf, af, bf, rf = (L0, a0, b0, r0) if fail_is_0 else (L1, a1, b1, r1)
                Ls, as_, bs, rs = (L1, a1, b1, r1) if fail_is_0 else (L0, a0, b0, r0)
                mf = np.zeros(Lf, dtype=bool)
                ms = np.zeros(Ls, dtype=bool)

                # Failed trace: 64 positions spanning next 256 tokens after first strong teacher disagreement
                lp_f = t_tok_lp[af:bf]
                strong = np.flatnonzero(lp_f < LOG_STRONG)
                start_f = int(strong[0]) if len(strong) else int(np.argmin(lp_f))
                end_f = min(Lf, start_f + 256)
                span_f = end_f - start_f
                if span_f >= 64:
                    picks_f = [start_f + x for x in unique_uniform(span_f, 64)]
                else:
                    # Backfill from earlier tokens if near end
                    picks_f = unique_uniform(Lf, 64)
                    if len(picks_f) < 64: shortages += 1
                mf[picks_f] = True

                # Successful trace: 32 ordinary positions + 32 final-step / natural stopping positions
                # Never teach synthetic stop at truncation: only include final tail if finish == "stop"
                sel_s = set()
                if rs.get("finish") == "stop" and Ls >= 32:
                    tail_start = max(0, Ls - 32)
                    sel_s.update(range(tail_start, Ls))
                    body_len = tail_start
                    if body_len >= 32:
                        sel_s.update(unique_uniform(body_len, 32))
                    else:
                        sel_s.update(unique_uniform(Ls, 64))
                else:
                    sel_s.update(unique_uniform(Ls, 64))
                # Deterministic backfill to exact 64
                if len(sel_s) < min(64, Ls):
                    for p in range(Ls):
                        if len(sel_s) == min(64, Ls): break
                        sel_s.add(p)
                if len(sel_s) < 64: shortages += 1
                ms[sorted(sel_s)[:64]] = True

                if fail_is_0:
                    m0, m1 = mf, ms
                    src0 = "teacher"
                    src1 = "parent" if arm == "paired_corr_pres" else "teacher"
                else:
                    m0, m1 = ms, mf
                    src0 = "parent" if arm == "paired_corr_pres" else "teacher"
                    src1 = "teacher"
            else:
                # Shared prespecified policy for both-correct and both-failed: 64 uniform/rollout
                p0s = unique_uniform(L0, 64)
                p1s = unique_uniform(L1, 64)
                m0[p0s] = True; m1[p1s] = True
                if len(p0s) < 64 or len(p1s) < 64: shortages += 1
                if c0 and c1 and arm == "paired_corr_pres":
                    src0 = src1 = "parent"
                else:
                    src0 = src1 = "teacher"

        for ridx, mm, s_tag in ((pi, m0, src0), (pi + 1, m1, src1)):
            c = int(mm.sum())
            if c > 0:
                items.append((ridx, mm, s_tag))
                if s_tag == "teacher": tot_teacher_lbl += c
                else: tot_parent_lbl += c

    h = hashlib.sha256()
    for ridx, mm, s_tag in items:
        h.update(f"{ridx}:{s_tag}:".encode() + np.flatnonzero(mm).tobytes())
    audit_info = {
        "arm": arm, "n_items": len(items), "total_labels": tot_teacher_lbl + tot_parent_lbl,
        "teacher_labels": tot_teacher_lbl, "parent_labels": tot_parent_lbl,
        "shortages": shortages, "mask_sha256": h.hexdigest()[:16],
    }
    return items, audit_info


def merge_parent(src, merged_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(src))
    import students_lib as SL

    ad = torch.load(Path(src) / "c0mix_r32_e3" / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(BASE_06B, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(BASE_06B)
    plain.to(torch.float16).save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    del model, plain


def make_mixed_batch(batch, rows, off, t_ids, t_lps, p_ids, p_lps, pad_id, device):
    import torch
    seqs, sel_b, sel_t, tids, tlps = [], [], [], [], []
    for b, (i, m, src_tag) in enumerate(batch):
        r = rows[i]
        P = len(r["prompt_ids"])
        seqs.append(r["prompt_ids"] + r["gen_ids"])
        ps = np.nonzero(m)[0]
        sel_b += [b] * len(ps)
        sel_t += [P + int(p) - 1 for p in ps]
        if src_tag == "teacher":
            tids.append(t_ids[off[i] + ps])
            tlps.append(t_lps[off[i] + ps])
        else:
            tids.append(p_ids[off[i] + ps])
            tlps.append(p_lps[off[i] + ps])
    L = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        inp[b, : len(s)] = torch.tensor(s)
        att[b, : len(s)] = 1
    return (inp.to(device), att.to(device), None,
            torch.tensor(sel_b, device=device), torch.tensor(sel_t, device=device),
            torch.from_numpy(np.concatenate(tids)).long().to(device),
            torch.from_numpy(np.concatenate(tlps)).float().to(device))


def train_and_eval_arm(arm, seed, name, parent_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, c004_dir = find_inputs()
    sys.path.insert(0, str(src))
    import baselines as B
    import students_lib as SL
    import train_lora as tr
    from vllm import LLM, SamplingParams

    work = Path("/kaggle/working")
    rows = [json.loads(l) for l in (c004_dir / "c004_rollouts.jsonl").open(encoding="utf-8")]
    off = np.load(c004_dir / "c004_offsets.npz")["offsets"]
    t_npz = np.load(c004_dir / "c004_teacher_lp.npz")
    p_npz = np.load(c004_dir / "c004_parent_lp.npz")
    t_ids, t_lps, t_tok_lp = t_npz["top_ids"], t_npz["top_lps"].astype(np.float32), t_npz["tok_lp"].astype(np.float32)
    p_ids, p_lps = p_npz["top_ids"], p_npz["top_lps"].astype(np.float32)

    items, audit_info = build_pair_masks(rows, off, t_tok_lp, arm)
    print(f"[{name}] mask audit: {audit_info}", flush=True)

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(parent_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    model = AutoModelForCausalLM.from_pretrained(parent_dir, dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    # Build deterministic micro-batches (token budget 6144, accum=2, 2 epochs)
    def make_plan():
        out = []
        for ep in range(2):
            rng = random.Random(seed + ep)
            order = list(items)
            rng.shuffle(order)
            cur, cur_max = [], 0
            for it in order:
                L = len(rows[it[0]]["prompt_ids"]) + len(rows[it[0]]["gen_ids"])
                if cur and max(cur_max, L) * (len(cur) + 1) > 6144:
                    out.append(cur); cur, cur_max = [], 0
                cur.append(it); cur_max = max(cur_max, L)
            if cur: out.append(cur)
        return out

    accum = 2
    plan = make_plan()
    total = max(1, len(plan) // accum)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    step = 0
    model.train()
    for k, bt in enumerate(plan):
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = tr.kd_loss(model, *make_mixed_batch(bt, rows, off, t_ids, t_lps, p_ids, p_lps, pad_id, "cuda:0"))
        scaler.scale(loss / accum).backward()
        if (k + 1) % accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
    train_s = round(time.time() - t0, 1)

    ad_dir = work / "adapters" / name
    ad_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, ad_dir / "adapter.pt")

    # Merge LoRA delta into parent_dir -> merged_eval
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    merged = Path("/kaggle/temp/merged_c004") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain
    torch.cuda.empty_cache()

    # Evaluate on BOTH 256 disjoint Split-A Dev AND Official GSM8K + MATH L1-3
    dev_probs = json.loads((c004_dir / "c004_dev_probs.json").read_text(encoding="utf-8"))
    test_probs = B.load_problems(None)
    all_probs = [{**p, "eval_split": "dev"} for p in dev_probs] + [{**p, "eval_split": "test"} for p in test_probs]

    llm = LLM(model=str(merged), dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in all_probs]
    te0 = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    eval_s = round(time.time() - te0, 1)

    st_dir = work / "students"
    st_dir.mkdir(parents=True, exist_ok=True)
    eval_rows = []
    for p, o in zip(all_probs, outs):
        txt = o.outputs[0].text
        eval_rows.append({
            "eval_split": p["eval_split"], "ds": p["ds"], "id": p["id"],
            "answer": p["answer"], "output": txt, "n_tokens": len(o.outputs[0].token_ids),
            "finish": o.outputs[0].finish_reason, "correct": bool(B.grade(p["answer"], txt)),
        })
    with (st_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_bucket = {}
    for sp_tag in ("dev", "test"):
        sub = [r for r in eval_rows if r["eval_split"] == sp_tag]
        for ds in sorted({r["ds"] for r in sub}):
            rs = [r for r in sub if r["ds"] == ds]
            by_bucket[f"{sp_tag}::{ds}"] = {
                "n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
                "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
                "truncated": sum(r["finish"] == "length" for r in rs),
            }
    summ = {"name": name, "arm": arm, "seed": seed, "steps": step, "train_s": train_s, "eval_s": eval_s,
            "mask_audit": audit_info, "by_bucket": by_bucket}
    (st_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[C004] {name} (train={train_s}s eval={eval_s}s): {by_bucket}", flush=True)


def run():
    t0 = time.time()
    src, c004_dir = find_inputs()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)

    parent_dir = Path("/kaggle/temp/parent_c0mix")
    merge_parent(src, parent_dir)

    seed = int(os.getenv("C004_SEED", "0"))
    arms = ["uniform_cont", "error_focused", "paired_corr_pres", "paired_teacher_only"]

    def worker(gpu, arm):
        name = f"c004_{arm}_s{seed}"
        logd = Path("/kaggle/temp/c004_logs"); logd.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        with (logd / f"{name}.log").open("w") as fo, (logd / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--arm", arm, str(seed), name, str(parent_dir)],
                           env=env, stdout=fo, stderr=fe, check=True)
        return json.loads((work / "students" / f"{name}.summary.json").read_text())

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(arms), 2):
            pair = arms[i : i + 2]
            futs = [pool.submit(worker, gpu, arm) for gpu, arm in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    # Validation-only winner (strictly on disjoint 256-problem dev set!)
    dev_scores = {c["name"]: 0.75 * c["by_bucket"]["dev::gsm8k"]["acc"] + 0.25 * c["by_bucket"]["dev::math"]["acc"] for c in completed}
    val_winner = max(dev_scores, key=dev_scores.get)
    summary = {"experiment_id": EXPERIMENT_ID, "seed": seed, "wall_s": round(time.time() - t0, 1),
               "dev_selected_winner": val_winner, "dev_scores": dev_scores, "runs": completed}
    (work / "c004_pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("C004 PILOT COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--arm" in sys.argv:
        train_and_eval_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        run()
