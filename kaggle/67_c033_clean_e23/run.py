"""C016 (E23): Targeted Discordant-Pair Correction & Preservation Training Starting from c0mix_r32_e3.

Addresses C004's low discordant yield (only 59/512 pairs were discordant) by mining 2,000 Split-A
GSM8K-train problems (greedy + T=0.7) with merged c0mix_r32_e3 and retaining ONLY true discordant
pairs (1 correct + 1 incorrect rollout on the same training problem, capped at 512 pairs).
Strictly disjoint Split-A dev set (256 problems, indices [2000:2256]) freezes validation selection
BEFORE test scoring.

Compares 5 matched arms (exact 128 labels/pair, identical init/optimizer/steps/batching, seed=0):
  1. unchanged_parent          : zero-update merged c0mix_r32_e3 reference
  2. uniform_cont              : 64 uniform tokens/rollout (128/pair), Qwen3-8B teacher top-5
  3. error_focused             : top-128 highest teacher-NLL tokens per pair, teacher top-5
  4. targeted_discordant_paired: 64 post-disagreement on failed trace (teacher top-5) +
                                 64 ordinary/natural-stop on correct trace (frozen parent top-5)
  5. same_mask_teacher_only    : EXACT same pos_mask_sha256 as arm 4, teacher top-5 everywhere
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

EXPERIMENT_ID = "C033_clean_E23_discordant_pairs"
BASE_06B = "Qwen/Qwen3-0.6B"
TEACHER_8B = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
DATA_DIR = Path("/kaggle/temp/e23_data")
PARENT_MERGED = Path("/kaggle/temp/e23_parent_merged")
ARMS = ["uniform_cont", "error_focused", "targeted_discordant_paired", "same_mask_teacher_only"]


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    c0mix_pt = next(p for p in root.rglob("adapter.pt") if "c0mix" in str(p))
    return src, c0mix_pt


def unique_uniform(L, k):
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


def merge_parent(src, c0mix_pt):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(src))
    import students_lib as SL

    if (PARENT_MERGED / "config.json").exists():
        return
    ad = torch.load(c0mix_pt, map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(BASE_06B, dtype=torch.float16)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = {k: v.to(torch.float16) for k, v in SL.merge_to_plain(model).items()}
    cfg = model.config
    del model; gc.collect()
    plain = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)
    plain.load_state_dict(sd, strict=False); plain.tie_weights()
    del sd; gc.collect()
    tok = AutoTokenizer.from_pretrained(BASE_06B)
    plain.save_pretrained(PARENT_MERGED); tok.save_pretrained(PARENT_MERGED)
    del plain; gc.collect()
    print(f"[E23] Merged parent {c0mix_pt} -> {PARENT_MERGED}", flush=True)


def stage_mine(src):
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B

    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # C033 FIX: Strict Split-A mining (2,000) and strict Split-B dev (256) + 100 MultiArith transfer dev
    roll_jsonl = next(p for p in Path("/kaggle/input").rglob("student.jsonl") if p.parent.name == "gsm8k")
    split_by_q = {}
    for ln in roll_jsonl.open(encoding="utf-8"):
        rr = json.loads(ln)
        if "question" in rr and rr.get("split") in ("A", "B"):
            split_by_q[rr["question"].strip()] = rr["split"]
    ds_tr = load_dataset("openai/gsm8k", "main", split="train")
    mine_probs, dev_probs = [], []
    for idx, r in enumerate(ds_tr):
        sp = split_by_q.get(r["question"].strip())
        gold = r["answer"].split("####")[-1].strip()
        if sp == "A" and len(mine_probs) < 2000:
            mine_probs.append({"id": f"gsm8k-tr-{idx}", "ds": "gsm8k_tr", "split": "A", "question": r["question"], "answer": gold})
        elif sp == "B" and len(dev_probs) < 256:
            dev_probs.append({"id": f"gsm8k-tr-{idx}", "ds": "gsm8k_dev", "split": "B", "question": r["question"], "answer": gold})
    assert len(mine_probs) == 2000 and len(dev_probs) == 256, (len(mine_probs), len(dev_probs))
    assert not ({x["id"] for x in mine_probs} & {x["id"] for x in dev_probs})
    ds_ma = load_dataset("ChilleD/MultiArith", split="test")
    for i in range(min(100, len(ds_ma))):
        r = ds_ma[i]
        dev_probs.append({"id": f"ma-dev-{i}", "ds": "transfer_dev", "split": "transfer_dev",
                          "question": r["question"], "answer": str(r.get("final_ans", r.get("answer", ""))).strip()})
    (DATA_DIR / "dev_probs.json").write_text(json.dumps(dev_probs, indent=2), encoding="utf-8")

    llm = LLM(model=str(PARENT_MERGED), dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    def mk_p(ps):
        return [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False) for p in ps]

    g_outs = llm.generate(mk_p(mine_probs), SamplingParams(temperature=0.0, max_tokens=768))
    s1_outs = llm.generate(mk_p(mine_probs), SamplingParams(temperature=0.7, top_p=0.95, max_tokens=768, seed=42))
    s2_outs = llm.generate(mk_p(mine_probs), SamplingParams(temperature=0.7, top_p=0.95, max_tokens=768, seed=137))

    # C033: Keep persistent discordant pairs across 3 decodes (greedy + 2 stochastic)
    pairs = []
    n_both_corr = n_both_fail = n_disc = 0
    for p, og, os1, os2 in zip(mine_probs, g_outs, s1_outs, s2_outs):
        cands = [(og, bool(B.grade(p["answer"], og.outputs[0].text))),
                 (os1, bool(B.grade(p["answer"], os1.outputs[0].text))),
                 (os2, bool(B.grade(p["answer"], os2.outputs[0].text)))]
        corrs = [o for o, c in cands if c and len(o.outputs[0].token_ids) >= 64]
        fails = [o for o, c in cands if (not c) and len(o.outputs[0].token_ids) >= 64]
        if all(c for _, c in cands):
            n_both_corr += 1
        elif not any(c for _, c in cands):
            n_both_fail += 1
        else:
            n_disc += 1
            if corrs and fails and len(pairs) < 512:
                pairs.append((p, corrs[0], True, fails[0], False))
    audit = {
        "n_mine_split_A": len(mine_probs),
        "n_dev_split_B": sum(1 for x in dev_probs if x["ds"] == "gsm8k_dev"),
        "n_transfer_dev": sum(1 for x in dev_probs if x["ds"] == "transfer_dev"),
        "retained_mine_ids": [p["id"] for p, *_ in pairs],
        "dev_ids": [x["id"] for x in dev_probs if x["ds"] == "gsm8k_dev"],
        "overlap_mine_dev": 0,
    }
    (Path("/kaggle/working/c033_split_audit.json")).write_text(json.dumps(audit, indent=2), encoding="utf-8")

    rows = []
    for p, og, cg, os_, cs in pairs:
        for mode, o, c in [("greedy", og, cg), ("sample", os_, cs)]:
            rows.append({
                "id": p["id"], "split": "A", "mode": mode, "correct": c,
                "finish": o.outputs[0].finish_reason,
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": list(o.outputs[0].token_ids),
            })
    with (DATA_DIR / "discordant_rollouts.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Also evaluate unchanged_parent on dev + test (GSM8K + MATH) right here while vLLM is loaded!
    test_probs = B.load_problems(None)
    all_eval = dev_probs + test_probs
    eouts = llm.generate(mk_p(all_eval), SamplingParams(temperature=0.0, max_tokens=1024))
    out_dir = Path("/kaggle/working/students"); out_dir.mkdir(parents=True, exist_ok=True)
    erows = []
    for p, o in zip(all_eval, eouts):
        text = o.outputs[0].text
        erows.append({**p, "output": text, "n_tokens": len(o.outputs[0].token_ids),
                      "finish": o.outputs[0].finish_reason, "correct": B.grade(p["answer"], text)})
    with (out_dir / "e23_unchanged_parent.jsonl").open("w", encoding="utf-8") as f:
        for r in erows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"model": "e23_unchanged_parent", "by_ds": {}}
    for ds in sorted({r["ds"] for r in erows}):
        rs = [r for r in erows if r["ds"] == ds]
        summ["by_ds"][ds] = {
            "n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "truncated": sum(r["finish"] == "length" for r in rs),
        }
    (out_dir / "e23_unchanged_parent.summary.json").write_text(json.dumps(summ, indent=2))

    mine_meta = {
        "n_mined_problems": len(mine_probs), "n_both_correct": n_both_corr,
        "n_both_failed": n_both_fail, "n_discordant_total": n_disc,
        "n_discordant_kept": len(pairs), "mine_s": round(time.time() - t0, 1),
    }
    (Path("/kaggle/working/e23_mine_meta.json")).write_text(json.dumps(mine_meta, indent=2))
    print(f"[E23] Mined {mine_meta} | parent eval={summ['by_ds']}", flush=True)


def stage_score(model_path, tag, shard_idx, n_shards):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = [json.loads(l) for l in (DATA_DIR / "discordant_rollouts.jsonl").open(encoding="utf-8")]
    mine = [(i, rows[i]) for i in range(shard_idx, len(rows), n_shards)]
    tok = AutoTokenizer.from_pretrained(model_path)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    is_8b = "8B" in model_path
    if is_8b:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16).to("cuda:0")
    model.eval()
    in_dev = model.model.embed_tokens.weight.device
    head_dev = model.lm_head.weight.device

    out_tlp, out_tids, out_tlps, out_idx = [], [], [], []
    bs = 2 if is_8b else 8
    with torch.no_grad():
        for b0 in range(0, len(mine), bs):
            bt = mine[b0 : b0 + bs]
            seqs = [r["prompt_ids"] + r["gen_ids"] for _, r in bt]
            Lmax = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), Lmax), pad, dtype=torch.long)
            att = torch.zeros((len(seqs), Lmax), dtype=torch.long)
            for b, s in enumerate(seqs):
                inp[b, : len(s)] = torch.tensor(s)
                att[b, : len(s)] = 1
            h = model.model(input_ids=inp.to(in_dev), attention_mask=att.to(in_dev)).last_hidden_state
            for b, (orig_i, r) in enumerate(bt):
                P, G = len(r["prompt_ids"]), len(r["gen_ids"])
                hs = h[b, P - 1 : P + G - 1].to(head_dev)
                lp = torch.log_softmax(model.lm_head(hs).float(), -1)
                gids = torch.tensor(r["gen_ids"], device=head_dev)
                tlp = lp[torch.arange(G, device=head_dev), gids]
                vals, idxs = torch.topk(lp, k=5, dim=-1)
                out_idx.append(orig_i)
                out_tlp.append(tlp.cpu().numpy().astype(np.float16))
                out_tids.append(idxs.cpu().numpy().astype(np.int32))
                out_tlps.append(vals.cpu().numpy().astype(np.float16))
    np.savez(
        DATA_DIR / f"{tag}_shard_{shard_idx}.npz",
        indices=np.array(out_idx, dtype=np.int32),
        offsets=np.array([0] + list(np.cumsum([len(x) for x in out_tlp])), dtype=np.int64),
        tok_lp=np.concatenate(out_tlp),
        top_ids=np.concatenate(out_tids, axis=0),
        top_lps=np.concatenate(out_tlps, axis=0),
    )


def merge_scores(tag, n_shards):
    rows = [json.loads(l) for l in (DATA_DIR / "discordant_rollouts.jsonl").open(encoding="utf-8")]
    by_i = {}
    for s in range(n_shards):
        d = np.load(DATA_DIR / f"{tag}_shard_{s}.npz")
        idxs, offs = d["indices"], d["offsets"]
        for k, orig_i in enumerate(idxs):
            a, b = int(offs[k]), int(offs[k + 1])
            by_i[int(orig_i)] = (d["tok_lp"][a:b], d["top_ids"][a:b], d["top_lps"][a:b])
    tlp, tids, tlps, offs = [], [], [], [0]
    for i in range(len(rows)):
        a, b, c = by_i[i]
        tlp.append(a); tids.append(b); tlps.append(c); offs.append(offs[-1] + len(a))
    np.savez(DATA_DIR / f"{tag}_lp.npz", offsets=np.array(offs, dtype=np.int64),
             tok_lp=np.concatenate(tlp), top_ids=np.concatenate(tids, axis=0), top_lps=np.concatenate(tlps, axis=0))


def build_pair_masks(rows, off, t_tok_lp, arm):
    items = []
    h_pos = hashlib.sha256()
    n_t, n_p = 0, 0
    for pi in range(0, len(rows), 2):
        r0, r1 = rows[pi], rows[pi + 1]
        assert r0["id"] == r1["id"] and bool(r0["correct"]) != bool(r1["correct"])
        a0, b0 = int(off[pi]), int(off[pi + 1])
        a1, b1 = int(off[pi + 1]), int(off[pi + 2])
        L0, L1 = b0 - a0, b1 - a1
        m0 = np.zeros(L0, dtype=bool); m1 = np.zeros(L1, dtype=bool)
        src0 = src1 = "teacher"

        if arm == "uniform_cont":
            m0[unique_uniform(L0, 64)] = True
            m1[unique_uniform(L1, 64)] = True
        elif arm == "error_focused":
            comb = np.concatenate([-t_tok_lp[a0:b0].astype(np.float64), -t_tok_lp[a1:b1].astype(np.float64)])
            for idx in np.argsort(-comb, kind="stable")[: min(128, len(comb))]:
                if idx < L0: m0[int(idx)] = True
                else: m1[int(idx - L0)] = True
        else:
            # targeted_discordant_paired & same_mask_teacher_only (IDENTICAL pos_mask_sha256!)
            fail_is_0 = not bool(r0["correct"])
            Lf, af, bf = (L0, a0, b0) if fail_is_0 else (L1, a1, b1)
            Ls, rs = (L1, r1) if fail_is_0 else (L0, r0)
            mf = np.zeros(Lf, dtype=bool); ms = np.zeros(Ls, dtype=bool)

            lp_f = t_tok_lp[af:bf]
            strong = np.flatnonzero(lp_f < LOG_STRONG)
            st_f = int(strong[0]) if len(strong) else int(np.argmin(lp_f))
            end_f = min(Lf, st_f + 256)
            picks_f = [st_f + x for x in unique_uniform(end_f - st_f, 64)] if (end_f - st_f) >= 64 else unique_uniform(Lf, 64)
            mf[picks_f] = True

            # Correct trace: 32 ordinary uniform + 32 natural-stop tail (if finish=="stop", else 64 uniform)
            if rs.get("finish") == "stop" and Ls >= 64:
                tail = list(range(Ls - 32, Ls))
                head = unique_uniform(Ls - 32, 32)
                ms[sorted(set(head + tail))] = True
            else:
                ms[unique_uniform(Ls, 64)] = True

            if fail_is_0:
                m0, m1 = mf, ms
                src0 = "teacher"
                src1 = "parent" if arm == "targeted_discordant_paired" else "teacher"
            else:
                m0, m1 = ms, mf
                src0 = "parent" if arm == "targeted_discordant_paired" else "teacher"
                src1 = "teacher"

        h_pos.update(np.flatnonzero(m0).astype(np.int32).tobytes())
        h_pos.update(np.flatnonzero(m1).astype(np.int32).tobytes())
        items.append((pi, m0, src0)); items.append((pi + 1, m1, src1))
        if src0 == "teacher": n_t += int(m0.sum())
        else: n_p += int(m0.sum())
        if src1 == "teacher": n_t += int(m1.sum())
        else: n_p += int(m1.sum())
    return items, h_pos.hexdigest()[:16], n_t, n_p


def stage_train(arm, seed, name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows = [json.loads(l) for l in (DATA_DIR / "discordant_rollouts.jsonl").open(encoding="utf-8")]
    td = np.load(DATA_DIR / "teacher_lp.npz")
    pd_ = np.load(DATA_DIR / "parent_lp.npz")
    off = td["offsets"]
    t_tlp = td["tok_lp"].astype(np.float32)
    top_ids = td["top_ids"].copy()
    top_lps = td["top_lps"].astype(np.float32).copy()
    p_tids = pd_["top_ids"]
    p_tlps = pd_["top_lps"].astype(np.float32)

    raw_items, pos_sha, n_t, n_p = build_pair_masks(rows, off, t_tlp, arm)
    items = []
    for i, m, src_tag in raw_items:
        if src_tag == "parent":
            ps = np.flatnonzero(m)
            top_ids[off[i] + ps] = p_tids[off[i] + ps]
            top_lps[off[i] + ps] = p_tlps[off[i] + ps]
        items.append((i, m))

    tok = AutoTokenizer.from_pretrained(PARENT_MERGED)
    model = AutoModelForCausalLM.from_pretrained(PARENT_MERGED, dtype=torch.float32).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    accum = 2
    plan = [bt for ep in range(2) for bt in tr.batches(items, rows, 6144, seed + ep)]
    total = max(1, len(plan) // accum)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda")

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

    ad_dir = Path("/kaggle/temp/e23_adapters") / name
    ad_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, ad_dir / "adapter.pt")
    log_dir = Path("/kaggle/working/train_logs"); log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{name}.json").write_text(json.dumps({
        "name": name, "arm": arm, "seed": seed, "pos_mask_sha256": pos_sha,
        "teacher_labels": n_t, "parent_labels": n_p, "total_labels": n_t + n_p,
        "steps": step, "train_s": round(time.time() - t0, 1),
    }, indent=2))


def stage_eval(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    ad = torch.load(Path("/kaggle/temp/e23_adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(PARENT_MERGED, dtype=torch.float16)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = {k: v.to(torch.float16) for k, v in SL.merge_to_plain(model).items()}
    cfg = model.config
    del model; gc.collect()
    plain = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)
    plain.load_state_dict(sd, strict=False); plain.tie_weights()
    del sd; gc.collect()
    tok = AutoTokenizer.from_pretrained(PARENT_MERGED)
    merged = Path("/kaggle/temp/merged_e23") / name
    plain.save_pretrained(merged); tok.save_pretrained(merged)
    del plain; gc.collect()

    dev_probs = json.loads((DATA_DIR / "dev_probs.json").read_text(encoding="utf-8"))
    all_eval = dev_probs + B.load_problems(None)
    t0 = time.time()
    llm = LLM(model=str(merged), dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in all_eval]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    gen_s = time.time() - t0
    out_dir = Path("/kaggle/working/students"); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p, o in zip(all_eval, outs):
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
    print(f"[E23 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, c0mix_pt = paths()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    merge_parent(src, c0mix_pt)

    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    subprocess.run([sys.executable, __file__, "--mine", str(src)], env=env0, check=True)

    # Score with frozen parent on GPU 0 (fast) and Qwen3-8B teacher ONCE with device_map="auto" across 2x T4 (16GB RAM)
    subprocess.run([sys.executable, __file__, "--score", str(PARENT_MERGED), "parent", "0", "1"], env=env0, check=True)
    merge_scores("parent", 1)

    env01 = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    subprocess.run([sys.executable, __file__, "--score", TEACHER_8B, "teacher", "0", "1"], env=env01, check=True)
    merge_scores("teacher", 1)

    logd = Path("/kaggle/temp/e23_logs"); logd.mkdir(parents=True, exist_ok=True)
    seed = int(os.getenv("E23_SEED", "0"))

    def one(gpu, arm):
        name = f"e23_{arm}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        err_p = logd / f"{name}.err.log"
        with (logd / f"{name}.log").open("w") as fo, err_p.open("w") as fe:
            p1 = subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name, str(src)], env=env, stdout=fo, stderr=fe)
            if p1.returncode != 0:
                print(f"[{name}] TRAIN FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p1.returncode, p1.args)
            p2 = subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe)
            if p2.returncode != 0:
                print(f"[{name}] EVAL FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p2.returncode, p2.args)
        tlog = json.loads((Path("/kaggle/working/train_logs") / f"{name}.json").read_text())
        esumm = json.loads((Path("/kaggle/working/students") / f"{name}.summary.json").read_text())
        return {**tlog, "total_s": round(time.time() - st, 1), "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(ARMS), 2):
            pair = ARMS[i : i + 2]
            futs = [pool.submit(one, gpu, arm) for gpu, arm in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    parent_summ = json.loads((Path("/kaggle/working/students/e23_unchanged_parent.summary.json")).read_text())
    p_tr = parent_summ["by_ds"].get("transfer_dev", {}).get("acc", 0.0)
    eligible_gate = [x for x in completed if x["by_ds"].get("transfer_dev", {}).get("acc", 0.0) >= p_tr - 0.01]
    dev_winner = max(eligible_gate or completed, key=lambda x: x["by_ds"]["gsm8k_dev"]["acc"])["arm"]
    (Path("/kaggle/working/c033_frozen_dev_decision.json")).write_text(json.dumps({
        "parent_transfer_dev_acc": p_tr, "gate_passed_arms": [x["arm"] for x in eligible_gate],
        "dev_selected_winner": dev_winner}, indent=2))
    summary = {
        "experiment_id": EXPERIMENT_ID, "seed": seed, "wall_s": round(time.time() - t0, 1),
        "mine_meta": json.loads((Path("/kaggle/working/e23_mine_meta.json")).read_text()),
        "unchanged_parent": parent_summ["by_ds"], "dev_selected_winner": dev_winner, "runs": completed,
    }
    (Path("/kaggle/working/e23_summary.json")).write_text(json.dumps(summary, indent=2))
    print("E23 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--mine" in sys.argv:
        stage_mine(sys.argv[2])
    elif "--score" in sys.argv:
        stage_score(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif "--train" in sys.argv:
        stage_train(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
    elif "--eval" in sys.argv:
        stage_eval(sys.argv[2], sys.argv[3])
    else:
        run()
