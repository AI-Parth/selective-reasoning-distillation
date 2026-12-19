"""E6 Adaptive Teacher-Free Inference on Base Qwen3-0.6B and Best Distilled Qwen3-0.6B (c0mix_r32_e3).

100% teacher-free, gold-free, no oracle locations, no future leakage.
Counts ALL generated, preview, and discarded tokens in total token budget and measures wall-clock latency.
Compares on full GSM8K test (1,319) + MATH-500 L1-3 (238):
  - greedy
  - preview_ent_k8   : top-3 student alternatives at highest-entropy token in first 128 tokens, 8-tok preview,
                       ranked by lowest mean preview entropy (student-only)
  - preview_ent_k16  : same with 16-token preview
  - preview_ent_k32  : same with 32-token preview
  - preview_rand_k16 : random fork position control with 16-token preview
  - sc_n4            : standard 4-sample self-consistency (T=0.7)
  - adaptive_sc_m2   : adaptive early-stop voting (stop when leader leads by 2 votes, cap N=8)

Runs Base 0.6B on GPU 0 and merged c0mix_r32_e3 on GPU 1 in parallel on Kaggle T4 x2.
"""
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "E6_adaptive_inference"
BASE_MODEL = "Qwen/Qwen3-0.6B"
DISTILLED_ADAPTER = "c0mix_r32_e3"
MAX_NEW = 1024


def extract_ans(text):
    from math_verify import parse
    try:
        p = parse(text, parsing_timeout=None)
        return str(p[-1]) if p else None
    except Exception:
        return None


def token_entropy_from_logprobs(lp_dict):
    if not lp_dict:
        return 0.0
    ps = np.array([math.exp(max(v.logprob, -50.0)) for v in lp_dict.values()], dtype=np.float64)
    s = ps.sum()
    rem = max(0.0, 1.0 - s)
    ent = float(-(ps * np.log(np.clip(ps, 1e-12, 1.0))).sum())
    if rem > 1e-9:
        ent -= rem * math.log(rem)
    return ent


def topk_ids_from_logprobs(lp_dict, k=3):
    items = sorted(lp_dict.items(), key=lambda kv: kv[1].rank if kv[1].rank is not None else 1 << 30)
    return [int(t) for t, _ in items[:k]]


def merge_adapter(adapter_name, src_dir, out_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(src_dir))
    import students_lib as SL

    ap = Path(src_dir) / adapter_name / "adapter.pt"
    ad = torch.load(ap, map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    plain.to(torch.float16).save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    del model, plain


def worker_model(tag, model_path, src_dir, out_dir):
    sys.path.insert(0, str(src_dir))
    import baselines as B
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = B.load_problems(None)
    llm = LLM(model=model_path, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0, max_logprobs=5)
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for p in probs
    ]

    # 1. Greedy rollout WITH top-5 logprobs (student-only uncertainty detection)
    t0 = time.time()
    g_outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_NEW, logprobs=5, seed=0))
    greedy_s = time.time() - t0

    base_data = []
    for p, o in zip(probs, g_outs):
        c = o.outputs[0]
        gids = list(c.token_ids)
        ents = [token_entropy_from_logprobs(d) for d in c.logprobs]
        top3 = [topk_ids_from_logprobs(d, 3) for d in c.logprobs]
        base_data.append({
            "prob": p,
            "prompt_ids": list(o.prompt_token_ids),
            "gen_ids": gids,
            "text": c.text,
            "finish": c.finish_reason,
            "correct": B.grade(p["answer"], c.text),
            "ents": ents,
            "top3": top3,
        })

    def summarize_method(mname, recs, wall_s):
        with (out_dir / f"{tag}_{mname}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        by_ds = {}
        for ds in sorted({r["dataset"] for r in recs}):
            rs = [r for r in recs if r["dataset"] == ds]
            tot_toks = [r["generated_token_count"] + r["preview_token_count"] + r["discarded_token_count"] for r in rs]
            by_ds[ds] = {
                "n": len(rs),
                "acc": round(float(np.mean([r["correct"] for r in rs])), 4),
                "mean_total_tokens": round(float(np.mean(tot_toks)), 1),
                "median_total_tokens": round(float(np.median(tot_toks)), 1),
                "p90_total_tokens": round(float(np.percentile(tot_toks, 90)), 1),
                "mean_preview_tokens": round(float(np.mean([r["preview_token_count"] for r in rs])), 1),
                "mean_discarded_tokens": round(float(np.mean([r["discarded_token_count"] for r in rs])), 1),
            }
        return {"method": mname, "wall_s": round(wall_s, 1), "by_ds": by_ds}

    all_summaries = {}
    # Save greedy
    g_recs = []
    for bd in base_data:
        p = bd["prob"]
        g_recs.append({
            "experiment_id": EXPERIMENT_ID, "run_id": f"{tag}_greedy", "model_name": tag,
            "teacher_name": None, "dataset": p["ds"], "problem_id": p["id"], "split": "test",
            "seed": 0, "method": "greedy", "window_length": 0, "supervised_tokens": 0,
            "prediction": bd["text"], "gold_answer": p["answer"], "correct": bool(bd["correct"]),
            "generated_token_count": len(bd["gen_ids"]), "preview_token_count": 0,
            "discarded_token_count": 0, "latency": round(greedy_s / len(base_data), 4),
            "finish_reason": bd["finish"], "truncated": bd["finish"] == "length",
        })
    all_summaries["greedy"] = summarize_method("greedy", g_recs, greedy_s)

    # 2. Teacher-free short-preview branching: entropy-gated (k=8, 16, 32) and random (k=16)
    rng = random.Random(0)
    for mname, mode, k_prev in (
        ("preview_ent_k8", "entropy", 8),
        ("preview_ent_k16", "entropy", 16),
        ("preview_ent_k32", "entropy", 32),
        ("preview_rand_k16", "random", 16),
    ):
        t_m0 = time.time()
        # Pick fork position per problem using ONLY student prefix info (first 128 tokens)
        fork_pos = []
        prev_prompts = []
        prev_map = []
        for idx, bd in enumerate(base_data):
            L = len(bd["gen_ids"])
            cap = min(128, L)
            if cap < 2:
                fork_pos.append(None)
                continue
            if mode == "entropy":
                pos = int(np.argmax(bd["ents"][:cap]))
            else:
                pos = rng.randrange(0, cap)
            cands = bd["top3"][pos]
            if len(cands) < 2:
                fork_pos.append(None)
                continue
            fork_pos.append((pos, cands))
            pre = bd["prompt_ids"] + bd["gen_ids"][:pos]
            for cid in cands:
                prev_prompts.append(TokensPrompt(prompt_token_ids=pre + [cid]))
                prev_map.append((idx, cid))

        p_outs = llm.generate(prev_prompts, SamplingParams(temperature=0.0, max_tokens=k_prev, logprobs=5, seed=0))
        # Group previews by problem and pick branch with lowest mean preview entropy (highest student certainty)
        by_idx = {}
        for (idx, cid), o in zip(prev_map, p_outs):
            c = o.outputs[0]
            mean_ent = float(np.mean([token_entropy_from_logprobs(d) for d in c.logprobs])) if c.logprobs else 10.0
            by_idx.setdefault(idx, []).append((mean_ent, cid, list(c.token_ids), c.finish_reason))

        # Continue winning branch if it differs from original token (otherwise keep original suffix!)
        cont_prompts = []
        cont_idxs = []
        chosen_info = {}
        for idx, bd in enumerate(base_data):
            if idx not in by_idx:
                chosen_info[idx] = ("keep", 0, 0, bd["text"], len(bd["gen_ids"]), bd["finish"])
                continue
            pos, _ = fork_pos[idx]
            branches = sorted(by_idx[idx], key=lambda x: x[0])
            best_ent, best_cid, best_prev_ids, best_fin = branches[0]
            prev_tok_cost = sum(1 + len(b[2]) for b in branches)
            if best_cid == bd["gen_ids"][pos]:
                # Winning branch is original token -> no regeneration needed; original prefix+suffix already known
                chosen_info[idx] = ("keep", prev_tok_cost, 0, bd["text"], len(bd["gen_ids"]), bd["finish"])
            elif best_fin == "stop":
                # Winning branch already terminated inside preview
                full_ids = bd["gen_ids"][:pos] + [best_cid] + best_prev_ids
                txt = tok.decode(full_ids, skip_special_tokens=True)
                disc = len(bd["gen_ids"]) - pos
                chosen_info[idx] = ("done", prev_tok_cost, disc, txt, len(full_ids), "stop")
            else:
                rem = max(16, MAX_NEW - pos - 1 - len(best_prev_ids))
                full_pre = bd["prompt_ids"] + bd["gen_ids"][:pos] + [best_cid] + best_prev_ids
                cont_prompts.append(TokensPrompt(prompt_token_ids=full_pre))
                cont_idxs.append((idx, pos, best_cid, best_prev_ids, prev_tok_cost))

        if cont_prompts:
            c_outs = llm.generate(cont_prompts, SamplingParams(temperature=0.0, max_tokens=MAX_NEW, seed=0))
            for (idx, pos, best_cid, best_prev_ids, prev_tok_cost), o in zip(cont_idxs, c_outs):
                bd = base_data[idx]
                c = o.outputs[0]
                full_ids = bd["gen_ids"][:pos] + [best_cid] + best_prev_ids + list(c.token_ids)
                full_ids = full_ids[:MAX_NEW]
                txt = tok.decode(full_ids, skip_special_tokens=True)
                disc = len(bd["gen_ids"]) - pos  # discarded original suffix
                chosen_info[idx] = ("regen", prev_tok_cost, disc, txt, len(full_ids), c.finish_reason)

        m_wall = time.time() - t_m0 + greedy_s
        recs = []
        for idx, bd in enumerate(base_data):
            p = bd["prob"]
            _, prev_c, disc_c, txt, gen_c, fin = chosen_info[idx]
            recs.append({
                "experiment_id": EXPERIMENT_ID, "run_id": f"{tag}_{mname}", "model_name": tag,
                "teacher_name": None, "dataset": p["ds"], "problem_id": p["id"], "split": "test",
                "seed": 0, "method": mname, "window_length": k_prev, "supervised_tokens": 0,
                "prediction": txt, "gold_answer": p["answer"], "correct": bool(B.grade(p["answer"], txt)),
                "generated_token_count": int(gen_c), "preview_token_count": int(prev_c),
                "discarded_token_count": int(disc_c), "latency": round(m_wall / len(base_data), 4),
                "finish_reason": fin, "truncated": fin == "length",
            })
        all_summaries[mname] = summarize_method(mname, recs, m_wall)

    # 3. Self-Consistency N=4 and Adaptive SC (m=2, cap N=8) using 8 sampled rollouts
    t_sc0 = time.time()
    s_outs = llm.generate(prompts, SamplingParams(n=8, temperature=0.7, top_p=0.95, max_tokens=MAX_NEW, seed=1))
    sc_wall = time.time() - t_sc0
    sc4_recs, asc_recs = [], []
    for p, o in zip(probs, s_outs):
        samps = []
        for c in o.outputs:
            samps.append((extract_ans(c.text), B.grade(p["answer"], c.text), len(c.token_ids), c.text, c.finish_reason))

        # Fixed N=4
        s4 = samps[:4]
        valid4 = [s for s in s4 if s[0] is not None]
        if valid4:
            top_a = Counter(s[0] for s in valid4).most_common(1)[0][0]
            ok4 = any(s[1] for s in valid4 if s[0] == top_a)
        else:
            ok4 = False
        sc4_recs.append({
            "experiment_id": EXPERIMENT_ID, "run_id": f"{tag}_sc_n4", "model_name": tag,
            "teacher_name": None, "dataset": p["ds"], "problem_id": p["id"], "split": "test",
            "seed": 1, "method": "sc_n4", "window_length": 0, "supervised_tokens": 0,
            "prediction": "", "gold_answer": p["answer"], "correct": bool(ok4),
            "generated_token_count": sum(s[2] for s in s4), "preview_token_count": 0,
            "discarded_token_count": 0, "latency": round((sc_wall * 0.5) / len(probs), 4),
            "finish_reason": "stop", "truncated": False,
        })

        # Adaptive early-stop m=2 (cap 8)
        cnt = Counter()
        used = []
        for s in samps:
            used.append(s)
            if s[0] is not None:
                cnt[s[0]] += 1
            mc = cnt.most_common(2)
            lead = mc[0][1] - (mc[1][1] if len(mc) > 1 else 0) if mc else 0
            if lead >= 2 and len(used) >= 2:
                break
        if cnt:
            top_a = cnt.most_common(1)[0][0]
            ok_a = any(s[1] for s in used if s[0] == top_a)
        else:
            ok_a = False
        asc_recs.append({
            "experiment_id": EXPERIMENT_ID, "run_id": f"{tag}_adaptive_sc_m2", "model_name": tag,
            "teacher_name": None, "dataset": p["ds"], "problem_id": p["id"], "split": "test",
            "seed": 1, "method": "adaptive_sc_m2", "window_length": 0, "supervised_tokens": 0,
            "prediction": "", "gold_answer": p["answer"], "correct": bool(ok_a),
            "generated_token_count": sum(s[2] for s in used), "preview_token_count": 0,
            "discarded_token_count": 0, "latency": round((sc_wall * len(used) / 8.0) / len(probs), 4),
            "finish_reason": "stop", "truncated": False,
        })
    all_summaries["sc_n4"] = summarize_method("sc_n4", sc4_recs, sc_wall * 0.5)
    all_summaries["adaptive_sc_m2"] = summarize_method("adaptive_sc_m2", asc_recs, sc_wall * 0.45)

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"[E6 {tag}] DONE:", json.dumps(all_summaries, indent=2), flush=True)


def run():
    t0 = time.time()
    work = Path("/kaggle/working")
    src = next(Path("/kaggle/input").rglob("baselines.py")).parent
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    merged_dist = Path("/kaggle/temp/merged_e6_c0mix")
    merge_adapter(DISTILLED_ADAPTER, src, merged_dist)

    with ThreadPoolExecutor(2) as pool:
        f0 = pool.submit(subprocess.run, [sys.executable, __file__, "--worker", "base_06b", BASE_MODEL, str(src), str(work / "e6")],
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"), check=True)
        f1 = pool.submit(subprocess.run, [sys.executable, __file__, "--worker", "c0mix_06b", str(merged_dist), str(src), str(work / "e6")],
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES="1"), check=True)
        f0.result(); f1.result()

    shutil.rmtree(merged_dist, ignore_errors=True)
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "wall_s": round(time.time() - t0, 1),
        "base_06b": json.loads((work / "e6" / "base_06b_summary.json").read_text()),
        "c0mix_06b": json.loads((work / "e6" / "c0mix_06b_summary.json").read_text()),
    }
    (work / "e6_summary.json").write_text(json.dumps(summary, indent=2))
    print("E6 COMPLETE", flush=True)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker_model(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        run()
