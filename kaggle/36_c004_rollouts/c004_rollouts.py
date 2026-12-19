"""C004 Stage 1: Fresh On-Policy Paired Rollouts + Teacher & Frozen-Parent Scoring from c0mix_r32_e3.

Selects 512 mixed training problems (384 GSM8K Split-A + 128 MATH Split-A) and 256 strictly disjoint
development/validation problems (192 GSM8K Split-A + 64 MATH Split-A) using deterministic SHA-256
sorting — guaranteed ZERO overlap with Split B, E14, GSM8K test, and MATH-500 test.

For each of the 512 train problems:
  - Generates 2 fresh on-policy continuations from merged c0mix_r32_e3 (T=0.6, p=0.95, max_tokens=1024, seeds 101/102)
  - Scores all 1,024 continuations with BOTH:
      1. Frozen parent c0mix_r32_e3 (vLLM prompt_logprobs=5) -> parent_lp.npz
      2. Teacher Qwen/Qwen3-8B (vLLM TP=2, prompt_logprobs=5) -> teacher_lp.npz
  - Evaluates parent greedy baseline on the 256 disjoint dev problems -> parent_dev.jsonl
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BASE_06B = "Qwen/Qwen3-0.6B"
TEACHER = "Qwen/Qwen3-8B"
K = 5


def sha256_key(s):
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()


def topk_from(d, k):
    items = sorted(d.items(), key=lambda kv: kv[1].logprob, reverse=True)[:k]
    ids = [int(i) for i, _ in items]
    lps = [float(v.logprob) for _, v in items]
    while len(ids) < k:
        ids.append(ids[-1] if ids else 0)
        lps.append(-50.0)
    return ids, lps


def find_inputs():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    gsm_roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    math_roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "math")
    return src, gsm_roll, math_roll


def select_disjoint_problems(gsm_roll, math_roll):
    def uniq_split_a(roll_dir, ds_tag):
        seen = {}
        for l in (roll_dir / "student.jsonl").open(encoding="utf-8"):
            r = json.loads(l)
            if r["split"] != "A":
                continue
            pid = r["id"]
            if pid not in seen:
                seen[pid] = {"ds": ds_tag, "id": pid, "question": r["question"], "answer": r["answer"]}
        items = list(seen.values())
        items.sort(key=lambda x: sha256_key(x["id"]))
        return items

    g_all = uniq_split_a(gsm_roll, "gsm8k")
    m_all = uniq_split_a(math_roll, "math")
    train_probs = g_all[:384] + m_all[:128]
    dev_probs = g_all[384 : 384 + 192] + m_all[128 : 128 + 64]
    assert not ({x["id"] for x in train_probs} & {x["id"] for x in dev_probs})
    return train_probs, dev_probs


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


def gen_and_score_parent(merged_dir, src, work):
    sys.path.insert(0, str(src))
    import baselines as B
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    train_probs = json.loads((work / "c004_train_probs.json").read_text(encoding="utf-8"))
    dev_probs = json.loads((work / "c004_dev_probs.json").read_text(encoding="utf-8"))

    llm = LLM(model=str(merged_dir), dtype="half", max_model_len=2048, gpu_memory_utilization=0.88, seed=0, max_logprobs=K)
    ltok = llm.get_tokenizer()

    # 1. Generate 2 fresh on-policy sampled continuations per train problem
    prompts_tr = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for p in train_probs]
    rows = []
    for s_idx, seed in enumerate((101, 102)):
        outs = llm.generate(prompts_tr, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=1024, seed=seed))
        for p, o in zip(train_probs, outs):
            txt = o.outputs[0].text
            gids = list(o.outputs[0].token_ids)
            pids = list(o.prompt_token_ids)
            # Keep total <= 2000 tokens for clean TP=2 scoring
            if len(pids) + len(gids) > 2000:
                gids = gids[: max(1, 2000 - len(pids))]
            rows.append({
                **p, "sample_idx": s_idx, "gen_seed": seed,
                "prompt_ids": pids, "gen_ids": gids, "output": txt,
                "finish": o.outputs[0].finish_reason, "correct": bool(B.grade(p["answer"], txt)),
            })

    # Sort by (id, sample_idx) so pairs are adjacent
    rows.sort(key=lambda r: (r["id"], r["sample_idx"]))
    with (work / "c004_rollouts.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2. Score all 1,024 rollouts with frozen parent c0mix_r32_e3
    sp = SamplingParams(max_tokens=1, prompt_logprobs=K)
    p_ids, p_lps, p_tok_lp = [], [], []
    outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"] + r["gen_ids"]) for r in rows], sp)
    for r, o in zip(rows, outs):
        plp = o.prompt_logprobs
        start = len(r["prompt_ids"])
        for pos, tid in enumerate(r["gen_ids"]):
            d = plp[start + pos]
            ids, lps = topk_from(d, K)
            p_ids.append(ids); p_lps.append(lps); p_tok_lp.append(d[tid].logprob)

    offsets = np.cumsum([0] + [len(r["gen_ids"]) for r in rows])
    np.savez_compressed(work / "c004_offsets.npz", offsets=offsets)
    np.savez_compressed(work / "c004_parent_lp.npz",
                        top_ids=np.array(p_ids, np.int32),
                        top_lps=np.array(p_lps, np.float16),
                        tok_lp=np.array(p_tok_lp, np.float16))

    # 3. Parent greedy baseline on 256 disjoint dev problems
    prompts_dev = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False) for p in dev_probs]
    d_outs = llm.generate(prompts_dev, SamplingParams(temperature=0.0, max_tokens=1024))
    dev_rows = []
    for p, o in zip(dev_probs, d_outs):
        txt = o.outputs[0].text
        dev_rows.append({**p, "output": txt, "n_tokens": len(o.outputs[0].token_ids),
                         "finish": o.outputs[0].finish_reason, "correct": bool(B.grade(p["answer"], txt))})
    with (work / "parent_dev.jsonl").open("w", encoding="utf-8") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[C004-data] parent generated & scored {len(rows)} train rollouts ({len(p_tok_lp)} tok) + {len(dev_rows)} dev.", flush=True)


def score_teacher(work):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    rows = [json.loads(l) for l in (work / "c004_rollouts.jsonl").open(encoding="utf-8")]
    llm = LLM(model=TEACHER, dtype="half", tensor_parallel_size=2, max_model_len=2048,
              gpu_memory_utilization=0.90, seed=0, max_logprobs=K)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=K)
    t_ids, t_lps, t_tok_lp = [], [], []
    CH = 256
    for i in range(0, len(rows), CH):
        chunk = rows[i : i + CH]
        outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"] + r["gen_ids"]) for r in chunk], sp)
        for r, o in zip(chunk, outs):
            plp = o.prompt_logprobs
            start = len(r["prompt_ids"])
            for pos, tid in enumerate(r["gen_ids"]):
                d = plp[start + pos]
                ids, lps = topk_from(d, K)
                t_ids.append(ids); t_lps.append(lps); t_tok_lp.append(d[tid].logprob)
    np.savez_compressed(work / "c004_teacher_lp.npz",
                        top_ids=np.array(t_ids, np.int32),
                        top_lps=np.array(t_lps, np.float16),
                        tok_lp=np.array(t_tok_lp, np.float16))
    print(f"[C004-data] Qwen3-8B scored {len(rows)} rollouts ({len(t_tok_lp)} tok).", flush=True)


def run():
    t0 = time.time()
    src, gsm_roll, math_roll = find_inputs()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)

    train_probs, dev_probs = select_disjoint_problems(gsm_roll, math_roll)
    (work / "c004_train_probs.json").write_text(json.dumps(train_probs, ensure_ascii=False), encoding="utf-8")
    (work / "c004_dev_probs.json").write_text(json.dumps(dev_probs, ensure_ascii=False), encoding="utf-8")

    merged = Path("/kaggle/temp/merged_c0mix")
    merge_parent(src, merged)

    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    subprocess.run([sys.executable, __file__, "--parent", str(merged), str(src), str(work)], env=env0, check=True)
    shutil.rmtree(merged, ignore_errors=True)

    env01 = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    subprocess.run([sys.executable, __file__, "--teacher", str(work)], env=env01, check=True)

    # Pair summary stats
    rows = [json.loads(l) for l in (work / "c004_rollouts.jsonl").open(encoding="utf-8")]
    both_ok = both_fail = disc = 0
    for i in range(0, len(rows), 2):
        c0, c1 = rows[i]["correct"], rows[i + 1]["correct"]
        if c0 and c1: both_ok += 1
        elif (not c0) and (not c1): both_fail += 1
        else: disc += 1
    dev_rows = [json.loads(l) for l in (work / "parent_dev.jsonl").open(encoding="utf-8")]
    manifest = {
        "wall_s": round(time.time() - t0, 1),
        "n_train_problems": len(train_probs), "n_dev_problems": len(dev_probs),
        "pair_types": {"both_correct": both_ok, "both_failed": both_fail, "discordant": disc},
        "parent_dev_acc": {
            ds: round(sum(r["correct"] for r in dev_rows if r["ds"] == ds) / max(1, sum(r["ds"] == ds for r in dev_rows)), 4)
            for ds in ("gsm8k", "math")
        },
    }
    (work / "c004_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("C004 DATA COMPLETE:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    if "--parent" in sys.argv:
        gen_and_score_parent(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif "--teacher" in sys.argv:
        score_teacher(Path(sys.argv[2]))
    else:
        run()
