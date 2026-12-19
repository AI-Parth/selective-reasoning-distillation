"""Day 1c-MATH (03m): student rollouts on MATH train levels 1-3 (3,502 problems; MATH-500 removed) + teacher scoring.
Same pipeline and output format as 03_rollouts_scoring (GSM8K); only the problem set and MAX_NEW differ.

Stage 1 (Qwen3-0.6B, one T4 each half): per problem, 1 greedy + 1 sampled (T=0.7) rollout.
         Saves generated token ids + student top-5 logprobs per generated token.
Stage 2 (Qwen3-8B, split across both T4s): prefill-only scoring of every rollout
         (prompt_logprobs=5): teacher logprob of the student's token, its rank, and teacher top-5.
         No teacher generation -> cheap.

These arrays give, with no further GPU work:
  * disagreement labels (teacher top-1 != student token, per-token KL estimate on top-5 support)
  * premise checks: share of disagreements at low student entropy; is the teacher's top-1
    inside the student's top-3?
Outputs (/kaggle/working/rollouts): student.jsonl, student_lp.npz, teacher_lp.npz, summary.json
MODE = "smoke" -> 16 problems.  MODE = "full" -> all 7,473.
"""
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

MODE = "full"
STUDENT = "Qwen/Qwen3-0.6B"
TEACHER = "Qwen/Qwen3-8B"
OUT = "/kaggle/working/rollouts"
INSTR = "\n\nSolve the problem step by step. Put the final answer in \\boxed{}."
K = 5  # top-k stored for both models
MAX_NEW = 1024


def split_of(qid):
    return "A" if int(hashlib.md5(qid.encode()).hexdigest(), 16) % 4 else "B"


def grade(gold, text):
    from math_verify import parse, verify

    try:
        p = parse(text)
        return bool(p) and bool(verify(parse("$" + gold + "$"), p))
    except Exception:
        return False


SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus"]


def last_boxed(s):
    i = s.rfind(r"\boxed")
    if i < 0:
        i = s.rfind(r"\fbox")
        if i < 0:
            return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k].strip()
    return None


def load_math_train(max_level=3):
    from datasets import load_dataset
    test500 = {r["problem"].strip() for r in load_dataset("HuggingFaceH4/MATH-500", split="test")}
    probs = []
    for sub in SUBJECTS:
        for i, r in enumerate(load_dataset("EleutherAI/hendrycks_math", sub, split="train")):
            try:
                lvl = int(r["level"].split()[-1])
            except Exception:
                continue
            if lvl > max_level or r["problem"].strip() in test500:
                continue
            ans = last_boxed(r["solution"])
            if not ans:
                continue
            probs.append({"id": f"math-train-{sub}-{i}", "question": r["problem"], "answer": ans,
                          "level": lvl, "subject": sub})
    return probs


def load_problems():
    probs = load_math_train(3)
    probs = probs[:16] if MODE == "smoke" else probs
    for p in probs:
        p["split"] = split_of(p["id"])
    return probs


def topk_from(d, k):
    """vLLM logprob dict {token_id: Logprob} -> (ids[k], lps[k]) sorted by rank."""
    items = sorted(d.items(), key=lambda kv: kv[1].rank if kv[1].rank is not None else 1 << 30)
    items = [kv for kv in items if kv[1].rank is not None and kv[1].rank <= k][:k]
    ids = [t for t, _ in items] + [-1] * (k - len(items))
    lps = [lp.logprob for _, lp in items] + [-1e4] * (k - len(items))
    return ids, lps


def stage_student():
    from vllm import LLM, SamplingParams

    probs = load_problems()
    llm = LLM(model=STUDENT, dtype="half", max_model_len=2048, gpu_memory_utilization=0.85,
              seed=0, max_logprobs=K, enforce_eager=MODE == "smoke")
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": p["question"] + INSTR}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for p in probs]
    runs = [("greedy", SamplingParams(temperature=0.0, max_tokens=MAX_NEW, logprobs=K)),
            ("sample", SamplingParams(temperature=0.7, top_p=0.95, max_tokens=MAX_NEW, logprobs=K, seed=1))]
    rows, s_ids, s_lps, s_tok_lp = [], [], [], []
    t0 = time.time()
    for tag, sp in runs:
        outs = llm.generate(prompts, sp)
        for p, o in zip(probs, outs):
            c = o.outputs[0]
            gen = list(c.token_ids)
            for pos, d in enumerate(c.logprobs):
                ids, lps = topk_from(d, K)
                s_ids.append(ids)
                s_lps.append(lps)
                s_tok_lp.append(d[gen[pos]].logprob)
            rows.append({**p, "sample": tag, "prompt_ids": list(o.prompt_token_ids), "gen_ids": gen,
                         "output": c.text, "finish": c.finish_reason, "correct": grade(p["answer"], c.text)})
    gen_s = time.time() - t0
    offsets = np.cumsum([0] + [len(r["gen_ids"]) for r in rows])
    np.savez_compressed(f"{OUT}/student_lp.npz", offsets=offsets,
                        top_ids=np.array(s_ids, np.int32), top_lps=np.array(s_lps, np.float16),
                        tok_lp=np.array(s_tok_lp, np.float16))
    with open(f"{OUT}/student.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = {"n_rollouts": len(rows), "gen_tokens": int(offsets[-1]), "gen_s": round(gen_s, 1)}
    for tag, _ in runs:
        rs = [r for r in rows if r["sample"] == tag]
        info[f"acc_{tag}"] = round(sum(r["correct"] for r in rs) / len(rs), 4)
    json.dump(info, open(f"{OUT}/student_info.json", "w"), indent=2)
    print(json.dumps(info), flush=True)


def stage_teacher():
    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(f"{OUT}/student.jsonl", encoding="utf-8")]
    llm = LLM(model=TEACHER, dtype="half", tensor_parallel_size=2, max_model_len=2048,
              gpu_memory_utilization=0.9, seed=0, max_logprobs=K, enforce_eager=MODE == "smoke")
    sp = SamplingParams(max_tokens=1, prompt_logprobs=K)
    t_ids, t_lps, t_tok_lp, t_rank = [], [], [], []
    t0 = time.time()
    CH = 1024
    for i in range(0, len(rows), CH):
        chunk = rows[i:i + CH]
        outs = llm.generate([{"prompt_token_ids": r["prompt_ids"] + r["gen_ids"]} for r in chunk], sp)
        for r, o in zip(chunk, outs):
            plp = o.prompt_logprobs
            start = len(r["prompt_ids"])
            for pos, tid in enumerate(r["gen_ids"]):
                d = plp[start + pos]
                ids, lps = topk_from(d, K)
                t_ids.append(ids)
                t_lps.append(lps)
                t_tok_lp.append(d[tid].logprob)
                t_rank.append(d[tid].rank)
        print(f"teacher scored {min(i + CH, len(rows))}/{len(rows)} in {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(f"{OUT}/teacher_lp.npz", top_ids=np.array(t_ids, np.int32),
                        top_lps=np.array(t_lps, np.float16), tok_lp=np.array(t_tok_lp, np.float16),
                        tok_rank=np.array(t_rank, np.int32))
    json.dump({"score_s": round(time.time() - t0, 1)}, open(f"{OUT}/teacher_info.json", "w"))


def premise_stats():
    """Quick look at the two premises; the full analysis happens on Day 2."""
    s = np.load(f"{OUT}/student_lp.npz")
    t = np.load(f"{OUT}/teacher_lp.npz")
    s_top1 = s["top_ids"][:, 0]
    s_tok = None  # student's emitted token = gen_ids; reconstruct from jsonl
    gen = np.concatenate([np.array(json.loads(l)["gen_ids"], np.int32)
                          for l in open(f"{OUT}/student.jsonl", encoding="utf-8")])
    s_tok = gen
    t_top1 = t["top_ids"][:, 0]
    disagree = t_top1 != s_tok
    p = np.exp(s["top_lps"].astype(np.float32))
    ent_top5 = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)  # lower bound on true entropy
    in_top3 = (s["top_ids"][:, :3] == t_top1[:, None]).any(1)
    stats = {
        "tokens": int(len(gen)),
        "disagree_rate": round(float(disagree.mean()), 4),
        "disagree_share_low_entropy(<0.1 nats, top5 approx)": round(float((ent_top5[disagree] < 0.1).mean()), 4),
        "teacher_top1_in_student_top3 | disagree": round(float(in_top3[disagree].mean()), 4),
        "teacher_top1_in_student_top5 | disagree": round(
            float((s["top_ids"] == t_top1[:, None]).any(1)[disagree].mean()), 4),
        "student_greedy_token_is_its_top1": round(float((s_top1 == s_tok).mean()), 4),
    }
    return stats


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    subprocess.run("nvidia-smi", shell=True)
    subprocess.run(f"{sys.executable} -m pip install -q vllm 'math-verify[antlr4_13_2]' 2>&1 | tail -5",
                   shell=True)
    script = os.path.abspath(sys.argv[0])
    status = {}
    for stage, gpus in (("student", "0"), ("teacher", "0,1")):
        ts = time.time()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, TOKENIZERS_PARALLELISM="false")
        with open(f"{OUT}/{stage}.log", "w") as log:
            rc = subprocess.run([sys.executable, script, "--stage", stage], env=env,
                                stdout=log, stderr=subprocess.STDOUT).returncode
        status[stage] = {"returncode": rc, "wall_s": round(time.time() - ts, 1)}
        print(stage, status[stage], flush=True)
        if rc != 0:
            subprocess.run(f"tail -40 {OUT}/{stage}.log", shell=True)
            break
    summary = {"mode": MODE, "status": status, "total_wall_s": round(time.time() - t0, 1)}
    if all(v["returncode"] == 0 for v in status.values()) and len(status) == 2:
        summary["student"] = json.load(open(f"{OUT}/student_info.json"))
        summary["teacher"] = json.load(open(f"{OUT}/teacher_info.json"))
        summary["premises"] = premise_stats()
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--stage":
        {"student": stage_student, "teacher": stage_teacher}[sys.argv[2]]()
    else:
        main()
