"""Day 1b: Qwen3-8B (teacher, split across both T4s) writes GSM8K-train solutions in 4 styles.

Every problem gets a fixed split by hash:
  A (~75%) -> SFT data for the 0.6B students
  B (~25%) -> held out; later used for student rollouts + teacher-disagreement labels,
              so the probe is never trained on problems the student memorised.
Only verified-correct traces are used downstream, but all are saved.

MODE = "smoke": 16 problems, short generations.  MODE = "full": all 7,473.
Outputs: /kaggle/working/traces/{style}.jsonl and summary.json
"""
import hashlib
import json
import os
import subprocess
import sys
import time

MODE = "smoke"
TEACHER = "Qwen/Qwen3-8B"
OUT = "/kaggle/working/traces"

STYLES = {
    "prose": (
        "Solve the problem. Explain your reasoning step by step in clear, complete sentences. "
        "End with the final answer in \\boxed{}."
    ),
    "terse": (
        "Solve the problem using as few words as possible. Write only short numbered steps, "
        "each a single equation or calculation. No explanations. End with the final answer in \\boxed{}."
    ),
    "ledger": (
        "Solve the problem by keeping an explicit ledger of quantities. First list every given quantity "
        "as `name = value`, one per line. Then each line computes exactly one new quantity as "
        "`name = expression = value`. No other prose. End with the final answer in \\boxed{}."
    ),
    "code": (
        "Solve the problem by writing a short Python program with one variable per quantity and brief "
        "comments, storing the result in a variable named `answer`. Do not run it. After the code, "
        "give the final answer in \\boxed{}."
    ),
}


def split_of(qid):
    return "A" if int(hashlib.md5(qid.encode()).hexdigest(), 16) % 4 else "B"


def grade(gold, text):
    from math_verify import parse, verify

    try:
        p = parse(text)
        return bool(p) and bool(verify(parse("$" + gold + "$"), p))
    except Exception:
        return False


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    subprocess.run("nvidia-smi", shell=True)
    subprocess.run(f"{sys.executable} -m pip install -q vllm 'math-verify[antlr4_13_2]' 2>&1 | tail -5",
                   shell=True)
    print(f"install took {time.time() - t0:.0f}s", flush=True)

    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    smoke = MODE == "smoke"
    ds = load_dataset("openai/gsm8k", "main", split="train")
    probs = [
        {"id": f"gsm8k-train-{i}", "question": r["question"],
         "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
        for i, r in enumerate(ds)
    ]
    if smoke:
        probs = probs[:16]
    for p in probs:
        p["split"] = split_of(p["id"])

    llm = LLM(model=TEACHER, dtype="half", tensor_parallel_size=2, max_model_len=2048,
              gpu_memory_utilization=0.9, seed=0, enforce_eager=smoke)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=256 if smoke else 768)

    summary = {"mode": MODE, "teacher": TEACHER, "n_problems": len(probs), "styles": {}}
    for style, instr in STYLES.items():
        prompts = [
            tok.apply_chat_template([{"role": "user", "content": p["question"] + "\n\n" + instr}],
                                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for p in probs
        ]
        t1 = time.time()
        outs = llm.generate(prompts, sp)
        gen_s = time.time() - t1
        rows = []
        for p, o in zip(probs, outs):
            text = o.outputs[0].text
            rows.append({**p, "style": style, "instruction": instr, "output": text,
                         "n_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason,
                         "correct": grade(p["answer"], text)})
        with open(f"{OUT}/{style}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ntok = sum(r["n_tokens"] for r in rows)
        summary["styles"][style] = {
            "acc": round(sum(r["correct"] for r in rows) / len(rows), 4),
            "mean_tokens": round(ntok / len(rows), 1),
            "truncated": sum(r["finish"] == "length" for r in rows),
            "gen_s": round(gen_s, 1),
            "tok_per_s": round(ntok / max(gen_s, 1e-6), 1),
        }
        print(style, summary["styles"][style], flush=True)
        with open(f"{OUT}/summary.json", "w") as f:  # rewrite after each style: partial results survive
            json.dump(summary, f, indent=2)

    summary["total_wall_s"] = round(time.time() - t0, 1)
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
