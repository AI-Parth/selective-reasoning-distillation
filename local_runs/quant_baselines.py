"""4-bit (bitsandbytes NF4) baselines, run on the local RTX 5070 because vLLM 0.35 on Kaggle dropped bitsandbytes.
Same problems, prompt, greedy decoding, 1024-token limit and Math-Verify checker as kaggle/01_baselines.
Writes results/quant_local/<model>.summary.json (+ .jsonl) in the baseline summary format.
Usage: python local_runs/quant_baselines.py qwen3-1.7b-nf4 Qwen/Qwen3-1.7B [batch]
"""
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kaggle", "01_baselines"))
import baselines as B  # noqa: E402  (reuse load_problems and INSTR)

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "quant_local")
MAX_NEW = 1024


def grade(gold, text):  # math_verify timeouts break on Windows, so disable them here
    from math_verify import parse, verify

    try:
        p = parse(text, parsing_timeout=None)
        return bool(p) and bool(verify(parse("$" + gold + "$", parsing_timeout=None), p, timeout_seconds=None))
    except Exception:
        return False


def main(name, hf_id, bs):
    os.makedirs(OUT, exist_ok=True)
    probs = B.load_problems(int(os.environ.get("QB_LIMIT", 0)) or None)  # QB_LIMIT=n -> n per dataset (smoke)
    tok = AutoTokenizer.from_pretrained(hf_id, padding_side="left")
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                           bnb_4bit_use_double_quant=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(hf_id, quantization_config=q, device_map="cuda:0").eval()
    load_s = time.time() - t0
    mem_gb = torch.cuda.memory_allocated() / 2**30
    prompts = [tok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for p in probs]
    order = sorted(range(len(probs)), key=lambda i: len(prompts[i]))
    rows = [None] * len(probs)
    t1 = time.time()
    def gen_batch(idx):  # returns list of generated-id lists; halves the batch on CUDA OOM
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda:0")
        try:
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            return [out[j, enc["input_ids"].shape[1]:].tolist() for j in range(len(idx))]
        except RuntimeError as e:  # OutOfMemoryError and AcceleratorError("CUDA error: out of memory") both subclass it
            if "out of memory" not in str(e).lower() or len(idx) == 1:
                raise
            del enc
            torch.cuda.empty_cache()
            h = len(idx) // 2
            print(f"OOM at batch {len(idx)}, splitting", flush=True)
            return gen_batch(idx[:h]) + gen_batch(idx[h:])

    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        gens = gen_batch(idx)
        for j, i in enumerate(idx):
            gen = gens[j]
            stop = next((k + 1 for k, t in enumerate(gen) if t in (151645, 151643)), None)
            gen = gen[:stop] if stop else gen
            text = tok.decode(gen, skip_special_tokens=True)
            rows[i] = {**probs[i], "output": text, "n_tokens": len(gen),
                       "finish": "stop" if stop else "length", "correct": grade(probs[i]["answer"], text)}
        print(f"{name}: {min(b + bs, len(order))}/{len(order)} in {time.time() - t1:.0f}s", flush=True)
    gen_s = time.time() - t1
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"model": name, "hf_id": hf_id, "quant": "bnb-nf4 (local RTX 5070, HF transformers)", "mode": "full",
            "weights_gpu_gb": round(mem_gb, 2), "load_s": round(load_s, 1), "gen_s": round(gen_s, 1), "by_ds": {}}
    for ds in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds]
        summ["by_ds"][ds] = {"n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
                             "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
                             "truncated": sum(r["finish"] == "length" for r in rs)}
    json.dump(summ, open(f"{OUT}/{name}.summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 48)
