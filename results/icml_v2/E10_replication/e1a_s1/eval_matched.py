"""Evaluate merged Qwen3-0.6B adapters with vLLM (greedy, 1024 tokens, GSM8K + MATH-500 L1-3)."""
import glob
import json
import os
import re
import sys
import time

MODE = "full"
OUT = "/kaggle/working/students"
TMP = "/kaggle/temp/merged"
ONLY = ""


def merge_all(src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import students_lib as SL
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    names = []
    for ap in sorted(glob.glob(f"{src}/**/adapter.pt", recursive=True)):
        name = os.path.basename(os.path.dirname(ap))
        if ONLY and not re.search(ONLY, name):
            continue
        ad = torch.load(ap, map_location="cpu")
        if ad["arch"] == "roles":
            continue
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32)
        SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
        missing = model.load_state_dict(ad["state"], strict=False)
        assert not missing.unexpected_keys, f"{name}: unexpected keys {missing.unexpected_keys[:5]}"
        sd = SL.merge_to_plain(model)
        cfg = model.config
        plain = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        res = plain.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys, f"{name}: {res.unexpected_keys[:5]}"
        assert all(k.startswith("lm_head") for k in res.missing_keys), f"{name}: missing {res.missing_keys[:5]}"
        plain.tie_weights()
        d = f"{TMP}/{name}"
        plain.to(torch.float16).save_pretrained(d)
        tok.save_pretrained(d)
        print(f"[merged] {name}: arch {ad['arch']} rank {ad['rank']} layers {cfg.num_hidden_layers}", flush=True)
        names.append(name)
        del model, plain
    return names


def worker(name, path, src):
    sys.path.insert(0, src)
    import baselines as B
    from vllm import LLM, SamplingParams
    smoke = MODE == "smoke"
    probs = B.load_problems(8 if smoke else None)
    t0 = time.time()
    llm = LLM(model=path, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0,
              enforce_eager=smoke)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=256 if smoke else 1024))
    gen_s = time.time() - t0
    rows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        rows.append({**p, "output": text, "n_tokens": len(o.outputs[0].token_ids),
                     "finish": o.outputs[0].finish_reason, "correct": B.grade(p["answer"], text)})
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"model": name, "path": path, "mode": MODE, "gen_s": round(gen_s, 1), "by_ds": {}}
    for ds in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds]
        summ["by_ds"][ds] = {"n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
                             "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
                             "truncated": sum(r["finish"] == "length" for r in rs)}
    json.dump(summ, open(f"{OUT}/{name}.summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "--merge":
        ONLY = "^" + re.escape(sys.argv[2]) + "$"
        sys.path.insert(0, os.path.dirname(next(iter(glob.glob("/kaggle/input/**/baselines.py", recursive=True)))))
        assert merge_all("/kaggle/working/adapters") == [sys.argv[2]]
    else:
        worker(*sys.argv[2:])
