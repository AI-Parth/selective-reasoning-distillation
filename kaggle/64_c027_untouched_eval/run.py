"""
C027 — Untouched Generalization Evaluation (Folder 64)
Evaluates frozen base + E5 + E20/E21 Qwen3-0.6B checkpoints on:
  - Related (GSM-derived): apple/GSM-Symbolic (500 deterministic items)
  - Independent #1: MU-NLPC/Calc-mawps (test)
  - Independent #2: ChilleD/MultiArith (test)
  - Independent #3: math-ai/amc23 (test)
Checks exact normalized-text overlap against GSM8K train/test before scoring.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPERIMENT_ID = "c027-64-untouched-eval"
MODEL_NAME = "Qwen/Qwen3-0.6B"

MODELS = [
    "base_qwen3_06b",
    "e5_sparse_topkl_s0", "e5_sparse_topkl_s1", "e5_sparse_topkl_s2",
    "e5_kl_prop_s0", "e5_kl_prop_s1", "e5_kl_prop_s2",
    "c006_cov_0pct_s0", "c006_cov_0pct_s1", "c006_cov_0pct_s2",
    "c006_cov_25pct_s0", "c006_cov_25pct_s1", "c006_cov_25pct_s2",
    "c006_cov_50pct_s0", "c006_cov_50pct_s1", "c006_cov_50pct_s2",
    "c006_cov_75pct_s0",
    "c006_cov_100pct_s0",
]


def norm_q(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def sha256_str(s: str) -> str:
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()


def extract_gsm_gold(ans: str) -> str:
    if "####" in str(ans):
        return str(ans).rsplit("####", 1)[1].strip().replace(",", "")
    return str(ans).strip().replace(",", "")


def build_benchmarks():
    from datasets import load_dataset

    gsm_train_qs = {norm_q(r["question"]) for r in load_dataset("openai/gsm8k", "main", split="train")}
    gsm_test_qs = {norm_q(r["question"]) for r in load_dataset("openai/gsm8k", "main", split="test")}

    items = []
    overlap_report = {}

    # 1. apple/GSM-Symbolic (related GSM-derived, 500 deterministic items)
    try:
        ds = load_dataset("apple/GSM-Symbolic", "main", split="test")
        rows = []
        for i, r in enumerate(ds):
            q = r.get("question") or r.get("original_question")
            a = extract_gsm_gold(r.get("answer", ""))
            rows.append({"ds": "gsm_symbolic_500", "category": "related_gsm_derived",
                         "id": f"gsmsym-{i}", "question": q, "answer": a})
        rows.sort(key=lambda x: sha256_str(x["question"]))
        rows = rows[:500]
        ov_tr = sum(1 for x in rows if norm_q(x["question"]) in gsm_train_qs)
        ov_te = sum(1 for x in rows if norm_q(x["question"]) in gsm_test_qs)
        overlap_report["gsm_symbolic_500"] = {"n": len(rows), "gsm8k_train_exact_overlap": ov_tr, "gsm8k_test_exact_overlap": ov_te}
        items.extend(rows)
    except Exception as e:
        overlap_report["gsm_symbolic_500"] = {"error": str(e)}

    # 2. MU-NLPC/Calc-mawps (independent, MIT)
    try:
        ds = load_dataset("MU-NLPC/Calc-mawps", split="test")
        rows = []
        for i, r in enumerate(ds):
            q = r.get("question") or r.get("input")
            a = str(r.get("result") if r.get("result") is not None else r.get("answer", "")).strip()
            if q and a:
                rows.append({"ds": "calc_mawps", "category": "independent_non_gsm",
                             "id": f"mawps-{i}", "question": q, "answer": a})
        ov_tr = sum(1 for x in rows if norm_q(x["question"]) in gsm_train_qs)
        ov_te = sum(1 for x in rows if norm_q(x["question"]) in gsm_test_qs)
        overlap_report["calc_mawps"] = {"n": len(rows), "gsm8k_train_exact_overlap": ov_tr, "gsm8k_test_exact_overlap": ov_te}
        items.extend(rows)
    except Exception as e:
        overlap_report["calc_mawps"] = {"error": str(e)}

    # 3. ChilleD/MultiArith (independent)
    try:
        ds = load_dataset("ChilleD/MultiArith", split="test")
        rows = []
        for i, r in enumerate(ds):
            q = r.get("question")
            a = str(r.get("final_ans") if r.get("final_ans") is not None else r.get("answer", "")).strip()
            if q and a:
                rows.append({"ds": "multiarith", "category": "independent_non_gsm",
                             "id": f"multiarith-{i}", "question": q, "answer": a})
        ov_tr = sum(1 for x in rows if norm_q(x["question"]) in gsm_train_qs)
        ov_te = sum(1 for x in rows if norm_q(x["question"]) in gsm_test_qs)
        overlap_report["multiarith"] = {"n": len(rows), "gsm8k_train_exact_overlap": ov_tr, "gsm8k_test_exact_overlap": ov_te}
        items.extend(rows)
    except Exception as e:
        overlap_report["multiarith"] = {"error": str(e)}

    # 4. math-ai/amc23 (independent competition math)
    try:
        ds = load_dataset("math-ai/amc23", split="test")
        rows = []
        for i, r in enumerate(ds):
            q = r.get("question") or r.get("problem")
            a = str(r.get("answer", "")).strip()
            if q and a:
                rows.append({"ds": "amc23", "category": "independent_competition_math",
                             "id": f"amc23-{i}", "question": q, "answer": a})
        ov_tr = sum(1 for x in rows if norm_q(x["question"]) in gsm_train_qs)
        ov_te = sum(1 for x in rows if norm_q(x["question"]) in gsm_test_qs)
        overlap_report["amc23"] = {"n": len(rows), "gsm8k_train_exact_overlap": ov_tr, "gsm8k_test_exact_overlap": ov_te}
        items.extend(rows)
    except Exception as e:
        overlap_report["amc23"] = {"error": str(e)}

    return items, overlap_report


def eval_one(name, adapter_path, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    work = Path("/kaggle/working")
    probs = json.loads((work / "c027_benchmarks.json").read_text(encoding="utf-8"))

    merged = Path("/kaggle/temp/merged_c027") / name
    if adapter_path == "BASE":
        model_ref = MODEL_NAME
    else:
        ad = torch.load(Path(adapter_path), map_location="cpu")
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
        model.load_state_dict(ad["state"], strict=False)
        sd = SL.merge_to_plain(model)
        plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
        plain.load_state_dict(sd, strict=False)
        plain.tie_weights()
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        plain.to(torch.float16).save_pretrained(merged)
        tok.save_pretrained(merged)
        del model, plain
        model_ref = str(merged)

    t0 = time.time()
    llm = LLM(model=model_ref, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    gen_s = time.time() - t0

    out_dir = work / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        rows.append({
            **p, "model": name, "output": text,
            "n_tokens": len(o.outputs[0].token_ids),
            "finish": o.outputs[0].finish_reason,
            "correct": bool(B.grade(p["answer"], text)),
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
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    if merged.exists():
        shutil.rmtree(merged, ignore_errors=True)
    print(f"[C027] {name} ({gen_s:.1f}s): {json.dumps(summ['by_ds'])}", flush=True)


def run():
    t0 = time.time()
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME); del _m

    items, overlap = build_benchmarks()
    (work / "c027_benchmarks.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    (work / "c027_overlap_report.json").write_text(json.dumps(overlap, indent=2), encoding="utf-8")
    print("C027 OVERLAP:", json.dumps(overlap, indent=2), flush=True)

    specs = []
    for name in MODELS:
        if name == "base_qwen3_06b":
            specs.append((name, "BASE"))
        else:
            ap = next(root.rglob(f"{name}/adapter.pt"))
            specs.append((name, str(ap)))

    def worker(gpu, spec):
        name, apath = spec
        logd = work / "c027_logs"; logd.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        with (logd / f"{name}.log").open("w") as fo, (logd / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--eval", name, apath, str(src)], env=env, stdout=fo, stderr=fe, check=True)
        return json.loads((work / "predictions" / f"{name}.summary.json").read_text())

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(specs), 2):
            pair = specs[i : i + 2]
            futs = [pool.submit(worker, gpu, sp) for gpu, sp in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1),
               "overlap": overlap, "runs": completed}
    (work / "c027_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("C027 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        eval_one(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run()
