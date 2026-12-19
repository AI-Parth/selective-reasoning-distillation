"""C046 — Fresh Official-Test-Only External Generalization Suite (19 Saved Adapters, Zero Retraining).

Strictly official test splits ONLY (zero train/val items; native Parquet/JSONL, datasets>=3.0 safe):
  Independent Non-GSM Official Test Families (Equal-Weight Macro-Average PRIMARY):
    1. aqua_rat_test_num  : deepmind/aqua_rat [split='test' ONLY], numeric-answer GRE/GMAT items
    2. theoremqa_test_num : TIGER-Lab/TheoremQA [split='test' ONLY], integer/float university STEM items
    3. aime_24_25_test    : math-ai/aime24 + math-ai/aime25 [split='test' ONLY], competition integer items
  Related Distribution-Shift Control (Reported Separately):
    4. gsm_hard_400       : reasoning-machines/gsm-hard (explicitly classified as GSM-derived related shift)

Evaluates 19 frozen Qwen3-0.6B adapters (base + 3 seeds each of strong_0, strong_8, retain, notch,
e5_kl_prop, e5_sparse_topkl) using identical greedy max_tokens=1024 decoding & grading.
"""
import gc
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

EXPERIMENT_ID = "c046-76-fresh-official-test"
MODEL_NAME = "Qwen/Qwen3-0.6B"

MODELS = [
    "base_qwen3_06b",
    "c026_strong_0_s0", "c026_strong_0_s1", "c026_strong_0_s2",
    "c026_strong_8_s0", "c026_strong_8_s1", "c026_strong_8_s2",
    "wave58_retain_s0", "wave58_retain_s1", "wave58_retain_s2",
    "wave58_notch_s0", "wave58_notch_s1", "wave58_notch_s2",
    "e5_kl_prop_s0", "e5_kl_prop_s1", "e5_kl_prop_s2",
    "e5_sparse_topkl_s0", "e5_sparse_topkl_s1", "e5_sparse_topkl_s2",
]


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    ad_root = next(p.parent for p in root.rglob("c026_strong_8_s0") if p.is_dir())
    return src, ad_root


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def extract_clean_number(s: str):
    s = str(s).strip().replace(",", "").replace("$", "").replace("%", "")
    m = re.fullmatch(r"[+-]?\d+(?:\.\d+)?", s)
    return s if m else None


def build_fresh_official_test_suite():
    from datasets import load_dataset
    items = []
    seen_norm = set()
    manifest = {"sources": {}, "excluded_duplicates": 0}

    # 1. AQuA-RAT OFFICIAL TEST SPLIT ONLY (254 raw items -> numeric-answer subset)
    ds_aqua = load_dataset("deepmind/aqua_rat", "raw", split="test")
    n_aqua = 0
    for idx, r in enumerate(ds_aqua):
        correct_letter = str(r["correct"]).strip().upper()
        ans_val = None
        for opt in r["options"]:
            m = re.match(r"^\s*([A-E])\s*[\)\.\:]\s*(.+)$", str(opt).strip())
            if m and m.group(1).upper() == correct_letter:
                ans_val = extract_clean_number(m.group(2).strip())
                break
        if ans_val is None:
            continue
        q = str(r["question"]).strip()
        nt = norm_text(q)
        if nt in seen_norm:
            manifest["excluded_duplicates"] += 1
            continue
        seen_norm.add(nt)
        items.append({
            "ds": "aqua_rat_test_num", "category": "independent_official_test",
            "source_split": "test", "id": f"aqua-offtest-{idx}", "question": q, "answer": ans_val,
        })
        n_aqua += 1
    manifest["sources"]["aqua_rat_test_num"] = {"repo": "deepmind/aqua_rat", "split": "test", "n": n_aqua}

    # 2. TheoremQA OFFICIAL TEST SPLIT ONLY (integer/float numeric subset)
    ds_tq = load_dataset("TIGER-Lab/TheoremQA", split="test")
    n_tq = 0
    for idx, r in enumerate(ds_tq):
        atype = str(r.get("Answer_type", "")).lower().strip()
        if atype not in ("integer", "float"):
            continue
        ans_val = extract_clean_number(r.get("Answer", ""))
        if ans_val is None:
            continue
        q = str(r["Question"]).strip()
        nt = norm_text(q)
        if nt in seen_norm:
            manifest["excluded_duplicates"] += 1
            continue
        seen_norm.add(nt)
        items.append({
            "ds": "theoremqa_test_num", "category": "independent_official_test",
            "source_split": "test", "id": f"theoremqa-test-{idx}", "question": q, "answer": ans_val,
        })
        n_tq += 1
    manifest["sources"]["theoremqa_test_num"] = {"repo": "TIGER-Lab/TheoremQA", "split": "test", "n": n_tq}

    # 3. AIME 2024 + 2025 OFFICIAL TEST SPLITS ONLY
    n_aime = 0
    for yr, repo in (("24", "math-ai/aime24"), ("25", "math-ai/aime25")):
        ds_a = load_dataset(repo, split="test")
        for idx, r in enumerate(ds_a):
            q = str(r.get("problem", r.get("question", ""))).strip()
            ans_val = extract_clean_number(r.get("answer", ""))
            if not q or ans_val is None:
                continue
            nt = norm_text(q)
            if nt in seen_norm:
                manifest["excluded_duplicates"] += 1
                continue
            seen_norm.add(nt)
            items.append({
                "ds": "aime_24_25_test", "category": "independent_official_test",
                "source_split": "test", "id": f"aime{yr}-test-{idx}", "question": q, "answer": ans_val,
            })
            n_aime += 1
    manifest["sources"]["aime_24_25_test"] = {"repo": "math-ai/aime24+aime25", "split": "test", "n": n_aime}

    # 4. GSM-Hard (related distribution shift — explicitly separated from independent macro)
    ds_gh = load_dataset("reasoning-machines/gsm-hard", split="train")
    n_gh = 0
    step = max(1, len(ds_gh) // 400)
    for idx in range(0, len(ds_gh), step):
        if n_gh >= 400:
            break
        r = ds_gh[idx]
        q = str(r.get("input", r.get("question", ""))).strip()
        ans_raw = r.get("target", r.get("answer", ""))
        try:
            fv = float(ans_raw)
            ans_val = str(int(fv)) if fv.is_integer() else f"{fv:.6g}"
        except Exception:
            continue
        nt = norm_text(q)
        if nt in seen_norm:
            manifest["excluded_duplicates"] += 1
            continue
        seen_norm.add(nt)
        items.append({
            "ds": "gsm_hard_400", "category": "related_gsm_shift",
            "source_split": "gsm_hard_full_shift", "id": f"gsmhard-{idx}", "question": q, "answer": ans_val,
        })
        n_gh += 1
    manifest["sources"]["gsm_hard_400"] = {"repo": "reasoning-machines/gsm-hard", "split": "shift_400", "n": n_gh}

    manifest["total_items"] = len(items)
    manifest["suite_sha256"] = hashlib.sha256(json.dumps([x["id"] for x in items]).encode()).hexdigest()[:16]
    Path("/kaggle/working/c046_benchmarks.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    Path("/kaggle/working/c046_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[C046] Built fresh official-test suite:", json.dumps(manifest, indent=2), flush=True)
    return items, manifest


def eval_one(name, src, ad_root):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    items = json.loads(Path("/kaggle/working/c046_benchmarks.json").read_text(encoding="utf-8"))
    if name == "base_qwen3_06b":
        model_path = MODEL_NAME
        cleanup = None
    else:
        ad_path = Path(ad_root) / name / "adapter.pt"
        ad = torch.load(ad_path, map_location="cpu")
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
        model.load_state_dict(ad["state"], strict=False)
        sd = SL.merge_to_plain(model)
        plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
        plain.load_state_dict(sd, strict=False)
        plain.tie_weights()
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        merged = Path("/kaggle/temp/merged_c046") / name
        plain.to(torch.float16).save_pretrained(merged)
        tok.save_pretrained(merged)
        del model, plain; gc.collect()
        model_path = str(merged)
        cleanup = merged

    t0 = time.time()
    llm = LLM(model=model_path, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in items]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    gen_s = time.time() - t0

    out_dir = Path("/kaggle/working/predictions"); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p, o in zip(items, outs):
        text = o.outputs[0].text
        rows.append({
            **p, "output": text, "n_tokens": len(o.outputs[0].token_ids),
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
    Path("/kaggle/temp/c046_summ").mkdir(parents=True, exist_ok=True)
    (Path("/kaggle/temp/c046_summ") / f"{name}.json").write_text(json.dumps(summ, indent=2))
    if cleanup:
        shutil.rmtree(cleanup, ignore_errors=True)
    print(f"[C046 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, ad_root = paths()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME); del _m; gc.collect()

    _, manifest = build_fresh_official_test_suite()
    logd = Path("/kaggle/temp/c046_logs"); logd.mkdir(parents=True, exist_ok=True)

    def one(gpu, name):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        err_p = logd / f"{name}.err.log"
        with (logd / f"{name}.log").open("w") as fo, err_p.open("w") as fe:
            p = subprocess.run([sys.executable, __file__, "--eval", name, str(src), str(ad_root)], env=env, stdout=fo, stderr=fe)
            if p.returncode != 0:
                print(f"[{name}] EVAL FAILED:\n{err_p.read_text()[-2000:]}", flush=True)
                raise subprocess.CalledProcessError(p.returncode, p.args)
        return json.loads((Path("/kaggle/temp/c046_summ") / f"{name}.json").read_text())

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(MODELS), 2):
            pair = MODELS[i : i + 2]
            futs = [pool.submit(one, gpu, m) for gpu, m in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1), "manifest": manifest, "runs": completed}
    Path("/kaggle/working/c046_fresh_summary.json").write_text(json.dumps(summary, indent=2))
    print("C046 FRESH OFFICIAL TEST COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        eval_one(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run()
