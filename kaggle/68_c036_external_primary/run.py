"""
C036 — Genuinely Unseen External Generalization (Primary 13 Models / Secondary 15 Models)
Evaluates frozen saved adapters (ZERO retraining) on 4 genuinely unseen benchmarks (~1,683 items):
  - Independent #1: microsoft/orca-math-word-problems-200k (500 deterministic unique items, MIT)
  - Independent #2: allenai/math_qa (500 deterministic unique numeric-choice test items, Apache-2.0)
  - Independent #3: AI-MO/aimo-validation-amc (83 AMC competition items, Apache-2.0)
  - Related Shift (GSM-derived, template-clustered by seed_question): qintongli/GSM-Plus (600 items, CC-BY-SA-4.0)
Performs exact normalized-text AND 5-gram near-duplicate deduplication against ALL prior datasets
(GSM8K train/test, MATH-500, SVAMP, MultiArith, Calc-MAWPS, AMC23, GSM-Symbolic) BEFORE scoring.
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

MODE = os.environ.get("C036_MODE", "primary")
EXPERIMENT_ID = f"c036-68-external-{MODE}"
MODEL_NAME = "Qwen/Qwen3-0.6B"

PRIMARY_MODELS = [
    "base_qwen3_06b",
    "c026_strong_0_s0", "c026_strong_0_s1", "c026_strong_0_s2",
    "c026_strong_8_s0", "c026_strong_8_s1", "c026_strong_8_s2",
    "wave58_retain_s0", "wave58_retain_s1", "wave58_retain_s2",
    "wave58_notch_s0", "wave58_notch_s1", "wave58_notch_s2",
]
SECONDARY_MODELS = [
    "wave58_swap_s0", "wave58_swap_s1", "wave58_swap_s2",
    "c026_strong_16_s0", "c026_strong_16_s1", "c026_strong_16_s2",
    "c026_mod_8_s0", "c026_rand_8_s0",
    "c006_cov_75pct_s0",
    "e5_kl_prop_s0", "e5_kl_prop_s1", "e5_kl_prop_s2",
    "e5_sparse_topkl_s0", "e5_sparse_topkl_s1", "e5_sparse_topkl_s2",
]
MODELS = PRIMARY_MODELS if MODE == "primary" else SECONDARY_MODELS


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def five_grams(s: str):
    toks = norm_text(s).split()
    if len(toks) < 5:
        return {tuple(toks)}
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def sha256_str(s: str) -> str:
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()


def extract_pure_number(ans: str):
    s = str(ans).strip().replace(",", "")
    if "####" in s:
        s = s.rsplit("####", 1)[1].strip()
    m = re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s)
    return s if m else None


def parse_aqua_numeric(options_list, correct_letter: str):
    # options_list like ["A)21", "B)21.5", "C)22", "D)22.5", "E)23"]
    target = str(correct_letter).strip().upper()
    for opt in (options_list or []):
        s = str(opt).strip()
        m = re.match(r"^([A-E])\s*\)\s*(.+)$", s, flags=re.I)
        if m and m.group(1).upper() == target:
            val = m.group(2).strip().replace("$", "").replace("%", "").replace(",", "").strip()
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", val):
                return val
    return None


def build_deduped_external_suite():
    from datasets import load_dataset

    # 1. Build exact & 5-gram exclusion index of ALL previously exposed datasets
    prior_exact = set()
    prior_5g = set()
    prior_specs = [
        ("openai/gsm8k", "main", "train", "question"),
        ("openai/gsm8k", "main", "test", "question"),
        ("HuggingFaceH4/MATH-500", None, "test", "problem"),
        ("ChilleD/SVAMP", None, "test", "Body"),
        ("ChilleD/MultiArith", None, "test", "question"),
        ("MU-NLPC/Calc-mawps", None, "test", "question"),
        ("math-ai/amc23", None, "test", "question"),
        ("apple/GSM-Symbolic", "main", "test", "question"),
    ]
    prior_counts = {}
    for repo, cfg, sp, col in prior_specs:
        try:
            ds = load_dataset(repo, cfg, split=sp) if cfg else load_dataset(repo, split=sp)
            cnt = 0
            for r in ds:
                q = r.get(col) or r.get("question") or r.get("problem") or ""
                if repo == "ChilleD/SVAMP" and r.get("Question"):
                    q = f"{r.get('Body', '')} {r.get('Question', '')}"
                nt = norm_text(q)
                if nt:
                    prior_exact.add(nt)
                    prior_5g.update(five_grams(nt))
                    cnt += 1
            prior_counts[f"{repo}:{sp}"] = cnt
        except Exception as e:
            prior_counts[f"{repo}:{sp}"] = f"ERR:{e}"

    def is_exposed(q: str, check_5g=True) -> bool:
        nt = norm_text(q)
        if not nt or nt in prior_exact:
            return True
        if check_5g:
            gs = five_grams(nt)
            if len(gs) >= 8:
                ov = sum(1 for g in gs if g in prior_5g) / len(gs)
                if ov >= 0.50:
                    return True
        return False

    items = []
    manifest = {"prior_index_counts": prior_counts, "benchmarks": {}}
    seen_suite_exact = set()

    # Benchmark 1: Independent — microsoft/orca-math-word-problems-200k (500 deterministic unique numeric items)
    ds = load_dataset("microsoft/orca-math-word-problems-200k", split="train")
    cands = []
    excluded = 0
    for i in range(min(12000, len(ds))):
        r = ds[i]
        q = str(r.get("question", "")).strip()
        # Extract final numeric answer from orca answer text (e.g. last number or ####)
        a_txt = str(r.get("answer", ""))
        nums = re.findall(r"(?<!\d)[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?!\d)", a_txt)
        if not q or not nums or len(q) > 700:
            continue
        ans = nums[-1].replace(",", "")
        if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", ans):
            continue
        if is_exposed(q, check_5g=True):
            excluded += 1
            continue
        nt = norm_text(q)
        if nt in seen_suite_exact:
            excluded += 1
            continue
        cands.append((sha256_str(q), {"ds": "orca_math_500", "category": "independent_non_gsm",
                                      "id": f"orca-{i}", "template_id": f"orca-{i}", "question": q, "answer": ans}))
    cands.sort(key=lambda x: x[0])
    chosen = [x[1] for x in cands[:500]]
    for x in chosen:
        seen_suite_exact.add(norm_text(x["question"]))
    items.extend(chosen)
    manifest["benchmarks"]["orca_math_500"] = {"repo": "microsoft/orca-math-word-problems-200k", "license": "mit",
                                               "category": "independent_non_gsm", "n": len(chosen), "excluded": excluded}

    # Benchmark 2: Independent — deepmind/aqua_rat (native Parquet, Apache-2.0, 500 unique numeric-choice GRE/GMAT items)
    cands = []
    excluded = 0
    for sp_name in ("test", "validation", "train"):
        ds = load_dataset("deepmind/aqua_rat", "raw", split=sp_name)
        lim = len(ds) if sp_name != "train" else min(4000, len(ds))
        for i in range(lim):
            r = ds[i]
            q = str(r.get("question", "")).strip()
            ans = parse_aqua_numeric(r.get("options", []), r.get("correct", ""))
            if not q or ans is None or len(q) > 700:
                continue
            if is_exposed(q, check_5g=True):
                excluded += 1
                continue
            nt = norm_text(q)
            if nt in seen_suite_exact:
                excluded += 1
                continue
            cands.append((sha256_str(q), {"ds": "aqua_num_500", "category": "independent_non_gsm",
                                          "id": f"aqua-{sp_name}-{i}", "template_id": f"aqua-{sp_name}-{i}", "question": q, "answer": ans}))
    cands.sort(key=lambda x: x[0])
    chosen = []
    for _, x in cands:
        nt = norm_text(x["question"])
        if nt in seen_suite_exact:
            continue
        seen_suite_exact.add(nt)
        chosen.append(x)
        if len(chosen) == 500:
            break
    items.extend(chosen)
    manifest["benchmarks"]["aqua_num_500"] = {"repo": "deepmind/aqua_rat", "license": "apache-2.0",
                                              "category": "independent_non_gsm", "n": len(chosen), "excluded": excluded}

    # Benchmark 3: Independent Competition — AI-MO/aimo-validation-amc (all clean numeric items, 0 overlap)
    ds = load_dataset("AI-MO/aimo-validation-amc", split="train")
    chosen = []
    excluded = 0
    for i, r in enumerate(ds):
        q = str(r.get("problem", "")).strip()
        ans = extract_pure_number(r.get("answer", ""))
        if not q or ans is None:
            continue
        if is_exposed(q, check_5g=True) or norm_text(q) in seen_suite_exact:
            excluded += 1
            continue
        seen_suite_exact.add(norm_text(q))
        chosen.append({"ds": "aimo_amc", "category": "independent_competition_math",
                       "id": f"aimoamc-{i}", "template_id": f"aimoamc-{i}", "question": q, "answer": ans})
    items.extend(chosen)
    manifest["benchmarks"]["aimo_amc"] = {"repo": "AI-MO/aimo-validation-amc", "license": "apache-2.0",
                                          "category": "independent_competition_math", "n": len(chosen), "excluded": excluded}

    # Benchmark 4: Related Distribution-Shift — qintongli/GSM-Plus (600 items, template-clustered by seed_question!)
    ds = load_dataset("qintongli/GSM-Plus", split="test")
    cands = []
    excluded = 0
    for i, r in enumerate(ds):
        q = str(r.get("question", "")).strip()
        ans = extract_pure_number(r.get("answer", ""))
        seed_q = str(r.get("seed_question", q)).strip()
        if not q or ans is None:
            continue
        # Exclude exact duplicates of prior GSM8K (GSM-Plus contains adversarial perturbations; keep only non-identical shifted items)
        if norm_text(q) in prior_exact or norm_text(q) in seen_suite_exact:
            excluded += 1
            continue
        cands.append((sha256_str(q), {
            "ds": "gsm_plus_600", "category": "related_gsm_derived",
            "id": f"gsmplus-{i}", "template_id": "tpl-" + sha256_str(norm_text(seed_q))[:12],
            "perturbation_type": str(r.get("perturbation_type", "unknown")),
            "question": q, "answer": ans,
        }))
    cands.sort(key=lambda x: x[0])
    chosen = [x[1] for x in cands[:600]]
    for x in chosen:
        seen_suite_exact.add(norm_text(x["question"]))
    items.extend(chosen)
    manifest["benchmarks"]["gsm_plus_600"] = {
        "repo": "qintongli/GSM-Plus", "license": "cc-by-sa-4.0",
        "category": "related_gsm_derived", "n": len(chosen),
        "n_unique_templates": len({x["template_id"] for x in chosen}), "excluded": excluded,
    }

    manifest["total_unique_items"] = len(items)
    manifest["suite_sha256"] = sha256_str(json.dumps([x["id"] for x in items]))
    return items, manifest


def eval_one(name, adapter_path, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    work = Path("/kaggle/working")
    probs = json.loads((work / "c036_benchmarks.json").read_text(encoding="utf-8"))

    merged = Path("/kaggle/temp/merged_c036") / name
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
    print(f"[C036] {name} ({gen_s:.1f}s): {json.dumps(summ['by_ds'])}", flush=True)


def run():
    t0 = time.time()
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME); del _m

    items, manifest = build_deduped_external_suite()
    (work / "c036_benchmarks.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    (work / "c036_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("C036 MANIFEST:", json.dumps(manifest, indent=2), flush=True)

    specs = []
    for name in MODELS:
        if name == "base_qwen3_06b":
            specs.append((name, "BASE"))
        else:
            ap = next(root.rglob(f"{name}/adapter.pt"))
            specs.append((name, str(ap)))

    def worker(gpu, spec):
        name, apath = spec
        logd = work / "c036_logs"; logd.mkdir(parents=True, exist_ok=True)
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

    summary = {"experiment_id": EXPERIMENT_ID, "mode": MODE, "wall_s": round(time.time() - t0, 1),
               "manifest": manifest, "runs": completed}
    (work / "c036_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("C036 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        eval_one(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run()
