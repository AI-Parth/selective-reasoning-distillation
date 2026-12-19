"""C056 — Prospective External Transfer Evaluation on Frozen Zero-Overlap Official Test Suite (970 items).

Evaluates:
  - Frozen Qwen/Qwen3-0.6B base
  - All 18 C052 multi-archive adapters (3 fresh archives x {Strong8, Random8, Aligned8} x seeds {11, 29})
  - All 12 C051 core deconfounding adapters ({A_GlobalFull, B_GlobalWindow, C_WindowTop64, D_Fixed64} x seeds {0, 1, 2})
    (or whichever adapter zips are present in the input dataset)

Frozen suite (SHA256=312a2af778a53f46, 970 items, strictly text-only official test splits):
  - minervamath_test (270 items, math_expr)
  - mmlu_pro_math_test (400 items, mc_letter A-J)
  - mmlu_pro_physics_test (300 items, mc_letter A-J)

Identical non-thinking Qwen3 chat template, temperature=0.0, max_tokens=1024 across all models.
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
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPERIMENT_ID = "c056-87-external-eval"
MODEL_NAME = "Qwen/Qwen3-0.6B"
EXPECTED_SUITE_SHA256 = "312a2af778a53f46"
MAX_TOKENS = 1024
WORK_TMP = Path("/kaggle/temp/c056_work")


def find_inputs():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    bench = next(root.rglob("c056_frozen_benchmarks.json"))
    zips = sorted(root.rglob("*_adapters.zip"))
    return src, bench, zips


def extract_last_boxed(text: str):
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def extract_mc_letter(text: str):
    boxed = extract_last_boxed(text)
    if boxed is not None:
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|operatorname)\{([^}]*)\}", r"\1", boxed)
        s = s.strip().strip("$").strip()
        m = re.match(r"^\(?([A-Ja-j])\)?(?:[\.\)\:\s]|$)", s)
        if m:
            return m.group(1).upper()
        # Handle e.g. "Option G" inside \boxed{}
        m2 = re.search(r"\b(?:option|choice|answer)\s*\(?([A-Ja-j])\)?\b", s, flags=re.IGNORECASE)
        if m2:
            return m2.group(1).upper()
    tail = text[-300:]
    matches = list(re.finditer(
        r"(?:final\s+answer|the\s+answer|correct\s+answer|correct\s+option|answer)\s*(?:is|:)\s*(?:\*\*)?\(?([A-Ja-j])\)?(?:\*\*)?(?:[\.\)\s,]|$)",
        tail, flags=re.IGNORECASE,
    ))
    if matches:
        return matches[-1].group(1).upper()
    return None


def grade_item(item: dict, text: str, B):
    atype = item["answer_type"]
    gold = str(item["answer"]).strip()
    if atype == "mc_letter":
        pred = extract_mc_letter(text)
        return (pred == gold.upper()), pred
    elif atype == "math_expr":
        return bool(B.grade(gold, text)), None
    else:
        raise ValueError(f"Unknown answer_type: {atype}")


def format_prompt(ltok, item: dict, instr: str):
    if item["answer_type"] == "mc_letter":
        content = item["question"]
    else:
        content = item["question"] + instr
    return ltok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def eval_one(model_tag: str, adapter_path: str, bench_path: str, src: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    t0 = time.time()
    merged = None
    if adapter_path == "BASE":
        model_ref = MODEL_NAME
    else:
        ad = torch.load(adapter_path, map_location="cpu")
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
        model.load_state_dict(ad["state"], strict=False)
        sd = SL.merge_to_plain(model)
        plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
        plain.load_state_dict(sd, strict=False)
        plain.tie_weights()
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        merged = WORK_TMP / "merged" / model_tag
        merged.mkdir(parents=True, exist_ok=True)
        plain.to(torch.float16).save_pretrained(merged)
        tok.save_pretrained(merged)
        del model, plain
        gc.collect()
        model_ref = str(merged)

    items = json.loads(Path(bench_path).read_text(encoding="utf-8"))
    llm = LLM(model=model_ref, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [format_prompt(ltok, it, B.INSTR) for it in items]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS))

    out_dir = Path("/kaggle/working/students")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for it, o in zip(items, outs):
        txt = o.outputs[0].text
        ok, pred_letter = grade_item(it, txt, B)
        rows.append({
            "id": it["id"], "ds": it["ds"], "repo": it["repo"], "split": it["split"],
            "answer_type": it["answer_type"], "answer": it["answer"],
            "pred_letter": pred_letter, "output": txt,
            "gen_ids": list(o.outputs[0].token_ids),
            "n_tokens": len(o.outputs[0].token_ids),
            "finish": o.outputs[0].finish_reason,
            "correct": bool(ok),
        })
    with (out_dir / f"{model_tag}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_ds = {}
    for ds_k in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds_k]
        by_ds[ds_k] = {
            "n": len(rs),
            "correct": sum(1 for r in rs if r["correct"]),
            "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "truncated": sum(1 for r in rs if r["finish"] == "length"),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
        }
    macro_acc = round(sum(v["acc"] for v in by_ds.values()) / len(by_ds), 4)
    pooled_acc = round(sum(r["correct"] for r in rows) / len(rows), 4)
    summ = {
        "model": model_tag, "adapter_path": adapter_path,
        "macro_acc": macro_acc, "pooled_acc": pooled_acc,
        "eval_s": round(time.time() - t0, 1), "by_ds": by_ds,
    }
    sdir = WORK_TMP / "summaries"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / f"{model_tag}.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    if merged is not None:
        shutil.rmtree(merged, ignore_errors=True)
    print(f"[C056] {model_tag}: macro={macro_acc:.4f} pooled={pooled_acc:.4f} ({summ['eval_s']}s)", flush=True)


def run():
    t0 = time.time()
    src, bench, zips = find_inputs()
    items = json.loads(bench.read_text(encoding="utf-8"))
    suite_sha = hashlib.sha256(json.dumps([x["id"] for x in items]).encode()).hexdigest()[:16]
    assert suite_sha == EXPECTED_SUITE_SHA256, f"Suite SHA mismatch: {suite_sha} != {EXPECTED_SUITE_SHA256}"
    print(f"[C056] Verified frozen suite: {len(items)} items, sha256={suite_sha}", flush=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    WORK_TMP.mkdir(parents=True, exist_ok=True)

    ad_root = WORK_TMP / "adapters"
    ad_root.mkdir(parents=True, exist_ok=True)
    for z in zips:
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(ad_root / z.stem)
        print(f"[C056] Extracted {z.name}", flush=True)

    # Discover all adapter.pt files both in /kaggle/input (Kaggle auto-unzips dataset zips!) and WORK_TMP/adapters
    pts = sorted(set(list(Path("/kaggle/input").rglob("adapter.pt")) + list(ad_root.rglob("adapter.pt"))))
    print(f"[C056] Discovered {len(pts)} adapter.pt files", flush=True)
    assert len(pts) >= 18, f"Expected >=18 adapters, found {len(pts)}"
    tasks = [("c056_base", "BASE")]
    seen = set()
    for pt in pts:
        tag = pt.parent.name
        if tag in seen:
            tag = f"{pt.parent.parent.name}_{tag}"
        seen.add(tag)
        tasks.append((f"c056_{tag}", str(pt)))
    print(f"[C056] Total evaluation targets: {len(tasks)}", flush=True)

    def worker(gpu, tag, apath):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        subprocess.run([sys.executable, __file__, "--eval-one", tag, apath, str(bench), str(src)], env=env, check=True)
        return json.loads((WORK_TMP / "summaries" / f"{tag}.json").read_text(encoding="utf-8"))

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(tasks), 2):
            futs = [pool.submit(worker, g, tag, ap) for g, (tag, ap) in enumerate(tasks[i : i + 2])]
            completed.extend(f.result() for f in futs)

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "suite_sha256": suite_sha,
        "n_items": len(items),
        "n_models": len(completed),
        "wall_s": round(time.time() - t0, 1),
        "models": completed,
    }
    Path("/kaggle/working/c056_external_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("C056 EXTERNAL EVAL COMPLETE:", json.dumps({m["model"]: m["macro_acc"] for m in completed}, indent=2), flush=True)


if __name__ == "__main__":
    if "--eval-one" in sys.argv:
        eval_one(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        run()
