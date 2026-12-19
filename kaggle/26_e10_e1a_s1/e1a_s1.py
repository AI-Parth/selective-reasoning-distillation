"""E1A Controlled Learning Horizon: matched-span supervision sweep on Kaggle T4 x2.

Run `--audit` locally on CPU to verify mask invariants; run without flags on Kaggle T4 x2.
Pilot runs arms (`error`, `random`) x spans (`32`, `256`) at seed 0 on the exact same
2,013 failed split-A rollouts (1,420 problems, 32 supervised positions/rollout = 64,416/epoch).
"""
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "E1A_learning_horizon"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_NAME = "Qwen/Qwen3-8B"


def masks(rows, off, lp, span, arm, seed):
    assert arm in ("error", "random", "prefix", "uniform") and span in (32, 64, 128, 256)
    offsets = np.rint(np.linspace(0, span - 1, 32)).astype(int)
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = map(int, off[i : i + 2])
        strong = np.flatnonzero(lp[a:b] < math.log(0.1))
        if not len(strong) or b - a - int(strong[0]) < 256:
            continue
        mask = np.zeros(b - a, bool)
        if arm == "uniform":
            rng = random.Random((seed + 1) * 20000000 + i)
            picks = rng.sample(range(b - a), 32)
            mask[picks] = True
        else:
            # Same random start across spans. Every anchor can support 256 tokens.
            start = {
                "error": int(strong[0]),
                "prefix": 0,
                "random": random.Random((seed + 1) * 10000000 + i).randrange(b - a - 255),
            }[arm]
            mask[start + offsets] = True
        yield i, mask


def audit():
    folder = Path("results/scoring/rollouts")
    rows = [json.loads(l) for l in (folder / "student.jsonl").open(encoding="utf8")]
    off = np.load(folder / "student_lp.npz")["offsets"]
    lp = np.load(folder / "teacher_lp.npz")["tok_lp"].astype(np.float32)
    assert off[-1] == len(lp)
    ref = None
    stats = {}
    for seed in (0, 1, 2):
        for span in (32, 64, 128, 256):
            for arm in ("error", "random", "prefix", "uniform"):
                batch = list(masks(rows, off, lp, span, arm, seed))
                ids = [i for i, _ in batch]
                if ref is None:
                    ref = ids
                assert ids == ref and len(ids) > 0
                for i, m in batch:
                    t = np.flatnonzero(m)
                    assert m.sum() == 32 and len(m) == len(rows[i]["gen_ids"])
                    if arm != "uniform":
                        assert t[-1] - t[0] + 1 == span
                    assert not rows[i]["correct"] and rows[i]["split"] == "A"
                stats[f"{seed}_{span}_{arm}"] = hashlib.sha256(
                    b"".join(m.tobytes() for _, m in batch)
                ).hexdigest()
    result = dict(
        rows=len(ref),
        problems=len({rows[i]["id"] for i in ref}),
        tokens=32 * len(ref),
        hashes=stats,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "hashes"}))
    Path("results/mask_audit.json").write_text(json.dumps(result, indent=2))


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("baselines.py")).parent
    assert (src / "train_lora.py").exists(), f"train_lora.py missing in {src}"
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    cf_hits = list(root.rglob("cf.jsonl"))
    fe_hits = list(root.rglob("fork_eval.py"))
    return src, roll, (cf_hits[0] if cf_hits else None), (fe_hits[0] if fe_hits else None)


def train(arm, span, seed, name):
    src, roll, _, _ = paths()
    sys.path.insert(0, str(src))
    import train_lora as tr

    orig = tr.select

    def choose(rows, off, lp, mode, win, split, s, cf=None):
        if split == "A":
            selected = list(masks(rows, off, lp, span, arm, seed))
            assert selected and all(m.sum() == 32 for _, m in selected)
            return selected
        return orig(rows, off, lp, mode, win, split, s, cf)

    tr.select = choose
    sys.argv = [
        "train_lora.py",
        "--rollouts", str(roll),
        "--mode", "errwin",
        "--win", str(span),
        "--name", name,
        "--arch", "lora",
        "--rank", "8",
        "--epochs", "2",
        "--seed", str(seed),
        "--precision", "fp16amp",
        "--out", "/kaggle/working/adapters",
    ]
    tr.main()


def get_env_info():
    import torch
    import transformers
    import vllm

    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "vllm": vllm.__version__,
        "cuda": torch.version.cuda,
        "gpu_count": len(gpus),
        "gpus": gpus,
    }


def write_standardized_run(work, name, arm, span, seed, env_info, timing, fork_metrics):
    run_id = f"e1a_{name}"
    rdir = work / "runs" / run_id
    rdir.mkdir(parents=True, exist_ok=True)

    tlog = json.loads((work / "adapters" / name / "train_log.json").read_text())
    esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
    raw_preds = [
        json.loads(l)
        for l in (work / "students" / f"{name}.jsonl").open(encoding="utf-8")
    ]

    # Link/copy adapter
    ad_src = work / "adapters" / name / "adapter.pt"
    ad_dst = rdir / "adapter.pt"
    if ad_src.exists() and not ad_dst.exists():
        os.link(ad_src, ad_dst)

    # Copy logs
    shutil.copy2(work / f"{name}.log", rdir / "stdout.log")
    err_src = work / f"{name}.err.log"
    if err_src.exists():
        shutil.copy2(err_src, rdir / "stderr.log")
    else:
        (rdir / "stderr.log").write_text("")

    # training_log.jsonl
    with (rdir / "training_log.jsonl").open("w", encoding="utf-8") as f:
        for s in tlog.get("steps", []):
            f.write(json.dumps({"event": "train_step", **s}) + "\n")
        for v in tlog.get("val", []):
            f.write(json.dumps({"event": "val", **v}) + "\n")

    # predictions.jsonl (standardized schema)
    n_sup = int(tlog["n_supervised_tokens"])
    n_probs = max(len(raw_preds), 1)
    avg_lat = round(float(esumm.get("gen_s", 0.0)) / n_probs, 4)
    with (rdir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in raw_preds:
            rec = {
                "experiment_id": EXPERIMENT_ID,
                "run_id": run_id,
                "model_name": MODEL_NAME,
                "teacher_name": TEACHER_NAME,
                "dataset": r["ds"],
                "problem_id": r["id"],
                "split": "test",
                "seed": seed,
                "method": f"matched_{arm}",
                "window_length": span,
                "supervised_tokens": n_sup,
                "prediction": r["output"],
                "gold_answer": r["answer"],
                "correct": bool(r["correct"]),
                "generated_token_count": int(r["n_tokens"]),
                "preview_token_count": 0,
                "discarded_token_count": 0,
                "latency": avg_lat,
                "finish_reason": r["finish"],
                "truncated": r["finish"] == "length",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    config = {
        "experiment_id": EXPERIMENT_ID,
        "run_id": run_id,
        "model_name": MODEL_NAME,
        "teacher_name": TEACHER_NAME,
        "arm": arm,
        "span": span,
        "seed": seed,
        "lora_rank": 8,
        "lora_alpha": 16,
        "epochs": 2,
        "precision": "fp16amp",
        "positions_per_rollout": 32,
        "train_args": tlog.get("args", {}),
    }
    (rdir / "config.json").write_text(json.dumps(config, indent=2))

    metrics = {
        "experiment_id": EXPERIMENT_ID,
        "run_id": run_id,
        "n_train_items": tlog["n_train_items"],
        "n_supervised_tokens_per_epoch": n_sup,
        "n_supervised_tokens_total": n_sup * 2,
        "final_val": tlog["val"][-1] if tlog.get("val") else None,
        "eval_by_ds": esumm["by_ds"],
        "fork_eval": fork_metrics,
    }
    (rdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    opt_steps = tlog["steps"][-1]["step"] if tlog.get("steps") else None
    compute = {
        "accelerator_type": env_info["gpus"][0] if env_info["gpus"] else None,
        "num_gpus_used_by_run": 1,
        "num_gpus_in_session": env_info["gpu_count"],
        "wall_clock_seconds": timing["total_s"],
        "train_seconds": tlog.get("train_s"),
        "eval_seconds": esumm.get("gen_s"),
        "gpu_hours": round(timing["total_s"] / 3600.0, 4),
        "training_tokens_processed": None,
        "supervised_target_tokens": n_sup * 2,
        "teacher_scoring_cost": "reused_existing_rollouts",
        "counterfactual_generation_cost": None,
        "evaluation_cost_seconds": esumm.get("gen_s"),
        "peak_memory_gb": None,
        "optimizer_steps": opt_steps,
    }
    (rdir / "compute.json").write_text(json.dumps(compute, indent=2))
    (rdir / "environment.json").write_text(json.dumps(env_info, indent=2))

    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "run_id": run_id,
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": sorted(p.name for p in rdir.iterdir()),
    }
    (rdir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))


def run():
    t_all = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    ev = work / "eval_matched.py"
    ev.write_text(EVAL)

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"],
        check=True,
    )
    # Pre-warm HuggingFace cache before spawning parallel GPU workers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    env_info = get_env_info()
    print("ENV:", json.dumps(env_info), flush=True)

    seed = int(os.getenv("MATCH_SEED", "1"))
    arms_spec = os.getenv("MATCH_ARMS", "error,random").split(",")
    spans = [int(s) for s in os.getenv("MATCH_SPANS", "32,256").split(",")]
    tasks = [(arm, span) for span in spans for arm in arms_spec]

    def one(gpu, arm, span):
        name = f"{arm}_{span}_s{seed}"
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu),
            TOKENIZERS_PARALLELISM="false",
            USE_HUB_KERNELS="0",
        )
        start = time.time()
        merged_dir = Path("/kaggle/temp/merged") / name
        with (work / f"{name}.log").open("w") as f_out, (work / f"{name}.err.log").open("w") as f_err:
            for args in (
                [__file__, "--train", arm, str(span), str(seed), name],
                [str(ev), "--merge", name],
                [str(ev), "--worker", name, str(merged_dir), str(src)],
            ):
                subprocess.run(
                    [sys.executable, *args],
                    env=env,
                    stdout=f_out,
                    stderr=f_err,
                    check=True,
                )
        shutil.rmtree(merged_dir, ignore_errors=True)
        log = json.loads((work / "adapters" / name / "train_log.json").read_text())
        assert "stopped_early_at_step" not in log
        result = dict(
            name=name,
            arm=arm,
            span=span,
            seed=seed,
            total_s=round(time.time() - start, 1),
            tokens=log["n_supervised_tokens"],
            rows=log["n_train_items"],
        )
        (work / f"{name}.json").write_text(json.dumps(result, indent=2))
        print("DONE:", result, flush=True)
        return result

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(tasks), 2):
            pair = tasks[i : i + 2]
            futs = [pool.submit(one, gpu, arm, span) for gpu, (arm, span) in enumerate(pair)]
            jobs = [f.result() for f in futs]
            completed.extend(jobs)

    # Verify strict token and row matching across all arms
    ref_tok = completed[0]["tokens"]
    ref_rows = completed[0]["rows"]
    for j in completed:
        assert j["tokens"] == ref_tok == 32 * ref_rows and j["rows"] == ref_rows, j

    # Run held-out fork repair (fp16) on GPU 0 for all trained adapters
    fork_res = {}
    if cf_path and fe_path:
        fe_env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="0",
            PYTHONPATH=f"{src}:{fe_path.parent}:{os.environ.get('PYTHONPATH', '')}",
            USE_HUB_KERNELS="0",
        )
        names = [j["name"] for j in completed]
        subprocess.run(
            [
                sys.executable,
                str(fe_path),
                "--names", *names,
                "--rollouts", str(roll),
                "--cf", str(cf_path),
                "--students", str(work / "adapters"),
                "--dtype", "fp16",
                "--device", "cuda:0",
            ],
            env=fe_env,
            check=True,
        )
        fe_json = work / "adapters" / "fork_eval.json"
        if fe_json.exists():
            fork_res = json.loads(fe_json.read_text())
            shutil.copy2(fe_json, work / "fork_eval.json")

    for j in completed:
        write_standardized_run(
            work, j["name"], j["arm"], j["span"], j["seed"], env_info, j, fork_res.get(j["name"])
        )

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "total_wall_seconds": round(time.time() - t_all, 1),
        "runs": completed,
        "fork_eval_base": fork_res.get("base"),
    }
    (work / "e1a_summary.json").write_text(json.dumps(summary, indent=2))
    print("ALL DONE:", json.dumps(summary, indent=2), flush=True)


EVAL = '''"""Evaluate merged Qwen3-0.6B adapters with vLLM (greedy, 1024 tokens, GSM8K + MATH-500 L1-3)."""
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
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")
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
'''

if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    elif "--train" in sys.argv:
        train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        run()
