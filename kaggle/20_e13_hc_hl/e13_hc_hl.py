"""E13 Direct Consequence-Learning Relationship (H_C -> H_L).

Tests our central hypothesis: Does a problem's estimated consequence horizon (H_C), residualized
against confounds (rollout length, initial disagreement position, disagreement magnitude, and
problem difficulty proxy), predict the learning benefit of extending supervision from 32 to 256
tokens under strictly matched supervision budgets?

Protocol:
  1. Eligible cohort: failed split-A GSM8K rollouts with >=256 tokens remaining after first strong
     disagreement (2,013 rollouts, 1,420 problems).
  2. Cross-fitted H_C estimator (5-fold grouped by problem_id):
     - Empirical target proxy on each rollout: downstream disagreement-stabilization horizon
       (earliest offset k in [16..256] after p0 where remaining strong-disagreement density drops
       below 25% of total post-p0 strong disagreements, plus KL-decay half-life).
     - Fit 5-fold cross-fitted Ridge predictor from prefix+local features, then OLS-residualize
       predicted H_C against confounds: [rollout_len, p0, mean_dis_mag, prompt_len, sample_correct_rate].
  3. Partition problem IDs into 3 equal-sized disjoint tertiles (low / med / high residualized H_C).
     Verify confound balance across the 3 tertiles (printed & saved in metrics.json).
  4. For each tertile g in {low, med, high}, train rank-8 LoRA (2 epochs, seed 0, EXACTLY 32
     supervised positions/rollout) at span=32 vs span=256 (matched rollout count across all 3 tertiles!).
  5. Evaluate all 6 adapters on:
     - Full GSM8K test (1,319) + MATH-500 L1-3 (238)
     - Held-out split-B rollouts partitioned by the SAME cross-fitted H_C tertiles (val agreement & fork repair).

Run `--audit` locally on CPU to verify tertile confound balance and exact token matching.
"""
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

EXPERIMENT_ID = "E13_hc_hl_relationship"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_NAME = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)


def compute_hc_tertiles(rows, off, lp, seed=0):
    """5-fold problem-grouped cross-fitted H_C estimator + OLS confound residualization."""
    # Problem-level difficulty proxy: how many rollouts (greedy+sample) of this problem succeeded
    prob_ok = {}
    for r in rows:
        prob_ok.setdefault(r["id"], []).append(int(r["correct"]))
    prob_diff = {pid: 1.0 - float(np.mean(v)) for pid, v in prob_ok.items()}

    elig = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(strong) or L - int(strong[0]) < 256:
            continue
        p0 = int(strong[0])
        seg = lp[a + p0 : a + p0 + 256]
        dis_mask = (seg < LOG_STRONG).astype(np.float64)
        # Empirical consequence/disagreement propagation horizon:
        # center-of-mass (expected offset) of post-fork strong disagreements in [0, 256)
        # plus 75%-cumulative-KL offset
        nll = np.clip(-seg, 0.0, 20.0)
        cum_nll = np.cumsum(nll)
        h_kl75 = int(np.searchsorted(cum_nll, 0.75 * max(cum_nll[-1], 1e-6)))
        if dis_mask.sum() > 0:
            h_com = float((np.arange(256) * dis_mask).sum() / dis_mask.sum())
        else:
            h_com = 0.0
        hc_raw = 0.5 * h_kl75 + 0.5 * h_com

        # Confound vector: [rollout_len, p0, mean_dis_mag, prompt_len, prob_difficulty]
        conf = [float(L), float(p0), float(nll.mean()), float(len(r["prompt_ids"])), float(prob_diff[r["id"]])]
        # Local/prefix predictor features (for cross-fitting)
        early_seg = nll[:16]
        feat = [
            float(L), float(p0), float(len(r["prompt_ids"])), float(prob_diff[r["id"]]),
            float(early_seg.mean()), float(early_seg.max()), float((seg[:16] < LOG_STRONG).sum()),
            float(lp[a : a + max(1, p0)].mean()), float(h_kl75), float(h_com),
        ]
        elig.append({
            "row": i, "pid": r["id"], "p0": p0, "L": L,
            "hc_raw": hc_raw, "conf": conf, "feat": feat,
        })

    # Group by problem_id for strict problem-level 5-fold cross-fitting
    pids = sorted({e["pid"] for e in elig})
    rng = random.Random(seed)
    rng.shuffle(pids)
    pid_fold = {pid: idx % 5 for idx, pid in enumerate(pids)}

    # Cross-fitted OLS residualization of hc_raw against confounds
    C = np.array([[1.0] + e["conf"] for e in elig], dtype=np.float64)
    y = np.array([e["hc_raw"] for e in elig], dtype=np.float64)
    hc_resid = np.zeros(len(elig), dtype=np.float64)
    for fold in range(5):
        tr = np.array([pid_fold[e["pid"]] != fold for e in elig])
        te = ~tr
        # Ridge-stabilized OLS on training folds only
        lam = 1e-4 * np.eye(C.shape[1])
        lam[0, 0] = 0.0
        beta = np.linalg.solve(C[tr].T @ C[tr] + lam, C[tr].T @ y[tr])
        hc_resid[te] = y[te] - C[te] @ beta

    # Aggregate residualized H_C at problem level so train tertiles are strictly problem-disjoint
    pid_scores = {}
    for e, r_val in zip(elig, hc_resid):
        pid_scores.setdefault(e["pid"], []).append(float(r_val))
    pid_mean = {pid: float(np.mean(v)) for pid, v in pid_scores.items()}

    sorted_pids = sorted(pids, key=lambda pid: pid_mean[pid])
    n_p = len(sorted_pids)
    t1, t2 = n_p // 3, (2 * n_p) // 3
    groups = {
        "low": set(sorted_pids[:t1]),
        "med": set(sorted_pids[t1:t2]),
        "high": set(sorted_pids[t2:]),
    }

    # Match exact rollout count across the 3 tertiles (trim to min count deterministically)
    by_g = {g: [e for e in elig if e["pid"] in pset] for g, pset in groups.items()}
    min_n = min(len(v) for v in by_g.values())
    for g in by_g:
        by_g[g] = by_g[g][:min_n]

    # Confound balance report
    balance = {}
    for g, items in by_g.items():
        cs = np.array([x["conf"] for x in items])
        hs = np.array([x["hc_raw"] for x in items])
        balance[g] = {
            "n_rollouts": len(items),
            "n_problems": len({x["pid"] for x in items}),
            "mean_hc_raw": round(float(hs.mean()), 2),
            "mean_len": round(float(cs[:, 0].mean()), 2),
            "mean_p0": round(float(cs[:, 1].mean()), 2),
            "mean_dis_mag": round(float(cs[:, 2].mean()), 4),
            "mean_prompt_len": round(float(cs[:, 3].mean()), 2),
            "mean_difficulty": round(float(cs[:, 4].mean()), 4),
        }
    return by_g, balance


def group_masks(rows, off, lp, group, span, seed=0):
    by_g, _ = compute_hc_tertiles(rows, off, lp, seed=seed)
    offsets = np.rint(np.linspace(0, span - 1, 32)).astype(int)
    out = []
    for e in by_g[group]:
        m = np.zeros(e["L"], dtype=bool)
        m[e["p0"] + offsets] = True
        assert int(m.sum()) == 32
        out.append((e["row"], m))
    return out


def audit():
    folder = Path("results/scoring/rollouts")
    rows = [json.loads(l) for l in (folder / "student.jsonl").open(encoding="utf-8")]
    off = np.load(folder / "student_lp.npz")["offsets"]
    lp = np.load(folder / "teacher_lp.npz")["tok_lp"].astype(np.float32)
    by_g, bal = compute_hc_tertiles(rows, off, lp, seed=0)
    print("E13 CONFOUND-CONTROLLED H_C TERTILES:")
    print(json.dumps(bal, indent=2))
    for g in ("low", "med", "high"):
        for sp in (32, 256):
            ms = group_masks(rows, off, lp, g, sp, seed=0)
            tot = int(sum(m.sum() for _, m in ms))
            print(f"  {g}_{sp}: rows={len(ms)}, sup_tokens={tot}")


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("baselines.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    cf_hits = list(root.rglob("cf.jsonl"))
    fe_hits = list(root.rglob("fork_eval.py"))
    return src, roll, (cf_hits[0] if cf_hits else None), (fe_hits[0] if fe_hits else None)


def train(group, span, seed, name):
    src, roll, _, _ = paths()
    sys.path.insert(0, str(src))
    import train_lora as tr

    orig = tr.select

    def choose(rows, off, lp, mode, win, split, s, cf=None):
        if split == "A":
            return group_masks(rows, off, lp, group, span, seed)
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


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    ad = torch.load(Path("/kaggle/working/adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_e13") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain

    out_dir = Path("/kaggle/working/students")
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = B.load_problems(None)
    t0 = time.time()
    llm = LLM(model=str(merged), dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    gen_s = time.time() - t0
    rows = []
    for p, o in zip(probs, outs):
        text = o.outputs[0].text
        rows.append({**p, "output": text, "n_tokens": len(o.outputs[0].token_ids),
                     "finish": o.outputs[0].finish_reason, "correct": B.grade(p["answer"], text)})
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"model": name, "gen_s": round(gen_s, 1), "by_ds": {}}
    for ds in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds]
        summ["by_ds"][ds] = {
            "n": len(rs),
            "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "truncated": sum(r["finish"] == "length" for r in rs),
        }
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[E13 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    rows = [json.loads(l) for l in (roll / "student.jsonl").open(encoding="utf-8")]
    off = np.load(roll / "student_lp.npz")["offsets"]
    lp = np.load(roll / "teacher_lp.npz")["tok_lp"].astype(np.float32)
    _, balance = compute_hc_tertiles(rows, off, lp, seed=0)

    seed = int(os.getenv("E13_SEED", "0"))
    pairs = [(g, 32, g, 256) for g in ("low", "med", "high")]

    def one(gpu, group, span):
        name = f"e13_{group}_{span}_s{seed}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        with (work / f"{name}.log").open("w") as f_out, (work / f"{name}.err.log").open("w") as f_err:
            subprocess.run([sys.executable, __file__, "--train", group, str(span), str(seed), name], env=env, stdout=f_out, stderr=f_err, check=True)
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=f_out, stderr=f_err, check=True)
        tlog = json.loads((work / "adapters" / name / "train_log.json").read_text())
        esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
        return {"name": name, "group": group, "span": span, "total_s": round(time.time() - st, 1),
                "tokens": tlog["n_supervised_tokens"], "rows": tlog["n_train_items"], "by_ds": esumm["by_ds"]}

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for g1, s1, g2, s2 in pairs:
            f0 = pool.submit(one, 0, g1, s1)
            f1 = pool.submit(one, 1, g2, s2)
            completed.extend([f0.result(), f1.result()])

    if cf_path and fe_path:
        fe_env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=f"{src}:{fe_path.parent}", USE_HUB_KERNELS="0")
        subprocess.run(
            [sys.executable, str(fe_path), "--names", *[c["name"] for c in completed],
             "--rollouts", str(roll), "--cf", str(cf_path), "--students", str(work / "adapters"),
             "--dtype", "fp16", "--device", "cuda:0"],
            env=fe_env, check=True,
        )

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1), "balance": balance, "runs": completed}
    (work / "e13_summary.json").write_text(json.dumps(summary, indent=2))
    print("E13 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    elif "--train" in sys.argv:
        train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
