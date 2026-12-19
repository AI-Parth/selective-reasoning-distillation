import gc,hashlib,json,math,os,random,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ARCHIVE_ID = int(os.environ.get("C052_ARCHIVE_ID", "1"))
GEN_SEEDS = [101, 1010] if ARCHIVE_ID == 1 else ([202, 2020] if ARCHIVE_ID == 2 else [303, 3030])
MASK_SEED = 1001 if ARCHIVE_ID == 1 else (2002 if ARCHIVE_ID == 2 else 3003)
EXPERIMENT_ID = f"c052-archive{ARCHIVE_ID}-s{GEN_SEEDS[0]}"

MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_MODEL = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
DATA_DIR = Path(f"/kaggle/working/c057_rebuild_arch{ARCHIVE_ID}")
CACHE_DIR = Path(f"/kaggle/temp/c052_cache{ARCHIVE_ID}")

ARMS = ["Strong8", "Random8", "Aligned8"]
OPT_SEEDS = [11, 29]
JOBS = [(s, arm) for s in OPT_SEEDS for arm in ARMS]


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    orig_roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    return src, orig_roll


def split_a_problems():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    probs = []
    for idx, r in enumerate(ds):
        pid = f"gsm8k-train-{idx}"
        if int(hashlib.md5(pid.encode()).hexdigest(), 16) % 4 != 0:
            gold = r["answer"].split("####")[-1].strip()
            probs.append({"id": pid, "split": "A", "question": r["question"], "answer": gold})
    assert len(probs) == 5604, f"Expected 5604 Split-A problems, got {len(probs)}"
    return probs


def stage_generate(src, orig_roll):
    from vllm import LLM, SamplingParams
    sys.path.insert(0, src)
    import baselines as B

    t0 = time.time()
    probs = split_a_problems()
    llm = LLM(model=MODEL_NAME,revision=os.environ["STUDENT_SHA"], dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=GEN_SEEDS[0])
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for p in probs]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    total_gen = 0
    total_fail = 0
    for r_i, gseed in enumerate(GEN_SEEDS):
        sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=768, seed=gseed)
        outs = llm.generate(prompts, sp)
        for p, o in zip(probs, outs):
            total_gen += 1
            c = o.outputs[0]
            corr = bool(B.grade(p["answer"], c.text))
            if not corr:
                total_fail += 1
                if len(c.token_ids) >= 260:
                    failed.append({
                        "id": p["id"], "split": "A", "sample": f"sample_s{gseed}",
                        "prompt_ids": list(o.prompt_token_ids),
                        "gen_ids": list(c.token_ids),
                        "finish": c.finish_reason, "correct": False,
                    })

    # Audit overlap against original archive
    orig_rows = [json.loads(l) for l in (Path(orig_roll) / "student.jsonl").open(encoding="utf-8") if l.strip()]
    orig_fail_a = [r for r in orig_rows if r["split"] == "A" and not r["correct"]]
    orig_pids = {r["id"] for r in orig_fail_a}
    orig_seqs = {(r["id"], tuple(r["gen_ids"])) for r in orig_fail_a}
    new_pids = {r["id"] for r in failed}
    new_seq_list = [(r["id"], tuple(r["gen_ids"])) for r in failed]
    dup_within = len(new_seq_list) - len(set(new_seq_list))
    dup_vs_orig = sum(1 for x in new_seq_list if x in orig_seqs)

    with (DATA_DIR / "failed.jsonl").open("w", encoding="utf-8") as f:
        for r in failed:
            f.write(json.dumps(r) + "\n")
    prov = {
        "archive_id": ARCHIVE_ID, "gen_seeds": GEN_SEEDS, "sampling_mix": "sampled_only_2x_T0.7_p0.95",
        "n_split_a_prompts": len(probs), "total_generated": total_gen, "total_failed": total_fail,
        "failed_len_ge_260": len(failed), "unique_failed_prompts": len(new_pids),
        "shared_failed_prompts_vs_orig": len(new_pids & orig_pids),
        "identical_sequences_vs_orig": dup_vs_orig,
        "identical_sequences_within_archive": dup_within,
        "gen_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "archive_provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"[C052 Arch {ARCHIVE_ID}] Generation provenance: {json.dumps(prov)}", flush=True)


def topk_from(d, k=5):
    pairs = sorted(((v.logprob, tid) for tid, v in d.items()), reverse=True)[:k]
    ids = [tid for _, tid in pairs]
    lps = [lp for lp, _ in pairs]
    while len(ids) < k:
        ids.append(ids[-1]); lps.append(-100.0)
    return ids, lps


def stage_score():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.time()
    rows = [json.loads(l) for l in (DATA_DIR / "failed.jsonl").open(encoding="utf-8")]
    print(f"[C052 Arch {ARCHIVE_ID}] Scoring {len(rows)} failed rollouts with {TEACHER_MODEL} (vLLM TP=2)", flush=True)
    llm = LLM(model=TEACHER_MODEL,revision=os.environ["TEACHER_SHA"], dtype="half", tensor_parallel_size=2, max_model_len=2048,
              gpu_memory_utilization=0.90, seed=0, max_logprobs=5)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=5)

    t_ids, t_lps, t_tok_lp = [], [], []
    CH = 512
    for i in range(0, len(rows), CH):
        chunk = rows[i : i + CH]
        outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"] + r["gen_ids"]) for r in chunk], sp)
        for r, o in zip(chunk, outs):
            plp = o.prompt_logprobs
            start = len(r["prompt_ids"])
            for pos, tid in enumerate(r["gen_ids"]):
                d = plp[start + pos]
                ids, lps = topk_from(d, 5)
                t_ids.append(ids)
                t_lps.append(lps)
                t_tok_lp.append(d[tid].logprob)
        print(f"[C052 Arch {ARCHIVE_ID}] scored {min(i + CH, len(rows))}/{len(rows)} in {time.time()-t0:.0f}s", flush=True)

    offsets = np.cumsum([0] + [len(r["gen_ids"]) for r in rows])
    shutil.copy(DATA_DIR / "failed.jsonl", DATA_DIR / "student.jsonl")
    np.savez_compressed(DATA_DIR / "student_lp.npz", offsets=offsets)
    np.savez_compressed(
        DATA_DIR / "teacher_lp.npz",
        top_ids=np.array(t_ids, np.int32),
        top_lps=np.array(t_lps, np.float16),
        tok_lp=np.array(t_tok_lp, np.float16),
    )
    print(f"[C052 Arch {ARCHIVE_ID}] Scored {len(t_tok_lp)} tokens in {time.time()-t0:.1f}s", flush=True)


def build_c052_masks(rows, off, lp, arm):
    elig = []
    for i, r in enumerate(rows):
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        s_all = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(s_all) or L - int(s_all[0]) < 256:
            continue
        p0 = int(s_all[0])
        x = lp[a + p0 : a + p0 + 256].astype(np.float64)
        if int((x < LOG_STRONG).sum()) >= 8 and int(((x >= LOG_STRONG) & (x < LOG_ALIGNED)).sum()) >= 8 and int((x >= LOG_ALIGNED).sum()) >= 64:
            elig.append((i, p0, L, a, b))

    items = []
    h_mask = hashlib.sha256()
    h_anchor = hashlib.sha256()
    fallbacks = 0
    accidental_strong = 0
    reserve56_matches = 0
    n_st = n_md = n_al = 0
    nll_sum = 0.0

    for i, p0, L, a, b in elig:
        x = lp[a + p0 : a + p0 + 256].astype(np.float64)
        aligned = np.flatnonzero(x >= LOG_ALIGNED)
        strong = np.flatnonzero(x < LOG_STRONG)
        base56 = aligned[np.rint(np.linspace(0, len(aligned) - 1, 56)).astype(int)]
        base56_set = set(int(p) for p in base56)
        assert len(base56_set) == 56
        h_anchor.update(np.array(sorted(base56_set), dtype="<i4").tobytes())

        s_order = strong[np.argsort(x[strong], kind="stable")]
        top8_strong = [int(p) for p in s_order[:8]]

        # Verify Reserve56 == Strong8 bit-for-bit on every feasible window
        r56 = set(base56_set)
        for p in np.argsort(x, kind="stable"):
            if len(r56) == 64:
                break
            r56.add(int(p))
        if r56 == (base56_set | set(top8_strong)):
            reserve56_matches += 1

        if arm == "Strong8":
            chosen = sorted(list(base56_set) + top8_strong)
        elif arm == "Aligned8":
            rem_al = [int(p) for p in aligned if int(p) not in base56_set]
            picked = []
            for t in top8_strong:
                bi = min(range(len(rem_al)), key=lambda idx: (abs(rem_al[idx] - t), rem_al[idx]))
                picked.append(rem_al.pop(bi))
            chosen = sorted(list(base56_set) + picked)
        elif arm == "Random8":
            h = hashlib.sha256(f"c052_rand8|{MASK_SEED}|{rows[i]['id']}|{rows[i]['sample']}|{i}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            unused = [int(p) for p in range(256) if int(p) not in base56_set]
            picked, used_ex = [], set()
            for t in top8_strong:
                bid = t // 32
                cands = [p for p in unused if (p // 32) == bid and p not in used_ex]
                if not cands:
                    fallbacks += 1
                    cands = [p for p in unused if p not in used_ex]
                psel = int(rng.choice(cands))
                picked.append(psel)
                used_ex.add(psel)
                if x[psel] < LOG_STRONG:
                    accidental_strong += 1
            chosen = sorted(list(base56_set) + picked)
        else:
            raise ValueError(arm)

        assert len(chosen) == 64 and len(set(chosen)) == 64
        j = np.array(chosen, dtype=int)
        n_st += int((x[j] < LOG_STRONG).sum())
        n_md += int(((x[j] >= LOG_STRONG) & (x[j] < LOG_ALIGNED)).sum())
        n_al += int((x[j] >= LOG_ALIGNED).sum())
        nll_sum += float((-x[j]).sum())
        h_mask.update(np.r_[i, p0, j].astype("<i4").tobytes())
        m = np.zeros(L, dtype=bool)
        m[p0 + j] = True
        items.append((i, m))

    assert reserve56_matches == len(elig), f"Reserve56 != Strong8 on {len(elig)-reserve56_matches} traces!"
    tot = max(len(elig) * 64, 1)
    stats = {
        "n_eligible_traces": len(elig),
        "n_unique_problems": len({rows[i]["id"] for i, *_ in elig}),
        "total_labels_per_epoch": int(tot),
        "reserve56_equals_strong8_all": True,
        "mask_seed": MASK_SEED,
        "anchor56_sha256": h_anchor.hexdigest()[:16],
        "pos_mask_sha256": h_mask.hexdigest()[:16],
        "random_bin_fallbacks": fallbacks,
        "random_accidental_strong_total": accidental_strong,
        "random_accidental_strong_per_trace": round(accidental_strong / max(len(elig), 1), 3),
        "strong_pct": round(100.0 * n_st / tot, 2),
        "moderate_pct": round(100.0 * n_md / tot, 2),
        "aligned_pct": round(100.0 * n_al / tot, 2),
        "mean_nll": round(nll_sum / tot, 4),
    }
    return items, stats



def execute(*args,gpu='0'):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,TOKENIZERS_PARALLELISM='false',USE_HUB_KERNELS='0')
    subprocess.run([sys.executable,__file__,*map(str,args)],env=env,check=True)
def mount(name):
    found=[p for p in Path('/kaggle/input').rglob(name) if p.is_dir()]
    assert len(found)==1,found
    return found[0]

def mask_file(path,items,rows):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w") as f:
        for i,m in items:
            ps=np.flatnonzero(m).tolist()
            assert len(ps)==64 and len(m)==len(rows[i]['gen_ids'])
            f.write(json.dumps(dict(row=int(i),problem=rows[i]["id"],sample=rows[i]["sample"],positions=ps))+"\n")

if __name__=="__main__":
    src,roll=paths()
    if "--gen" in sys.argv:stage_generate(str(src),str(roll))
    elif "--score" in sys.argv:stage_score()
    else:
        execute('--gen')
        execute('--score',gpu='0,1')
        sys.path.insert(0,str(src))
        import train_lora as tr
        rows,off,_,_,lp=tr.load_data(str(DATA_DIR))
        info={}
        for arm in ARMS:
            items,stats=build_c052_masks(rows,off,lp,arm)
            mask_file(DATA_DIR/(arm+'_mask.jsonl'),items,rows)
            info[arm]=stats
        (DATA_DIR/'reconstruction.json').write_text(json.dumps(info,indent=2))
