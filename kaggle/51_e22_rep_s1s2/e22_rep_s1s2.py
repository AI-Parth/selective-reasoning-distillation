"""C010 (E22): Separate Selection Policy from Target Source.

Holds the exact 32 highest-NLL core positions fixed per rollout across all 2,013 eligible
Split-A failed rollouts in [p0, p0+256), and selects 32 additional distinct positions (64 total,
128,832 labels/epoch) under 4 matched arms:
  1. aligned_teacher    : 32 uniformly spaced remaining teacher-aligned (p_T >= 0.5) tokens; teacher top-5 targets
  2. aligned_parent     : EXACT SAME 64 positions as aligned_teacher (identical pos_mask_sha256),
                          32 core -> teacher top-5 targets, 32 aligned -> frozen pre-training Qwen3-0.6B top-5 targets
  3. random_posmatched  : 32 remaining tokens matching the 8-bin (32-tok) spatial histogram of aligned_teacher; teacher top-5
  4. middle_nll_rank    : 32 uniformly spaced positions from rank 32..95 by descending NLL; teacher top-5

Zero shortages across all 4 arms. Separate pos_mask_sha256 and target_source_sha256 hashes logged.
"""
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "C018_E22_mechanism_replication_s1s2"
MODEL_NAME = "Qwen/Qwen3-0.6B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
ARMS = ["aligned_teacher", "aligned_parent", "random_posmatched"]


def get_eligible(rows, off, lp):
    elig = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(strong) or L - int(strong[0]) < 256:
            continue
        elig.append((i, int(strong[0]), L, a, b))
    return elig


def det_rng(tag: str, row_idx: int, seed: int = 0) -> np.random.Generator:
    h = hashlib.sha256(f"{tag}|{row_idx}|{seed}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def build_e22_masks(rows, off, lp, arm, seed=0):
    assert arm in ARMS
    elig = get_eligible(rows, off, lp)
    full_items, extra_items = [], []
    h_pos = hashlib.sha256()
    shortages = 0

    for i, p0, L, a, b in elig:
        lp_256 = lp[a + p0 : a + p0 + 256].astype(np.float64)
        nll_256 = -lp_256
        hi_order = np.argsort(-nll_256, kind="stable")
        core = sorted(int(x) for x in hi_order[:32])
        core_set = set(core)

        rem = np.array([p for p in range(256) if p not in core_set], dtype=int)
        rem_lp = lp_256[rem]
        rem_nll = -rem_lp
        aligned_rem = rem[rem_lp >= LOG_ALIGNED]

        if arm in ("aligned_teacher", "aligned_parent"):
            if len(aligned_rem) >= 32:
                idxs = np.rint(np.linspace(0, len(aligned_rem) - 1, 32)).astype(int)
                extra = [int(aligned_rem[int(ii)]) for ii in idxs]
            else:
                shortages += 1
                extra = [int(x) for x in aligned_rem]
                s_ex = set(extra)
                for p in rem[np.argsort(rem_nll, kind="stable")]:
                    if len(extra) == 32:
                        break
                    if int(p) not in s_ex:
                        extra.append(int(p)); s_ex.add(int(p))
        elif arm == "random_posmatched":
            idxs = np.rint(np.linspace(0, len(aligned_rem) - 1, 32)).astype(int)
            ref = [int(aligned_rem[int(ii)]) for ii in idxs]
            bin_counts = np.bincount([p // 32 for p in ref], minlength=8)
            rng = det_rng("e22_rand_pos", i, seed)
            extra, chosen = [], set()
            for b_id in range(8):
                need = int(bin_counts[b_id])
                if need == 0:
                    continue
                cand = [int(p) for p in rem if (p // 32) == b_id]
                if len(cand) >= need:
                    for x in rng.choice(cand, size=need, replace=False):
                        extra.append(int(x)); chosen.add(int(x))
                else:
                    shortages += 1
                    for x in cand:
                        extra.append(int(x)); chosen.add(int(x))
            if len(extra) < 32:
                leftover = [int(p) for p in rem if int(p) not in chosen]
                for x in rng.choice(leftover, size=32 - len(extra), replace=False):
                    extra.append(int(x)); chosen.add(int(x))
        elif arm == "middle_nll_rank":
            rem_hi = rem[np.argsort(-rem_nll, kind="stable")][:64]
            rem_hi_sorted = np.sort(rem_hi)
            idxs = np.rint(np.linspace(0, len(rem_hi_sorted) - 1, 32)).astype(int)
            extra = [int(rem_hi_sorted[int(ii)]) for ii in idxs]

        extra = sorted(extra)
        full = sorted(core + extra)
        assert len(extra) == 32 and len(full) == 64 and len(set(full)) == 64
        h_pos.update(np.array(full, dtype=np.int32).tobytes())

        m_full = np.zeros(L, dtype=bool)
        m_full[[p0 + c for c in full]] = True
        m_extra = np.zeros(L, dtype=bool)
        m_extra[[p0 + c for c in extra]] = True
        full_items.append((i, m_full))
        extra_items.append((i, m_extra))

    return full_items, extra_items, shortages, h_pos.hexdigest()[:16]


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    cf = next(root.rglob("cf.jsonl"), None)
    fe = next(root.rglob("fork_eval.py"), None)
    return src, roll, cf, fe


def overwrite_with_frozen_parent_top5(model, tok, rows, off, top_ids, top_lps, extra_items, device="cuda:0"):
    """Replace top-5 targets ONLY at extra_items positions using the frozen pre-training student."""
    import torch
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    replaced = 0
    # Batch by token budget for fast forward passes (~15s on T4)
    batches, cur, cur_max = [], [], 0
    for it in extra_items:
        i, m = it
        L = len(rows[i]["prompt_ids"]) + len(rows[i]["gen_ids"])
        if cur and max(cur_max, L) * (len(cur) + 1) > 6144:
            batches.append(cur); cur = []; cur_max = 0
        cur.append(it); cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)

    with torch.no_grad():
        for bt in batches:
            seqs, sel_b, sel_t, flat_idx = [], [], [], []
            for b, (i, m) in enumerate(bt):
                r = rows[i]
                P = len(r["prompt_ids"])
                seqs.append(r["prompt_ids"] + r["gen_ids"])
                ps = np.nonzero(m)[0]
                sel_b += [b] * len(ps)
                sel_t += [P + int(p) - 1 for p in ps]
                flat_idx.append(off[i] + ps)
            Lmax = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), Lmax), pad, dtype=torch.long)
            att = torch.zeros((len(seqs), Lmax), dtype=torch.long)
            for b, s in enumerate(seqs):
                inp[b, : len(s)] = torch.tensor(s)
                att[b, : len(s)] = 1
            with torch.autocast("cuda", dtype=torch.float16):
                h = model.model(input_ids=inp.to(device), attention_mask=att.to(device)).last_hidden_state
            hs = h[torch.tensor(sel_b, device=device), torch.tensor(sel_t, device=device)]
            tids_out, tlps_out = [], []
            for c0 in range(0, hs.shape[0], 512):
                lp = torch.log_softmax(model.lm_head(hs[c0 : c0 + 512]).float(), -1)
                vals, idxs = torch.topk(lp, k=5, dim=-1)
                tids_out.append(idxs.cpu().numpy())
                tlps_out.append(vals.cpu().numpy())
            fidx = np.concatenate(flat_idx)
            top_ids[fidx] = np.concatenate(tids_out, axis=0)
            top_lps[fidx] = np.concatenate(tlps_out, axis=0)
            replaced += len(fidx)
    return replaced


def train_arm(arm, seed, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, roll, _, _ = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(roll))
    top_ids = top_ids.copy()
    top_lps = top_lps.copy()

    items, extra_items, sh, pos_sha = build_e22_masks(rows, off, tok_lp, arm, seed=seed)
    n_sup = int(sum(int(m.sum()) for _, m in items))
    val = tr.select(rows, off, tok_lp, "all", 32, "B", 0)[:300]

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda:0")

    parent_replaced = 0
    t_parent = time.time()
    if arm == "aligned_parent":
        parent_replaced = overwrite_with_frozen_parent_top5(model, tok, rows, off, top_ids, top_lps, extra_items, "cuda:0")
        print(f"[{name}] Replaced {parent_replaced} aligned positions with frozen Qwen3-0.6B top-5 in {time.time()-t_parent:.1f}s", flush=True)

    # Hash target sources across all supervised positions separately from pos_mask_sha256
    h_tgt = hashlib.sha256()
    h_tgt.update(("parent_aligned" if arm == "aligned_parent" else "teacher_only").encode("utf-8"))
    for i, m in items:
        ps = np.nonzero(m)[0]
        h_tgt.update(top_ids[off[i] + ps].astype(np.int32).tobytes())
    tgt_sha = h_tgt.hexdigest()[:16]

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]

    accum = 2
    plan = [bt for ep in range(2) for bt in tr.batches(items, rows, 6144, seed + ep)]
    total = max(1, len(plan) // accum)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda")

    @torch.no_grad()
    def validate():
        model.eval()
        tl, ta, cnt = 0.0, 0.0, 0
        for bt in tr.batches(val, rows, 6144, 0):
            with torch.autocast("cuda", dtype=torch.float16):
                l, g = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
            tl += l.item() * len(bt); ta += g.item() * len(bt); cnt += len(bt)
        model.train()
        return tl / max(cnt, 1), ta / max(cnt, 1)

    t0 = time.time()
    step = 0
    v0 = validate()
    val_log = [{"step": 0, "kd": v0[0], "top1_agree": v0[1]}]
    model.train()
    for k, bt in enumerate(plan):
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = tr.kd_loss(model, *tr.make_batch(bt, rows, off, top_ids, top_lps, tok, "lora", "cuda:0"))
        scaler.scale(loss / accum).backward()
        if (k + 1) % accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0 or step == total:
                v = validate()
                val_log.append({"step": step, "kd": v[0], "top1_agree": v[1]})
                print(f"[{name}] step {step}/{total} val_agree={v[1]:.4f}", flush=True)

    out_dir = Path("/kaggle/temp/e22_adapters") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "lora", "rank": 8, "alpha": 16.0, "state": SL.lora_state(model)}, out_dir / "adapter.pt")
    (out_dir / "train_log.json").write_text(json.dumps({
        "name": name, "arm": arm, "seed": seed, "n_train_items": len(items), "shortages": sh,
        "pos_mask_sha256": pos_sha, "target_source_sha256": tgt_sha, "parent_replaced_tokens": parent_replaced,
        "n_supervised_tokens": n_sup, "steps": step, "train_s": round(time.time() - t0, 1), "val": val_log,
    }, indent=2))


def eval_adapter(name, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    ad = torch.load(Path("/kaggle/temp/e22_adapters") / name / "adapter.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = Path("/kaggle/temp/merged_e22") / name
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
            "n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "truncated": sum(r["finish"] == "length" for r in rs),
        }
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[E22 eval] {name}: {summ['by_ds']}", flush=True)


def run():
    t0 = time.time()
    src, roll, cf_path, fe_path = paths()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    jobs = [(1, a) for a in ARMS] + [(2, a) for a in ARMS]

    def one(gpu, seed, arm):
        name = f"e22_{arm}_s{seed}"
        logd = Path("/kaggle/temp/e22_logs"); logd.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        st = time.time()
        with (logd / f"{name}.log").open("w") as fo, (logd / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--train", arm, str(seed), name], env=env, stdout=fo, stderr=fe, check=True)
            subprocess.run([sys.executable, __file__, "--eval", name, str(src)], env=env, stdout=fo, stderr=fe, check=True)
        tlog = json.loads((Path("/kaggle/temp/e22_adapters") / name / "train_log.json").read_text())
        esumm = json.loads((work / "students" / f"{name}.summary.json").read_text())
        return {
            "name": name, "arm": arm, "total_s": round(time.time() - st, 1),
            "tokens": tlog["n_supervised_tokens"], "pos_mask_sha256": tlog["pos_mask_sha256"],
            "target_source_sha256": tlog["target_source_sha256"],
            "parent_replaced_tokens": tlog["parent_replaced_tokens"], "by_ds": esumm["by_ds"],
        }

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(jobs), 2):
            pair = jobs[i : i + 2]
            futs = [pool.submit(one, gpu, s, arm) for gpu, (s, arm) in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    if cf_path and fe_path:
        fe_env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=f"{src}:{fe_path.parent}", USE_HUB_KERNELS="0")
        subprocess.run(
            [sys.executable, str(fe_path), "--names", *[c["name"] for c in completed],
             "--rollouts", str(roll), "--cf", str(cf_path), "--students", "/kaggle/temp/e22_adapters",
             "--dtype", "fp16", "--device", "cuda:0"],
            env=fe_env, check=True,
        )

    summary = {"experiment_id": EXPERIMENT_ID, "seeds": [1, 2], "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "e22_summary.json").write_text(json.dumps(summary, indent=2))
    print("E22 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_arm(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif "--eval" in sys.argv:
        eval_adapter(sys.argv[2], sys.argv[3])
    else:
        run()
