"""C011 (E24): Gradient Conflict Between Correction and Preservation Objectives.

Measures token-normalized LoRA parameter gradients in FP32 (dropout disabled, no optimizer steps)
on frozen, disjoint Split-B probe sets (0 problem-ID overlap with Split-A) at matched nonzero
training steps (step 0, 10, 50, 150, 300, final) along cov_0pct vs cov_50pct trajectories.

Objectives measured on frozen Split-B probes (n=128 unique-pid rollouts each):
  1. corr_fail         : 32 highest-NLL tokens in [p0, p0+256) on 128 failed Split-B rollouts (teacher top-5)
  2. pres_fail_aligned : 32 uniformly spaced aligned (p_T>=0.5) tokens on same 128 failed rollouts (teacher top-5)
  3. pres_corr_teacher : 32 uniformly spaced aligned tokens on 128 correct Split-B rollouts (teacher top-5)
  4. pres_corr_parent  : EXACT SAME 128 correct rollouts & positions, frozen pre-training Qwen3-0.6B top-5 target

Reports global & per-microbatch (16x8) cosine similarities, L2 norms, negative-cosine frequencies,
layerwise cosine summaries, and Split-B preservation KD/top-1 agreement trajectories.
Near-zero gradient norms (< 1e-8) are explicitly marked undefined (None).
"""
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "C020_E24_gradient_conflict_s1s2"
MODEL_NAME = "Qwen/Qwen3-0.6B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
NORM_EPS = 1e-8
MEASURE_STEPS = [0, 10, 50, 150, 300]  # plus final step


def get_eligible_train(rows, off, lp):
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


def build_cov_masks(rows, off, lp, k_ord):
    elig = get_eligible_train(rows, off, lp)
    out = []
    for i, p0, L, a, b in elig:
        lp_256 = lp[a + p0 : a + p0 + 256].astype(np.float64)
        nll_256 = -lp_256
        ord_pool = np.flatnonzero(lp_256 >= LOG_ALIGNED)
        sel = set()
        if k_ord > 0:
            idxs = np.rint(np.linspace(0, len(ord_pool) - 1, k_ord)).astype(int)
            for ii in idxs:
                sel.add(int(ord_pool[int(ii)]))
        for p in np.argsort(-nll_256, kind="stable"):
            if len(sel) == 64:
                break
            sel.add(int(p))
        m = np.zeros(L, dtype=bool)
        m[[p0 + c for c in sorted(sel)]] = True
        out.append((i, m))
    return out


def build_frozen_split_b_probes(rows, off, lp, n_probe=128):
    """Build strictly disjoint Split-B probe lists (1 rollout per unique problem ID, 0 fail/corr overlap)."""
    a_pids = {r["id"] for r in rows if r["split"] == "A"}
    seen_fail, seen_corr = set(), set()
    fail_corr_items, fail_align_items, corr_items = [], [], []
    fail_pids, corr_pids = [], []

    # Pass 1: collect n_probe unique-pid failed Split-B rollouts
    for i, r in enumerate(rows):
        if r["split"] != "B" or r["correct"]:
            continue
        pid = r["id"]
        assert pid not in a_pids, f"Leakage: {pid} in both A and B"
        if pid in seen_fail or len(fail_corr_items) >= n_probe:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if len(strong) and L - int(strong[0]) >= 256:
            p0 = int(strong[0])
            lp_256 = lp[a + p0 : a + p0 + 256].astype(np.float64)
            nll_256 = -lp_256
            core = sorted(int(x) for x in np.argsort(-nll_256, kind="stable")[:32])
            core_set = set(core)
            rem = np.array([p for p in range(256) if p not in core_set], dtype=int)
            al_rem = rem[lp_256[rem] >= LOG_ALIGNED]
            if len(al_rem) >= 32:
                idxs = np.rint(np.linspace(0, len(al_rem) - 1, 32)).astype(int)
                al_pos = sorted(int(al_rem[int(ii)]) for ii in idxs)
                mc = np.zeros(L, dtype=bool); mc[[p0 + c for c in core]] = True
                ma = np.zeros(L, dtype=bool); ma[[p0 + c for c in al_pos]] = True
                fail_corr_items.append((i, mc))
                fail_align_items.append((i, ma))
                seen_fail.add(pid); fail_pids.append(pid)

    # Pass 2: collect n_probe unique-pid correct Split-B rollouts strictly disjoint from seen_fail
    for i, r in enumerate(rows):
        if r["split"] != "B" or not r["correct"]:
            continue
        pid = r["id"]
        assert pid not in a_pids, f"Leakage: {pid} in both A and B"
        if pid in seen_corr or pid in seen_fail or len(corr_items) >= n_probe:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        lp_r = lp[a:b].astype(np.float64)
        al_pool = np.flatnonzero(lp_r >= LOG_ALIGNED)
        if len(al_pool) >= 32:
            idxs = np.rint(np.linspace(0, len(al_pool) - 1, 32)).astype(int)
            al_pos = sorted(int(al_pool[int(ii)]) for ii in idxs)
            m = np.zeros(L, dtype=bool); m[al_pos] = True
            corr_items.append((i, m))
            seen_corr.add(pid); corr_pids.append(pid)

    assert len(fail_corr_items) == n_probe and len(corr_items) == n_probe
    inter_cnt = len(seen_fail & seen_corr)
    train_ovlp = len((seen_fail | seen_corr) & a_pids)
    assert inter_cnt == 0 and train_ovlp == 0
    h = hashlib.sha256(json.dumps({"fail": fail_pids, "corr": corr_pids}).encode()).hexdigest()[:16]
    return fail_corr_items, fail_align_items, corr_items, {
        "probe_sha256": h,
        "fail_pids": fail_pids,
        "corr_pids": corr_pids,
        "fail_corr_intersection_count": inter_cnt,
        "train_probe_overlap_count": train_ovlp,
    }


def paths():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    return src, roll


def compute_frozen_parent_top5(model, tok, rows, off, top_ids, top_lps, items, device="cuda:0"):
    import torch
    tids = top_ids.copy()
    tlps = top_lps.copy()
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    with torch.no_grad():
        for b0 in range(0, len(items), 8):
            bt = items[b0 : b0 + 8]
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
            lp = torch.log_softmax(model.lm_head(hs).float(), -1)
            vals, idxs = torch.topk(lp, k=5, dim=-1)
            fidx = np.concatenate(flat_idx)
            tids[fidx] = idxs.cpu().numpy()
            tlps[fidx] = vals.cpu().numpy()
    return tids, tlps


def extract_named_lora_params(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def compute_objective_grad(model, named_params, items, rows, off, tids, tlps, tok, tr, device="cuda:0", mb_size=8, sub_bs=2):
    """Compute FP32 token-normalized total gradient and per-microbatch gradients (dropout off, no step).

    Uses sub_bs=2 inside each mb_size=8 group so peak VRAM stays <4GB even with model.eval()
    (which disables HF gradient checkpointing).
    """
    import torch
    model.eval()
    total_toks = 0
    total_loss = 0.0
    total_agree = 0.0
    sum_grad = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named_params}
    mb_grads = []

    for b0 in range(0, len(items), mb_size):
        grp = items[b0 : b0 + mb_size]
        grp_toks = 0
        grp_grad = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named_params}
        for s0 in range(0, len(grp), sub_bs):
            bt = grp[s0 : s0 + sub_bs]
            n_tok = int(sum(int(m.sum()) for _, m in bt))
            for _, p in named_params:
                p.grad = None
            batch_t = tr.make_batch(bt, rows, off, tids, tlps, tok, "lora", device)
            with torch.autocast("cuda", dtype=torch.float16):
                loss, agree = tr.kd_loss(model, *batch_t)
            (loss * n_tok).backward()
            for n, p in named_params:
                g = p.grad.detach().float().cpu() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32, device="cpu")
                grp_grad[n] += g
                sum_grad[n] += g
                p.grad = None
            grp_toks += n_tok
            total_toks += n_tok
            total_loss += float(loss.item()) * n_tok
            total_agree += float(agree.item()) * n_tok
            del batch_t, loss, agree
        mb_vec = [(grp_grad[n] / max(grp_toks, 1)).reshape(-1) for n, _ in named_params]
        mb_grads.append(torch.cat(mb_vec))
        torch.cuda.empty_cache()

    for n in sum_grad:
        sum_grad[n] /= max(total_toks, 1)
    flat_global = torch.cat([sum_grad[n].reshape(-1) for n, _ in named_params])
    return {
        "loss": total_loss / max(total_toks, 1),
        "agree": total_agree / max(total_toks, 1),
        "n_toks": total_toks,
        "global_vec": flat_global,
        "by_param": sum_grad,
        "mb_vecs": mb_grads,
    }


def safe_cos(u, v):
    nu = float(u.norm().item())
    nv = float(v.norm().item())
    if nu < NORM_EPS or nv < NORM_EPS:
        return None, nu, nv
    return float((u.dot(v) / (nu * nv)).item()), nu, nv


def layer_group(param_name: str) -> str:
    parts = param_name.split(".")
    for j, p in enumerate(parts):
        if p == "layers" and j + 1 < len(parts):
            return f"layer_{int(parts[j+1]):02d}"
    return "other"


def compare_grads(g_a, g_b, named_params, paired_ids: bool):
    import torch
    cos_g, na, nb = safe_cos(g_a["global_vec"], g_b["global_vec"])
    # For truly ID-matched probes, pair microbatch k with k; for unrelated probes, compute all M x M cross-microbatch permutations
    mb_cos = []
    if paired_ids:
        for ua, ub in zip(g_a["mb_vecs"], g_b["mb_vecs"]):
            c, _, _ = safe_cos(ua, ub)
            if c is not None:
                mb_cos.append(c)
        pairing_mode = "true_id_matched_mb"
    else:
        for ua in g_a["mb_vecs"]:
            for ub in g_b["mb_vecs"]:
                c, _, _ = safe_cos(ua, ub)
                if c is not None:
                    mb_cos.append(c)
        pairing_mode = "all_cross_mb_permutation"
    # Layerwise cosine (primary global token-normalized vectors)
    by_layer = {}
    layers = sorted({layer_group(n) for n, _ in named_params})
    for lg in layers:
        ua = torch.cat([g_a["by_param"][n].reshape(-1) for n, _ in named_params if layer_group(n) == lg])
        ub = torch.cat([g_b["by_param"][n].reshape(-1) for n, _ in named_params if layer_group(n) == lg])
        c, la, lb = safe_cos(ua, ub)
        by_layer[lg] = {"cos": round(c, 5) if c is not None else None, "norm_a": round(la, 6), "norm_b": round(lb, 6)}
    return {
        "primary_global_cos": round(cos_g, 5) if cos_g is not None else None,
        "norm_a": round(na, 6),
        "norm_b": round(nb, 6),
        "mb_pairing_mode": pairing_mode,
        "mb_n_valid": len(mb_cos),
        "mb_mean_cos": round(float(np.mean(mb_cos)), 5) if mb_cos else None,
        "mb_median_cos": round(float(np.median(mb_cos)), 5) if mb_cos else None,
        "mb_neg_cos_frac": round(float(np.mean([c < 0 for c in mb_cos])), 4) if mb_cos else None,
        "by_layer": by_layer,
    }


def run_arm(arm, k_ord, seed):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, roll = paths()
    sys.path.insert(0, str(src))
    import students_lib as SL
    import train_lora as tr

    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows, off, top_ids, top_lps, tok_lp = tr.load_data(str(roll))
    items = build_cov_masks(rows, off, tok_lp, k_ord)
    fail_corr, fail_align, corr_items, probe_meta = build_frozen_split_b_probes(rows, off, tok_lp, n_probe=128)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda:0")
    parent_tids, parent_tlps = compute_frozen_parent_top5(model, tok, rows, off, top_ids, top_lps, corr_items, "cuda:0")

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    SL.build(model, "lora", 8, 16.0)
    model.to("cuda:0")
    named_params = extract_named_lora_params(model)
    params = [p for _, p in named_params]

    accum = 2
    plan = [bt for ep in range(2) for bt in tr.batches(items, rows, 6144, seed + ep)]
    total = max(1, len(plan) // accum)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    scaler = torch.amp.GradScaler("cuda")
    m_steps = sorted(set(MEASURE_STEPS + [total]))

    def param_digest():
        h = hashlib.sha256()
        for _, p in named_params:
            h.update(p.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    def measure(step_idx):
        t_m = time.time()
        # Verify no pending training grads and snapshot parameter checksum before probe pass
        assert all(p.grad is None for _, p in named_params), "Non-empty training grad before probe measure"
        pre_sha = param_digest()
        g_cf = compute_objective_grad(model, named_params, fail_corr, rows, off, top_ids, top_lps, tok, tr)
        g_fa = compute_objective_grad(model, named_params, fail_align, rows, off, top_ids, top_lps, tok, tr)
        g_ct = compute_objective_grad(model, named_params, corr_items, rows, off, top_ids, top_lps, tok, tr)
        g_cp = compute_objective_grad(model, named_params, corr_items, rows, off, parent_tids, parent_tlps, tok, tr)
        post_sha = param_digest()
        assert pre_sha == post_sha, "Probe measurement altered model parameters!"
        assert all(p.grad is None for _, p in named_params), "Probe measurement leaked gradients!"
        rec = {
            "step": step_idx,
            "measure_s": round(time.time() - t_m, 1),
            "param_sha256_unchanged": pre_sha == post_sha,
            "losses": {
                "corr_fail": round(g_cf["loss"], 5),
                "pres_fail_aligned": round(g_fa["loss"], 5),
                "pres_corr_teacher": round(g_ct["loss"], 5),
                "pres_corr_parent": round(g_cp["loss"], 5),
            },
            "top1_agree": {
                "corr_fail": round(g_cf["agree"], 5),
                "pres_fail_aligned": round(g_fa["agree"], 5),
                "pres_corr_teacher": round(g_ct["agree"], 5),
                "pres_corr_parent": round(g_cp["agree"], 5),
            },
            "pairs": {
                "corr_vs_pres_fail_aligned": compare_grads(g_cf, g_fa, named_params, paired_ids=True),
                "corr_vs_pres_corr_teacher": compare_grads(g_cf, g_ct, named_params, paired_ids=False),
                "corr_vs_pres_corr_parent": compare_grads(g_cf, g_cp, named_params, paired_ids=False),
                "pres_teacher_vs_pres_parent": compare_grads(g_ct, g_cp, named_params, paired_ids=True),
            },
        }
        print(
            f"[{arm} step={step_idx}] cos(corr,pres_ct)={rec['pairs']['corr_vs_pres_corr_teacher']['primary_global_cos']} "
            f"cos(corr,pres_cp)={rec['pairs']['corr_vs_pres_corr_parent']['primary_global_cos']} "
            f"cos(corr,pres_fa)={rec['pairs']['corr_vs_pres_fail_aligned']['primary_global_cos']} "
            f"pres_cp_loss={rec['losses']['pres_corr_parent']:.4f}",
            flush=True,
        )
        return rec

    t0 = time.time()
    records = [measure(0)]
    step = 0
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
            if step in m_steps:
                records.append(measure(step))
                model.train()

    out = {
        "experiment_id": EXPERIMENT_ID, "arm": arm, "k_ord": k_ord, "seed": seed,
        "total_steps": total, "wall_s": round(time.time() - t0, 1),
        "probe_meta": probe_meta, "records": records,
    }
    out_p = Path("/kaggle/working") / f"e24_{arm}_s{seed}.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")


def main():
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    jobs = [(1, "cov_0pct", 0), (1, "cov_50pct", 32), (2, "cov_0pct", 0), (2, "cov_50pct", 32)]
    logd = Path("/kaggle/temp/e24_logs"); logd.mkdir(parents=True, exist_ok=True)

    def one(gpu, seed, arm, k_ord):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        err_p = logd / f"{arm}_s{seed}.err.log"
        with (logd / f"{arm}_s{seed}.log").open("w") as fo, err_p.open("w") as fe:
            p = subprocess.run([sys.executable, __file__, "--arm", arm, str(k_ord), str(seed)], env=env, stdout=fo, stderr=fe)
        if p.returncode != 0:
            print(f"[{arm}_s{seed}] FAILED rc={p.returncode}; stderr tail:\n{err_p.read_text()[-2500:]}", flush=True)
            raise subprocess.CalledProcessError(p.returncode, p.args)
        return json.loads((Path("/kaggle/working") / f"e24_{arm}_s{seed}.json").read_text())

    res = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(jobs), 2):
            pair = jobs[i : i + 2]
            futs = [pool.submit(one, gpu, s_, arm, k_ord) for gpu, (s_, arm, k_ord) in enumerate(pair)]
            res.extend(f.result() for f in futs)

    summary = {"experiment_id": EXPERIMENT_ID, "wall_s": round(time.time() - t0, 1), "arms": [r["arm"] for r in res]}
    (Path("/kaggle/working") / "e24_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("E24 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--arm" in sys.argv:
        run_arm(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
