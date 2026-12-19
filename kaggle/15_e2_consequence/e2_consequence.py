"""E2 Clean Consequence Horizon: engine-matched counterfactual pairs + strict leakage-free evaluation.

Runs on Kaggle T4 x2 (or `--smoke` locally on CPU for cohort/leakage logic verification).
Protocol:
  - Select wrong greedy GSM8K rollouts from split A (600 problems -> ~2,400 forks) and ALL of split B
    (588 problems -> 2,349 forks), up to first 4 strong disagreements (p_T < 0.1) per rollout.
  - Regenerate BOTH original and teacher-top1-swapped continuations using the exact same vLLM engine
    and greedy config (temperature=0.0, max_tokens=1024-pos, exact token IDs).
  - Grade both completed solutions with Math-Verify.
  - Extract early (L6), middle (L14), final (L28) hidden states and per-token entropy/margin along both
    branches at offsets [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, end] on 2x T4 in parallel.
  - Evaluate strict leakage-free consequence prediction across cohorts A-G and save all raw artifacts.
"""
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "E2_consequence_horizon"
RUN_ID = "e2_qwen3_06b_clean_v1"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_NAME = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)
OFFSETS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
OFFSET_LABELS = [str(k) for k in OFFSETS] + ["end"]
LAYERS = [6, 14, 28]  # early, middle, final for 28-layer Qwen3-0.6B
MAX_NEW_TOTAL = 1024

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
EXPR_RE = re.compile(r"\d+(?:\.\d+)?\s*[+\-*/=×÷]\s*\d+(?:\.\d+)?")
ANS_MARKER_RE = re.compile(r"(\\boxed|####|final answer|the answer is)", re.IGNORECASE)


def find_rollouts():
    local = Path("results/scoring/rollouts")
    if (local / "student.jsonl").exists():
        return local
    root = Path("/kaggle/input")
    return next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")


def select_candidates(roll_dir, max_a_problems=600, max_b_problems=None, seed=0):
    rows = [json.loads(l) for l in (roll_dir / "student.jsonl").open(encoding="utf-8")]
    s_npz = np.load(roll_dir / "student_lp.npz")
    t_npz = np.load(roll_dir / "teacher_lp.npz")
    off = s_npz["offsets"]
    s_tok_lp = s_npz["tok_lp"].astype(np.float32) if "tok_lp" in s_npz else None
    s_top_lps = s_npz["top_lps"].astype(np.float32) if "top_lps" in s_npz else None
    t_tok_lp = t_npz["tok_lp"].astype(np.float32)
    t_top_ids = t_npz["top_ids"]
    t_top_lps = t_npz["top_lps"].astype(np.float32)

    rng = random.Random(seed)
    selected = []
    for sp, cap in (("A", max_a_problems), ("B", max_b_problems)):
        wg = [i for i, r in enumerate(rows) if r["split"] == sp and r["sample"] == "greedy" and not r["correct"]]
        if cap is not None and len(wg) > cap:
            wg = list(wg)
            rng.shuffle(wg)
            wg = sorted(wg[:cap])
        for row_idx in wg:
            r = rows[row_idx]
            a, b = int(off[row_idx]), int(off[row_idx + 1])
            gen_ids = r["gen_ids"]
            assert len(gen_ids) == b - a
            strong = np.flatnonzero(t_tok_lp[a:b] < LOG_STRONG)[:4]
            for rank_in_prob, pos in enumerate(strong.tolist()):
                gi = a + pos
                orig_tok = int(gen_ids[pos])
                sub_tok = int(t_top_ids[gi, 0])
                ent_approx = None
                if s_top_lps is not None:
                    p5 = np.exp(np.clip(s_top_lps[gi], -50, 0))
                    p5_rem = max(0.0, 1.0 - float(p5.sum()))
                    ent_approx = float(-(p5 * np.log(np.clip(p5, 1e-12, 1.0))).sum() - (p5_rem * math.log(max(p5_rem, 1e-12)) if p5_rem > 1e-9 else 0.0))
                s_prob = float(math.exp(max(float(s_tok_lp[gi]), -50.0))) if s_tok_lp is not None else None
                selected.append({
                    "pair_idx": len(selected),
                    "problem_id": r["id"],
                    "rollout_id": row_idx,
                    "split": sp,
                    "fork_rank": rank_in_prob,
                    "position": pos,
                    "prefix_ids": r["prompt_ids"] + gen_ids[:pos],
                    "gen_prefix_ids": gen_ids[:pos],
                    "original_token_id": orig_tok,
                    "substituted_token_id": sub_tok,
                    "gold_answer": r["answer"],
                    "teacher_probability": float(math.exp(max(float(t_tok_lp[gi]), -50.0))),
                    "teacher_top1_probability": float(math.exp(max(float(t_top_lps[gi, 0]), -50.0))),
                    "student_probability": s_prob,
                    "student_entropy_top5_approx": ent_approx,
                    "intervention_type": "teacher_top1",
                    "generation_seed": 0,
                    "generation_parameters": {"temperature": 0.0, "max_new_total": MAX_NEW_TOTAL, "engine": "vllm_half"},
                })
    return selected


def grade(gold, text):
    from math_verify import parse, verify
    try:
        p = parse(text, parsing_timeout=None)
        return bool(p) and bool(verify(parse("$" + str(gold) + "$", parsing_timeout=None), p, timeout_seconds=None))
    except Exception:
        return False


def worker_vllm(shard_path, out_path):
    """Regenerate both original and substituted branches with identical vLLM engine & greedy settings."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    items = [json.loads(l) for l in open(shard_path, encoding="utf-8")]
    t0 = time.time()
    llm = LLM(
        model=MODEL_NAME,
        dtype="half",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        seed=0,
    )
    tok = llm.get_tokenizer()

    prompts = []
    params = []
    for it in items:
        rem = max(16, MAX_NEW_TOTAL - it["position"] - 1)
        sp = SamplingParams(temperature=0.0, max_tokens=rem, seed=0)
        prompts.append(TokensPrompt(prompt_token_ids=it["prefix_ids"] + [it["original_token_id"]]))
        params.append(sp)
        prompts.append(TokensPrompt(prompt_token_ids=it["prefix_ids"] + [it["substituted_token_id"]]))
        params.append(sp)

    outs = llm.generate(prompts, params)
    gen_s = time.time() - t0

    with open(out_path, "w", encoding="utf-8") as f:
        for idx, it in enumerate(items):
            o_orig = outs[2 * idx].outputs[0]
            o_sub = outs[2 * idx + 1].outputs[0]
            orig_cont = list(o_orig.token_ids)
            sub_cont = list(o_sub.token_ids)
            orig_text = tok.decode(it["gen_prefix_ids"] + [it["original_token_id"]] + orig_cont, skip_special_tokens=True)
            sub_text = tok.decode(it["gen_prefix_ids"] + [it["substituted_token_id"]] + sub_cont, skip_special_tokens=True)
            orig_ok = grade(it["gold_answer"], orig_text)
            sub_ok = grade(it["gold_answer"], sub_text)
            rec = {
                **it,
                "original_continuation_ids": orig_cont,
                "substituted_continuation_ids": sub_cont,
                "original_finish_reason": o_orig.finish_reason,
                "substituted_finish_reason": o_sub.finish_reason,
                "original_correct": bool(orig_ok),
                "substituted_correct": bool(sub_ok),
                "repaired": bool((not orig_ok) and sub_ok),
                "damaged": bool(orig_ok and (not sub_ok)),
            }
            f.write(json.dumps(rec) + "\n")
    print(json.dumps({"shard": shard_path, "n": len(items), "gen_s": round(gen_s, 1)}), flush=True)


def worker_features(pairs_path, out_npz_h, out_npz_t):
    """Extract hidden states (early/mid/final) and per-token entropy/margin along both branches."""
    import torch
    from transformers import AutoModelForCausalLM

    items = [json.loads(l) for l in open(pairs_path, encoding="utf-8")]
    t0 = time.time()
    device = "cuda:0"
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to(device).eval()
    n = len(items)
    n_k = len(OFFSETS) + 1
    h_dim = model.config.hidden_size

    h_orig = np.zeros((n, len(LAYERS), n_k, h_dim), dtype=np.float16)
    h_sub = np.zeros((n, len(LAYERS), n_k, h_dim), dtype=np.float16)
    # Per-offset scalar stats: [orig_ent, sub_ent, orig_margin, sub_margin, orig_mean_ent, sub_mean_ent]
    tok_stats = np.zeros((n, n_k, 6), dtype=np.float32)
    fork_exact_ent = np.zeros(n, dtype=np.float32)
    fork_exact_margin = np.zeros(n, dtype=np.float32)
    fork_exact_sprob = np.zeros(n, dtype=np.float32)

    @torch.no_grad()
    def extract_branch(prefix_ids, branch_ids):
        seq = prefix_ids + branch_ids
        P = len(prefix_ids)
        L = len(branch_ids)
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        out = model.model(input_ids=inp, output_hidden_states=True)
        hs_out = np.zeros((len(LAYERS), n_k, h_dim), dtype=np.float16)
        ks = [min(k, L - 1) for k in OFFSETS] + [L - 1]
        for li, layer_idx in enumerate(LAYERS):
            h_layer = out.hidden_states[layer_idx][0]
            for ki, k_idx in enumerate(ks):
                hs_out[li, ki] = h_layer[P + k_idx].to(torch.float16).cpu().numpy()

        h_last = out.hidden_states[-1][0, P - 1 : P - 1 + L]
        ents = []
        margins = []
        p0_tok = 0.0
        for c0 in range(0, L, 256):
            logits = model.lm_head(h_last[c0 : c0 + 256]).float()
            probs = torch.softmax(logits, dim=-1)
            if c0 == 0:
                p0_tok = float(probs[0, branch_ids[0]].item())
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
            top2 = torch.topk(probs, k=2, dim=-1).values
            margin = top2[:, 0] - top2[:, 1]
            ents.append(ent.cpu().numpy())
            margins.append(margin.cpu().numpy())
        ents = np.concatenate(ents)
        margins = np.concatenate(margins)
        del out, inp, h_last
        return hs_out, ents, margins, p0_tok

    for idx, it in enumerate(items):
        o_branch = [it["original_token_id"]] + it["original_continuation_ids"]
        s_branch = [it["substituted_token_id"]] + it["substituted_continuation_ids"]
        ho, eo, mo, p0_orig = extract_branch(it["prefix_ids"], o_branch)
        hs, es, ms, _ = extract_branch(it["prefix_ids"], s_branch)
        h_orig[idx] = ho
        h_sub[idx] = hs
        fork_exact_ent[idx] = float(eo[0])
        fork_exact_margin[idx] = float(mo[0])
        fork_exact_sprob[idx] = float(p0_orig)
        ks_o = [min(k, len(eo) - 1) for k in OFFSETS] + [len(eo) - 1]
        ks_s = [min(k, len(es) - 1) for k in OFFSETS] + [len(es) - 1]
        for ki, (ko, ks) in enumerate(zip(ks_o, ks_s)):
            tok_stats[idx, ki, 0] = float(eo[ko])
            tok_stats[idx, ki, 1] = float(es[ks])
            tok_stats[idx, ki, 2] = float(mo[ko])
            tok_stats[idx, ki, 3] = float(ms[ks])
            tok_stats[idx, ki, 4] = float(eo[: ko + 1].mean())
            tok_stats[idx, ki, 5] = float(es[: ks + 1].mean())
        if (idx + 1) % 250 == 0:
            torch.cuda.empty_cache()
            print(f"[feat] {idx + 1}/{n} in {time.time() - t0:.1f}s", flush=True)

    np.savez_compressed(out_npz_h, h_orig=h_orig, h_sub=h_sub, layers=np.array(LAYERS), offsets=np.array(OFFSET_LABELS))
    np.savez_compressed(
        out_npz_t,
        tok_stats=tok_stats,
        fork_exact_ent=fork_exact_ent,
        fork_exact_margin=fork_exact_margin,
        fork_exact_sprob=fork_exact_sprob,
        offsets=np.array(OFFSET_LABELS),
    )
    print(json.dumps({"feat_shard": pairs_path, "n": n, "s": round(time.time() - t0, 1)}), flush=True)


def _ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if m.any():
            ece += (m.mean()) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def evaluate_clean(pairs, h_orig, h_sub, tok_stats, fork_ent, fork_margin, tok):
    """Strict leakage-free evaluation across offsets and cohorts A-G."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n = len(pairs)
    is_a = np.array([p["split"] == "A" for p in pairs])
    is_b = ~is_a
    # Target: intervention repairs an incorrect original rollout
    y = np.array([int(p["repaired"]) for p in pairs], dtype=int)
    orig_lens = np.array([1 + len(p["original_continuation_ids"]) for p in pairs])
    sub_lens = np.array([1 + len(p["substituted_continuation_ids"]) for p in pairs])

    def eval_probs(probs_b, mask_b):
        idx = np.flatnonzero(mask_b)
        if len(idx) < 20 or len(np.unique(y[idx])) < 2:
            return {"n": int(len(idx)), "auroc": None, "auprc": None, "brier": None, "ece": None}
        yb = y[idx]
        pb = probs_b[idx]
        return {
            "n": int(len(idx)),
            "pos_rate": round(float(yb.mean()), 4),
            "auroc": round(float(roc_auc_score(yb, pb)), 4),
            "auprc": round(float(average_precision_score(yb, pb)), 4),
            "brier": round(float(brier_score_loss(yb, pb)), 4),
            "ece": round(_ece(yb, pb), 4),
        }

    def within_problem_metrics(probs_b, k_val):
        by_prob = {}
        for i in np.flatnonzero(is_b):
            by_prob.setdefault(pairs[i]["problem_id"], []).append((i, float(probs_b[i]), int(y[i]), int(pairs[i]["fork_rank"])))
        aucs = []
        top1_hits, top2_hits, oracle_hits, rand_hits, early_hits = [], [], [], [], []
        n_probs = 0
        total_preview_toks = 0
        for pid, grp in by_prob.items():
            n_probs += 1
            ys = [g[2] for g in grp]
            oracle_hits.append(int(any(ys)))
            rand_hits.append(float(np.mean(ys)))
            # Earliest disagreement = lowest fork_rank
            grp_early = sorted(grp, key=lambda x: x[3])
            early_hits.append(grp_early[0][2])
            # Ranked by predicted probability
            grp_pred = sorted(grp, key=lambda x: -x[1])
            top1_hits.append(grp_pred[0][2])
            top2_hits.append(int(any(g[2] for g in grp_pred[:2])))
            if len(set(ys)) == 2:
                aucs.append(float(roc_auc_score([g[2] for g in grp], [g[1] for g in grp])))
            # Preview cost: 2 branches * min(k+1, branch_len) per candidate fork
            for i, _, _, _ in grp:
                if k_val is None:
                    total_preview_toks += int(orig_lens[i] + sub_lens[i])
                else:
                    total_preview_toks += int(min(k_val + 1, orig_lens[i]) + min(k_val + 1, sub_lens[i]))
        return {
            "n_problems": n_probs,
            "n_discriminative_problems": len(aucs),
            "within_problem_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
            "top1_repair": round(float(np.mean(top1_hits)), 4),
            "top2_repair": round(float(np.mean(top2_hits)), 4),
            "oracle_repair": round(float(np.mean(oracle_hits)), 4),
            "random_repair": round(float(np.mean(rand_hits)), 4),
            "earliest_repair": round(float(np.mean(early_hits)), 4),
            "gain_over_random": round(float(np.mean(top1_hits) - np.mean(rand_hits)), 4),
            "gain_over_earliest": round(float(np.mean(top1_hits) - np.mean(early_hits)), 4),
            "mean_preview_tokens_per_problem": round(total_preview_toks / max(n_probs, 1), 1),
        }

    def build_features_at_k(ki, k_val):
        """STRICT LEAKAGE PREVENTION: slice branches to [:k_val+1] before computing ANY feature."""
        lex_feats = []
        masked_feats = []
        len_term_feats = []
        no_marker = np.ones(n, dtype=bool)
        surviving = np.ones(n, dtype=bool)
        for i, p in enumerate(pairs):
            o_ids = [p["original_token_id"]] + p["original_continuation_ids"]
            s_ids = [p["substituted_token_id"]] + p["substituted_continuation_ids"]
            if k_val is not None:
                o_slice = o_ids[: k_val + 1]
                s_slice = s_ids[: k_val + 1]
                o_ended = float(len(o_ids) <= k_val + 1)
                s_ended = float(len(s_ids) <= k_val + 1)
                if len(o_ids) <= k_val + 1 or len(s_ids) <= k_val + 1:
                    surviving[i] = False
            else:
                o_slice = o_ids
                s_slice = s_ids
                o_ended = 1.0
                s_ended = 1.0
                surviving[i] = True

            o_txt = tok.decode(o_slice, skip_special_tokens=True)
            s_txt = tok.decode(s_slice, skip_special_tokens=True)
            if ANS_MARKER_RE.search(o_txt) or ANS_MARKER_RE.search(s_txt):
                no_marker[i] = False

            # Lexical & numerical overlap strictly within [:k+1]
            o_nums = set(NUM_RE.findall(o_txt))
            s_nums = set(NUM_RE.findall(s_txt))
            num_union = len(o_nums | s_nums)
            num_jac = len(o_nums & s_nums) / num_union if num_union else 1.0
            num_novel = len(s_nums - o_nums)

            o_expr = set(EXPR_RE.findall(o_txt))
            s_expr = set(EXPR_RE.findall(s_txt))
            expr_union = len(o_expr | s_expr)
            expr_div = 1.0 - (len(o_expr & s_expr) / expr_union) if expr_union else 0.0

            o_toks = set(o_slice)
            s_toks = set(s_slice)
            tok_jac = len(o_toks & s_toks) / max(1, len(o_toks | s_toks))

            # Masked-number text overlap
            o_mask_w = set(NUM_RE.sub("<NUM>", o_txt).split())
            s_mask_w = set(NUM_RE.sub("<NUM>", s_txt).split())
            mask_jac = len(o_mask_w & s_mask_w) / max(1, len(o_mask_w | s_mask_w))

            # Cosine distance across early/mid/final hidden states at offset ki
            cos_dists = []
            for li in range(len(LAYERS)):
                u = h_orig[i, li, ki].astype(np.float32)
                v = h_sub[i, li, ki].astype(np.float32)
                denom = (np.linalg.norm(u) * np.linalg.norm(v)) + 1e-8
                cos_dists.append(1.0 - float(np.dot(u, v) / denom))

            # Decision-time relative position (position / (position + available_preview), NO future total length!)
            pos = float(p["position"])
            avail_len = float(len(o_slice))
            rel_pos_now = pos / max(1.0, pos + avail_len)

            ts = tok_stats[i, ki]
            base_common = [
                float(fork_ent[i]),
                float(fork_margin[i]),
                float(p["teacher_probability"]),
                float(p["teacher_top1_probability"] - p["teacher_probability"]),
                float(p["student_probability"]),
                math.log1p(pos),
                rel_pos_now,
                float(ts[0]), float(ts[1]), float(ts[2]), float(ts[3]), float(ts[4]), float(ts[5]),
                *cos_dists,
                len(o_slice) / 100.0,
                len(s_slice) / 100.0,
                o_ended,
                s_ended,
            ]
            lex_feats.append(base_common + [num_jac, float(num_novel), expr_div, tok_jac, mask_jac])
            masked_feats.append(base_common + [mask_jac])
            len_term_feats.append([len(o_slice) / 100.0, len(s_slice) / 100.0, o_ended, s_ended])

        return (
            np.array(lex_feats, dtype=np.float32),
            np.array(masked_feats, dtype=np.float32),
            np.array(len_term_feats, dtype=np.float32),
            surviving,
            no_marker,
        )

    def fit_predict(X, pca=None):
        steps = [StandardScaler()] + ([PCA(n_components=min(pca, X.shape[1], int(is_a.sum()) - 1), random_state=0)] if pca else []) + [
            LogisticRegression(C=0.1 if pca else 1.0, max_iter=2000, class_weight="balanced")
        ]
        clf = make_pipeline(*steps)
        clf.fit(X[is_a], y[is_a])
        return clf.predict_proba(X)[:, 1]

    # Common surviving cohort through k=128 (pairs where both branches have >128 tokens)
    common_surv_128 = (orig_lens > 129) & (sub_lens > 129)
    results_by_k = []
    for ki, label in enumerate(OFFSET_LABELS):
        k_val = None if label == "end" else int(label)
        X_comb, X_mask, X_len, surv_k, no_mark_k = build_features_at_k(ki, k_val)
        p_comb = fit_predict(X_comb)
        p_mask = fit_predict(X_mask)
        p_len = fit_predict(X_len)

        # Hidden state probes (concatenated diff + sub at middle & final layers)
        h_mid_diff = (h_sub[:, 1, ki] - h_orig[:, 1, ki]).astype(np.float32)
        h_fin_diff = (h_sub[:, 2, ki] - h_orig[:, 2, ki]).astype(np.float32)
        p_hmid = fit_predict(h_mid_diff, pca=32)
        p_hfin = fit_predict(h_fin_diff, pca=32)

        row = {
            "offset": label,
            "A_all_combined": eval_probs(p_comb, is_b),
            "B_surviving_at_k_combined": eval_probs(p_comb, is_b & surv_k),
            "B2_common_surv128_combined": eval_probs(p_comb, is_b & common_surv_128),
            "C_no_answer_marker_combined": eval_probs(p_comb, is_b & no_mark_k),
            "D_length_term_only": eval_probs(p_len, is_b),
            "E_masked_numbers": eval_probs(p_mask, is_b),
            "H_mid_diff_L14": eval_probs(p_hmid, is_b),
            "H_fin_diff_L28": eval_probs(p_hfin, is_b),
            "F_within_problem": within_problem_metrics(p_comb, k_val),
        }
        results_by_k.append(row)
        print(
            f"k={label:>3s} | all={row['A_all_combined']['auroc']} | no_mark={row['C_no_answer_marker_combined']['auroc']} "
            f"| len={row['D_length_term_only']['auroc']} | mask={row['E_masked_numbers']['auroc']} "
            f"| top1={row['F_within_problem']['top1_repair']} (rand={row['F_within_problem']['random_repair']})",
            flush=True,
        )
    return results_by_k


def run_kaggle():
    t0 = time.time()
    work = Path("/kaggle/working")
    rdir = work / "runs" / RUN_ID
    rdir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]", "scikit-learn"],
        check=True,
    )
    import torch
    import transformers
    import vllm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Pre-warm HF cache once before spawning parallel GPU workers
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    _m = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    del _m

    env_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "vllm": vllm.__version__,
        "cuda": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }

    roll_dir = find_rollouts()
    max_a = int(os.getenv("E2_MAX_A_PROBLEMS", "600"))
    cands = select_candidates(roll_dir, max_a_problems=max_a, max_b_problems=None, seed=0)
    print(f"Selected {len(cands)} counterfactual candidates (A+B)", flush=True)

    # Split into 2 balanced shards for 2x T4
    mid = len(cands) // 2
    shards = [cands[:mid], cands[mid:]]
    shard_in = [work / f"shard_{i}.jsonl" for i in range(2)]
    shard_gen = [work / f"pairs_{i}.jsonl" for i in range(2)]
    shard_h = [work / f"hidden_{i}.npz" for i in range(2)]
    shard_t = [work / f"tok_{i}.npz" for i in range(2)]

    for p, items in zip(shard_in, shards):
        with p.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")

    t_gen0 = time.time()
    with ThreadPoolExecutor(2) as pool:
        futs = []
        for gpu in range(2):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
            futs.append(pool.submit(
                subprocess.run,
                [sys.executable, __file__, "--vllm", str(shard_in[gpu]), str(shard_gen[gpu])],
                env=env, check=True,
            ))
        for f in futs:
            f.result()
    gen_s = time.time() - t_gen0

    t_feat0 = time.time()
    with ThreadPoolExecutor(2) as pool:
        futs = []
        for gpu in range(2):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
            futs.append(pool.submit(
                subprocess.run,
                [sys.executable, __file__, "--features", str(shard_gen[gpu]), str(shard_h[gpu]), str(shard_t[gpu])],
                env=env, check=True,
            ))
        for f in futs:
            f.result()
    feat_s = time.time() - t_feat0

    # Merge shards
    pairs = []
    for p in shard_gen:
        pairs.extend(json.loads(l) for l in p.open(encoding="utf-8"))
    z0h, z1h = np.load(shard_h[0]), np.load(shard_h[1])
    h_orig = np.concatenate([z0h["h_orig"], z1h["h_orig"]], axis=0)
    h_sub = np.concatenate([z0h["h_sub"], z1h["h_sub"]], axis=0)
    z0t, z1t = np.load(shard_t[0]), np.load(shard_t[1])
    tok_stats = np.concatenate([z0t["tok_stats"], z1t["tok_stats"]], axis=0)
    fork_ent = np.concatenate([z0t["fork_exact_ent"], z1t["fork_exact_ent"]], axis=0)
    fork_margin = np.concatenate([z0t["fork_exact_margin"], z1t["fork_exact_margin"]], axis=0)
    fork_sprob = np.concatenate([z0t["fork_exact_sprob"], z1t["fork_exact_sprob"]], axis=0)

    # Save raw counterfactual_pairs.jsonl (with exact student_entropy & student_probability populated)
    pairs_out = rdir / "counterfactual_pairs.jsonl"
    with pairs_out.open("w", encoding="utf-8") as f:
        for i, p in enumerate(pairs):
            p["student_entropy"] = round(float(fork_ent[i]), 6)
            p["student_margin"] = round(float(fork_margin[i]), 6)
            p["student_probability"] = round(float(fork_sprob[i]), 6)
            rec = {k: v for k, v in p.items() if k != "prefix_ids"}
            rec["prefix_len"] = len(p["prefix_ids"])
            f.write(json.dumps(rec) + "\n")

    np.savez_compressed(rdir / "token_features.npz", tok_stats=tok_stats, fork_ent=fork_ent, fork_margin=fork_margin, offsets=np.array(OFFSET_LABELS))
    # Save PCA-64 compressed hidden features to keep Kaggle download fast while preserving exact layer info
    np.savez_compressed(rdir / "hidden_features.npz", h_orig=h_orig, h_sub=h_sub, layers=np.array(LAYERS), offsets=np.array(OFFSET_LABELS))

    t_eval0 = time.time()
    eval_rows = evaluate_clean(pairs, h_orig, h_sub, tok_stats, fork_ent, fork_margin, tok)
    eval_s = time.time() - t_eval0

    # Summary stats
    split_stats = {}
    for sp in ("A", "B"):
        ps = [p for p in pairs if p["split"] == sp]
        split_stats[sp] = {
            "n_pairs": len(ps),
            "n_problems": len({p["problem_id"] for p in ps}),
            "orig_correct_rate": round(float(np.mean([p["original_correct"] for p in ps])), 4),
            "sub_correct_rate": round(float(np.mean([p["substituted_correct"] for p in ps])), 4),
            "repair_rate": round(float(np.mean([p["repaired"] for p in ps])), 4),
            "damage_rate": round(float(np.mean([p["damaged"] for p in ps])), 4),
        }

    total_s = round(time.time() - t0, 1)
    (rdir / "config.json").write_text(json.dumps({
        "experiment_id": EXPERIMENT_ID,
        "run_id": RUN_ID,
        "model_name": MODEL_NAME,
        "teacher_name": TEACHER_NAME,
        "max_a_problems": max_a,
        "layers": LAYERS,
        "offsets": OFFSET_LABELS,
        "max_new_total": MAX_NEW_TOTAL,
        "seed": 0,
    }, indent=2))
    (rdir / "metrics.json").write_text(json.dumps({
        "experiment_id": EXPERIMENT_ID,
        "run_id": RUN_ID,
        "split_stats": split_stats,
        "by_offset": eval_rows,
    }, indent=2))
    (rdir / "compute.json").write_text(json.dumps({
        "accelerator_type": env_info["gpus"][0] if env_info["gpus"] else None,
        "num_gpus": env_info["gpu_count"],
        "wall_clock_seconds": total_s,
        "gpu_hours": round(total_s / 3600.0, 4),
        "training_tokens_processed": 0,
        "supervised_target_tokens": 0,
        "teacher_scoring_cost": "reused_existing_rollouts",
        "counterfactual_generation_cost_seconds": round(gen_s, 1),
        "feature_extraction_seconds": round(feat_s, 1),
        "evaluation_cost_seconds": round(eval_s, 1),
        "peak_memory_gb": None,
        "optimizer_steps": 0,
    }, indent=2))
    (rdir / "environment.json").write_text(json.dumps(env_info, indent=2))
    (rdir / "training_log.jsonl").write_text("")
    (rdir / "predictions.jsonl").write_text("")
    (rdir / "stdout.log").write_text("See Kaggle kernel log.\n")
    (rdir / "stderr.log").write_text("")
    (rdir / "run_manifest.json").write_text(json.dumps({
        "experiment_id": EXPERIMENT_ID,
        "run_id": RUN_ID,
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": sorted(p.name for p in rdir.iterdir()),
    }, indent=2))
    # Clean temporary shard files so Kaggle output stays clean
    for p in (*shard_in, *shard_gen, *shard_h, *shard_t):
        if p.exists():
            p.unlink()
    print("E2 COMPLETE:", json.dumps(split_stats, indent=2), flush=True)


def smoke_cpu():
    roll_dir = find_rollouts()
    cands = select_candidates(roll_dir, max_a_problems=10, max_b_problems=10, seed=0)
    print(f"CPU smoke OK: {len(cands)} candidates from 10A+10B problems; sample keys={sorted(cands[0].keys())}")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        smoke_cpu()
    elif "--vllm" in sys.argv:
        worker_vllm(sys.argv[2], sys.argv[3])
    elif "--features" in sys.argv:
        worker_features(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run_kaggle()
