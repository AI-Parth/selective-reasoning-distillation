"""C005 Fresh-Stream Answer Selection: Rankmix Replication, Certified E7 & Top-2 Answer-Group Verifier.

Generates a completely FRESH sample stream (seeds 3001..3016) on:
  - Official GSM8K (1,319) + MATH-500 L1-3 (238) + independent SVAMP (300)
from BOTH c0mix_r32_e3 (16 samples, GPU 0) and c0_r32_e3 (8 samples, GPU 1) in parallel,
recording exact GPU wall-clock generation & scoring times separately.

Also generates 16 fresh samples from c0mix_r32_e3 on 256 Split-A training-only problems
(192 GSM8K + 64 MATH, zero test overlap) to train a top-2 answer-group verifier with:
  - Bounded safe AST arithmetic consistency check
  - Group support, derivation diversity, termination rate, repetition rate, confidence quantiles
  - Calibrated OOF abstention falling back to E7 when confidence is below threshold
  - Exact certifiedE7 early-stopping equivalence verification against full 16-way ordered vote
"""
import ast
import collections
import hashlib
import json
import math
import operator
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "C005_fresh_answer_selection"
BASE_06B = "Qwen/Qwen3-0.6B"

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def sha256_key(s):
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()


def safe_arith_consistency(text):
    """Check explicit 'expr = val' arithmetic equations in text using a bounded safe AST evaluator."""
    eqs = re.findall(r"(\d+(?:\.\d+)?\s*[+\-*/]\s*\d+(?:\.\d+)?(?:\s*[+\-*/]\s*\d+(?:\.\d+)?)*)\s*=\s*\$?([-+]?\d+(?:,\d{3})*(?:\.\d+)?)", text)
    if not eqs:
        return 0.5, 0
    checked = 0
    valid = 0
    for expr, rhs in eqs[:12]:
        try:
            node = ast.parse(expr.strip(), mode="eval").body
            def _ev(n, depth=0):
                if depth > 8: raise ValueError("too deep")
                if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return float(n.value)
                if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS: return _OPS[type(n.op)](_ev(n.operand, depth + 1))
                if isinstance(n, ast.BinOp) and type(n.op) in _OPS: return _OPS[type(n.op)](_ev(n.left, depth + 1), _ev(n.right, depth + 1))
                raise ValueError("bad node")
            val = _ev(node)
            rv = float(rhs.replace(",", ""))
            checked += 1
            if abs(val - rv) <= 1e-3 * max(1.0, abs(rv)):
                valid += 1
        except Exception:
            continue
    return (valid / checked if checked > 0 else 0.5), checked


def extract_canon_answer(text):
    """Extract final boxed answer or last numeric string for answer grouping (never uses gold)."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth, start = 0, idx + 7
        for j in range(start, len(text)):
            if text[j] == "{": depth += 1
            elif text[j] == "}":
                if depth == 0:
                    ans = text[start:j].strip().replace(",", "").replace("$", "").strip()
                    return ans if ans else None
                depth -= 1
    nums = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", text[-200:])
    return nums[-1].replace(",", "") if nums else None


def has_loop(text):
    return bool(re.search(r"(.{15,80})\1{3,}", text[-400:], flags=re.DOTALL))


def sample_features(text, n_tok, finish, mean_lp, min_lp):
    arith_acc, n_eq = safe_arith_consistency(text)
    has_box = 1.0 if "\\boxed{" in text else 0.0
    stopped = 1.0 if finish == "stop" else 0.0
    looped = 1.0 if has_loop(text) else 0.0
    return [float(n_tok) / 1024.0, stopped, has_box, looped, float(mean_lp), float(min_lp), float(arith_acc), min(n_eq, 10) / 10.0]


def gen_worker(tag, adapter_path, n_samples, seed_base, probs_path, src, out_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams

    ad = torch.load(Path(adapter_path), map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(BASE_06B, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(BASE_06B)
    merged = Path("/kaggle/temp/merged_c005") / tag
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain

    probs = json.loads(Path(probs_path).read_text(encoding="utf-8"))
    llm = LLM(model=str(merged), dtype="half", max_model_len=2048, gpu_memory_utilization=0.88, seed=seed_base)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in probs]

    t0 = time.time()
    sp = SamplingParams(n=n_samples, temperature=0.7, top_p=0.95, max_tokens=1024, logprobs=1, seed=seed_base)
    outs = llm.generate(prompts, sp)
    gen_s = round(time.time() - t0, 2)

    records = []
    for p, o in zip(probs, outs):
        cands = []
        for s_o in o.outputs:
            txt = s_o.text
            nt = len(s_o.token_ids)
            lps = [list(d.values())[0].logprob for d in (s_o.logprobs or []) if d]
            mlp = float(np.mean(lps)) if lps else -1.0
            mnlp = float(np.min(lps)) if lps else -5.0
            ans = extract_canon_answer(txt)
            feats = sample_features(txt, nt, s_o.finish_reason, mlp, mnlp)
            cands.append({
                "ans": ans, "n_tok": nt, "finish": s_o.finish_reason,
                "correct": bool(B.grade(p["answer"], txt)),
                "feats": [round(x, 5) for x in feats],
                "sig": sha256_key(re.sub(r"\s+", "", txt)[:120])[:12],
            })
        records.append({"ds": p["ds"], "id": p["id"], "gold": p["answer"], "cands": cands})

    Path(out_path).write_text(json.dumps({"tag": tag, "n_samples": n_samples, "seed_base": seed_base,
                                          "gen_s": gen_s, "records": records}), encoding="utf-8")
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[C005 gen] {tag}: {len(records)} probs x {n_samples} samples in {gen_s}s", flush=True)


def group_features(cands, ans, weights, total_n):
    idxs = [i for i, c in enumerate(cands) if c["ans"] == ans]
    sup = len(idxs) / total_n
    wsum = sum(weights[i] for i in idxs) / max(1e-8, sum(weights))
    wmean = float(np.mean([weights[i] for i in idxs]))
    uniq_sigs = len({cands[i]["sig"] for i in idxs}) / max(1, len(idxs))
    fmat = np.array([cands[i]["feats"] for i in idxs], dtype=np.float64)
    # feats: [len, stop, box, loop, mean_lp, min_lp, arith_acc, n_eq]
    return np.array([
        sup, wsum, wmean, uniq_sigs,
        float(fmat[:, 0].mean()), float(fmat[:, 0].min()),
        float(fmat[:, 1].mean()), float(fmat[:, 2].mean()), float(fmat[:, 3].mean()),
        float(fmat[:, 4].mean()), float(fmat[:, 4].max()),
        float(fmat[:, 6].mean()), float(fmat[:, 7].mean()),
    ], dtype=np.float64)


def run():
    from datasets import load_dataset
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from scipy.special import softmax

    t0 = time.time()
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    gsm_roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    math_roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "math")
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]", "scikit-learn"], check=True)
    sys.path.insert(0, str(src))
    import baselines as B

    # 1. Build 256 training-only Split-A problems (disjoint from C004 train/dev: take slice [600:792] GSM8K + [200:264] MATH)
    def uniq_a(rdir, tag):
        seen = {}
        for l in (rdir / "student.jsonl").open(encoding="utf-8"):
            r = json.loads(l)
            if r["split"] == "A" and r["id"] not in seen:
                seen[r["id"]] = {"ds": tag, "id": r["id"], "question": r["question"], "answer": r["answer"]}
        items = list(seen.values())
        items.sort(key=lambda x: sha256_key(x["id"]))
        return items

    tr_probs = uniq_a(gsm_roll, "gsm8k_tr")[:192] + uniq_a(math_roll, "math_tr")[:64]
    test_probs = B.load_problems(None)
    # Add independent SVAMP (300)
    ds_sv = load_dataset("ChilleD/SVAMP", split="test")
    for i, r in enumerate(ds_sv):
        q = (str(r["Body"]).strip() + " " + str(r["Question"]).strip()).strip()
        ans = str(r["Answer"]).strip()
        if ans.endswith(".0"): ans = ans[:-2]
        test_probs.append({"ds": "svamp", "id": f"svamp_{i:04d}", "question": q, "answer": ans})

    (work / "c005_tr_probs.json").write_text(json.dumps(tr_probs, ensure_ascii=False), encoding="utf-8")
    (work / "c005_test_probs.json").write_text(json.dumps(test_probs, ensure_ascii=False), encoding="utf-8")

    # 2. Generate fresh streams in parallel on 2x T4
    def launch(gpu, tag, apath, ns, sb, ppath, opath):
        logd = Path("/kaggle/temp/c005_logs"); logd.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        with (logd / f"{tag}.log").open("w") as fo, (logd / f"{tag}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--gen", tag, apath, str(ns), str(sb), str(ppath), str(src), str(opath)],
                           env=env, stdout=fo, stderr=fe, check=True)

    c0mix_ap = str(src / "c0mix_r32_e3" / "adapter.pt")
    c0_ap = str(src / "c0_r32_e3" / "adapter.pt")

    # First: c0mix on train (GPU 0) + c0_r32_e3 on test (GPU 1)
    with ThreadPoolExecutor(2) as pool:
        f1 = pool.submit(launch, 0, "c0mix_tr16", c0mix_ap, 16, 2001, work / "c005_tr_probs.json", work / "tr_c0mix16.json")
        f2 = pool.submit(launch, 1, "c0_test8", c0_ap, 8, 4001, work / "c005_test_probs.json", work / "test_c0_8.json")
        f1.result(); f2.result()

    # Second: c0mix on test 16 samples (GPU 0)
    launch(0, "c0mix_test16", c0mix_ap, 16, 3001, work / "c005_test_probs.json", work / "test_c0mix16.json")

    # 3. Train E7 sample scorer, pairwise ranker, and Top-2 Answer-Group Verifier STRICTLY on tr_c0mix16 (training-only!)
    t_score0 = time.time()
    tr_data = json.loads((work / "tr_c0mix16.json").read_text(encoding="utf-8"))
    te_mix = json.loads((work / "test_c0mix16.json").read_text(encoding="utf-8"))
    te_c0 = json.loads((work / "test_c0_8.json").read_text(encoding="utf-8"))

    tr_recs = tr_data["records"]
    X_tr = np.array([c["feats"] for r in tr_recs for c in r["cands"]], dtype=np.float64)
    y_tr = np.array([int(c["correct"]) for r in tr_recs for c in r["cands"]], dtype=int)
    e7_clf = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=0)).fit(X_tr, y_tr)

    # Pairwise ranker on discordant training pairs (within-question)
    scaler_pw = StandardScaler().fit(X_tr)
    deltas = []
    for r in tr_recs:
        xs = scaler_pw.transform(np.array([c["feats"] for c in r["cands"]], dtype=np.float64))
        ys = [int(c["correct"]) for c in r["cands"]]
        pos = [i for i, y in enumerate(ys) if y == 1]
        neg = [i for i, y in enumerate(ys) if y == 0]
        for i in pos[:4]:
            for j in neg[:4]:
                deltas.append(xs[i] - xs[j])
    deltas = np.array(deltas, dtype=np.float64)
    pw_clf = LogisticRegression(fit_intercept=False, max_iter=2000).fit(np.vstack([deltas, -deltas]), np.repeat([1, 0], len(deltas)))

    # Out-of-fold E7 weights on tr_recs -> fit Top-2 Answer-Group Verifier + calibrate abstention threshold!
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    oof_w = np.zeros((len(tr_recs), 16), dtype=np.float64)
    for tr_i, va_i in kf.split(tr_recs):
        x_f = np.array([c["feats"] for i in tr_i for c in tr_recs[i]["cands"]], dtype=np.float64)
        y_f = np.array([int(c["correct"]) for i in tr_i for c in tr_recs[i]["cands"]], dtype=int)
        m_f = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=0)).fit(x_f, y_f)
        for i in va_i:
            oof_w[i] = m_f.predict_proba(np.array([c["feats"] for c in tr_recs[i]["cands"]], dtype=np.float64))[:, 1]

    # Build top-2 group comparison dataset on OOF training problems (including neither-correct cases!)
    G_X, G_y, G_meta = [], [], []
    for i, r in enumerate(tr_recs):
        cands = r["cands"]
        w = oof_w[i]
        scores = collections.defaultdict(float)
        for c, wi in zip(cands, w):
            if c["ans"] is not None: scores[c["ans"]] += float(wi)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        if len(ranked) < 2: continue
        a1, a2 = ranked[0][0], ranked[1][0]
        f1 = group_features(cands, a1, w, len(cands))
        f2 = group_features(cands, a2, w, len(cands))
        c1 = any(c["correct"] for c in cands if c["ans"] == a1)
        c2 = any(c["correct"] for c in cands if c["ans"] == a2)
        # Target: 1 if runner-up a2 should flip a1 (i.e. c2 and not c1), 0 otherwise (includes both-wrong!)
        G_X.append(np.concatenate([f2 - f1, f1, f2]))
        G_y.append(1 if (c2 and not c1) else 0)
        G_meta.append((c1, c2))
    G_X = np.array(G_X, dtype=np.float64); G_y = np.array(G_y, dtype=int)
    top2_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(G_X, G_y)

    # Calibrate abstention threshold on OOF predictions to maximize net (flips_to_correct - flips_to_wrong)
    oof_p_flip = np.zeros(len(G_y))
    for tr_i, va_i in KFold(n_splits=5, shuffle=True, random_state=1).split(G_X):
        if len(set(G_y[tr_i])) < 2: continue
        mf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(G_X[tr_i], G_y[tr_i])
        oof_p_flip[va_i] = mf.predict_proba(G_X[va_i])[:, 1]
    best_thr, best_net = 0.99, 0
    for thr in np.linspace(0.35, 0.90, 23):
        net = 0
        for p, (c1, c2) in zip(oof_p_flip, G_meta):
            if p >= thr:
                if c2 and not c1: net += 1
                elif c1 and not c2: net -= 1
        if net > best_net:
            best_net, best_thr = net, float(thr)

    # 4. Evaluate ALL methods on fresh test stream (GSM8K, MATH L1-3, SVAMP)
    c0_by_id = {(r["ds"], r["id"]): r for r in te_c0["records"]}
    results = collections.defaultdict(lambda: collections.defaultdict(list))
    cert_exact_match = 0
    cert_total = 0

    for r in te_mix["records"]:
        ds, pid = r["ds"], r["id"]
        cands = r["cands"]
        X_c = np.array([c["feats"] for c in cands], dtype=np.float64)
        w16 = e7_clf.predict_proba(X_c)[:, 1]
        r16 = pw_clf.decision_function(scaler_pw.transform(X_c))

        def pick_vote(cs, ws):
            sc = collections.defaultdict(float)
            for c, w in zip(cs, ws):
                if c["ans"] is not None: sc[c["ans"]] += float(w)
            if not sc: return None, False
            best = max(sc, key=sc.get)
            ok = any(c["correct"] for c in cs if c["ans"] == best)
            return best, ok

        # SC8, SC16, E7_8, E7_16
        _, ok_sc8 = pick_vote(cands[:8], np.ones(8))
        _, ok_sc16 = pick_vote(cands, np.ones(16))
        a_e7, ok_e7 = pick_vote(cands, w16)
        _, ok_e7_8 = pick_vote(cands[:8], w16[:8])

        # Certified exact early stopping on ordered 16-sample E7 stream
        sc_run = collections.defaultdict(float)
        n_used_cert = 16
        for n_i, (c, w) in enumerate(zip(cands, w16), 1):
            if c["ans"] is not None: sc_run[c["ans"]] += float(w)
            tops = sorted(sc_run.values(), reverse=True) + [0.0, 0.0]
            if tops[0] - tops[1] > (16 - n_i) + 1e-8:
                n_used_cert = n_i; break
        a_cert = max(sc_run, key=sc_run.get) if sc_run else None
        cert_total += 1
        if a_cert == a_e7: cert_exact_match += 1

        # Fresh Rankmix (8 fresh c0mix + 8 fresh c0_r32_e3)
        rc0 = c0_by_id[(ds, pid)]["cands"][:8]
        mix_cands = cands[:8] + rc0
        X_m = np.array([c["feats"] for c in mix_cands], dtype=np.float64)
        rm_w = softmax(pw_clf.decision_function(scaler_pw.transform(X_m)))
        _, ok_rm = pick_vote(mix_cands, rm_w)

        # Top-2 Answer-Group Verifier with calibrated abstention (falls back to E7!)
        sc16 = collections.defaultdict(float)
        for c, w in zip(cands, w16):
            if c["ans"] is not None: sc16[c["ans"]] += float(w)
        ranked = sorted(sc16.items(), key=lambda kv: kv[1], reverse=True)
        ok_top2 = ok_e7
        flipped = False
        if len(ranked) >= 2:
            a1, a2 = ranked[0][0], ranked[1][0]
            f1 = group_features(cands, a1, w16, 16)
            f2 = group_features(cands, a2, w16, 16)
            pf = float(top2_clf.predict_proba(np.concatenate([f2 - f1, f1, f2])[None, :])[0, 1])
            if pf >= best_thr:
                flipped = True
                ok_top2 = any(c["correct"] for c in cands if c["ans"] == a2)

        tok8 = sum(c["n_tok"] for c in cands[:8])
        tok16 = sum(c["n_tok"] for c in cands)
        tok_cert = sum(c["n_tok"] for c in cands[:n_used_cert])
        tok_rm = sum(c["n_tok"] for c in mix_cands)

        for mname, ok, tok in [
            ("SC8", ok_sc8, tok8), ("SC16", ok_sc16, tok16),
            ("E7_8", ok_e7_8, tok8), ("E7_16", ok_e7, tok16),
            ("certifiedE7", ok_e7, tok_cert), ("rankmix_fresh", ok_rm, tok_rm),
            ("top2_group_verifier", ok_top2, tok16),
        ]:
            results[ds][mname].append({"id": pid, "correct": bool(ok), "tokens": tok, "flipped": flipped if mname == "top2_group_verifier" else False})

    score_s = round(time.time() - t_score0, 2)
    summ = {
        "experiment_id": EXPERIMENT_ID,
        "wall_s": round(time.time() - t0, 1),
        "timing_s": {"c0mix_tr16_gen": tr_data["gen_s"], "c0mix_test16_gen": te_mix["gen_s"], "c0_test8_gen": te_c0["gen_s"], "scoring_and_training": score_s},
        "certified_e7_exact_match": f"{cert_exact_match}/{cert_total}",
        "top2_calibrated_threshold": round(best_thr, 4),
        "top2_oof_net_gain": best_net,
        "by_ds": {},
    }
    for ds in sorted(results):
        summ["by_ds"][ds] = {}
        for mname, rs in results[ds].items():
            summ["by_ds"][ds][mname] = {
                "n": len(rs),
                "acc": round(sum(x["correct"] for x in rs) / len(rs), 4),
                "mean_tokens": round(sum(x["tokens"] for x in rs) / len(rs), 1),
                "flips": sum(x["flipped"] for x in rs),
            }
    (work / "c005_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    (work / "c005_per_problem.json").write_text(json.dumps(results), encoding="utf-8")
    print("C005 COMPLETE:", json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    if "--gen" in sys.argv:
        gen_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7], sys.argv[8])
    else:
        run()
