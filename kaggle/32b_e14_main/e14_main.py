"""E14 Shared-Prefix Execution Experiment (Priority 1, 2026-12-14).

Directly separates Correction, Execution, and Preservation by evaluating 7 existing
adapters from identical shared prefixes using exact token IDs and greedy decoding:
  Models:
    base_06b, c0_all, e5_fixed_64_s0, e5_sparse_topkl_s0, e5_kl_prop_s0,
    e1a_error_32_s0, e1a_error_256_s0

  Cohort 1 — E2 Split B (zero Split-A overlap, deterministic fork_rank==0, NOT filtered on repair):
    A_free    : prompt_ids + gen_prefix_ids (measures free-choice local agreement + final acc)
    B_student : prompt_ids + gen_prefix_ids + [original_token_id]
    C_teacher : prompt_ids + gen_prefix_ids + [substituted_token_id]
    N_neutral : position-matched correct Split-B base rollout prefix (checks broad degradation)

  Cohort 2 — Fresh Disjoint GSM8K Test (independently Python-verified arithmetic steps):
    A_free           : question prompt only
    D_correct_step   : question prompt + verified correct intermediate reasoning step(s)
    E_incorrect_step : exact same prefix with last intermediate value minimally perturbed

E14_MODE=pilot runs 64 disjoint problems per cohort; E14_MODE=main runs the remaining disjoint problems.
"""
import ast
import hashlib
import json
import operator
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPERIMENT_ID = "E14_shared_prefix_execution"
BASE_06B = "Qwen/Qwen3-0.6B"

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_arith(expr):
    node = ast.parse(expr.strip(), mode="eval").body
    def _ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](_ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](_ev(n.left), _ev(n.right))
        raise ValueError(f"Unsupported AST: {ast.dump(n)}")
    return _ev(node)


def strip_calc_tags(text):
    return re.sub(r"<<[^<>]+>>", "", text)


def parse_and_verify_gsm8k_step(question, full_answer_str):
    """Build verified (D_prefix, E_prefix, meta) or return (None, None, reject_reason)."""
    if "####" not in full_answer_str:
        return None, None, "missing_final_marker"
    rationale, gold_raw = full_answer_str.rsplit("####", 1)
    gold_str = gold_raw.strip().replace(",", "")
    try:
        gold_val = float(gold_str)
    except ValueError:
        return None, None, "non_numeric_gold"

    # Split into non-empty lines/steps
    lines = [ln.strip() for ln in rationale.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None, None, "fewer_than_2_lines"

    # Find lines with verifiable <<expr=val>> tags
    tag_re = re.compile(r"<<([^<>]+)=([^<>]+)>>")
    verified_lines = []
    for li, ln in enumerate(lines):
        tags = tag_re.findall(ln)
        if not tags:
            continue
        ok = True
        parsed_vals = []
        for expr, val_s in tags:
            try:
                ev = safe_eval_arith(expr.replace(",", ""))
                vv = float(val_s.replace(",", "").strip())
                if abs(ev - vv) > 1e-4:
                    ok = False
                    break
                parsed_vals.append((expr, val_s.strip(), vv))
            except Exception:
                ok = False
                break
        if ok and parsed_vals:
            verified_lines.append((li, ln, parsed_vals))

    if len(verified_lines) < 2:
        return None, None, "fewer_than_2_verified_steps"

    # Pick intermediate step strictly before the final verified step
    pick_idx = max(0, (len(verified_lines) // 2) - 1)
    target_line_idx, target_line, target_vals = verified_lines[pick_idx]
    # Must leave at least one remaining line after target_line_idx
    if target_line_idx >= len(lines) - 1:
        return None, None, "target_is_last_line"

    _, val_str_raw, val_num = target_vals[-1]
    # Reject if intermediate value already equals final gold answer (leakage prevention)
    if abs(val_num - gold_val) < 1e-6:
        return None, None, "intermediate_equals_gold"
    if not float(val_num).is_integer() or val_num < 1:
        return None, None, "non_positive_int_intermediate"

    val_int = int(round(val_num))
    # Build clean D prefix (lines 0..target_line_idx with <<...>> stripped)
    d_lines = [strip_calc_tags(ln) for ln in lines[: target_line_idx + 1]]
    d_prefix = "\n".join(d_lines) + "\n"
    if "\\boxed" in d_prefix or "####" in d_prefix:
        return None, None, "answer_marker_in_prefix"

    # Construct minimally altered incorrect E prefix: perturb ONLY the last occurrence of val_int on target line
    target_clean = d_lines[-1]
    # Find exact standalone occurrence of val_int in target_clean
    matches = list(re.finditer(rf"(?<!\d){re.escape(str(val_int))}(?!\d)", target_clean))
    if not matches:
        return None, None, "val_not_found_in_clean_line"

    # Choose minimal non-zero perturbation preserving digit count where possible and != gold_val
    delta = None
    for cand_d in (2, -2, 3, -3, 1, -1, 4, 5):
        cand_v = val_int + cand_d
        if cand_v >= 1 and abs(cand_v - gold_val) > 1e-6 and len(str(cand_v)) == len(str(val_int)):
            delta = cand_d
            break
    if delta is None:
        for cand_d in (2, 3, 1, 5):
            cand_v = val_int + cand_d
            if cand_v >= 1 and abs(cand_v - gold_val) > 1e-6:
                delta = cand_d
                break
    if delta is None:
        return None, None, "no_valid_perturbation"

    err_int = val_int + delta
    m = matches[-1]
    e_last_line = target_clean[: m.start()] + str(err_int) + target_clean[m.end() :]
    e_prefix = "\n".join(d_lines[:-1] + [e_last_line]) + "\n"

    meta = {
        "n_lines_total": len(lines),
        "prefix_lines": target_line_idx + 1,
        "val_correct": val_int,
        "val_perturbed": err_int,
        "delta": delta,
        "gold_answer": gold_str,
    }
    return d_prefix, e_prefix, meta


def sha256_key(s):
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()


def find_inputs():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    cf_path = next(root.rglob("counterfactual_pairs.jsonl"))
    e5_dir = next(root.rglob("e5_kl_prop_s0")).parent
    e1a_dir = next(root.rglob("error_256_s0")).parent
    return src, roll, cf_path, e5_dir, e1a_dir


def build_frozen_cohorts(roll, cf_path, tok, instr, mode):
    from datasets import load_dataset
    # 1. Load Split A / Split B rollouts & verify zero overlap
    roll_rows = [json.loads(l) for l in (roll / "student.jsonl").open(encoding="utf-8")]
    split_a_pids = {r["id"] for r in roll_rows if r["split"] == "A"}
    by_rollout = {i: r for i, r in enumerate(roll_rows)}

    # Neutral pool: correct Split-B base rollouts with no \boxed in prefix
    neutral_pool = [r for r in roll_rows if r["split"] == "B" and r["correct"] and len(r["gen_ids"]) >= 48]
    neutral_pool.sort(key=lambda r: sha256_key(r["id"]))

    # Load E2 Split B fork_rank==0 (prefix-only deterministic selection; NO filtering on repaired!)
    cf_rows = [json.loads(l) for l in cf_path.open(encoding="utf-8")]
    seen_pids = set()
    e2_items = []
    for r in cf_rows:
        if r.get("split") != "B" or int(r.get("fork_rank", -1)) != 0:
            continue
        pid = r["problem_id"]
        assert pid not in split_a_pids, f"LEAKAGE: {pid} in Split A!"
        if pid in seen_pids:
            continue
        seen_pids.add(pid)
        rr = by_rollout[int(r["rollout_id"])]
        pos = int(r["position"])
        p_ids = rr["prompt_ids"]
        g_pref = r["gen_prefix_ids"]
        assert len(g_pref) == pos, f"Prefix length mismatch {len(g_pref)} vs {pos}"
        e2_items.append({
            "cohort": "e2_split_b",
            "problem_id": pid,
            "gold_answer": str(r["gold_answer"]),
            "position": pos,
            "prompt_ids": p_ids,
            "gen_prefix_ids": g_pref,
            "original_token_id": int(r["original_token_id"]),
            "substituted_token_id": int(r["substituted_token_id"]),
            "teacher_repaired_ref": bool(r["repaired"]),
        })
    e2_items.sort(key=lambda x: sha256_key(x["problem_id"]))

    # Attach neutral position-matched correct Split-B prefix to each e2_item
    for idx, it in enumerate(e2_items):
        nr = neutral_pool[idx % len(neutral_pool)]
        npos = min(max(4, it["position"]), len(nr["gen_ids"]) - 24)
        it["neutral_problem_id"] = nr["id"]
        it["neutral_gold_answer"] = str(nr["answer"])
        it["neutral_prompt_ids"] = nr["prompt_ids"]
        it["neutral_gen_prefix_ids"] = nr["gen_ids"][:npos]
        it["neutral_position"] = npos

    # 2. Fresh Disjoint GSM8K Test Cohort (verified D & E steps)
    ds_test = load_dataset("openai/gsm8k", "main", split="test")
    exclusions = {}
    gsm_items = []
    for i, r in enumerate(ds_test):
        pid = f"gsm8k-test-{i}"
        d_pref, e_pref, meta = parse_and_verify_gsm8k_step(r["question"], r["answer"])
        if d_pref is None:
            exclusions[meta] = exclusions.get(meta, 0) + 1
            continue
        prompt_str = tok.apply_chat_template(
            [{"role": "user", "content": r["question"] + instr}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        base_ids = tok.encode(prompt_str, add_special_tokens=False)
        d_ids = tok.encode(prompt_str + d_pref, add_special_tokens=False)
        e_ids = tok.encode(prompt_str + e_pref, add_special_tokens=False)
        gsm_items.append({
            "cohort": "gsm8k_test_verified",
            "problem_id": pid,
            "gold_answer": meta["gold_answer"],
            "base_ids": base_ids,
            "d_ids": d_ids,
            "e_ids": e_ids,
            "d_prefix_text": d_pref,
            "e_prefix_text": e_pref,
            "step_meta": meta,
        })
    gsm_items.sort(key=lambda x: sha256_key(x["problem_id"]))

    # Freeze Pilot (first 64) vs Main (rest)
    if mode == "pilot":
        e2_sel = e2_items[:64]
        gsm_sel = gsm_items[:64]
    else:
        e2_sel = e2_items[64:]
        gsm_sel = gsm_items[64:64+512]

    manifest = {
        "mode": mode,
        "e2_split_b_total_eligible": len(e2_items),
        "e2_split_b_selected": len(e2_sel),
        "e2_split_b_zero_split_a_overlap_verified": True,
        "gsm8k_test_total_eligible": len(gsm_items),
        "gsm8k_test_selected": len(gsm_sel),
        "gsm8k_test_exclusions": exclusions,
        "e2_problem_ids_sha256": sha256_key(",".join(x["problem_id"] for x in e2_sel)),
        "gsm_problem_ids_sha256": sha256_key(",".join(x["problem_id"] for x in gsm_sel)),
    }
    return e2_sel, gsm_sel, manifest


def eval_model(name, kind, adapter_path, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    work = Path("/kaggle/working")
    e2_sel = json.loads((work / "e2_cohort.json").read_text(encoding="utf-8"))
    gsm_sel = json.loads((work / "gsm_cohort.json").read_text(encoding="utf-8"))

    merged = None
    if kind == "base":
        model_path = adapter_path
    else:
        ad = torch.load(Path(adapter_path), map_location="cpu")
        model = AutoModelForCausalLM.from_pretrained(BASE_06B, dtype=torch.float32)
        SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
        model.load_state_dict(ad["state"], strict=False)
        sd = SL.merge_to_plain(model)
        plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
        plain.load_state_dict(sd, strict=False)
        plain.tie_weights()
        tok = AutoTokenizer.from_pretrained(BASE_06B)
        merged = Path("/kaggle/temp/merged_e14") / name
        plain.to(torch.float16).save_pretrained(merged)
        tok.save_pretrained(merged)
        del model, plain
        model_path = str(merged)

    # Build flat list of (meta, prompt_token_ids, prefix_text_for_grading)
    jobs = []
    for it in e2_sel:
        p = it["prompt_ids"] + it["gen_prefix_ids"]
        jobs.append(({"cohort": "e2_split_b", "cond": "A_free", "problem_id": it["problem_id"], "gold": it["gold_answer"],
                      "orig_tok": it["original_token_id"], "sub_tok": it["substituted_token_id"], "pos": it["position"]},
                     p, ""))
        jobs.append(({"cohort": "e2_split_b", "cond": "B_student", "problem_id": it["problem_id"], "gold": it["gold_answer"],
                      "orig_tok": it["original_token_id"], "sub_tok": it["substituted_token_id"], "pos": it["position"]},
                     p + [it["original_token_id"]], ""))
        jobs.append(({"cohort": "e2_split_b", "cond": "C_teacher", "problem_id": it["problem_id"], "gold": it["gold_answer"],
                      "orig_tok": it["original_token_id"], "sub_tok": it["substituted_token_id"], "pos": it["position"]},
                     p + [it["substituted_token_id"]], ""))
        jobs.append(({"cohort": "e2_split_b", "cond": "N_neutral", "problem_id": it["neutral_problem_id"], "gold": it["neutral_gold_answer"],
                      "matched_fork_pid": it["problem_id"], "pos": it["neutral_position"]},
                     it["neutral_prompt_ids"] + it["neutral_gen_prefix_ids"], ""))

    for it in gsm_sel:
        jobs.append(({"cohort": "gsm8k_test_verified", "cond": "A_free", "problem_id": it["problem_id"], "gold": it["gold_answer"]},
                     it["base_ids"], ""))
        jobs.append(({"cohort": "gsm8k_test_verified", "cond": "D_correct_step", "problem_id": it["problem_id"], "gold": it["gold_answer"]},
                     it["d_ids"], it["d_prefix_text"]))
        jobs.append(({"cohort": "gsm8k_test_verified", "cond": "E_incorrect_step", "problem_id": it["problem_id"], "gold": it["gold_answer"]},
                     it["e_ids"], it["e_prefix_text"]))

    t0 = time.time()
    llm = LLM(model=model_path, dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    prompts = [TokensPrompt(prompt_token_ids=toks) for _, toks, _ in jobs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    gen_s = time.time() - t0

    out_dir = work / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    by_cond = {}
    for (meta, toks, pref_txt), o in zip(jobs, outs):
        suffix_text = o.outputs[0].text
        suffix_ids = list(o.outputs[0].token_ids)
        full_text = pref_txt + suffix_text
        correct = bool(B.grade(meta["gold"], full_text))
        first_tok = suffix_ids[0] if suffix_ids else -1
        rec = {
            **meta,
            "model": name,
            "prompt_len": len(toks),
            "suffix_len": len(suffix_ids),
            "first_gen_token_id": first_tok,
            "agree_teacher_at_fork": (first_tok == meta["sub_tok"]) if meta["cond"] == "A_free" and "sub_tok" in meta else None,
            "agree_student_at_fork": (first_tok == meta["orig_tok"]) if meta["cond"] == "A_free" and "orig_tok" in meta else None,
            "finish_reason": o.outputs[0].finish_reason,
            "truncated": o.outputs[0].finish_reason == "length",
            "correct": correct,
            "suffix_text": suffix_text,
        }
        rows.append(rec)
        ck = f"{meta['cohort']}::{meta['cond']}"
        by_cond.setdefault(ck, []).append(rec)

    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summ = {"model": name, "gen_s": round(gen_s, 1), "conditions": {}}
    for ck, rs in sorted(by_cond.items()):
        entry = {
            "n": len(rs),
            "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_suffix_tok": round(sum(r["suffix_len"] for r in rs) / len(rs), 1),
            "truncated": sum(r["truncated"] for r in rs),
        }
        if ck == "e2_split_b::A_free":
            entry["local_agree_teacher"] = round(sum(bool(r["agree_teacher_at_fork"]) for r in rs) / len(rs), 4)
            entry["local_agree_student"] = round(sum(bool(r["agree_student_at_fork"]) for r in rs) / len(rs), 4)
        summ["conditions"][ck] = entry

    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    if merged is not None:
        shutil.rmtree(merged, ignore_errors=True)
    print(f"[E14] {name} ({gen_s:.1f}s): {json.dumps(summ['conditions'])}", flush=True)


def run():
    t0 = time.time()
    mode = os.getenv("E14_MODE", "main")
    src, roll, cf_path, e5_dir, e1a_dir = find_inputs()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    sys.path.insert(0, str(src))
    import baselines as B
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_06B)
    _m = AutoModelForCausalLM.from_pretrained(BASE_06B)
    del _m

    e2_sel, gsm_sel, manifest = build_frozen_cohorts(roll, cf_path, tok, B.INSTR, mode)
    (work / "e2_cohort.json").write_text(json.dumps(e2_sel, ensure_ascii=False), encoding="utf-8")
    (work / "gsm_cohort.json").write_text(json.dumps(gsm_sel, ensure_ascii=False), encoding="utf-8")
    (work / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[E14] Frozen cohorts:", json.dumps(manifest, indent=2), flush=True)

    models = [
        ("base_06b", "base", BASE_06B),
        ("c0_all", "adapter", str(src / "c0_all" / "adapter.pt")),
        ("e5_fixed_64_s0", "adapter", str(e5_dir / "e5_fixed_64_s0" / "adapter.pt")),
        ("e5_sparse_topkl_s0", "adapter", str(e5_dir / "e5_sparse_topkl_s0" / "adapter.pt")),
        ("e5_kl_prop_s0", "adapter", str(e5_dir / "e5_kl_prop_s0" / "adapter.pt")),
        ("e1a_error_32_s0", "adapter", str(e1a_dir / "error_32_s0" / "adapter.pt")),
        ("e1a_error_256_s0", "adapter", str(e1a_dir / "error_256_s0" / "adapter.pt")),
    ]

    def worker(gpu, spec):
        name, kind, apath = spec
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        logd = Path("/kaggle/temp/e14_logs"); logd.mkdir(parents=True, exist_ok=True)
        with (logd / f"{name}.log").open("w") as fo, (logd / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--eval", name, kind, apath, str(src)],
                           env=env, stdout=fo, stderr=fe, check=True)
        return json.loads((work / "predictions" / f"{name}.summary.json").read_text())

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(models), 2):
            pair = models[i : i + 2]
            futs = [pool.submit(worker, gpu, spec) for gpu, spec in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "mode": mode,
        "wall_s": round(time.time() - t0, 1),
        "manifest": manifest,
        "runs": completed,
    }
    (work / "e14_main_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("E14 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        eval_model(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        run()
