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

EXPERIMENT_ID = "w3-56-prefix-s0"
BASE_06B = "Qwen/Qwen3-0.6B"

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def sha256_key(s):
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()


def safe_eval_arith(expr):
    node = ast.parse(expr.strip(), mode="eval").body
    def _ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS: return _OPS[type(n.op)](_ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS: return _OPS[type(n.op)](_ev(n.left), _ev(n.right))
        raise ValueError("bad node")
    return _ev(node)


def strip_calc_tags(text):
    return re.sub(r"<<[^<>]+>>", "", text)


def parse_and_verify_gsm8k_step(question, full_answer_str):
    if "####" not in full_answer_str: return None, None, "missing_final_marker"
    rationale, gold_raw = full_answer_str.rsplit("####", 1)
    gold_str = gold_raw.strip().replace(",", "")
    try: gold_val = float(gold_str)
    except ValueError: return None, None, "non_numeric_gold"
    lines = [ln.strip() for ln in rationale.strip().splitlines() if ln.strip()]
    if len(lines) < 2: return None, None, "fewer_than_2_lines"
    tag_re = re.compile(r"<<([^<>]+)=([^<>]+)>>")
    verified_lines = []
    for li, ln in enumerate(lines):
        tags = tag_re.findall(ln)
        if not tags: continue
        ok, parsed_vals = True, []
        for expr, val_s in tags:
            try:
                ev = safe_eval_arith(expr.replace(",", ""))
                vv = float(val_s.replace(",", "").strip())
                if abs(ev - vv) > 1e-4: ok = False; break
                parsed_vals.append((expr, val_s.strip(), vv))
            except Exception:
                ok = False; break
        if ok and parsed_vals:
            verified_lines.append((li, ln, parsed_vals))
    if len(verified_lines) < 2: return None, None, "fewer_than_2_verified_steps"
    pick_idx = max(0, (len(verified_lines) // 2) - 1)
    target_line_idx, _, target_vals = verified_lines[pick_idx]
    if target_line_idx >= len(lines) - 1: return None, None, "target_is_last_line"
    _, _, val_num = target_vals[-1]
    if abs(val_num - gold_val) < 1e-6: return None, None, "intermediate_equals_gold"
    if not float(val_num).is_integer() or val_num < 1: return None, None, "non_positive_int_intermediate"
    val_int = int(round(val_num))
    d_lines = [strip_calc_tags(ln) for ln in lines[: target_line_idx + 1]]
    d_prefix = "\n".join(d_lines) + "\n"
    if "\\boxed" in d_prefix or "####" in d_prefix: return None, None, "answer_marker_in_prefix"
    target_clean = d_lines[-1]
    matches = list(re.finditer(rf"(?<!\d){re.escape(str(val_int))}(?!\d)", target_clean))
    if not matches: return None, None, "val_not_found_in_clean_line"
    delta = None
    for cand_d in (2, -2, 3, -3, 1, -1, 4, 5):
        cand_v = val_int + cand_d
        if cand_v >= 1 and abs(cand_v - gold_val) > 1e-6 and len(str(cand_v)) == len(str(val_int)):
            delta = cand_d; break
    if delta is None:
        for cand_d in (2, 3, 1, 5):
            cand_v = val_int + cand_d
            if cand_v >= 1 and abs(cand_v - gold_val) > 1e-6:
                delta = cand_d; break
    if delta is None: return None, None, "no_valid_perturbation"
    m = matches[-1]
    e_last_line = target_clean[: m.start()] + str(val_int + delta) + target_clean[m.end() :]
    e_prefix = "\n".join(d_lines[:-1] + [e_last_line]) + "\n"
    return d_prefix, e_prefix, {"gold_answer": gold_str, "val_correct": val_int, "val_perturbed": val_int + delta}


import re,random
def variants(d,e):
    # Preserve all text except the changed numeral. Omission removes final line.
    def parts(z):return re.split(r'(\d+)',z)
    u,v=parts(d),parts(e)
    diff=[i for i,(a,b) in enumerate(zip(u,v)) if a!=b]
    assert len(u)==len(v) and len(diff)==1 and diff[0]%2
    j=diff[0];n=int(u[j]);bad=int(v[j])
    u[j]=f'({n-1} + 1)'
    return {'D':d,'E':e,'omit':'\n'.join(d.rstrip('\n').split('\n')[:-1])+'\n','equiv':''.join(u)},n,bad
def synthetic():
    rng=random.Random(14473)
    for depth in [1,3,6,9]:
        for i in range(48):
            x,y=rng.randint(11,79),rng.randint(12,59)
            z=x+y;ops=[rng.randint(1,18) for _ in range(depth)]
            q=f'Start with {x} plus {y}. Then perform these additions in order: '+', '.join('add '+str(k) for k in ops)+'. What is the final total?'
            yield f'chain-{depth}-{i}',q,str(z+sum(ops)),f'{x} + {y} = {z}\n',f'{x} + {y} = {z-3}\n',depth
def probes(tok,B):
    from datasets import load_dataset
    gs=[]
    for i,r in enumerate(load_dataset('openai/gsm8k','main',split='test')):
        d,e,meta=parse_and_verify_gsm8k_step(r['question'],r['answer'])
        if d:gs.append((f'gsm8k-test-{i}',r['question'],meta['gold_answer'],d,e,0))
    gs.sort(key=lambda t:sha256_key(t[0]))
    assert len(gs[576:])==587, ('GSM cohort drift',len(gs))
    for pid,q,gold,d,e,depth in gs[576:]+list(synthetic()):
        pref,n,bad=variants(d,e)
        prompt=tok.apply_chat_template([{'role':'user','content':q+B.INSTR}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        for k,s in pref.items():
            meta=dict(cohort='chain' if depth else 'gsm',cond=k,problem_id=pid,gold=str(gold),depth=depth,true_value=n,wrong_value=bad,prefix=s,question=q)
            yield meta,tok.encode(prompt+s,add_special_tokens=False),s
def measure(name,llm,tok,B,work):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    jobs=list(probes(tok,B))
    out=llm.generate([TokensPrompt(prompt_token_ids=t) for _,t,_ in jobs],SamplingParams(temperature=0.0,max_tokens=1024))
    assert len(out)==len(jobs)
    with (work/(name+'.prefix.jsonl')).open('w',encoding='utf8') as f:
        for (meta,_,s),r in zip(jobs,out):
            o=r.outputs[0]
            print(json.dumps(dict(meta,model=name,suffix_text=o.text,finish=o.finish_reason,n_tokens=len(o.token_ids),correct=bool(B.grade(meta['gold'],s+o.text)),suffix_correct=bool(B.grade(meta['gold'],o.text)))),file=f)


def find_inputs():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    roll = next(p.parent for p in root.rglob("student.jsonl") if p.parent.name == "gsm8k")
    e5_s1 = next(root.rglob("e5_kl_prop_s1")).parent
    e5_s2 = next(root.rglob("e5_kl_prop_s2")).parent
    e1a_s1 = next(root.rglob("e1a_error_256_s1")).parent
    c006 = next(root.rglob("c006_cov_50pct_s0")).parent
    return src, roll, e5_s1, e5_s2, e1a_s1, c006


def eval_model(name, adapter_path, src):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    work = Path("/kaggle/working")
    gsm_sel = json.loads((work / "e19_gsm_cohort.json").read_text(encoding="utf-8"))
    neut_sel = json.loads((work / "e19_neutral_cohort.json").read_text(encoding="utf-8"))

    ad = torch.load(Path(adapter_path), map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(BASE_06B, dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    model.load_state_dict(ad["state"], strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(BASE_06B)
    merged = Path("/kaggle/temp/merged_e19") / name
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain

    jobs = list(probes(tok,B))
    t0 = time.time()
    llm = LLM(model=str(merged), dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    outs = llm.generate([TokensPrompt(prompt_token_ids=toks) for _, toks, _ in jobs], SamplingParams(temperature=0.0, max_tokens=1024))
    gen_s = time.time() - t0

    out_dir = work / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, by_cond = [], {}
    assert len(outs)==len(jobs)
    for (meta, toks, pref_txt), o in zip(jobs, outs):
        txt = o.outputs[0].text
        rec = {**meta, "suffix_text":txt, "suffix_correct":bool(B.grade(meta["gold"],txt)), "model": name, "suffix_len": len(o.outputs[0].token_ids), "gen_token_ids": list(o.outputs[0].token_ids), "prompt_token_ids": list(toks),
               "finish": o.outputs[0].finish_reason, "truncated": o.outputs[0].finish_reason == "length",
               "correct": bool(B.grade(meta["gold"], pref_txt + txt))}
        rows.append(rec)
        by_cond.setdefault(f"{meta['cohort']}::{meta['cond']}", []).append(rec)

    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summ = {"model": name, "gen_s": round(gen_s, 1), "conditions": {
        ck: {"n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
             "mean_suffix_tok": round(sum(r["suffix_len"] for r in rs) / len(rs), 1),
             "truncated": sum(r["truncated"] for r in rs)}
        for ck, rs in sorted(by_cond.items())
    }}
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[E19] {name} ({gen_s:.1f}s): {json.dumps(summ['conditions'])}", flush=True)


def run():
    t0 = time.time()
    src, roll, e5_s1, e5_s2, e1a_s1, c006 = find_inputs()
    work = Path("/kaggle/working")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    sys.path.insert(0, str(src))
    import baselines as B
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_06B)
    _m = AutoModelForCausalLM.from_pretrained(BASE_06B); del _m

    # 1. Fresh GSM8K test problems [576:] (ZERO overlap with E14 pilot [0:64] or E14 main [64:576]!)
    ds_test = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = []
    for i, r in enumerate(ds_test):
        d_pref, e_pref, meta = parse_and_verify_gsm8k_step(r["question"], r["answer"])
        if d_pref is None: continue
        prompt_str = tok.apply_chat_template([{"role": "user", "content": r["question"] + B.INSTR}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        gsm_items.append({
            "problem_id": f"gsm8k-test-{i}", "gold_answer": meta["gold_answer"],
            "base_ids": tok.encode(prompt_str, add_special_tokens=False),
            "d_ids": tok.encode(prompt_str + d_pref, add_special_tokens=False),
            "e_ids": tok.encode(prompt_str + e_pref, add_special_tokens=False),
            "d_prefix_text": d_pref, "e_prefix_text": e_pref,
        })
    gsm_items.sort(key=lambda x: sha256_key(x["problem_id"]))
    gsm_fresh = gsm_items[576:]

    # 2. 256 STRICTLY DISTINCT Neutral Correct Split-B Prefixes (ZERO repeated problem_ids!)
    roll_rows = [json.loads(l) for l in (roll / "student.jsonl").open(encoding="utf-8")]
    seen_n = {}
    for r in roll_rows:
        if r["split"] == "B" and r["correct"] and len(r["gen_ids"]) >= 48 and r["id"] not in seen_n:
            seen_n[r["id"]] = r
    neut_list = sorted(seen_n.values(), key=lambda x: sha256_key(x["id"]))[:256]
    neut_sel = [
        {"problem_id": r["id"], "gold_answer": str(r["answer"]),
         "prompt_ids": r["prompt_ids"], "gen_prefix_ids": r["gen_ids"][: min(32, len(r["gen_ids"]) - 24)]}
        for r in neut_list
    ]
    assert len({x["problem_id"] for x in neut_sel}) == len(neut_sel) == 256

    (work / "e19_gsm_cohort.json").write_text(json.dumps(gsm_fresh, ensure_ascii=False), encoding="utf-8")
    (work / "e19_neutral_cohort.json").write_text(json.dumps(neut_sel, ensure_ascii=False), encoding="utf-8")

    models = [
        ("e5_kl_prop_s1", str(e5_s1 / "e5_kl_prop_s1" / "adapter.pt")),
        ("e5_sparse_topkl_s1", str(e5_s1 / "e5_sparse_topkl_s1" / "adapter.pt")),
        ("e5_kl_prop_s2", str(e5_s2 / "e5_kl_prop_s2" / "adapter.pt")),
        ("e5_sparse_topkl_s2", str(e5_s2 / "e5_sparse_topkl_s2" / "adapter.pt")),
        ("e1a_error_32_s1", str(e1a_s1 / "e1a_error_32_s1" / "adapter.pt")),
        ("e1a_error_256_s1", str(e1a_s1 / "e1a_error_256_s1" / "adapter.pt")),
        ("c006_cov_0pct_s0", str(c006 / "c006_cov_0pct_s0" / "adapter.pt")),
        ("c006_cov_50pct_s0", str(c006 / "c006_cov_50pct_s0" / "adapter.pt")),
    ]

    def worker(gpu, spec):
        name, apath = spec
        logd = Path("/kaggle/working/w3_logs"); logd.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        with (logd / f"{name}.log").open("w") as fo, (logd / f"{name}.err.log").open("w") as fe:
            subprocess.run([sys.executable, __file__, "--eval", name, apath, str(src)], env=env, stdout=fo, stderr=fe, check=True)
        return json.loads((work / "predictions" / f"{name}.summary.json").read_text())

    completed = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(models), 2):
            pair = models[i : i + 2]
            futs = [pool.submit(worker, gpu, spec) for gpu, spec in enumerate(pair)]
            completed.extend(f.result() for f in futs)

    summary = {"experiment_id": EXPERIMENT_ID, "n_gsm_fresh": len(gsm_fresh), "synthetic_questions":192,
               "wall_s": round(time.time() - t0, 1), "runs": completed}
    (work / "wave3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("W3 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        eval_model(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run()
