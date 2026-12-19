"""Exploratory Perturbation Control (GEMINI_C051_C056.md line 87): Norm-Matched Random Low-Rank LoRA Update.

Constructs 3 random rank-8 LoRA adapters (seeds 101, 202, 303) whose per-layer effective update Frobenius norms
||B_l @ A_l||_F match EXACTLY those of the trained Strong8 adapter (c052_arch1_Strong8_s11), with ZERO tuning on
evaluation scores. Evaluates on GSM8K (1,319) + MATH-500 L1-3 (238) under identical greedy decoding (max_tokens=1024).
"""
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPERIMENT_ID = "c052-88-rand-lora-perturbation-ctrl"
MODEL_NAME = "Qwen/Qwen3-0.6B"
SEEDS = [101, 202, 303]
WORK_TMP = Path("/kaggle/temp/c052_rand_ctrl")


def find_inputs():
    root = Path("/kaggle/input")
    src = next(root.rglob("students_lib.py")).parent
    direct = [p for p in root.rglob("adapter.pt") if "Strong8_s11" in str(p)]
    if direct:
        return src, direct[0], None
    arch1_zip = next(root.rglob("c052_arch1_adapters.zip"))
    return src, None, arch1_zip


def eval_seed(seed: int, ref_pt: str, src: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, src)
    import baselines as B
    import students_lib as SL

    t0 = time.time()
    ref = torch.load(ref_pt, map_location="cpu")
    ref_state = ref["state"]

    # Group A/B pairs per module and generate norm-matched random low-rank updates
    gen = torch.Generator(device="cpu").manual_seed(seed)
    by_mod = {}
    for k, v in ref_state.items():
        if k.endswith(".A"):
            by_mod.setdefault(k[:-2], {})["A"] = v.float()
        elif k.endswith(".B"):
            by_mod.setdefault(k[:-2], {})["B"] = v.float()

    rand_state = {}
    matched_norms = []
    for mod, ab in sorted(by_mod.items()):
        A_ref, B_ref = ab["A"], ab["B"]
        target_norm = float(torch.linalg.norm(B_ref @ A_ref).item())
        A_rnd = torch.randn(A_ref.shape, generator=gen, dtype=torch.float32)
        B_rnd = torch.randn(B_ref.shape, generator=gen, dtype=torch.float32)
        cur_norm = float(torch.linalg.norm(B_rnd @ A_rnd).item())
        scale = (target_norm / max(cur_norm, 1e-12)) ** 0.5
        A_rnd = (A_rnd * scale).to(A_ref.dtype)
        B_rnd = (B_rnd * scale).to(B_ref.dtype)
        realized = float(torch.linalg.norm(B_rnd.float() @ A_rnd.float()).item())
        matched_norms.append(abs(realized - target_norm))
        rand_state[mod + ".A"] = A_rnd
        rand_state[mod + ".B"] = B_rnd

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    SL.build(model, ref["arch"], ref["rank"], ref["alpha"])
    model.load_state_dict(rand_state, strict=False)
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    plain.load_state_dict(sd, strict=False)
    plain.tie_weights()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    merged = WORK_TMP / f"merged_s{seed}"
    merged.mkdir(parents=True, exist_ok=True)
    plain.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model, plain
    gc.collect()

    out_dir = Path("/kaggle/working/students")
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = B.load_problems(None)
    llm = LLM(model=str(merged), dtype="half", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    ltok = llm.get_tokenizer()
    prompts = [ltok.apply_chat_template([{"role": "user", "content": p["question"] + B.INSTR}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in probs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    rows = []
    for p, o in zip(probs, outs):
        txt = o.outputs[0].text
        rows.append({**p, "output": txt, "gen_ids": list(o.outputs[0].token_ids),
                     "n_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason,
                     "correct": B.grade(p["answer"], txt)})
    name = f"rand_lora_normmatched_s{seed}"
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_ds = {}
    for ds_k in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds_k]
        by_ds[ds_k] = {"n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
                       "truncated": sum(r["finish"] == "length" for r in rs)}
    summ = {"model": name, "seed": seed, "n_layers_matched": len(by_mod),
            "max_layer_norm_err": round(max(matched_norms), 6), "eval_s": round(time.time() - t0, 1), "by_ds": by_ds}
    (WORK_TMP / f"{name}.summary.json").write_text(json.dumps(summ, indent=2))
    shutil.rmtree(merged, ignore_errors=True)
    print(f"[RandLoRA Ctrl] {name}: {by_ds} (max_norm_err={summ['max_layer_norm_err']})", flush=True)


def run():
    t0 = time.time()
    src, ref_pt, arch1_zip = find_inputs()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], check=True)
    WORK_TMP.mkdir(parents=True, exist_ok=True)
    if ref_pt is None:
        ex = WORK_TMP / "arch1"
        with zipfile.ZipFile(arch1_zip, "r") as zf:
            zf.extractall(ex)
        ref_pt = next(p for p in ex.rglob("adapter.pt") if "Strong8_s11" in str(p))
    print(f"[RandLoRA Ctrl] Reference adapter: {ref_pt}", flush=True)

    def one(gpu, sd):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
        subprocess.run([sys.executable, __file__, "--seed", str(sd), str(ref_pt), str(src)], env=env, check=True)
        return json.loads((WORK_TMP / f"rand_lora_normmatched_s{sd}.summary.json").read_text())

    done = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(SEEDS), 2):
            futs = [pool.submit(one, g, sd) for g, sd in enumerate(SEEDS[i : i + 2])]
            done.extend(f.result() for f in futs)

    summary = {"experiment_id": EXPERIMENT_ID, "ref_adapter": "c052_arch1_Strong8_s11",
               "wall_s": round(time.time() - t0, 1), "runs": done}
    Path("/kaggle/working/rand_lora_ctrl_summary.json").write_text(json.dumps(summary, indent=2))
    print("RAND LORA CTRL COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--seed" in sys.argv:
        eval_seed(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        run()
