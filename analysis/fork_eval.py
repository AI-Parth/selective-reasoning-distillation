"""Held-out fork repair: does a trained student now pick the teacher's token at forks it never saw?

On split-B rollouts that have tested counterfactual forks (04 cf.jsonl), for each model (base + adapters) report
  fix_flip   : share of flip forks (teacher token flips the answer) where the student's top-1 is now the teacher top-1
  fix_noflip : same for tested forks that do not flip the answer
  keep_agree : share of tokens where the base student already agreed with the teacher that still agree (damage check)
  agree_all  : top-1 agreement with the teacher over all tokens of those rollouts
Teacher-forced on the original prefixes (a proxy: it ignores how a repaired fork changes later tokens).
Usage: python analysis/fork_eval.py --names n1_cfflip n1_cfnoflip ...   -> results/students/fork_eval.json (merged)
"""
import argparse
import json
import os
import random
import sys

os.environ.setdefault("USE_HUB_KERNELS", "0")
import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "local_runs"))
import students_lib as SL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--rollouts", default="results/scoring/rollouts")
    ap.add_argument("--cf", default="results/probes/probes/cf.jsonl")
    ap.add_argument("--students", default="results/students")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_correct", type=int, default=100, help="extra correct greedy B rollouts for the damage check")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"], help="fp16 on Kaggle T4 (no bf16)")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(f"{a.rollouts}/student.jsonl", encoding="utf-8")]
    off = np.load(f"{a.rollouts}/student_lp.npz")["offsets"]
    t1 = np.load(f"{a.rollouts}/teacher_lp.npz")["top_ids"][:, 0]
    cf = {}
    for c in map(json.loads, open(a.cf, encoding="utf-8")):
        if c["split"] == "B":
            cf.setdefault(c["row"], {})[c["pos"]] = bool(c["flip"])
    extra = [i for i, r in enumerate(rows) if r["split"] == "B" and r["sample"] == "greedy" and r["correct"]]
    random.Random(0).shuffle(extra)
    use = sorted(cf) + sorted(extra[: a.n_correct])
    print(f"{len(cf)} rollouts with B forks ({sum(len(v) for v in cf.values())} forks), +{a.n_correct} correct", flush=True)

    out_path = f"{a.students}/fork_eval.json"
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    base_top1 = {}
    for name in ["base"] + a.names:
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float16)
        if name != "base":
            ad = torch.load(f"{a.students}/{name}/adapter.pt", map_location="cpu")
            if ad["arch"] == "roles":
                print(f"skip {name}: roles", flush=True)
                continue
            SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
            bad = model.load_state_dict(ad["state"], strict=False).unexpected_keys
            assert not bad, bad[:5]
        model.to(a.device).eval()
        ff, fn, ka, aa = [], [], [], []
        with torch.no_grad():
            for i in use:
                r = rows[i]
                P, n = len(r["prompt_ids"]), off[i + 1] - off[i]
                ids = torch.tensor([r["prompt_ids"] + r["gen_ids"]], device=a.device)
                h = model.model(input_ids=ids).last_hidden_state[0, P - 1:P - 1 + n]
                top = torch.cat([model.lm_head(h[j:j + 512]).argmax(-1) for j in range(0, n, 512)]).cpu().numpy()
                tt = t1[off[i]:off[i + 1]]
                agree = top == tt
                if name == "base":
                    base_top1[i] = agree
                aa.append(agree)
                ka.append(agree[base_top1[i]])
                for p, fl in cf.get(i, {}).items():
                    (ff if fl else fn).append(bool(agree[p]))
        cat = np.concatenate
        res[name] = {"fix_flip": float(np.mean(ff)), "n_flip": len(ff), "fix_noflip": float(np.mean(fn)),
                     "n_noflip": len(fn), "keep_agree": float(cat(ka).mean()), "agree_all": float(cat(aa).mean())}
        print(name, json.dumps(res[name]), flush=True)
        json.dump(res, open(out_path, "w"), indent=1)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
