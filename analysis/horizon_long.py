"""Long-horizon follow-up to horizon.py, on a subset of forks:
 1) label noise: regenerate the FULL swapped continuation with HF fp16 greedy and regrade; agreement with 04's
    vLLM flip label bounds how predictable the label can be from HF-generated continuations at all.
 2) horizon beyond 32 tokens: flip AUROC (train A / test B) at k = 64, 128, 256 tokens after the fork and at the end,
    from cheap features (entropy, lexical number re-convergence, whether a boxed answer has appeared and matches the
    original's) and from the layer-20 hidden state of the swapped branch.
Labels for (2) are the HF regraded labels (self-consistent with the continuations the features come from).
Output: results/horizon/long.json (+ long_items.jsonl)
"""
import argparse
import json
import os
import random
import re
import sys

os.environ.setdefault("USE_HUB_KERNELS", "0")
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "local_runs"))
NUM = re.compile(r"-?\d+(?:\.\d+)?")
BOX = re.compile(r"\\boxed\{([^{}]*)\}")
KS = [64, 128, 256, 10 ** 6]


def grade(gold, text):  # same as 04 (math_verify), with timeouts disabled because they break on Windows
    from math_verify import parse, verify
    try:
        p = parse(text, parsing_timeout=None)
        return bool(p) and bool(verify(parse("$" + gold + "$", parsing_timeout=None), p, timeout_seconds=None))
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default="results/scoring/rollouts")
    ap.add_argument("--cf", default="results/probes/probes/cf.jsonl")
    ap.add_argument("--n", type=int, default=600, help="forks per split")
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(f"{a.rollouts}/student.jsonl", encoding="utf-8")]
    off = np.load(f"{a.rollouts}/student_lp.npz")["offsets"]
    top_ids = np.load(f"{a.rollouts}/teacher_lp.npz")["top_ids"]
    cf = [json.loads(l) for l in open(a.cf, encoding="utf-8")]
    rng = random.Random(0)
    sel = []
    for sp in ("A", "B"):
        c = [x for x in cf if x["split"] == sp]
        rng.shuffle(c)
        sel += c[: a.n]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float16).to(a.device).eval()
    pad = tok.pad_token_id
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    items = []
    for c in sel:
        r = rows[c["row"]]
        p = c["pos"]
        items.append(dict(c, prefix=r["prompt_ids"] + r["gen_ids"][:p], sub=int(top_ids[off[c["row"]] + p, 0]),
                          orig=r["gen_ids"][p:], gold=r["answer"], gen_pre=r["gen_ids"][:p]))
    order = sorted(range(len(items)), key=lambda i: len(items[i]["prefix"]))
    b, bs = 0, a.bs
    while b < len(order):
        idx = order[b:b + bs]
        seqs = [items[i]["prefix"] + [items[i]["sub"]] for i in idx]
        L = max(map(len, seqs))
        ids = torch.tensor([[pad] * (L - len(s)) + s for s in seqs], device=a.device)
        att = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs], device=a.device)
        mx = max(16, a.max_new - min(items[i]["pos"] for i in idx))
        try:
            with torch.no_grad():
                g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=mx, do_sample=False,
                                   pad_token_id=pad, top_p=None, top_k=None, temperature=None)
        except Exception as e:  # GPU is shared with training: halve and retry
            if "out of memory" not in str(e).lower() or bs == 1:
                raise
            del ids, att
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            print(f"OOM -> bs {bs}", flush=True)
            continue
        b += len(idx)
        for i, gen in zip(idx, g[:, L:].tolist()):
            cap = max(16, a.max_new - items[i]["pos"])
            out = []
            for t in gen[:cap]:
                out.append(t)
                if t in eos:
                    break
            items[i]["cont"] = out
        print(f"gen {b}/{len(order)} bs {bs}", flush=True)
        del g
        torch.cuda.empty_cache()
    # regrade + hidden states
    H = {}
    for i, it in enumerate(items):
        text = tok.decode(it["gen_pre"] + [it["sub"]] + it["cont"])
        it["hf_flip"] = grade(it["gold"], text)
        tail = [it["sub"]] + it["cont"]
        seq = it["prefix"] + tail
        with torch.no_grad():
            o = model.model(input_ids=torch.tensor([seq], device=a.device), output_hidden_states=True)
        P = len(it["prefix"])
        H[i] = np.stack([o.hidden_states[20][0, P + min(k, len(tail) - 1)].float().cpu().numpy() for k in KS])
    y_v = np.array([it["flip"] for it in items])
    y_h = np.array([it["hf_flip"] for it in items])
    res = {"n": len(items), "label_agreement": float((y_v == y_h).mean()),
           "flip_rate_vllm": float(y_v.mean()), "flip_rate_hf": float(y_h.mean()),
           "p_hf_flip_given_vllm_flip": float(y_h[y_v].mean()),
           "p_hf_flip_given_vllm_noflip": float(y_h[~y_v].mean())}
    print(json.dumps(res), flush=True)

    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    A = np.array([it["split"] == "A" for it in items])
    B = ~A
    orig_box = [BOX.findall(tok.decode(it["orig"])) for it in items]

    def feats(k):
        f = []
        for it, ob in zip(items, orig_box):
            s = [it["sub"]] + it["cont"]
            st = tok.decode(s[:k + 1])
            ot = tok.decode(it["orig"][:k + 1])
            ns, no = set(NUM.findall(st)), set(NUM.findall(tok.decode(it["orig"])))
            novel = len([x for x in ns if x not in no])
            sb = BOX.findall(st)
            boxed = float(bool(sb))
            same_box = float(bool(sb) and bool(ob) and sb[-1].strip() == ob[-1].strip())
            jac = len(set(NUM.findall(st)) & set(NUM.findall(ot))) / max(1, len(set(NUM.findall(st)) | set(NUM.findall(ot))))
            f.append([novel, jac, boxed, same_box, min(k, len(s)) / 100])
        return np.array(f, np.float32)

    def ev(X, y, pca=None):
        steps = [StandardScaler()] + ([PCA(pca, random_state=0)] if pca else []) + \
                [LogisticRegression(C=0.1 if pca else 1.0, max_iter=3000, class_weight="balanced")]
        m = make_pipeline(*steps).fit(X[A], y[A])
        return float(roc_auc_score(y[B], m.predict_proba(X[B])[:, 1]))

    res["rows"] = []
    for ki, k in enumerate(KS):
        X = feats(k)
        h = np.stack([H[i][ki] for i in range(len(items))])
        row = {"k": "end" if k >= 10 ** 6 else k, "lexical_hf": ev(X, y_h), "lexical_vllm": ev(X, y_v),
               "h_L20_hf": ev(h, y_h, pca=32), "h_L20_vllm": ev(h, y_v, pca=32)}
        res["rows"].append(row)
        print(row, flush=True)
    json.dump(res, open("results/horizon/long.json", "w"), indent=1)
    with open("results/horizon/long_items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({k: it[k] for k in ("row", "pos", "split", "flip", "hf_flip")} |
                               {"cont_len": len(it["cont"])}) + "\n")


if __name__ == "__main__":
    main()
