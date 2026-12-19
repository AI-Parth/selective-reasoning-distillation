"""Decision horizon: how many tokens after a fork does it become predictable whether the fork flips the answer?

For every tested counterfactual position (04 cf.jsonl: wrong greedy rollout, strong-disagreement token, swap in the
teacher top-1, greedy continue, flip = becomes correct) we regenerate the first K tokens of the swapped branch with the
0.6B student, run one forward pass over each arm (swapped and original), and save:
  - hidden states (layers 20 and 28) at offsets k in KS after the fork, for both arms
  - student entropy at each of the K positions after the fork, both arms
  - decoded K-token continuations of both arms (for lexical re-convergence features)
The analysis (horizon_analyze.py) trains probes on split A and reports AUROC on split B per offset k.
Output: results/horizon/horizon.npz + continuations.jsonl
"""
import argparse
import json
import os

os.environ.setdefault("USE_HUB_KERNELS", "0")
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

KS = [0, 1, 2, 4, 8, 16, 32]
K = max(KS)
LAYERS = [20, 28]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default="results/scoring/rollouts")
    ap.add_argument("--cf", default="results/probes/probes/cf.jsonl")
    ap.add_argument("--out", default="results/horizon")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = [json.loads(l) for l in open(f"{a.rollouts}/student.jsonl", encoding="utf-8")]
    off = np.load(f"{a.rollouts}/student_lp.npz")["offsets"]
    top_ids = np.load(f"{a.rollouts}/teacher_lp.npz")["top_ids"]
    cf = [json.loads(l) for l in open(a.cf, encoding="utf-8")]
    if a.limit:
        cf = cf[:a.limit]
    for c in cf:  # sanity: rows must be the same rollouts 04 used
        r = rows[c["row"]]
        assert r["sample"] == "greedy" and not r["correct"] and r["split"] == c["split"], c

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float16).to(a.device).eval()
    pad = tok.pad_token_id
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

    items = []
    for c in cf:
        r = rows[c["row"]]
        p = c["pos"]
        t1 = int(top_ids[off[c["row"]] + p, 0])
        items.append(dict(prefix=r["prompt_ids"] + r["gen_ids"][:p], sub=t1, orig=r["gen_ids"][p:p + K + 1],
                          flip=bool(c["flip"]), split=c["split"], row=c["row"], pos=p))
    order = sorted(range(len(items)), key=lambda i: len(items[i]["prefix"]))

    # 1) regenerate K tokens of the swapped branch (greedy, same as 04)
    for b in range(0, len(order), a.bs):
        idx = order[b:b + a.bs]
        seqs = [items[i]["prefix"] + [items[i]["sub"]] for i in idx]
        L = max(map(len, seqs))
        ids = torch.tensor([[pad] * (L - len(s)) + s for s in seqs], device=a.device)
        att = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs], device=a.device)
        with torch.no_grad():
            g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=K, do_sample=False,
                               pad_token_id=pad, top_p=None, top_k=None, temperature=None)
        for i, gen in zip(idx, g[:, L:].tolist()):
            out = []
            for t in gen:
                out.append(t)
                if t in eos:
                    break
            items[i]["cont"] = out
        if b // a.bs % 50 == 0:
            print(f"gen {b}/{len(order)}", flush=True)

    # 2) one forward per arm: hidden states at fork + k, entropies over the window
    n = len(items)
    H = {(arm, l): np.zeros((n, len(KS), model.config.hidden_size), np.float16) for arm in ("sub", "orig") for l in LAYERS}
    ENT = {arm: np.full((n, K + 1), np.nan, np.float32) for arm in ("sub", "orig")}
    LEN = {arm: np.zeros(n, np.int32) for arm in ("sub", "orig")}
    for arm in ("sub", "orig"):
        for b in range(0, len(order), a.bs):
            idx = order[b:b + a.bs]
            tails = [([items[i]["sub"]] + items[i]["cont"]) if arm == "sub" else items[i]["orig"] for i in idx]
            seqs = [items[i]["prefix"] + t for i, t in zip(idx, tails)]
            Lmax = max(map(len, seqs))
            ids = torch.tensor([s + [pad] * (Lmax - len(s)) for s in seqs], device=a.device)
            att = torch.tensor([[1] * len(s) + [0] * (Lmax - len(s)) for s in seqs], device=a.device)
            with torch.no_grad():
                o = model.model(input_ids=ids, attention_mask=att, output_hidden_states=True)
                for j, (i, t) in enumerate(zip(idx, tails)):
                    P = len(items[i]["prefix"])
                    m = len(t)  # tokens available after the fork, fork token included
                    LEN[arm][i] = m
                    pos = [P + min(k, m - 1) for k in KS]
                    for l in LAYERS:
                        H[(arm, l)][i] = o.hidden_states[l][j, pos].float().cpu().numpy().astype(np.float16)
                    lg = model.lm_head(o.last_hidden_state[j, P:P + m]).float()
                    lp = torch.log_softmax(lg, -1)
                    ENT[arm][i, :m] = (-(lp.exp() * lp).sum(-1)).cpu().numpy()
            if b // a.bs % 50 == 0:
                print(f"fwd {arm} {b}/{len(order)}", flush=True)

    np.savez_compressed(f"{a.out}/horizon.npz", ks=np.array(KS), layers=np.array(LAYERS),
                        flip=np.array([it["flip"] for it in items]),
                        split=np.array([it["split"] for it in items]),
                        row=np.array([it["row"] for it in items]), pos=np.array([it["pos"] for it in items]),
                        **{f"h_{arm}_{l}": H[(arm, l)] for arm, l in H},
                        **{f"ent_{arm}": ENT[arm] for arm in ENT}, **{f"len_{arm}": LEN[arm] for arm in LEN})
    with open(f"{a.out}/continuations.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"row": it["row"], "pos": it["pos"], "flip": it["flip"], "split": it["split"],
                                "sub": tok.decode([it["sub"]] + it["cont"]), "orig": tok.decode(it["orig"])}) + "\n")
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
