"""A5 line-level critic: LoRA + per-token fault head on the same Qwen3-0.6B backbone.

Attention is bidirectional INSIDE the current line of the solution and causal to everything before it (--mask bidir),
or plain causal (--mask causal, the control). The head reads the final hidden state at the position of the emitted
token y_t and predicts (a) strong teacher disagreement at y_t and (b) answer flip at y_t (counterfactual label, only
where tested). Key test (R1 follow-up): among the tested candidates, entropy/position give AUROC ~0.50; can a critic
that sees the rest of the line tell which disagreement flips the answer?

Usage: python local_runs/train_critic.py --name a5_bidir --mask bidir
Out: results/students/<name>/{critic.pt, eval.json}
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import students_lib as SL  # noqa: E402
from train_lora import LOG_STRONG, cf_all, load_data  # noqa: E402


def line_ids(tok, ids, P):
    """-1 for prompt tokens, then 0,1,2,... per generated line (a token containing a newline ends its line)."""
    out = [-1] * P
    k = 0
    for t in ids[P:]:
        out.append(k)
        if "\n" in tok.decode([t]):
            k += 1
    return out


def build_batch(items, rows, tok, mask_kind, device, dtype, tok_lp, off, cf):
    seqs = [rows[i]["prompt_ids"] + rows[i]["gen_ids"] for i in items]
    T = max(len(s) for s in seqs)
    B = len(seqs)
    inp = torch.zeros(B, T, dtype=torch.long)
    allow = torch.zeros(B, 1, T, T, dtype=torch.bool)
    tri = torch.tril(torch.ones(T, T, dtype=torch.bool))
    pos_b, pos_t, y_s, y_c, c_mask, meta = [], [], [], [], [], []
    for b, i in enumerate(items):
        s = seqs[b]
        n = len(s)
        P = len(rows[i]["prompt_ids"])
        inp[b, :n] = torch.tensor(s)
        a = tri[:n, :n].clone()
        if mask_kind == "bidir":
            ln = torch.tensor(line_ids(tok, s, P))
            same = (ln[:, None] == ln[None, :]) & (ln[:, None] >= 0)
            a |= same
        allow[b, 0, :n, :n] = a
        allow[b, 0, n:, 0] = True  # padded queries attend to something (avoid NaN rows)
        g = len(rows[i]["gen_ids"])
        sl = tok_lp[off[i]: off[i] + g]
        for p in range(g):
            pos_b.append(b)
            pos_t.append(P + p)  # state AT the emitted token y_p (it has read y_p)
            y_s.append(float(sl[p] < LOG_STRONG))
            fl = cf.get((i, p))
            y_c.append(float(bool(fl)) if fl is not None else 0.0)
            c_mask.append(1.0 if fl is not None else 0.0)
            meta.append((i, p))
    neg = torch.finfo(dtype).min
    am = torch.zeros(B, 1, T, T, dtype=dtype)
    am.masked_fill_(~allow, neg)
    t = lambda x, dt=torch.float32: torch.tensor(x, dtype=dt, device=device)  # noqa: E731
    return (inp.to(device), am.to(device), t(pos_b, torch.long), t(pos_t, torch.long), t(y_s), t(y_c), t(c_mask),
            meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--mask", default="bidir", choices=["bidir", "causal"])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--n_train", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--cf_weight", type=float, default=5.0)
    ap.add_argument("--rollouts", default="results/scoring/rollouts")
    ap.add_argument("--cf", default="results/probes/probes/cf.jsonl")
    ap.add_argument("--out", default="results/students")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit_eval", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    rng = random.Random(0)
    out_dir = f"{a.out}/{a.name}"
    os.makedirs(out_dir, exist_ok=True)
    rows, off, _, _, tok_lp = load_data(a.rollouts)
    cf = cf_all(a.cf)
    trA = [i for i, r in enumerate(rows) if r["split"] == "A"]
    # every rollout that has tested cf positions, plus a random sample of the rest
    cf_rows = sorted({r for (r, _) in cf if rows[r]["split"] == "A"})
    rest = [i for i in trA if i not in set(cf_rows)]
    rng.shuffle(rest)
    train = cf_rows + rest[: max(0, a.n_train - len(cf_rows))]
    rng.shuffle(train)
    ev_rows = sorted({r for (r, _) in cf if rows[r]["split"] == "B"})
    ev_extra = [i for i, r in enumerate(rows) if r["split"] == "B" and r["sample"] == "greedy" and i not in set(ev_rows)]
    rng.shuffle(ev_extra)
    evl = ev_rows + ev_extra[:300]
    if a.limit_eval:
        evl = ev_rows[: a.limit_eval] + ev_extra[:2]
    print(f"{a.name}: train {len(train)} rollouts ({len(cf_rows)} with cf), eval {len(evl)}", flush=True)

    dt = torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=dt, attn_implementation="sdpa").to(a.device)
    SL.build(model, "lora", a.rank, 2 * a.rank)
    head = torch.nn.Linear(model.config.hidden_size, 2).to(a.device)
    for n_, p in model.named_parameters():
        if n_.endswith(".A") or n_.endswith(".B"):
            p.data = p.data.float()
            p.requires_grad_(True)
    if a.device.startswith("cuda"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr)
    pw_s = torch.tensor(15.0, device=a.device)  # ~5% strong positives
    pw_c = torch.tensor(3.0, device=a.device)   # ~25% flips among tested
    order = sorted(train, key=lambda i: len(rows[i]["prompt_ids"]) + len(rows[i]["gen_ids"]))
    batches = [order[k:k + a.bs] for k in range(0, len(order), a.bs)]
    rng.shuffle(batches)
    total = len(batches) if not a.max_steps else min(a.max_steps, len(batches))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total)))
                                              * max(0.0, 1 - s / max(1, total)))
    t0 = time.time()
    model.train()
    for step, bt in enumerate(batches[:total]):
        inp, am, pb, pt, ys, yc, cm, _ = build_batch(bt, rows, tok, a.mask, a.device, dt, tok_lp, off, cf)
        h = model.model(input_ids=inp, attention_mask=am).last_hidden_state[pb, pt].float()
        z = head(h)
        ls = torch.nn.functional.binary_cross_entropy_with_logits(z[:, 0], ys, pos_weight=pw_s)
        lc = (torch.nn.functional.binary_cross_entropy_with_logits(z[:, 1], yc, pos_weight=pw_c, reduction="none")
              * cm).sum() / cm.sum().clamp(min=1)
        loss = ls + a.cf_weight * lc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print(f"step {step}/{total} loss {loss.item():.4f} (strong {ls.item():.4f} cf {lc.item():.4f}) "
                  f"{time.time() - t0:.0f}s", flush=True)

    # ---- evaluation on split B
    model.eval()
    S, C, YS, YC, CM, MET = [], [], [], [], [], []
    with torch.no_grad():
        eo = sorted(evl, key=lambda i: len(rows[i]["prompt_ids"]) + len(rows[i]["gen_ids"]))
        for k in range(0, len(eo), a.bs):
            inp, am, pb, pt, ys, yc, cm, meta = build_batch(eo[k:k + a.bs], rows, tok, a.mask, a.device, dt, tok_lp,
                                                            off, cf)
            z = head(model.model(input_ids=inp, attention_mask=am).last_hidden_state[pb, pt].float())
            S += z[:, 0].tolist(); C += z[:, 1].tolist(); YS += ys.tolist(); YC += yc.tolist(); CM += cm.tolist()
            MET += meta
    S, C, YS, YC, CM = map(np.array, (S, C, YS, YC, CM))
    cand = CM > 0
    res = {"mask": a.mask, "train_s": round(time.time() - t0), "n_eval_tokens": int(len(S)),
           "strong_auroc_head_s": float(roc_auc_score(YS > 0, S)),
           "within_candidates_n": int(cand.sum()), "within_candidates_flip_rate": float(YC[cand].mean()),
           "within_candidates_auroc_head_cf": float(roc_auc_score(YC[cand] > 0, C[cand])),
           "within_candidates_auroc_head_s": float(roc_auc_score(YC[cand] > 0, S[cand]))}
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(f"{out_dir}/eval.json", "w"), indent=1)
    torch.save({"mask": a.mask, "rank": a.rank, "lora": SL.lora_state(model), "head": head.state_dict()},
               f"{out_dir}/critic.pt")


if __name__ == "__main__":
    main()
