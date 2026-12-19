"""Family C trainer: sparse on-policy distillation into tiny modules on Qwen3-0.6B (local RTX 5070, bf16).

Data: the 0.6B's own GSM8K-train rollouts (03 scoring output) with the 8B's top-5 log-probs at every generated token.
Loss: cross-entropy of the student's full-vocab log-softmax against the teacher's renormalised top-5 distribution
(= forward KL up to a constant), on the generated tokens selected by --mode. Train on split A, validate on split B.

Modes (which generated tokens carry the loss)
  all      every generated token (C0, full-sequence on-policy KD)
  errwin   wrong rollouts only: window of --win tokens starting at the first strong disagreement
           (teacher p(student token) < 0.1)  (C1, error-localised KD)
  errwin_cf  same, window starts at the first counterfactual flip position from 04's cf.jsonl (if available)
  randwin  same number of windows and tokens as errwin, at random rollouts/offsets (C1 control)
Archs: see students_lib (lora | loop | roles).

Usage
  python local_runs/train_lora.py --name c0_r8 --mode all --arch lora --rank 8
  python local_runs/train_lora.py --name c1_err --mode errwin --arch lora --rank 8 --epochs 3
  python local_runs/train_lora.py --name c2_loop --mode all --arch loop --rank 8
  smoke: --device cpu --limit 8 --max_steps 2
Out: results/students/<name>/{adapter.pt, train_log.json}
"""
import argparse
import contextlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.utils.checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import students_lib as SL  # noqa: E402

LOG_STRONG = math.log(0.1)


def load_one(roll_dir):
    rows = [json.loads(l) for l in open(f"{roll_dir}/student.jsonl", encoding="utf-8")]
    s = np.load(f"{roll_dir}/student_lp.npz")
    t = np.load(f"{roll_dir}/teacher_lp.npz")
    off = s["offsets"]
    assert off[-1] == len(t["tok_lp"]), "teacher/student token count mismatch"
    return rows, off, t["top_ids"], t["top_lps"].astype(np.float32), t["tok_lp"].astype(np.float32)


def load_data(roll_dirs):
    """Comma-separated rollout dirs are concatenated; each row gets src = index of its dir.
    Validation (split B) is drawn from src 0 only, so val agreement stays comparable across students."""
    parts = [load_one(d) for d in roll_dirs.split(",")]
    rows, offs, ids, lps, tlp, base = [], [], [], [], [], 0
    for i, (r, o, a, b, c) in enumerate(parts):
        for x in r:
            x["src"] = i
        rows += r
        offs.append((o[:-1] if i < len(parts) - 1 else o) + base)
        base += int(o[-1])
        ids.append(a); lps.append(b); tlp.append(c)
    off = np.concatenate(offs)
    assert len(off) == len(rows) + 1 and off[-1] == base
    return rows, off, np.concatenate(ids), np.concatenate(lps), np.concatenate(tlp)


def cf_all(path):
    """{(row, pos): flip} for every tested counterfactual position in 04's cf.jsonl."""
    return {(r["row"], r["pos"]): bool(r["flip"]) for r in map(json.loads, open(path, encoding="utf-8"))}


def cf_starts(path):
    """first counterfactual flip position per rollout row index from 04's cf.jsonl (fields: row, pos, flip)."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if r.get("flip"):
            out[r["row"]] = min(out.get(r["row"], 10 ** 9), r["pos"])
    return out


def select(rows, off, tok_lp, mode, win, split, seed, cf=None):
    """Return list of (row_index, np.bool_ mask over generated tokens)."""
    rng = random.Random(seed)
    idx = [i for i, r in enumerate(rows) if r["split"] == split]
    out = []
    if mode == "all":
        for i in idx:
            n = off[i + 1] - off[i]
            if n:
                out.append((i, np.ones(n, bool)))
        return out
    if mode in ("cfflip", "cfnoflip"):  # N1: single verified fork tokens (flip) vs tested non-flip forks (control)
        want = mode == "cfflip"
        by_row = {}
        for (r, p), fl in cf.items():
            if fl == want and rows[r]["split"] == split:
                by_row.setdefault(r, []).append(p)
        for r, ps in by_row.items():
            m = np.zeros(off[r + 1] - off[r], bool)
            m[ps] = True
            out.append((r, m))
        if not want:  # match the flip set's token count
            rng.shuffle(out)
            n_flip = sum(1 for (r, p), fl in cf.items() if fl and rows[r]["split"] == split)
            keep, got = [], 0
            for r, m in out:
                if got >= n_flip:
                    break
                keep.append((r, m))
                got += int(m.sum())
            out = keep
        return out
    wins = []
    for i in idx:
        if rows[i]["correct"]:
            continue
        a, b = off[i], off[i + 1]
        if mode == "errwin_cf":
            if i not in cf:
                continue
            p0 = cf[i]
        else:
            strong = np.nonzero(tok_lp[a:b] < LOG_STRONG)[0]
            if not len(strong):
                continue
            p0 = int(strong[0])
        m = np.zeros(b - a, bool)
        m[p0: p0 + win] = True
        wins.append((i, m))
    if mode in ("errwin", "errwin_cf"):
        return wins
    if mode == "randwin":
        n_tok = sum(int(m.sum()) for _, m in wins)
        cand = [i for i in idx if off[i + 1] - off[i] > win]
        picked, got = [], 0
        while got < n_tok:
            i = rng.choice(cand)
            n = off[i + 1] - off[i]
            p0 = rng.randrange(0, n - win + 1)
            m = np.zeros(n, bool)
            m[p0: p0 + win] = True
            picked.append((i, m))
            got += win
        return picked
    raise ValueError(mode)


def batches(items, rows, tok_budget, seed):
    rng = random.Random(seed)
    items = sorted(items, key=lambda x: len(rows[x[0]]["prompt_ids"]) + len(rows[x[0]]["gen_ids"]))
    out, cur, cur_max = [], [], 0
    for it in items:
        L = len(rows[it[0]]["prompt_ids"]) + len(rows[it[0]]["gen_ids"])
        if cur and max(cur_max, L) * (len(cur) + 1) > tok_budget:
            out.append(cur)
            cur, cur_max = [], 0
        cur.append(it)
        cur_max = max(cur_max, L)
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def make_batch(batch, rows, off, top_ids, top_lps, tok, arch, device):
    seqs, roles, sel_b, sel_t, tids, tlps = [], [], [], [], [], []
    for b, (i, m) in enumerate(batch):
        r = rows[i]
        P = len(r["prompt_ids"])
        ids = r["prompt_ids"] + r["gen_ids"]
        seqs.append(ids)
        if arch == "roles":
            ro = SL.line_roles(tok, ids, P)
            roles.append(ro[1:] + [0])  # input position i predicts token i+1 -> use the role of token i+1's line
        ps = np.nonzero(m)[0]
        sel_b += [b] * len(ps)
        sel_t += [P + int(p) - 1 for p in ps]
        tids.append(top_ids[off[i] + ps])
        tlps.append(top_lps[off[i] + ps])
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    inp = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    rm = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        inp[b, : len(s)] = torch.tensor(s)
        att[b, : len(s)] = 1
        if roles:
            rm[b, : len(s)] = torch.tensor(roles[b])
    return (inp.to(device), att.to(device), rm.to(device) if roles else None,
            torch.tensor(sel_b, device=device), torch.tensor(sel_t, device=device),
            torch.from_numpy(np.concatenate(tids)).long().to(device),
            torch.from_numpy(np.concatenate(tlps)).float().to(device))


def kd_loss(model, inp, att, rm, sb, st, tid, tlp):
    SL.Route.mask = rm
    h = model.model(input_ids=inp, attention_mask=att).last_hidden_state
    hs = h[sb, st]
    pt = torch.softmax(tlp, -1)  # renormalised teacher top-5

    def chunk_fn(hc, tc, pc):  # full-vocab log-softmax for a chunk; recomputed in backward (checkpoint)
        lp = torch.log_softmax(model.lm_head(hc).float(), -1)
        return -(pc * lp.gather(1, tc)).sum(-1), (lp.argmax(-1) == tc[:, 0]).float()

    ces, agr = [], []
    for c0 in range(0, hs.shape[0], 512):
        sl = slice(c0, c0 + 512)
        if torch.is_grad_enabled():
            ce_c, ag_c = torch.utils.checkpoint.checkpoint(chunk_fn, hs[sl], tid[sl], pt[sl], use_reentrant=False)
        else:
            ce_c, ag_c = chunk_fn(hs[sl], tid[sl], pt[sl])
        ces.append(ce_c); agr.append(ag_c)
    SL.Route.mask = None
    return torch.cat(ces).mean(), torch.cat(agr).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", default="all", choices=["all", "errwin", "errwin_cf", "randwin", "cfflip", "cfnoflip"])
    ap.add_argument("--arch", default="lora", choices=["lora", "loop", "roles"])
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16)
    ap.add_argument("--win", type=int, default=32)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--tok_budget", type=int, default=6144, help="padded tokens per micro-batch")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--rollouts", default="results/scoring/rollouts")
    ap.add_argument("--cf", default="results/probes/probes/cf.jsonl")
    ap.add_argument("--out", default="results/students")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="smoke: cap training items")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--val_n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16amp"],
                    help="bf16 (local RTX 5070) | fp16amp (Kaggle T4: no bf16)")
    ap.add_argument("--max_hours", type=float, default=0, help="stop training after this many hours and save")
    ap.add_argument("--init", default="", help="start from this adapter.pt (same arch/rank) instead of zero LoRA")
    ap.add_argument("--src_frac", default="", help="comma list, one per --rollouts dir: fraction of its train items kept")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    out_dir = f"{a.out}/{a.name}"
    os.makedirs(out_dir, exist_ok=True)
    rows, off, top_ids, top_lps, tok_lp = load_data(a.rollouts)
    cf = cf_starts(a.cf) if a.mode == "errwin_cf" else cf_all(a.cf) if a.mode in ("cfflip", "cfnoflip") else None
    train = select(rows, off, tok_lp, a.mode, a.win, "A", a.seed, cf)
    val = select(rows, off, tok_lp, "all", a.win, "B", a.seed)
    val = [v for v in val if rows[v[0]]["sample"] == "greedy" and rows[v[0]]["src"] == 0]
    random.Random(1).shuffle(val)
    val = val[: a.val_n]
    if a.src_frac:  # e.g. self-generated data in full + a fraction of the teacher-KD data as an anchor
        fr = [float(x) for x in a.src_frac.split(",")]
        rng = random.Random(a.seed + 7)
        train = [t for t in train if rng.random() < fr[rows[t[0]]["src"]]]
    if a.limit:
        src_seen, lim = {}, []
        for t in train:  # smoke: keep a few items from every source
            s_ = rows[t[0]]["src"]
            if src_seen.get(s_, 0) < max(1, a.limit // 2):
                lim.append(t); src_seen[s_] = src_seen.get(s_, 0) + 1
        train, val = lim[: a.limit * 2], val[: max(2, a.limit // 4)]
    n_sup = int(sum(m.sum() for _, m in train))
    by_src = {}
    for i, _ in train:
        by_src[rows[i]["src"]] = by_src.get(rows[i]["src"], 0) + 1
    print(f"{a.name}: {len(train)} train items {dict(sorted(by_src.items()))}, {n_sup} supervised tokens; "
          f"{len(val)} val rollouts", flush=True)

    amp16 = a.precision == "fp16amp" and a.device.startswith("cuda")  # T4: fp32 weights, fp16 autocast, loss scaling
    dt = torch.bfloat16 if a.device.startswith("cuda") and not amp16 else torch.float32
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if amp16 else contextlib.nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=amp16)
    log_extra = {"precision": "fp16amp" if amp16 else str(dt)}
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=dt).to(a.device)
    SL.build(model, a.arch, a.rank, a.alpha)
    if a.init:
        ad = torch.load(a.init, map_location="cpu")
        assert (ad["arch"], ad["rank"]) == (a.arch, a.rank), (ad["arch"], ad["rank"])
        res = model.load_state_dict({k: v.to(dt) for k, v in ad["state"].items()}, strict=False)
        assert not res.unexpected_keys, res.unexpected_keys[:5]
        print(f"init from {a.init}: {len(ad['state'])} tensors", flush=True)
    for n, p in model.named_parameters():
        if n.endswith(".A") or n.endswith(".B"):
            p.data = p.data.float()
            p.requires_grad_(True)
    n_tr = SL.n_trainable(model)
    print(f"trainable params {n_tr / 1e6:.2f}M; layers {len(model.model.layers)}", flush=True)
    if a.device.startswith("cuda"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    log = {"args": vars(a), "n_train_items": len(train), "n_supervised_tokens": n_sup,
           "trainable_params": n_tr, "steps": [], "val": [], **log_extra}

    @torch.no_grad()
    def validate():
        model.eval()
        tot, agr, n = 0.0, 0.0, 0
        for bt in batches(val, rows, a.tok_budget, 0):
            with amp():
                l, g = kd_loss(model, *make_batch(bt, rows, off, top_ids, top_lps, tok, a.arch, a.device))
            tot += l.item() * len(bt); agr += g.item() * len(bt); n += len(bt)
        model.train()
        return tot / max(n, 1), agr / max(n, 1)

    v0 = validate() if (params or a.max_steps == 0) else (float("nan"), float("nan"))
    log["val"].append({"step": 0, "kd": v0[0], "top1_agree": v0[1]})
    print(f"val@0 kd {v0[0]:.4f} agree {v0[1]:.4f}", flush=True)
    if not params:  # rank 0 = weight-tied loop: nothing to train, evaluate only
        torch.save({"arch": a.arch, "rank": 0, "alpha": a.alpha, "state": {}, "args": vars(a)}, f"{out_dir}/adapter.pt")
        json.dump(log, open(f"{out_dir}/train_log.json", "w"), indent=1)
        return

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    n_ep = math.ceil(a.epochs)
    plan = []
    for ep in range(n_ep):
        bs = batches(train, rows, a.tok_budget, a.seed + ep)
        if ep == n_ep - 1 and a.epochs != n_ep:
            bs = bs[: int(len(bs) * (a.epochs - (n_ep - 1)))]
        plan += bs
    total = len(plan) // a.accum
    if a.max_steps:
        total = min(total, a.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) * max(0.0, 1 - s / max(1, total)))
    t0 = time.time()
    model.train()
    step, run_l, run_a = 0, 0.0, 0.0
    for k, bt in enumerate(plan):
        with amp():
            l, g = kd_loss(model, *make_batch(bt, rows, off, top_ids, top_lps, tok, a.arch, a.device))
        scaler.scale(l / a.accum).backward()
        run_l += l.item(); run_a += g.item()
        if (k + 1) % a.accum:
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 25 == 0 or step == total:
            rec = {"step": step, "kd": run_l / (25 * a.accum) if step % 25 == 0 else None,
                   "agree": run_a / (25 * a.accum) if step % 25 == 0 else None, "s": round(time.time() - t0)}
            log["steps"].append(rec)
            print(f"step {step}/{total} {rec}", flush=True)
            run_l, run_a = 0.0, 0.0
        if step % 200 == 0 or step == total:
            v = validate()
            log["val"].append({"step": step, "kd": v[0], "top1_agree": v[1]})
            print(f"val@{step} kd {v[0]:.4f} agree {v[1]:.4f}", flush=True)
        if step >= total:
            break
        if a.max_hours and time.time() - t0 > a.max_hours * 3600:  # Kaggle 12 h cap: stop early, still save
            v = validate()
            log["val"].append({"step": step, "kd": v[0], "top1_agree": v[1]})
            log["stopped_early_at_step"] = step
            print(f"!! time budget hit: stopped at step {step}/{total}; val agree {v[1]:.4f}", flush=True)
            break
    log["train_s"] = round(time.time() - t0)
    torch.save({"arch": a.arch, "rank": a.rank, "alpha": a.alpha, "state": SL.lora_state(model), "args": vars(a)},
               f"{out_dir}/adapter.pt")
    json.dump(log, open(f"{out_dir}/train_log.json", "w"), indent=1)
    print(f"saved {out_dir}", flush=True)


if __name__ == "__main__":
    main()
