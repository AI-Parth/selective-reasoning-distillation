"""Day 2: labels, student hidden states, gate probes -> Result 1 (go/no-go) + premise checks P1-P3.

Input: output of kernel small-model-rollouts-scoring (student.jsonl, student_lp.npz, teacher_lp.npz).

Stage cf     (vLLM, GPU 0): counterfactual labels. In each WRONG greedy rollout, at the first <=4 strong-
              disagreement tokens, swap in the teacher's top-1 token and let the 0.6B continue greedily.
              flip = the answer becomes correct.  -> consequential-disagreement labels (gate G4).
Stage hidden (HF, GPU 1, runs in parallel): student hidden states at layers LAYERS for selected tokens,
              plus exact entropy / max-prob. The feature for "act at token p" is the state that PRODUCES
              token p's logits (sequence index len(prompt)+p-1), so a gate can fire before p is chosen.
              Train tokens: split-A rollouts, all disagreement tokens + 3x random others.
              Eval tokens:  split-B greedy rollouts, every token (unbiased).
Stage train  (GPU 0): probes per (target, layer, arch); baselines entropy / 1-maxprob / random;
              outcome probe (G2); consequential probe (G4). Model selection on a val slice of split A.

Labels per generated token p of a rollout:
  dis    : teacher top-1 != student token
  strong : teacher prob of the student's token < 0.1
  cf     : (only at counterfactual positions) swapping in teacher top-1 flips the outcome to correct
Outputs: /kaggle/working/probes/{results.json, meta.npz, cf.jsonl, *.pt}
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

MODE = "full"
STUDENT = "Qwen/Qwen3-0.6B"
OUT = os.environ.get("PROBES_OUT", "/kaggle/working/probes")
TMP = os.environ.get("PROBES_TMP", "/tmp/feats")
IN_ROOT = os.environ.get("PROBES_IN", "/kaggle/input")  # local testing overrides these three
LAYERS = [12, 20, 28]  # Qwen3-0.6B has 28 layers; hidden_states[L] = output of layer L
MAX_NEW = 768
STRONG_P = 0.1
CF_PER_ROLLOUT = 4
NEG_RATIO = 3
TRAIN_TOKEN_CAP = 600_000
LOW_ENT = 0.1  # nats


# ---------------------------------------------------------------- shared helpers
def load_in():
    p = sorted(glob.glob(f"{IN_ROOT}/**/student.jsonl", recursive=True))[0]
    d = os.path.dirname(p)
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    return rows, np.load(f"{d}/student_lp.npz"), np.load(f"{d}/teacher_lp.npz")


def token_labels(rows, s, t):
    off = s["offsets"]
    tok = np.concatenate([np.array(r["gen_ids"], np.int64) for r in rows])
    t_top1 = t["top_ids"][:, 0].astype(np.int64)
    y_dis = t_top1 != tok
    y_strong = t["tok_lp"].astype(np.float32) < np.log(STRONG_P)
    return off, tok, t_top1, y_dis, y_strong


def cf_positions(rows, off, y_strong):
    out = []
    for i, r in enumerate(rows):
        if r["sample"] != "greedy" or r["correct"]:
            continue
        idx = np.nonzero(y_strong[off[i]:off[i + 1]])[0][:CF_PER_ROLLOUT]
        out += [(i, int(p)) for p in idx]
    return out


def grade(gold, text):
    from math_verify import parse, verify

    try:
        p = parse(text)
        return bool(p) and bool(verify(parse("$" + gold + "$"), p))
    except Exception:
        return False


def is_val(qid):  # 10% of split-A problems for model selection
    return int(hashlib.sha1(qid.encode()).hexdigest(), 16) % 10 == 0


# ---------------------------------------------------------------- stage cf
def stage_cf():
    from vllm import LLM, SamplingParams

    rows, s, t = load_in()
    off, tok, t_top1, y_dis, y_strong = token_labels(rows, s, t)
    cps = cf_positions(rows, off, y_strong)
    print(f"counterfactual positions: {len(cps)}", flush=True)
    llm = LLM(model=STUDENT, dtype="half", max_model_len=2048, gpu_memory_utilization=0.85, seed=0,
              enforce_eager=MODE == "smoke")
    tk = llm.get_tokenizer()
    prompts, params = [], []
    for i, p in cps:
        r = rows[i]
        prompts.append({"prompt_token_ids": r["prompt_ids"] + r["gen_ids"][:p] + [int(t_top1[off[i] + p])]})
        params.append(SamplingParams(temperature=0.0, max_tokens=max(16, MAX_NEW - p)))
    outs = llm.generate(prompts, params) if prompts else []
    with open(f"{OUT}/cf.jsonl", "w") as f:
        for (i, p), o in zip(cps, outs):
            r = rows[i]
            text = tk.decode(r["gen_ids"][:p] + [int(t_top1[off[i] + p])]) + o.outputs[0].text
            f.write(json.dumps({"row": i, "pos": p, "flip": grade(r["answer"], text),
                                "split": r["split"]}) + "\n")


# ---------------------------------------------------------------- stage hidden
def stage_hidden():
    import torch
    from transformers import AutoModelForCausalLM

    rows, s, t = load_in()
    off, tok, t_top1, y_dis, y_strong = token_labels(rows, s, t)
    cps = cf_positions(rows, off, y_strong)
    cf_set = {(i, p) for i, p in cps}
    rng = np.random.default_rng(0)

    sel = {}
    for i, r in enumerate(rows):
        n = int(off[i + 1] - off[i])
        if n == 0:
            continue
        if r["split"] == "B":
            if r["sample"] == "greedy":
                sel[i] = np.arange(n)
            continue
        pos = np.nonzero(y_strong[off[i]:off[i + 1]] | y_dis[off[i]:off[i + 1]])[0]
        k = min(n, max(8, NEG_RATIO * len(pos)))
        sel[i] = np.unique(np.concatenate([pos, rng.choice(n, size=k, replace=False)]))
    train_rows = [i for i in sel if rows[i]["split"] == "A"]
    rng.shuffle(train_rows)
    total, keep = 0, set()
    for i in train_rows:
        if total + len(sel[i]) > TRAIN_TOKEN_CAP:
            continue
        total += len(sel[i])
        keep.add(i)
    sel = {i: v for i, v in sel.items() if rows[i]["split"] == "B" or i in keep}
    N = sum(len(v) for v in sel.values())
    print(f"selected tokens: {N} (train {total})", flush=True)

    os.makedirs(TMP, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float16).cuda().eval()
    hid = model.config.hidden_size  # 1024 for Qwen3-0.6B, 2048 for Qwen3-1.7B
    feats = {L: np.lib.format.open_memmap(f"{TMP}/L{L}.npy", mode="w+", dtype=np.float16, shape=(N, hid))
             for L in LAYERS}
    meta = {k: np.zeros(N, dt) for k, dt in [("row", np.int32), ("pos", np.int32), ("entropy", np.float32),
                                             ("maxprob", np.float32), ("dis", bool), ("strong", bool),
                                             ("eval", bool), ("val", bool), ("wrong", bool), ("cfpos", bool),
                                             ("t_top1", np.int32)]}

    order = sorted(sel, key=lambda i: len(rows[i]["prompt_ids"]) + len(rows[i]["gen_ids"]))
    BS, cur, t0 = 16, 0, time.time()
    for b in range(0, len(order), BS):
        batch = order[b:b + BS]
        seqs = [rows[i]["prompt_ids"] + rows[i]["gen_ids"] for i in batch]
        T = max(len(x) for x in seqs)
        ids = torch.zeros(len(seqs), T, dtype=torch.long)
        att = torch.zeros(len(seqs), T, dtype=torch.long)
        for j, x in enumerate(seqs):
            ids[j, :len(x)] = torch.tensor(x)
            att[j, :len(x)] = 1
        with torch.no_grad():  # base model only: full-vocab logits for every position would not fit on a T4
            out = model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True)
        for j, i in enumerate(batch):
            r = rows[i]
            ps = sel[i]
            idx = torch.tensor(len(r["prompt_ids"]) + ps - 1, device="cuda")
            with torch.no_grad():
                lg = model.lm_head(out.last_hidden_state[j, idx]).float()
            lp = torch.log_softmax(lg, -1)
            ent = -(lp.exp() * lp).sum(-1)
            n = len(ps)
            sl = slice(cur, cur + n)
            for L in LAYERS:
                feats[L][sl] = out.hidden_states[L][j, idx].cpu().numpy()
            g = off[i] + ps
            meta["row"][sl] = i
            meta["pos"][sl] = ps
            meta["entropy"][sl] = ent.cpu().numpy()
            meta["maxprob"][sl] = lp.max(-1).values.exp().cpu().numpy()
            meta["dis"][sl] = y_dis[g]
            meta["strong"][sl] = y_strong[g]
            meta["eval"][sl] = r["split"] == "B"
            meta["val"][sl] = r["split"] == "A" and is_val(r["id"])
            meta["wrong"][sl] = not r["correct"]
            meta["cfpos"][sl] = [(i, int(p)) in cf_set for p in ps]
            meta["t_top1"][sl] = t_top1[g]
            cur += n
        del out
        if b % (BS * 50) == 0:
            print(f"hidden {b}/{len(order)} rows, {time.time() - t0:.0f}s", flush=True)
    for L in LAYERS:
        feats[L].flush()
    np.savez_compressed(f"{OUT}/meta.npz", **meta)


# ---------------------------------------------------------------- stage train
def auroc(y, s):
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y, bool)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def at_budget(y, s, frac):
    k = max(1, int(round(frac * len(s))))
    top = np.argsort(-s)[:k]
    return {"precision": float(np.mean(y[top])), "recall": float(y[top].sum() / max(1, y.sum()))}


def report(y, s, ent):
    y = np.asarray(y, bool)
    low = ent < LOW_ENT
    top10 = np.argsort(-s)[:max(1, len(s) // 10)]
    return {"auroc": auroc(y, s), "auroc_lowent": auroc(y[low], s[low]) if low.any() else float("nan"),
            # of the confident (low-entropy) disagreements, what share lands in the gate's top 10%?
            "recall_lowent_pos@10%": float((y & low)[top10].sum() / max(1, (y & low).sum())),
            "@5%": at_budget(y, s, 0.05), "@10%": at_budget(y, s, 0.10), "pos_rate": float(y.mean())}


def train_probe(X, y, Xv, yv, arch, seed=0):
    import torch

    torch.manual_seed(seed)
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True) + 1e-4
    dev = "cuda"
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, dtype=torch.float32, device=dev)
    d = X.shape[1]
    net = (torch.nn.Linear(d, 1) if arch == "linear" else
           torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.GELU(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(256, 1))).to(dev)
    pw = torch.tensor(max(1.0, (1 - y.mean()) / max(y.mean(), 1e-6)), device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    n = len(Xt)
    for ep in range(4):
        perm = torch.randperm(n, device=dev)
        for k in range(0, n, 4096):
            b = perm[k:k + 4096]
            opt.zero_grad()
            lossf(net(Xt[b]).squeeze(-1), yt[b]).backward()
            opt.step()
    net.eval()

    def score(Z):
        with torch.no_grad():
            out = []
            for k in range(0, len(Z), 65536):
                z = torch.tensor((np.asarray(Z[k:k + 65536], np.float32) - mu) / sd, device=dev)
                out.append(net(z).squeeze(-1).float().cpu().numpy())
            return np.concatenate(out) if out else np.zeros(0)

    return net, mu, sd, score, auroc(yv, score(Xv))


MEM_LAYER = 20
MEM_DIM = 128


def build_memory(m, tr):
    """Exception memory (fix F3): student states at strong-disagreement tokens of TRAIN problems only,
    PCA-compressed, each paired with the teacher's preferred token. Used at test time by kNN vote."""
    import torch

    idx = np.nonzero(tr & m["strong"])[0]
    if len(idx) < MEM_DIM + 1:
        return {"entries": int(len(idx)), "skipped": True}
    X = np.load(f"{TMP}/L{MEM_LAYER}.npy", mmap_mode="r")
    Xs = torch.tensor(np.asarray(X[idx], np.float32), device="cuda")
    mean = Xs.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(Xs - mean, q=MEM_DIM, center=False)
    keys = ((Xs - mean) @ V).half().cpu()
    torch.save({"layer": MEM_LAYER, "mean": mean.cpu(), "proj": V.cpu(), "keys": keys,
                "t_top1": torch.tensor(m["t_top1"][idx].astype(np.int64))}, f"{OUT}/memory.pt")
    return {"entries": int(len(idx)), "layer": MEM_LAYER, "dim": MEM_DIM,
            "size_mb": round(keys.numel() * 2 / 2**20, 1)}


def stage_train():
    import torch

    m = dict(np.load(f"{OUT}/meta.npz"))
    cf = [json.loads(l) for l in open(f"{OUT}/cf.jsonl")] if os.path.exists(f"{OUT}/cf.jsonl") else []
    flip = {(c["row"], c["pos"]): c["flip"] for c in cf}
    m["cf"] = np.array([flip.get((int(r), int(p)), False) for r, p in zip(m["row"], m["pos"])])
    ev = m["eval"]
    tr = ~ev & ~m["val"]
    va = ~ev & m["val"]
    if va.sum() == 0 or tr.sum() == 0:  # smoke-size fallback
        va = ~ev
        tr = ~ev
    ent_e = m["entropy"][ev]
    res = {"counts": {"train": int(tr.sum()), "val": int(va.sum()), "eval": int(ev.sum()),
                      "cf_positions": len(cf), "cf_flips": int(sum(c["flip"] for c in cf))}}

    # premise checks on unbiased eval tokens
    res["premises"] = {
        "P3_dis_rate": float(m["dis"][ev].mean()), "P3_strong_rate": float(m["strong"][ev].mean()),
        "P1_strong_share_entropy<0.1": float((ent_e[m["strong"][ev]] < 0.1).mean()),
        "P1_strong_share_entropy<0.3": float((ent_e[m["strong"][ev]] < 0.3).mean()),
        "P1_dis_share_entropy<0.1": float((ent_e[m["dis"][ev]] < 0.1).mean()),
        "eval_token_share_entropy<0.1": float((ent_e < 0.1).mean()),
        "cf_flip_rate": float(np.mean([c["flip"] for c in cf])) if cf else float("nan"),
    }

    rng = np.random.default_rng(0)
    res["gates"] = {}
    for target in ("strong", "dis"):
        y_e = m[target][ev]
        res["gates"][target] = {
            "G0_random": report(y_e, rng.random(ev.sum()), ent_e),
            "G1_entropy": report(y_e, ent_e, ent_e),
            "G1_1-maxprob": report(y_e, 1 - m["maxprob"][ev], ent_e),
        }

    best = {}
    for target in ("strong", "dis", "wrong"):
        for L in LAYERS:
            X = np.load(f"{TMP}/L{L}.npy", mmap_mode="r")
            Xtr, Xva = np.asarray(X[tr], np.float32), np.asarray(X[va], np.float32)
            for arch in ("linear", "mlp"):
                net, mu, sd, score, val_auc = train_probe(Xtr, m[target][tr], Xva, m[target][va], arch)
                key = f"{target}/L{L}/{arch}"
                print(key, "val auroc", round(val_auc, 4), flush=True)
                if target not in best or val_auc > best[target][0]:
                    best[target] = (val_auc, key, score(X[ev]), (net.state_dict(), mu, sd, L, arch))
    for target, (val_auc, key, s_e, (sdict, mu, sd, L, arch)) in best.items():
        torch.save({"state_dict": sdict, "mu": mu, "sd": sd, "layer": L, "arch": arch, "val_auroc": val_auc},
                   f"{OUT}/probe_{target}.pt")
        name = {"strong": "G3_disagree_probe(strong)", "dis": "G3_disagree_probe(dis)",
                "wrong": "G2_outcome_probe"}[target]
        for tgt in ("strong", "dis"):
            res["gates"][tgt][name] = {**report(m[tgt][ev], s_e, ent_e), "selected": key}

    # G4 consequential probe: positives = flip positions; negatives = non-flip cf positions + agree tokens
    if m["cf"][~ev].sum() >= 5:
        neg = (~m["dis"]) | (m["cfpos"] & ~m["cf"])
        mask_tr = tr & (m["cf"] | neg)
        mask_va = va & (m["cf"] | neg)
        if mask_va.sum() == 0:
            mask_va = mask_tr
        best4 = None
        for L in LAYERS:
            X = np.load(f"{TMP}/L{L}.npy", mmap_mode="r")
            net, mu, sd, score, val_auc = train_probe(np.asarray(X[mask_tr], np.float32), m["cf"][mask_tr],
                                                      np.asarray(X[mask_va], np.float32), m["cf"][mask_va], "mlp")
            if best4 is None or val_auc > best4[0]:
                best4 = (val_auc, L, score(X[ev]), net.state_dict(), mu, sd)
        val_auc, L, s_e, sdict, mu, sd = best4
        torch.save({"state_dict": sdict, "mu": mu, "sd": sd, "layer": L, "arch": "mlp", "val_auroc": val_auc},
                   f"{OUT}/probe_cf.pt")
        for tgt in ("strong", "dis"):
            res["gates"][tgt]["G4_consequential_probe"] = {**report(m[tgt][ev], s_e, ent_e),
                                                           "selected": f"cf/L{L}/mlp"}
        wr = m["wrong"][ev]
        if m["cf"][ev].sum() > 0:  # finding flip tokens inside wrong held-out rollouts
            res["gates"]["cf_in_wrong_rollouts"] = {
                "G1_entropy": report(m["cf"][ev][wr], ent_e[wr], ent_e[wr]),
                "G3_disagree_probe(strong)": report(m["cf"][ev][wr], best["strong"][2][wr], ent_e[wr]),
                "G4_consequential_probe": report(m["cf"][ev][wr], s_e[wr], ent_e[wr]),
            }
    res["memory"] = build_memory(m, tr)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


# ---------------------------------------------------------------- driver
def run_stage(stage, gpus):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, TOKENIZERS_PARALLELISM="false")
    log = open(f"{OUT}/{stage}.log", "w")
    return subprocess.Popen([sys.executable, os.path.abspath(sys.argv[0]), "--stage", stage],
                            env=env, stdout=log, stderr=subprocess.STDOUT)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    subprocess.run("nvidia-smi", shell=True)
    subprocess.run(f"{sys.executable} -m pip install -q vllm 'math-verify[antlr4_13_2]' 2>&1 | tail -5",
                   shell=True)
    status = {}
    procs = {"cf": run_stage("cf", "0"), "hidden": run_stage("hidden", "1")}
    for k, p in procs.items():
        status[k] = p.wait()
        print(k, "rc", status[k], f"{time.time() - t0:.0f}s", flush=True)
    if status["hidden"] == 0:
        status["train"] = run_stage("train", "0").wait()
    for k, rc in status.items():
        if rc != 0:
            subprocess.run(f"tail -40 {OUT}/{k}.log", shell=True)
    json.dump({"mode": MODE, "status": status, "wall_s": round(time.time() - t0, 1)},
              open(f"{OUT}/run.json", "w"), indent=2)
    if os.path.exists(f"{OUT}/results.json"):
        print(open(f"{OUT}/results.json").read())


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--stage":
        {"cf": stage_cf, "hidden": stage_hidden, "train": stage_train}[sys.argv[2]]()
    else:
        main()
