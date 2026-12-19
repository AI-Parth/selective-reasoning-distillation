"""12: per-token confidence of the saved self-consistency samples (no new generation).

For each distilled student (c0mix_r32_e3 from 09_d1mix, c0_r32_e3 from 07_d1) re-reads its 16 saved samples per test
problem and runs one teacher-forced forward pass of the same student over prompt + sample. Saved per generated token:
  lp    log-prob of the sampled token (T=1)
  conf  DeepConf-style token confidence = -mean of the top-20 log-probs
  ent   full-vocabulary entropy
The offline analysis (analysis/offline_conf.py) uses these to test confidence-weighted voting, confidence-based
early abort of samples, and confidence-aware adaptive stopping.

Inputs: dataset parthasati/small-model-students (students_lib.py, <name>/adapter.pt);
        kernel outputs parthasati/small-model-d1mix and parthasati/small-model-d1 (base_test.json, sc_samples.json).
One student per GPU, in parallel. Output /kaggle/working/conf/<adapter>.npz + <adapter>.json
"""
import glob
import json
import os
import subprocess
import sys
import time

JOBS = {"c0mix_r32_e3": "d1mix", "c0_r32_e3": "d1"}  # adapter -> run dir holding base_test.json / sc_samples.json
SRC = os.environ.get("CS_SRC", "/kaggle/input")
OUT = os.environ.get("CS_OUT", "/kaggle/working/conf")
TMP = os.environ.get("CS_TMP", "/kaggle/tmp/merged")
LIMIT = int(os.environ.get("CS_LIMIT", "0"))  # smoke: first N problems
TOPK = 20
TOK_BUDGET = int(os.environ.get("CS_TOK_BUDGET", "12000"))  # padded tokens per forward batch
CHUNK = 2048  # generated positions per lm_head chunk


def find(pattern, must_contain=""):
    hits = [h for h in glob.glob(f"{SRC}/**/{pattern}", recursive=True) if must_contain in h.replace("\\", "/")]
    assert hits, f"{pattern} ({must_contain}) not found under {SRC}"
    return hits[0]


def merge(adapter, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = os.path.dirname(find("students_lib.py"))
    sys.path.insert(0, src)
    import students_lib as SL
    aps = [p for p in glob.glob(f"{src}/**/adapter.pt", recursive=True)
           if os.path.basename(os.path.dirname(p)) == adapter]
    assert aps, f"adapter {adapter} not found"
    ad = torch.load(aps[0], map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32)
    SL.build(model, ad["arch"], ad["rank"], ad["alpha"])
    res = model.load_state_dict(ad["state"], strict=False)
    assert not res.unexpected_keys, res.unexpected_keys[:5]
    sd = SL.merge_to_plain(model)
    plain = AutoModelForCausalLM.from_config(model.config, dtype=torch.float32)
    res = plain.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys[:5]
    assert all(k.startswith("lm_head") for k in res.missing_keys), res.missing_keys[:5]
    plain.tie_weights()
    dt = torch.float16 if device.startswith("cuda") else torch.float32
    return plain.to(dt).to(device).eval(), AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")


def score(adapter):
    import numpy as np
    import torch
    device = os.environ.get("CS_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
    run = JOBS[adapter]
    base = json.load(open(find("base_test.json", f"/{run}/"), encoding="utf-8"))
    sc = {s["id"]: s for s in json.load(open(find("sc_samples.json", f"/{run}/"), encoding="utf-8"))}
    if LIMIT:
        base = base[:LIMIT]
    model, tok = merge(adapter, device)
    print(f"[{adapter}] merged on {device}; {len(base)} problems", flush=True)

    seqs = []  # (problem idx, sample idx, prompt ids, gen ids)
    mism = 0
    diffs = {}
    for i, r in enumerate(base):
        s = sc[r["id"]]
        for j, (text, ntok) in enumerate(zip(s["texts"], s["ntok"])):
            g = tok.encode(text, add_special_tokens=False)
            mism += len(g) != ntok
            diffs[ntok - len(g)] = diffs.get(ntok - len(g), 0) + 1
            seqs.append((i, j, r["prompt_ids"], g))
    print(f"[{adapter}] {len(seqs)} samples; retokenized length != vLLM ntok for {mism}; ntok-len hist {sorted(diffs.items())[:8]}", flush=True)

    W = model.lm_head.weight
    res = {}
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k][2]) + len(seqs[k][3]))
    t0, done, b = time.time(), 0, 0
    while b < len(order):
        L = len(seqs[order[b]][2]) + len(seqs[order[b]][3])
        e = b + 1
        while e < len(order):
            L2 = len(seqs[order[e]][2]) + len(seqs[order[e]][3])
            if L2 * (e - b + 1) > TOK_BUDGET:
                break
            e += 1
        batch = [seqs[k] for k in order[b:e]]
        T = max(len(p) + len(g) for _, _, p, g in batch)
        ids = torch.full((len(batch), T), tok.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for r_, (_, _, p, g) in enumerate(batch):
            x = p + g
            ids[r_, :len(x)] = torch.tensor(x)
            att[r_, :len(x)] = 1
        with torch.no_grad():
            h = model.model(input_ids=ids.to(device), attention_mask=att.to(device)).last_hidden_state
            # positions predicting generated tokens: for gen token k (abs pos P+k), predictor is P+k-1
            rows, cols, tgt, owner = [], [], [], []
            for r_, (_, _, p, g) in enumerate(batch):
                P = len(p)
                rows += [r_] * len(g)
                cols += list(range(P - 1, P - 1 + len(g)))
                tgt += g
                owner.append(len(g))
            hs = h[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]
            tgt = torch.tensor(tgt, device=device)
            lp_all, conf_all, ent_all = [], [], []
            for c in range(0, hs.shape[0], CHUNK):
                logits = (hs[c:c + CHUNK] @ W.T).float()
                logp = torch.log_softmax(logits, -1)
                lp_all.append(logp.gather(1, tgt[c:c + CHUNK, None])[:, 0])
                conf_all.append(-logp.topk(TOPK, -1).values.mean(-1))
                ent_all.append(-(logp.exp() * logp).sum(-1))
            lp = torch.cat(lp_all).cpu().numpy()
            cf = torch.cat(conf_all).cpu().numpy()
            en = torch.cat(ent_all).cpu().numpy()
        o = 0
        for (i, j, _, g), n in zip(batch, owner):
            res[(i, j)] = (lp[o:o + n], cf[o:o + n], en[o:o + n])
            o += n
        done += len(batch)
        b = e
        if done % 2000 < len(batch):
            print(f"[{adapter}] {done}/{len(seqs)} {time.time() - t0:.0f}s", flush=True)

    keys = sorted(res)
    lens = np.array([len(res[k][0]) for k in keys], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens)])
    cat = lambda m: np.concatenate([res[k][m] for k in keys]).astype(np.float16) if keys else np.zeros(0, np.float16)
    np.savez_compressed(f"{OUT}/{adapter}.npz", lp=cat(0), conf=cat(1), ent=cat(2), off=off,
                        prob=np.array([k[0] for k in keys]), samp=np.array([k[1] for k in keys]))
    json.dump({"adapter": adapter, "ids": [r["id"] for r in base], "n_samples": len(keys), "retok_mismatch": mism, "retok_diff_hist": {str(k): v for k, v in diffs.items()},
               "topk": TOPK, "wall_s": round(time.time() - t0, 1)}, open(f"{OUT}/{adapter}.json", "w"))
    print(f"[{adapter}] done in {time.time() - t0:.0f}s", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    t0 = time.time()
    procs = {}
    for g, adapter in enumerate(JOBS):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), TOKENIZERS_PARALLELISM="false")
        log = open(f"{OUT}/{adapter}.log", "w")
        procs[adapter] = subprocess.Popen([sys.executable, os.path.abspath(sys.argv[0]), "--score", adapter],
                                          env=env, stdout=log, stderr=subprocess.STDOUT)
    status = {a: p.wait() for a, p in procs.items()}
    for a, rc in status.items():
        print(a, "rc", rc, flush=True)
        subprocess.run(f"tail -15 {OUT}/{a}.log", shell=True)
    json.dump({"status": status, "wall_s": round(time.time() - t0, 1)}, open(f"{OUT}/run.json", "w"))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--score":
        score(sys.argv[2])
    else:
        main()
