"""Day 3b (05b): new gates and fixes on top of 05's saved rollouts (no s0/teacher stages; reads 05's output).
Adds: G5 entropy x position gate (logistic regression fitted on 04 labels, no hidden states); F4 latent steering
(one gradient step on the layer-28 state against the G3s probe, re-rank the top-3); F3 with a distance radius;
N3 branch merging (a fork whose branches emit the same numbers is cosmetic: keep the original, no regeneration).

Original 05 docstring:
Day 3: Gate x Fix branching on GSM8K test + MATH-500 L1-3 (the paper's main result R2).

Teacher-free at test time: the student (Qwen3-0.6B) decodes; a gate decides WHERE to act; a fix decides WHAT to do.
Round-based: greedy decoding is deterministic, so "generate -> find first gate firing after the committed prefix ->
branch there -> regenerate from the chosen token" equals in-loop branching while keeping vLLM's speed.

Stage s0      (GPU 0, vLLM): base greedy rollouts (+ top-3 per token) for dev (300 GSM8K-train split-B problems,
              used only to set gate thresholds) and both test sets; 16 sampled rollouts per test problem for
              self-consistency curves.
Stage teacher (GPUs 0+1, 8B): scores the base greedy test rollouts once -> oracle gate G* (round 1 only).
Stage main    (vLLM on GPU 0, HF student + probes on GPU 1): calibrate thresholds on dev, run all configs.

Gates: G0 random, G1 entropy, G2 outcome probe, G3s/G3d disagreement probes (strong/dis labels),
       G4 consequential probe, Gstar oracle teacher disagreement.
Fixes: F2 top-3 micro-branching (H=16 tokens, choose by selector, commit, regenerate), up to R rounds.
       F1 sample-vote: K samples from the gated prefix, majority vote with the original.
Selectors for F2: probe (mean G3s score on the branch; lower = less predicted disagreement), student_lp,
       second (always take the 2nd-ranked token: tests whether selection matters).
Cost: generated tokens (base + branch + regenerated). Gate scores come from hidden states a real decoder
already computes; the HF re-forward here is an implementation shortcut and is not counted.
"""
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter

import numpy as np

MODE = "full"
STUDENT = "Qwen/Qwen3-0.6B"
TEACHER = "Qwen/Qwen3-8B"
OUT = os.environ.get("BRANCH_OUT", "/kaggle/working/branch")
IN_ROOT = os.environ.get("BRANCH_IN", "/kaggle/input")
INSTR = "\n\nSolve the problem step by step. Put the final answer in \\boxed{}."
MAX_NEW = int(os.environ.get("BRANCH_MAX_NEW", 1024))
H = 16          # micro-horizon length
N_SC = int(os.environ.get("BRANCH_N_SC", 16))  # self-consistency samples per problem
STRONG_P = 0.1
SMOKE_N = int(os.environ.get("BRANCH_SMOKE_N", 12))
# G5: logistic regression on (entropy, maxprob, log1p(pos), entropy*log1p(pos)), fitted on 04 split-A cf labels
G5 = {"mu": [0.2152019888162613, 0.9294256567955017, 4.654968738555908, 0.9525922536849976],
      "sd": [0.38199812173843384, 0.1398351788520813, 1.025599479675293, 1.7938438653945923],
      "coef": [1.8917310237884521, -0.517583966255188, -0.805199146270752, -1.3390681743621826],
      "intercept": -1.8660746812820435}
NUM_RE = __import__("re").compile(r"-?\d+(?:\.\d+)?")


# ---------------------------------------------------------------- data
def split_of(qid):
    return "A" if int(hashlib.md5(qid.encode()).hexdigest(), 16) % 4 else "B"


def load_sets():
    from datasets import load_dataset

    tr = load_dataset("openai/gsm8k", "main", split="train")
    dev = [{"ds": "dev", "id": f"gsm8k-train-{i}", "question": r["question"],
            "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
           for i, r in enumerate(tr) if split_of(f"gsm8k-train-{i}") == "B"][:300]
    te = load_dataset("openai/gsm8k", "main", split="test")
    gsm = [{"ds": "gsm8k", "id": f"gsm8k-{i}", "question": r["question"],
            "answer": r["answer"].split("####")[-1].strip().replace(",", "")} for i, r in enumerate(te)]
    m = load_dataset("HuggingFaceH4/MATH-500", split="test")
    mth = [{"ds": "math500_l1-3", "id": r["unique_id"], "question": r["problem"], "answer": r["answer"]}
           for r in m if int(r["level"]) <= 3]
    if MODE == "smoke":
        dev, gsm, mth = dev[:SMOKE_N], gsm[:SMOKE_N], mth[:SMOKE_N]
    return dev, gsm + mth


# math_verify's timeouts use signals on Linux (fine on Kaggle) but multiprocessing on Windows (breaks).
_NO_TO = os.environ.get("MV_NO_TIMEOUT") == "1"
_PKW = {"parsing_timeout": None} if _NO_TO else {}
_VKW = {"timeout_seconds": None} if _NO_TO else {}


def grade(gold, text):
    from math_verify import parse, verify

    try:
        p = parse(text, **_PKW)
        return bool(p) and bool(verify(parse("$" + gold + "$", **_PKW), p, **_VKW))
    except Exception:
        return False


def extract(text):
    """Canonical answer string for majority voting."""
    from math_verify import parse

    try:
        p = parse(text, **_PKW)
        return str(p[-1]) if p else None
    except Exception:
        return None


def vote(texts):
    ans = [a for a in (extract(t) for t in texts) if a is not None]
    if not ans:
        return texts[0]
    win = Counter(ans).most_common(1)[0][0]
    return next(t for t in texts if extract(t) == win)


def chat_ids(tok, q):
    text = tok.apply_chat_template([{"role": "user", "content": q + INSTR}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return tok.encode(text, add_special_tokens=False)


def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def jload(path):
    return json.load(open(path, encoding="utf-8"))


# ---------------------------------------------------------------- vLLM helpers
def top3_of(lp_list):
    out = []
    for d in lp_list:
        items = sorted(d.items(), key=lambda kv: kv[1].rank)[:3]
        out.append([[t, float(v.logprob)] for t, v in items])
    return out


def gen_greedy(llm, prompts, prefixes, max_left):
    """prompts/prefixes: token-id lists. Returns (gen_ids, top3, text) continuing after prefix."""
    from vllm import SamplingParams

    reqs = [{"prompt_token_ids": p + x} for p, x in zip(prompts, prefixes)]
    sps = [SamplingParams(temperature=0.0, max_tokens=max(1, m), logprobs=3) for m in max_left]
    outs = llm.generate(reqs, sps, use_tqdm=False)
    return [(list(o.outputs[0].token_ids), top3_of(o.outputs[0].logprobs), o.outputs[0].cumulative_logprob)
            for o in outs]


# ---------------------------------------------------------------- stage s0
def stage_s0():
    from vllm import LLM, SamplingParams

    dev, test = load_sets()
    llm = LLM(model=STUDENT, dtype="half", max_model_len=2048, gpu_memory_utilization=0.85, seed=0,
              max_logprobs=3, enforce_eager=MODE == "smoke")
    tok = llm.get_tokenizer()
    for name, probs in (("dev", dev), ("test", test)):
        prompts = [chat_ids(tok, p["question"]) for p in probs]
        res = gen_greedy(llm, prompts, [[]] * len(probs), [MAX_NEW] * len(probs))
        rows = []
        for p, pr, (g, t3, _) in zip(probs, prompts, res):
            text = tok.decode(g, skip_special_tokens=True)
            rows.append({**p, "prompt_ids": pr, "gen": g, "top3": t3, "text": text,
                         "correct": grade(p["answer"], text)})
        jdump(rows, f"{OUT}/base_{name}.json")
        print(name, "greedy acc", np.mean([r["correct"] for r in rows]), flush=True)
    prompts = [chat_ids(tok, p["question"]) for p in test]
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts],
                        SamplingParams(n=N_SC, temperature=0.7, top_p=0.95, max_tokens=MAX_NEW, seed=3),
                        use_tqdm=False)
    sc = [{"id": p["id"], "texts": [c.text for c in o.outputs], "ntok": [len(c.token_ids) for c in o.outputs]}
          for p, o in zip(test, outs)]
    jdump(sc, f"{OUT}/sc_samples.json")


# ---------------------------------------------------------------- stage teacher
def stage_teacher():
    from vllm import LLM, SamplingParams

    rows = jload(f"{OUT}/base_test.json")
    llm = LLM(model=TEACHER, dtype="half", tensor_parallel_size=2, max_model_len=2048, gpu_memory_utilization=0.9,
              seed=0, max_logprobs=1, enforce_eager=MODE == "smoke")
    outs = llm.generate([{"prompt_token_ids": r["prompt_ids"] + r["gen"]} for r in rows],
                        SamplingParams(max_tokens=1, prompt_logprobs=1), use_tqdm=False)
    oracle = {}
    for r, o in zip(rows, outs):
        L = len(r["prompt_ids"])
        lps = [o.prompt_logprobs[L + k][t].logprob for k, t in enumerate(r["gen"])]
        oracle[r["id"]] = [float(x) for x in lps]
    jdump(oracle, f"{OUT}/teacher_lp_test.json")


# ---------------------------------------------------------------- gate scorer (HF + probes)
class Scorer:
    def __init__(self, probe_dir, device):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch, self.dev = torch, device
        self.model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float16 if str(device).startswith("cuda") else torch.float32).to(device).eval()
        self.probes = {}
        for name, fn in (("G2", "probe_wrong.pt"), ("G3s", "probe_strong.pt"), ("G3d", "probe_dis.pt"),
                         ("G4", "probe_cf.pt")):
            path = os.path.join(probe_dir, fn)
            if not os.path.exists(path):
                print("missing probe", path, flush=True)
                continue
            ck = torch.load(path, map_location=device, weights_only=False)
            d = ck["mu"].shape[1]
            net = (torch.nn.Linear(d, 1) if ck["arch"] == "linear" else
                   torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.GELU(), torch.nn.Dropout(0.1),
                                       torch.nn.Linear(256, 1)))
            net.load_state_dict(ck["state_dict"])
            net.to(device).eval()
            self.probes[name] = (ck["layer"], net, torch.tensor(ck["mu"], device=device, dtype=torch.float32),
                                 torch.tensor(ck["sd"], device=device, dtype=torch.float32))

    def score(self, prompts, gens, bs=16):
        """-> list of dicts {gate: np.array(len(gen))}; score at p uses the state that produces token p."""
        torch = self.torch
        order = sorted(range(len(gens)), key=lambda i: len(prompts[i]) + len(gens[i]))
        res = [None] * len(gens)
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            seqs = [prompts[i] + gens[i] for i in idx]
            T = max(len(s) for s in seqs)
            ids = torch.zeros(len(seqs), T, dtype=torch.long)
            att = torch.zeros(len(seqs), T, dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            with torch.no_grad():
                # base model only; logits computed just at generated positions (full logits won't fit a T4)
                out = self.model.model(input_ids=ids.to(self.dev), attention_mask=att.to(self.dev),
                                       output_hidden_states=True)
                for j, i in enumerate(idx):
                    n = len(gens[i])
                    if n == 0:
                        res[i] = {g: np.zeros(0) for g in ["G1", "G5"] + list(self.probes)}
                        continue
                    pos = torch.arange(n, device=self.dev) + len(prompts[i]) - 1
                    lp = torch.log_softmax(self.model.lm_head(out.last_hidden_state[j, pos]).float(), -1)
                    ent = (-(lp.exp() * lp).sum(-1)).cpu().numpy()
                    mxp = lp.max(-1).values.exp().cpu().numpy()
                    lpos = np.log1p(np.arange(n, dtype=np.float32))
                    X = (np.stack([ent, mxp, lpos, ent * lpos], 1) - np.array(G5["mu"])) / np.array(G5["sd"])
                    d = {"G1": ent, "G5": X @ np.array(G5["coef"]) + G5["intercept"]}
                    for g, (L, net, mu, sd) in self.probes.items():
                        h = (out.hidden_states[L][j, pos].float() - mu) / sd
                        d[g] = net(h).squeeze(-1).float().cpu().numpy()
                    res[i] = d
            del out
        return res

    def steer_choice(self, prompt, prefix, top3, alpha, gate="G3s"):
        """F4: one normalised gradient step on the final (post-norm) hidden state that LOWERS the disagreement
        probe's score, then re-rank the student's own top-3 with the steered logits. Teacher-free."""
        torch = self.torch
        L, net, mu, sd = self.probes[gate]
        assert L == self.model.config.num_hidden_layers, "steering implemented for the last-layer probe only"
        ids = torch.tensor([prompt + prefix], device=self.dev)
        with torch.no_grad():
            h = self.model.model(input_ids=ids).last_hidden_state[0, -1].float()
        h = h.detach().requires_grad_(True)
        with torch.enable_grad():
            score = net(((h - mu) / sd)[None]).sum()
            g, = torch.autograd.grad(score, h)
        h2 = (h - alpha * h.norm() * g / (g.norm() + 1e-8)).detach()
        with torch.no_grad():
            lg = self.model.lm_head(h2.to(self.model.lm_head.weight.dtype)[None])[0].float()
        return max(top3, key=lambda c: float(lg[c[0]]))[0]

    def last_state(self, prompts, prefixes, layer, bs=16):
        """Hidden state at `layer` that produces the NEXT token after prompt+prefix (one vector per sequence)."""
        torch = self.torch
        out_vecs = [None] * len(prompts)
        for b in range(0, len(prompts), bs):
            seqs = [prompts[i] + prefixes[i] for i in range(b, min(b + bs, len(prompts)))]
            T = max(len(s) for s in seqs)
            ids = torch.zeros(len(seqs), T, dtype=torch.long)
            att = torch.zeros(len(seqs), T, dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            with torch.no_grad():
                hs = self.model.model(input_ids=ids.to(self.dev), attention_mask=att.to(self.dev),
                                      output_hidden_states=True).hidden_states[layer]
            for j, s in enumerate(seqs):
                out_vecs[b + j] = hs[j, len(s) - 1].float()
        return out_vecs


class Memory:
    """Exception memory (fix F3): kNN over student states at training-set strong disagreements; the neighbours'
    teacher tokens vote among the student's top-3 candidates. No teacher at test time."""

    def __init__(self, path, device, k=16, lam=1.0):
        import torch

        ck = torch.load(path, map_location=device, weights_only=False)
        self.layer, self.k, self.lam, self.torch = ck["layer"], k, lam, torch
        self.mean, self.proj = ck["mean"].to(device), ck["proj"].to(device)
        self.keys = ck["keys"].to(device).float()
        self.t_top1 = ck["t_top1"].tolist()

    def min_dist(self, h):
        z = (h[None] - self.mean) @ self.proj
        return float(self.torch.cdist(z, self.keys)[0].min())

    def choose(self, h, top3, radius=None):
        z = (h[None] - self.mean) @ self.proj
        d = self.torch.cdist(z, self.keys)[0]
        if radius is not None and float(d.min()) > radius:
            return top3[0][0]  # no stored exception nearby: keep the greedy token
        nn = d.topk(min(self.k, len(d)), largest=False).indices.tolist()
        votes = Counter(self.t_top1[i] for i in nn)
        best = max(top3, key=lambda c: c[1] + self.lam * np.log((votes.get(c[0], 0) + 0.5) / (len(nn) + 1.5)))
        return best[0]


# ---------------------------------------------------------------- stage main
def first_fire(scores, start, tau, rng_u=None, q=None):
    if rng_u is not None:  # random gate
        hits = np.nonzero(rng_u[start:] < q)[0]
    else:
        hits = np.nonzero(scores[start:] > tau)[0]
    return int(start + hits[0]) if len(hits) else None


def run_f2(llm, tok, scorer, base, gate, tau, q, rounds, selector, oracle=None, seed=0, radius=None, alpha=0.1,
           merge=False):
    """Top-3 micro-branching. Returns per-problem records."""
    st = [{"prompt": r["prompt_ids"], "gen": list(r["gen"]), "top3": list(r["top3"]), "start": 0,
           "extra": 0, "fired": 0, "done": False, "id": r["id"]} for r in base]
    rng = np.random.default_rng(seed)
    rand_u = {s["id"]: rng.random(MAX_NEW + 8) for s in st}
    for rd in range(rounds):
        live = [s for s in st if not s["done"]]
        if not live:
            break
        if gate in ("G0", "Gstar"):
            sc = [None] * len(live)
        else:
            sc = scorer.score([s["prompt"] for s in live], [s["gen"] for s in live])
        fire = []
        for s, d in zip(live, sc):
            if gate == "G0":
                p = first_fire(None, s["start"], None, rand_u[s["id"]][:len(s["gen"])], q)
            elif gate == "Gstar":
                lp = np.array(oracle[s["id"]]) if rd == 0 else None
                p = None if lp is None else first_fire(-lp, s["start"], -np.log(STRONG_P))
            else:
                p = first_fire(d[gate], s["start"], tau)
            if p is None or p >= len(s["top3"]) or len(s["top3"][p]) < 2:
                s["done"] = True
            else:
                fire.append((s, p))
        if not fire:
            break
        # candidates: student's top-3 at p (the greedy token is candidate 0)
        cands = [(s, p, c, clp) for s, p in fire for c, clp in s["top3"][p]]
        if selector == "knn":
            hs = scorer.last_state([s["prompt"] for s, p in fire], [s["gen"][:p] for s, p in fire],
                                   scorer.memory.layer)
            choice = {id(s): scorer.memory.choose(h, s["top3"][p], radius) for (s, p), h in zip(fire, hs)}
        elif selector == "steer":
            choice = {id(s): scorer.steer_choice(s["prompt"], s["gen"][:p], s["top3"][p], alpha) for s, p in fire}
        elif selector == "second":
            choice = {id(s): s["top3"][p][1][0] for s, p in fire}
        else:
            br = gen_greedy(llm, [s["prompt"] for s, _, _, _ in cands],
                            [s["gen"][:p] + [c] for s, p, c, _ in cands], [H] * len(cands))
            for (s, p, c, clp), (g, _, _) in zip(cands, br):
                if c != s["gen"][p]:  # the original token's continuation already exists: not extra
                    s["extra"] += len(g)
            if selector == "probe":
                bsc = scorer.score([s["prompt"] for s, _, _, _ in cands],
                                   [s["gen"][:p] + [c] + g for (s, p, c, _), (g, _, _) in zip(cands, br)])
                vals = [float(np.mean(d["G3s"][p + 1:])) if len(d["G3s"]) > p + 1 else 0.0
                        for (s, p, c, _), d in zip(cands, bsc)]
            else:  # student_lp: higher is better -> negate
                vals = [-(clp + (cl or 0.0)) for (s, p, c, clp), (g, _, cl) in zip(cands, br)]
            best = {}
            for (s, p, c, _), v in zip(cands, vals):
                if id(s) not in best or v < best[id(s)][0]:
                    best[id(s)] = (v, c)
            choice = {k: v[1] for k, v in best.items()}
            if merge:  # N3: same numbers in the chosen and the original branch -> cosmetic fork, keep original
                texts = {(id(s), c): tok.decode(g, skip_special_tokens=True)
                         for (s, p, c, _), (g, _, _) in zip(cands, br)}
                for s, p in fire:
                    c = choice[id(s)]
                    if c == s["gen"][p]:
                        continue
                    a_ = NUM_RE.findall(tok.decode([c], skip_special_tokens=True) + texts[(id(s), c)])
                    b_ = NUM_RE.findall(tok.decode([s["gen"][p]], skip_special_tokens=True)
                                        + texts[(id(s), s["gen"][p])])
                    if a_ and a_ == b_:
                        choice[id(s)] = s["gen"][p]
                        s["merged"] = s.get("merged", 0) + 1
        # commit the chosen token. If it is the original greedy token, a real decoder just continues the
        # existing rollout (greedy is deterministic), so nothing is regenerated or charged.
        for s, p in fire:
            s["fired"] += 1
            s["start"] = p + 1
        changed = [(s, p) for s, p in fire if choice[id(s)] != s["gen"][p]]
        regen = gen_greedy(llm, [s["prompt"] for s, _ in changed],
                           [s["gen"][:p] + [choice[id(s)]] for s, p in changed],
                           [MAX_NEW - p - 1 for s, p in changed]) if changed else []
        for (s, p), (g, t3, _) in zip(changed, regen):
            c = choice[id(s)]
            s["changed"] = s.get("changed", 0) + 1
            s["extra"] += len(g) + 1
            ctop = s["top3"][p]
            s["gen"] = s["gen"][:p] + [c] + g
            s["top3"] = s["top3"][:p] + [ctop] + t3
    return st


def run_f1(llm, tok, scorer, base, gate, tau, q, K, oracle=None, seed=0):
    from vllm import SamplingParams

    rng = np.random.default_rng(seed)
    sc = None if gate in ("G0", "Gstar") else scorer.score([r["prompt_ids"] for r in base], [r["gen"] for r in base])
    recs, reqs, owners = [], [], []
    for i, r in enumerate(base):
        if gate == "G0":
            p = first_fire(None, 0, None, rng.random(len(r["gen"])), q)
        elif gate == "Gstar":
            p = first_fire(-np.array(oracle[r["id"]]), 0, -np.log(STRONG_P))
        else:
            p = first_fire(sc[i][gate], 0, tau)
        recs.append({"id": r["id"], "p": p, "texts": [r["text"]], "extra": 0})
        if p is not None:
            reqs.append({"prompt_token_ids": r["prompt_ids"] + r["gen"][:p]})
            owners.append((i, p))
    if reqs:
        outs = llm.generate(reqs, [SamplingParams(n=K, temperature=0.7, top_p=0.95, max_tokens=MAX_NEW - p, seed=seed)
                                   for _, p in owners], use_tqdm=False)
        for (i, p), o in zip(owners, outs):
            pre = tok.decode(base[i]["gen"][:p], skip_special_tokens=True)
            recs[i]["texts"] += [pre + c.text for c in o.outputs]
            recs[i]["extra"] = sum(len(c.token_ids) for c in o.outputs)
    return recs


def run_f6(llm, tok, scorer, base, gate, tau, q, oracle=None, seed=0):
    """F6 (N11): CoT-decoding anchored at the first uncertain token. At the gate's first fire, force each of the
    student's other top-3 tokens, decode each greedily to the end, and majority-vote over the original + the forced
    branches (ties keep the original). Full-length branches, because the outcome of a fork is not decided locally."""
    from vllm import SamplingParams

    rng = np.random.default_rng(seed)
    sc = None if gate in ("G0", "Gstar") else scorer.score([r["prompt_ids"] for r in base], [r["gen"] for r in base])
    recs, reqs, owners = [], [], []
    for i, r in enumerate(base):
        if gate == "G0":
            p = first_fire(None, 0, None, rng.random(len(r["gen"])), q)
        elif gate == "Gstar":
            p = first_fire(-np.array(oracle[r["id"]]), 0, -np.log(STRONG_P))
        else:
            p = first_fire(sc[i][gate], 0, tau)
        recs.append({"id": r["id"], "p": p, "texts": [r["text"]], "extra": 0})
        if p is None or p >= len(r["top3"]):
            continue
        for c, _ in r["top3"][p]:
            if c != r["gen"][p]:
                reqs.append({"prompt_token_ids": r["prompt_ids"] + r["gen"][:p] + [c]})
                owners.append((i, p, c))
    if reqs:
        outs = llm.generate(reqs, [SamplingParams(temperature=0.0, max_tokens=max(16, MAX_NEW - p - 1))
                                   for _, p, _ in owners], use_tqdm=False)
        for (i, p, c), o in zip(owners, outs):
            pre = tok.decode(base[i]["gen"][:p] + [c], skip_special_tokens=True)
            recs[i]["texts"].append(pre + o.outputs[0].text)
            recs[i]["extra"] += len(o.outputs[0].token_ids)
    return recs


def summarize(base, finals, extras, fired, changed=None):
    out = {}
    for ds in sorted({r["ds"] for r in base}):
        idx = [i for i, r in enumerate(base) if r["ds"] == ds]
        out[ds] = {
            "acc": round(float(np.mean([grade(base[i]["answer"], finals[i]) for i in idx])), 4),
            "base_tokens": round(float(np.mean([len(base[i]["gen"]) for i in idx])), 1),
            "extra_tokens": round(float(np.mean([extras[i] for i in idx])), 1),
            "fire_rate": round(float(np.mean([fired[i] > 0 for i in idx])), 4),
            "changed_rate": round(float(np.mean([changed[i] > 0 for i in idx])), 4) if changed else None,
            "n": len(idx),
        }
    return out


def stage_main():
    from vllm import LLM

    probe_dir = os.path.dirname(sorted(glob.glob(f"{IN_ROOT}/**/probe_strong.pt", recursive=True))[0])
    base_dev, base = jload(f"{OUT}/base_dev.json"), jload(f"{OUT}/base_test.json")
    oracle = jload(f"{OUT}/teacher_lp_test.json") if os.path.exists(f"{OUT}/teacher_lp_test.json") else None
    llm = LLM(model=STUDENT, dtype="half", max_model_len=2048, gpu_memory_utilization=0.6, seed=0,
              max_logprobs=3, enforce_eager=MODE == "smoke")
    tok = llm.get_tokenizer()
    import torch

    scorer = Scorer(probe_dir, os.environ.get("BRANCH_SCORER_DEV") or ("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"))
    mem_path = os.path.join(probe_dir, "memory.pt")
    scorer.memory = Memory(mem_path, scorer.dev) if os.path.exists(mem_path) else None
    gates = ["G1", "G5"] + list(scorer.probes)

    # thresholds: per-gate quantiles of token scores on dev greedy rollouts (no labels used)
    dsc = scorer.score([r["prompt_ids"] for r in base_dev], [r["gen"] for r in base_dev])
    QS = [0.02, 0.05]
    tau = {g: {q: float(np.quantile(np.concatenate([d[g] for d in dsc]), 1 - q)) for q in QS} for g in gates}
    results = {"thresholds": tau, "configs": {}}
    results["configs"]["greedy"] = summarize(base, [r["text"] for r in base], [0] * len(base), [0] * len(base))

    sc = {s["id"]: s for s in jload(f"{OUT}/sc_samples.json")}
    for n in (2, 4, 8, 16):
        fin = [vote(sc[r["id"]]["texts"][:n]) for r in base]
        ext = [sum(sc[r["id"]]["ntok"][:n]) - len(r["gen"]) for r in base]
        results["configs"][f"SC_n{n}"] = summarize(base, fin, ext, [1] * len(base))

    def save():
        jdump(results, f"{OUT}/results.json")

    only = os.environ.get("FIXES_ONLY")  # optional regex: run only matching configs (smoke tests)

    def do_f2(name, gate, q, rounds, selector, **kw):
        if only and not re.search(only, name):
            return
        t0 = time.time()
        st = run_f2(llm, tok, scorer, base, gate, tau.get(gate, {}).get(q), q, rounds, selector, oracle, **kw)
        finals = [tok.decode(s["gen"], skip_special_tokens=True) for s in st]
        results["configs"][name] = {**summarize(base, finals, [s["extra"] for s in st], [s["fired"] for s in st],
                                                [s.get("changed", 0) for s in st]),
                                    "wall_s": round(time.time() - t0, 1),
                                    "merged_rate": round(float(np.mean([s.get("merged", 0) > 0 for s in st])), 4)}
        print(name, json.dumps(results["configs"][name]), flush=True)
        save()

    def do_f1(name, gate, q, K):
        if only and not re.search(only, name):
            return
        recs = run_f1(llm, tok, scorer, base, gate, tau.get(gate, {}).get(q), q, K, oracle)
        results["configs"][name] = summarize(base, [vote(r["texts"]) for r in recs], [r["extra"] for r in recs],
                                             [int(r["p"] is not None) for r in recs])
        print(name, json.dumps(results["configs"][name]), flush=True)
        save()

    # memory radius: median nearest-stored-state distance at dev positions where G1 fires (no labels used)
    radius = None
    if scorer.memory is not None:
        dev_fire = []
        for r, d in zip(base_dev, dsc):
            p = first_fire(d["G1"], 0, tau["G1"][0.05])
            if p is not None:
                dev_fire.append((r, p))
        hs = scorer.last_state([r["prompt_ids"] for r, _ in dev_fire], [r["gen"][:p] for r, p in dev_fire],
                               scorer.memory.layer)
        radius = float(np.median([scorer.memory.min_dist(h) for h in hs])) if hs else None
        results["memory_radius"] = radius
    # 1) G5 (entropy x position) as gate, both budgets, look-ahead probe selector; and student_lp for G1/G5
    for q in QS:
        do_f2(f"F2|G5|q{q}|R1|probe", "G5", q, 1, "probe")
    for g in ("G1", "G5"):
        do_f2(f"F2|{g}|q0.05|R1|student_lp", g, 0.05, 1, "student_lp")
    # 2) N3 branch merging on the look-ahead selector
    for g in ("G1", "G5"):
        do_f2(f"F2|{g}|q0.05|R1|probe|merge", g, 0.05, 1, "probe", merge=True)
    # 3) F4 latent steering (zero look-ahead tokens)
    if "G3s" in scorer.probes:
        for g in ("G1", "G5"):
            for a in (0.05, 0.15, 0.3):
                do_f2(f"F4|{g}|q0.05|R1|steer{a}", g, 0.05, 1, "steer", alpha=a)
    # 4) F3 exception memory with a distance radius
    if scorer.memory is not None:
        for g in ("G1", "G5"):
            do_f2(f"F3|{g}|q0.05|R1|knn_r", g, 0.05, 1, "knn", radius=radius)
            do_f2(f"F3|{g}|q0.05|R1|knn", g, 0.05, 1, "knn")
    # 5) more rounds and sample-vote for G5
    for R in (2, 4):
        do_f2(f"F2|G5|q0.05|R{R}|probe", "G5", 0.05, R, "probe")
    do_f1("F1|G5|q0.05|K4", "G5", 0.05, 4)
    # 6) F6 / N11: top-3 forced full-length branches from the first fire (G0 = random position control)
    for g in ("G5", "G1", "G0") + (("Gstar",) if oracle else ()):
        name = f"F6|{g}|q0.05|top3full"
        if only and not re.search(only, name):
            continue
        recs = run_f6(llm, tok, scorer, base, g, tau.get(g, {}).get(0.05), 0.05, oracle)
        results["configs"][name] = summarize(base, [vote(r["texts"]) for r in recs], [r["extra"] for r in recs],
                                             [int(r["p"] is not None) for r in recs])
        print(name, json.dumps(results["configs"][name]), flush=True)
        save()
    save()
    print(json.dumps(results, indent=2))


# ---------------------------------------------------------------- driver
def run(stage, gpus):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, TOKENIZERS_PARALLELISM="false")
    with open(f"{OUT}/{stage}.log", "w") as log:
        rc = subprocess.run([sys.executable, os.path.abspath(sys.argv[0]), "--stage", stage], env=env,
                            stdout=log, stderr=subprocess.STDOUT).returncode
    print(stage, "rc", rc, flush=True)
    if rc != 0:
        subprocess.run(f"tail -40 {OUT}/{stage}.log", shell=True)
    return rc


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    subprocess.run("nvidia-smi", shell=True)
    subprocess.run(f"{sys.executable} -m pip install -q vllm 'math-verify[antlr4_13_2]' 2>&1 | tail -5",
                   shell=True)
    import shutil
    need = ("base_dev.json", "base_test.json", "sc_samples.json", "teacher_lp_test.json")
    for fn in need:
        hits = sorted(glob.glob(f"{IN_ROOT}/**/{fn}", recursive=True))
        if hits:
            shutil.copy(hits[0], f"{OUT}/{fn}")
        print(fn, "<-", hits[:1], flush=True)
    status = {"main": run("main", "0,1")}
    jdump({"mode": MODE, "status": status, "wall_s": round(time.time() - t0, 1)}, f"{OUT}/run.json")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--stage":
        {"s0": stage_s0, "teacher": stage_teacher, "main": stage_main}[sys.argv[2]]()
    else:
        main()
