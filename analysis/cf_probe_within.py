"""R1 control: do hidden-state probes tell WHICH tested disagreement flips the answer, beyond entropy/position?
Scores only the counterfactual candidate positions (first <=4 strong disagreements of wrong rollouts), where
cheap signals give AUROC ~0.5. Recomputes hidden states on CPU (fp32) for those rollouts.
Usage: python analysis/cf_probe_within.py results/scoring/rollouts results/probes/probes [cpu|cuda:0]"""
import json
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM

roll, pdir = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
rows = [json.loads(l) for l in open(f"{roll}/student.jsonl", encoding="utf-8")]
cf = [json.loads(l) for l in open(f"{pdir}/cf.jsonl")]
probes = {k: torch.load(f"{pdir}/probe_{k}.pt", map_location="cpu", weights_only=False)
          for k in ("cf", "strong", "dis", "wrong")}


def net_of(p):
    d = p["mu"].shape[1]
    net = (torch.nn.Linear(d, 1) if p["arch"] == "linear" else
           torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 1)))
    net.load_state_dict(p["state_dict"])
    return net.eval()


nets = {k: net_of(p) for k, p in probes.items()}
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).to(dev).eval()
by_row = {}
for c in cf:
    by_row.setdefault(c["row"], []).append(c)
res = {}
for split in ("B", "A"):
    ys, sc, ent = [], {k: [] for k in nets}, []
    items = [(r, cs) for r, cs in by_row.items() if rows[r]["split"] == split]
    if split == "A":
        items = items[:600]  # a sample is enough for the train-side sanity check
    for n_done, (r, cs) in enumerate(items):
        R = rows[r]
        ids = torch.tensor([R["prompt_ids"] + R["gen_ids"]], device=dev)
        with torch.no_grad():
            out = model.model(input_ids=ids, output_hidden_states=True)
            idx = torch.tensor([len(R["prompt_ids"]) + c["pos"] - 1 for c in cs], device=dev)
            lp = torch.log_softmax(model.lm_head(out.last_hidden_state[0, idx]).float(), -1)
            ent += (-(lp.exp() * lp).sum(-1)).cpu().tolist()
            for k, p in probes.items():
                h = out.hidden_states[p["layer"]][0, idx].float().cpu().numpy()
                z = torch.tensor((h - p["mu"]) / p["sd"], dtype=torch.float32)
                sc[k] += nets[k](z).squeeze(-1).tolist()
        ys += [bool(c["flip"]) for c in cs]
        if n_done % 100 == 0:
            print(split, n_done, len(items), flush=True)
    y = np.array(ys)
    res[split] = {"n": int(len(y)), "flip_rate": float(y.mean()), "auroc_entropy": float(roc_auc_score(y, ent)),
                  **{f"auroc_probe_{k}": float(roc_auc_score(y, v)) for k, v in sc.items()}}
    print(split, res[split], flush=True)
json.dump(res, open(f"{pdir}/cf_probe_within.json", "w"), indent=1)
