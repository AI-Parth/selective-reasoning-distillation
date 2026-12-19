import collections, json, re
from pathlib import Path
import numpy as np

root = Path(r"D:\Research\results\icml_v4")

print("=== C036 EXTERNAL GENERALIZATION (1,643 genuinely unseen items) ===")
runs = []
for sp in ("primary", "secondary"):
    runs += json.loads((root / "C036_external_gen" / sp / "c036_summary.json").read_text())["runs"]
dss = ["orca_math_500", "aqua_num_500", "aimo_amc", "gsm_plus_600"]
grp = collections.defaultdict(list)
for r in runs:
    fam = re.sub(r"_s[012]$", "", r["model"])
    grp[fam].append(r)

print(f"{'Policy':22s} | nS | {'Orca-500':11s} | {'AQuA-500':11s} | {'AIMO-43':11s} | {'GSM-Plus':11s} | Indep3")
print("-" * 92)
for fam, rs in grp.items():
    vals = {d: [r["by_ds"][d]["acc"] * 100 for r in rs] for d in dss}
    indep = float(np.mean([np.mean(vals[d]) for d in dss[:3]]))
    cells = []
    for d in dss:
        sd = float(np.std(vals[d], ddof=1)) if len(rs) > 1 else 0.0
        cells.append(f"{np.mean(vals[d]):5.2f}+-{sd:4.2f}")
    print(f"{fam:22s} | {len(rs):2d} | " + " | ".join(cells) + f" | {indep:5.2f}%")

print("\n=== C036 KEY 3-SEED DELTAS (pp, mean across seeds 0..2) ===")
def delta(a, b):
    ra = sorted(grp[a], key=lambda x: x["model"])
    rb = sorted(grp[b], key=lambda x: x["model"])
    parts = []
    for d in dss:
        diffs = [(x["by_ds"][d]["acc"] - y["by_ds"][d]["acc"]) * 100 for x, y in zip(ra, rb)]
        parts.append(f"{d[:4]}={np.mean(diffs):+5.2f} ({[round(z,2) for z in diffs]})")
    print(f"  {a} - {b}: " + " | ".join(parts))

for a, b in [
    ("c026_strong_8", "c026_strong_0"),
    ("c026_strong_16", "c026_strong_0"),
    ("wave58_notch", "wave58_retain"),
    ("wave58_notch", "wave58_swap"),
    ("wave58_notch", "c026_strong_0"),
    ("e5_kl_prop", "e5_sparse_topkl"),
]:
    if a in grp and b in grp:
        delta(a, b)

print("\n=== C037 3-SEED EXACT 4096-TOKEN DECODE (C026 strong_0 vs strong_8) ===")
c37 = json.loads((root / "C037_long_decode" / "c026_3seed" / "c029_summary.json").read_text())
print("prefix_drift:", c37.get("prefix_drift"))
cgrp = collections.defaultdict(list)
for r in c37["runs"]:
    fam = re.sub(r"_s[012]$", "", r["model"])
    cgrp[fam].append(r)
for ds in ("gsm8k", "math500_l1-3"):
    print(f"\n  Dataset: {ds}")
    for cap in ("512", "1024", "2048", "4096"):
        s0 = [r["by_ds_cap"][ds][cap]["acc"] * 100 for r in sorted(cgrp["c026_strong_0"], key=lambda x: x["model"])]
        s8 = [r["by_ds_cap"][ds][cap]["acc"] * 100 for r in sorted(cgrp["c026_strong_8"], key=lambda x: x["model"])]
        t0 = np.mean([r["by_ds_cap"][ds][cap]["truncated"] for r in cgrp["c026_strong_0"]])
        t8 = np.mean([r["by_ds_cap"][ds][cap]["truncated"] for r in cgrp["c026_strong_8"]])
        diffs = [b - a for a, b in zip(s0, s8)]
        print(f"    cap={cap:4s} | strong_0={np.mean(s0):5.2f}% (tr={t0:4.1f}) | strong_8={np.mean(s8):5.2f}% (tr={t8:4.1f}) | s8-s0={np.mean(diffs):+5.2f} pp {[round(z,2) for z in diffs]}")
