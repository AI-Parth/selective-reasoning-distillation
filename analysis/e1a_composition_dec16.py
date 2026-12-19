"""CPU check (exploratory, 16 Dec 2026): does the E1A 'learning horizon' effect coincide with a
composition change of the same kind as the C006/E20 coverage effect?

Rebuilds E1A masks exactly as kaggle/14_horizons/matched.py (seed 0) from local rollouts + teacher
log-probs and reports label-set composition. No training, no test labels used.
"""
import json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle" / "14_horizons"))
from matched import masks  # noqa: E402

folder = Path(r"D:\Research\results\scoring\rollouts")
rows = [json.loads(l) for l in (folder / "student.jsonl").open(encoding="utf8")]
off = np.load(folder / "student_lp.npz")["offsets"]
lp = np.load(folder / "teacher_lp.npz")["tok_lp"].astype(np.float32)
LOG_AL, LOG_ST = math.log(0.5), math.log(0.1)

out = {}
for arm in ("error", "random"):
    for span in (32, 256):
        nll, al, st, mod, n = [], 0, 0, 0, 0
        cover256_al = []
        for i, m in masks(rows, off, lp, span, arm, 0):
            a = int(off[i]); ps = np.flatnonzero(m); l = lp[a + ps]
            nll.append(-l); n += len(ps)
            al += int((l >= LOG_AL).sum()); st += int((l < LOG_ST).sum())
            mod += int(((l < LOG_AL) & (l >= LOG_ST)).sum())
        nll = np.concatenate(nll)
        out[f"{arm}_{span}"] = dict(labels=n, mean_nll=round(float(nll.mean()), 3),
                                    p50_nll=round(float(np.median(nll)), 4),
                                    aligned_share=round(al / n, 3), strong_share=round(st / n, 3),
                                    moderate_share=round(mod / n, 3))
for k, v in out.items():
    print(k, v)
Path(r"D:\Research\analysis\e1a_composition_dec16.json").write_text(json.dumps(out, indent=2))
