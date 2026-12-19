"""
C037 — Exact 3-Seed Long-Decode Verification (512, 1024, 2048, 4096 tokens, 0 prefix drift)
Verifies all 12 primary checkpoints (C026 strong_0/strong_8 x 3 seeds; C028 retain/notch x 3 seeds)
on full GSM8K (1,319) and MATH-500 L1-3 (238) with 10,000-draw paired CIs and DiD (Delta_4096 - Delta_1024).
"""
import json
from pathlib import Path
import numpy as np


def boot(arr, n_boot=10000, seed=42):
    a = np.asarray(arr, float)
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
    return round(float(a.mean() * 100.0), 2), [round(float(np.percentile(m, 2.5) * 100.0), 2), round(float(np.percentile(m, 97.5) * 100.0), 2)]


def main():
    root = Path(r"D:\Research\results\icml_v4\C037_long_decode")
    caps = ["512", "1024", "2048", "4096"]
    preds = {}
    walls = {}
    for sub in ("c026_3seed", "c028_3seed"):
        s = json.loads((root / sub / "c029_summary.json").read_text(encoding="utf-8"))
        walls[sub] = s["wall_s"]
        for fp in (root / sub / "predictions").glob("*.jsonl"):
            m = fp.stem
            by_ds = {}
            drift = 0
            for ln in fp.open(encoding="utf-8"):
                r = json.loads(ln)
                by_ds.setdefault(r["ds"], {})[r["id"]] = r
                for c1, c2 in [("512", "1024"), ("1024", "2048"), ("2048", "4096")]:
                    if not r["by_cap"][c1]["truncated"] and r["by_cap"][c1]["correct"] != r["by_cap"][c2]["correct"]:
                        drift += 1
            assert drift == 0, f"Prefix drift in {m}: {drift}"
            preds[m] = by_ds

    print("=== C037 3-SEED EXACT LONG-DECODE VERIFICATION (0 prefix drift across all 12 models!) ===")
    groups = {
        "C026_strong_0": [f"c026_strong_0_s{s}" for s in (0, 1, 2)],
        "C026_strong_8": [f"c026_strong_8_s{s}" for s in (0, 1, 2)],
        "C028_retain": [f"wave58_retain_s{s}" for s in (0, 1, 2)],
        "C028_notch": [f"wave58_notch_s{s}" for s in (0, 1, 2)],
    }

    table = {}
    for ds in ("gsm8k", "math500_l1-3"):
        print(f"\n--- {ds.upper()} (3-seed mean acc% [mean trunc]) ---")
        print("Policy".ljust(16) + "".join(f"cap={c}".rjust(16) for c in caps))
        table[ds] = {}
        for g, ms in groups.items():
            table[ds][g] = {}
            line = g.ljust(16)
            for c in caps:
                accs = [sum(r["by_cap"][c]["correct"] for r in preds[m][ds].values()) / len(preds[m][ds]) * 100.0 for m in ms]
                trcs = [sum(r["by_cap"][c]["truncated"] for r in preds[m][ds].values()) for m in ms]
                table[ds][g][c] = {"mean": round(float(np.mean(accs)), 2), "sd": round(float(np.std(accs, ddof=1)), 2),
                                   "seeds": [round(x, 2) for x in accs], "mean_trunc": round(float(np.mean(trcs)), 1)}
                line += f"{np.mean(accs):6.2f}% [{np.mean(trcs):4.1f}]".rjust(16)
            print(line)

    contrasts = {}
    print("\n=== 10,000-DRAW PAIRED CONTRASTS & DiD (Delta_4096 - Delta_1024) ===")
    for cname, ga, gb in [("strong8_minus_strong0", "C026_strong_8", "C026_strong_0"), ("notch_minus_retain", "C028_notch", "C028_retain")]:
        contrasts[cname] = {}
        ma, mb = groups[ga], groups[gb]
        for ds in ("gsm8k", "math500_l1-3"):
            ids = sorted(preds[ma[0]][ds].keys())
            contrasts[cname][ds] = {}
            by_c_arr = {}
            line = f"  {cname:22s} {ds:12s}:"
            for c in caps:
                arr = [float(np.mean([int(preds[a][ds][q]["by_cap"][c]["correct"]) - int(preds[b][ds][q]["by_cap"][c]["correct"]) for a, b in zip(ma, mb)])) for q in ids]
                by_c_arr[c] = arr
                dm, ci = boot(arr)
                contrasts[cname][ds][c] = {"delta_pp": dm, "ci95": ci}
                line += f"  {c}:{dm:+6.2f}{ci}"
            did_arr = [x - y for x, y in zip(by_c_arr["4096"], by_c_arr["1024"])]
            did_m, did_ci = boot(did_arr)
            contrasts[cname][ds]["DiD_4096_minus_1024"] = {"delta_pp": did_m, "ci95": did_ci}
            print(line + f"  | DiD={did_m:+5.2f}{did_ci}")

    (root / "c037_verified_stats.json").write_text(json.dumps({"walls_s": walls, "prefix_drift": 0, "table": table, "contrasts": contrasts}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
