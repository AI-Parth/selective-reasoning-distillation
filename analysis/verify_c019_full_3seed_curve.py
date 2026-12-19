"""Independent C019 Verification: Full 7-Point (0% -> 100%) 3-Seed Coverage Curve (21 models)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

BASE_GSM = Path(r"D:\Research\results\baselines\results\qwen3-0.6b.jsonl")
OUT_JSON = Path(r"D:\Research\results\icml_v2\E21_upper_coverage\e21_full_7pt_3seed_verified_stats.json")

ARM_INFO = [
    ("cov_0pct", 0, 33.92),
    ("cov_12_5pct", 8, 35.45),
    ("cov_25pct", 16, 38.54),
    ("cov_50pct", 32, 52.30),
    ("cov_75pct", 48, 75.04),
    ("cov_87_5pct", 56, 87.50),
    ("cov_100pct", 64, 100.00),
]


def get_path(arm, seed):
    if arm in ("cov_0pct", "cov_12_5pct", "cov_25pct", "cov_50pct"):
        if seed == 0:
            return Path(r"D:\Research\results\icml_v2\E15B_E17_coverage\c006_s0\students") / f"c006_{arm}_s0.jsonl"
        return Path(rf"D:\Research\results\icml_v2\E20_coverage_replication\e20_s{seed}\students") / f"c006_{arm}_s{seed}.jsonl"
    else:
        if seed == 0:
            return Path(r"D:\Research\results\icml_v2\E21_upper_coverage\e21_s0\students") / f"c006_{arm}_s0.jsonl"
        return Path(r"D:\Research\results\icml_v2\E21_upper_coverage\e21_s1s2_v2\students") / f"c006_{arm}_s{seed}.jsonl"


def main():
    base = {r["id"]: int(r["correct"]) for r in map(json.loads, BASE_GSM.open(encoding="utf-8")) if r["ds"] == "gsm8k"}
    ids = sorted(base.keys())
    vb = np.array([base[i] for i in ids])

    gsm_mat, math_mat, rep_mat, reg_mat, trunc_mat = {}, {}, {}, {}, {}
    out = {"curve_3seed": {}, "contrasts_vs_0pct": {}, "contrasts_vs_50pct": {}}

    for arm, k_ord, real_al in ARM_INFO:
        gm, mm, reps, regs, trs = [], [], [], [], []
        for s in [0, 1, 2]:
            rows = [json.loads(l) for l in get_path(arm, s).open(encoding="utf-8")]
            gmap = {r["id"]: r for r in rows if r["ds"] == "gsm8k"}
            mmap = {r["id"]: r for r in rows if r["ds"] != "gsm8k"}
            assert len(gmap) == 1319 and len(mmap) == 238
            gv = np.array([int(gmap[i]["correct"]) for i in ids])
            mv = np.array([int(mmap[i]["correct"]) for i in sorted(mmap.keys())])
            gm.append(gv); mm.append(mv)
            reps.append(int(((vb == 0) & (gv == 1)).sum()))
            regs.append(int(((vb == 1) & (gv == 0)).sum()))
            trs.append(sum(1 for r in gmap.values() if r.get("finish") == "length"))
        ga = np.stack(gm, axis=0); ma = np.stack(mm, axis=0)
        gsm_mat[arm] = ga; math_mat[arm] = ma
        rep_mat[arm] = reps; reg_mat[arm] = regs; trunc_mat[arm] = trs
        s_g = ga.mean(axis=1); s_m = ma.mean(axis=1)
        out["curve_3seed"][arm] = {
            "reserved_slots": k_ord, "realized_aligned_pct": real_al,
            "gsm_seeds": [round(float(x), 4) for x in s_g],
            "gsm_mean": round(float(s_g.mean()), 4), "gsm_sd": round(float(s_g.std(ddof=1)), 4),
            "math_seeds": [round(float(x), 4) for x in s_m],
            "math_mean": round(float(s_m.mean()), 4), "math_sd": round(float(s_m.std(ddof=1)), 4),
            "rep_seeds": reps, "rep_mean": round(float(np.mean(reps)), 1),
            "reg_seeds": regs, "reg_mean": round(float(np.mean(regs)), 1),
            "trunc_mean": round(float(np.mean(trs)), 1),
        }

    rng = np.random.default_rng(20261216)
    idx = rng.integers(0, 1319, size=(5000, 1319))
    for ref_name, ref_key in [("cov_0pct", "contrasts_vs_0pct"), ("cov_50pct", "contrasts_vs_50pct")]:
        gref = gsm_mat[ref_name]
        for arm, _, _ in ARM_INFO:
            if arm == ref_name:
                continue
            ga = gsm_mat[arm]
            sd = (ga.mean(axis=1) - gref.mean(axis=1)) * 100.0
            bd = (ga.mean(axis=0) - gref.mean(axis=0))[idx].mean(axis=1) * 100.0
            out[ref_key][arm] = {
                "seed_diffs_pp": [round(float(x), 2) for x in sd],
                "mean_diff_pp": round(float(sd.mean()), 2),
                "sd_diff_pp": round(float(sd.std(ddof=1)), 2),
                "prob_ci95_pp": [round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)],
            }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== FULL 7-POINT 3-SEED INVERTED-U CURVE (21 MODELS, 0 SHORTAGES) ===")
    for arm, k_ord, real_al in ARM_INFO:
        c = out["curve_3seed"][arm]
        d0 = out["contrasts_vs_0pct"].get(arm, {}).get("mean_diff_pp", 0.0)
        ci0 = out["contrasts_vs_0pct"].get(arm, {}).get("prob_ci95_pp", [0.0, 0.0])
        print(f"  {k_ord:2d}/64 (real={real_al:5.1f}%): GSM={c['gsm_mean']*100:5.2f}% ± {c['gsm_sd']*100:4.2f}% (Δ0={d0:+5.2f} {ci0}) | MATH={c['math_mean']*100:5.2f}% | rep={c['rep_mean']:5.1f} reg={c['reg_mean']:5.1f} trunc={c['trunc_mean']:4.1f}")
    print("\n=== KEY UPPER CONTRASTS vs 50% (3-SEED) ===")
    for arm in ["cov_75pct", "cov_87_5pct", "cov_100pct"]:
        r = out["contrasts_vs_50pct"][arm]
        print(f"  {arm:12s} vs 50%: {r['mean_diff_pp']:+5.2f} pp (SD={r['sd_diff_pp']:.2f}, seeds={r['seed_diffs_pp']}, prob-CI={r['prob_ci95_pp']})")


if __name__ == "__main__":
    main()
