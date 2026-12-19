"""Independent C009 Verification for E21 (Upper Coverage 48/56/64 combined with C006 Seed 0 0/8/16/32)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

C006_DIR = Path(r"D:\Research\results\icml_v2\E15B_E17_coverage\c006_s0")
E21_DIR = Path(r"D:\Research\results\icml_v2\E21_upper_coverage\e21_s0")
BASE_GSM = Path(r"D:\Research\results\baselines\results\qwen3-0.6b.jsonl")
OUT_JSON = E21_DIR / "e21_verified_stats.json"

ALL_ARMS = [
    ("cov_0pct", 0, C006_DIR),
    ("cov_12_5pct", 8, C006_DIR),
    ("cov_25pct", 16, C006_DIR),
    ("cov_50pct", 32, C006_DIR),
    ("cov_75pct", 48, E21_DIR),
    ("cov_87_5pct", 56, E21_DIR),
    ("cov_100pct", 64, E21_DIR),
]


def mcnemar_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 20261216):
    a = a.astype(int); b = b.astype(int)
    n = len(a)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    diff = float((a - b).mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    return {
        "n": n, "acc_a": round(float(a.mean()), 4), "acc_b": round(float(b.mean()), 4),
        "diff_pp": round(100.0 * diff, 2),
        "ci95_pp": [round(100.0 * float(np.percentile(diffs, 2.5)), 2), round(100.0 * float(np.percentile(diffs, 97.5)), 2)],
        "n10": n10, "n01": n01, "mcnemar_p": float(f"{p:.6g}"),
    }


def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = max(prev, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = val; prev = val
    return [float(f"{x:.6g}") for x in adj]


def has_loop(text: str) -> bool:
    return len(text) >= 200 and text.count(text[-120:][:40]) >= 3


def main():
    base_rows = [json.loads(l) for l in BASE_GSM.open(encoding="utf-8")]
    base_gsm = {r["id"]: bool(r["correct"]) for r in base_rows if r.get("ds") == "gsm8k"}
    ref_ids = sorted(base_gsm.keys())
    base_vec = np.array([int(base_gsm[i]) for i in ref_ids])

    fe_c006 = json.loads((C006_DIR / "adapters" / "fork_eval.json").read_text(encoding="utf-8"))
    fe_e21 = json.loads((E21_DIR / "adapters" / "fork_eval.json").read_text(encoding="utf-8"))
    fe_all = {**fe_c006, **fe_e21}

    curve = {}
    gvecs, mvecs = {}, {}
    for arm, k_ord, d in ALL_ARMS:
        name = f"c006_{arm}_s0"
        tlog = json.loads((d / "adapters" / name / "train_log.json").read_text(encoding="utf-8"))
        assert int(tlog["seed"]) == 0 and int(tlog["n_supervised_tokens"]) == 128832 and int(tlog["shortages"]) == 0
        rows = [json.loads(l) for l in (d / "students" / f"{name}.jsonl").open(encoding="utf-8")]
        gsm = {r["id"]: r for r in rows if r["ds"] == "gsm8k"}
        mth = {r["id"]: r for r in rows if r["ds"] != "gsm8k"}
        assert len(gsm) == 1319 and len(mth) == 238
        m_ids = sorted(mth.keys())
        gv = np.array([int(gsm[i]["correct"]) for i in ref_ids])
        mv = np.array([int(mth[i]["correct"]) for i in m_ids])
        gvecs[arm] = gv; mvecs[arm] = mv

        rep = int(((base_vec == 0) & (gv == 1)).sum())
        reg = int(((base_vec == 1) & (gv == 0)).sum())
        fe_rec = fe_all.get(name, {})
        ff = fe_rec.get("flip_agree") if isinstance(fe_rec, dict) else None
        curve[arm] = {
            "reserved_slots": k_ord,
            "gsm8k_acc": round(float(gv.mean()), 4),
            "math_acc": round(float(mv.mean()), 4),
            "repairs": rep, "regressions": reg, "net_gain": rep - reg,
            "gsm_truncated": sum(1 for r in gsm.values() if r.get("finish") == "length"),
            "gsm_loops": sum(1 for r in gsm.values() if has_loop(r.get("output", ""))),
            "gsm_mean_tokens": round(float(np.mean([r["n_tokens"] for r in gsm.values()])), 1),
            "fork_eval": fe_rec,
        }

    # Upper floors vs cov_50pct (primary C009 family, Holm-adjusted) and vs cov_0pct
    vs_50, vs_0 = {}, {}
    upper = ["cov_75pct", "cov_87_5pct", "cov_100pct"]
    p50, p0 = [], []
    for arm in upper:
        c50 = mcnemar_boot(gvecs[arm], gvecs["cov_50pct"])
        c0 = mcnemar_boot(gvecs[arm], gvecs["cov_0pct"])
        vs_50[arm] = c50; vs_0[arm] = c0
        p50.append(c50["mcnemar_p"]); p0.append(c0["mcnemar_p"])
    for arm, h50, h0 in zip(upper, holm_adjust(p50), holm_adjust(p0)):
        vs_50[arm]["holm_p"] = h50
        vs_0[arm]["holm_p"] = h0

    out = {"curve_seed0": curve, "upper_vs_50pct_gsm": vs_50, "upper_vs_0pct_gsm": vs_0}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== E21 FULL 7-POINT COVERAGE CURVE (Seed 0, 128,832 labels/ep, 0 shortages) ===")
    for arm, k_ord, _ in ALL_ARMS:
        c = curve[arm]
        fe = c["fork_eval"]
        ff_s = f"{fe.get('flip_agree', fe.get('flip', 'N/A'))}" if isinstance(fe, dict) else str(fe)
        print(f"  {k_ord:2d}/64 ({arm:11s}): GSM={c['gsm8k_acc']*100:5.2f}% MATH={c['math_acc']*100:5.2f}% | rep={c['repairs']:3d} reg={c['regressions']:3d} net={c['net_gain']:+4d} | trunc={c['gsm_truncated']:2d} loops={c['gsm_loops']:2d} len={c['gsm_mean_tokens']:5.1f} | fe={ff_s}")
    print("\n=== UPPER FLOORS vs 32/64 (50%) (Holm-adjusted) ===")
    for arm in upper:
        r = vs_50[arm]
        print(f"  {arm:11s} vs 50%: {r['diff_pp']:+6.2f} pp {r['ci95_pp']} | p={r['mcnemar_p']} (holm={r['holm_p']})")
    print("\n=== UPPER FLOORS vs 0/64 (0%) (Holm-adjusted) ===")
    for arm in upper:
        r = vs_0[arm]
        print(f"  {arm:11s} vs  0%: {r['diff_pp']:+6.2f} pp {r['ci95_pp']} | p={r['mcnemar_p']} (holm={r['holm_p']})")


if __name__ == "__main__":
    main()
