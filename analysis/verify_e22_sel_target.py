"""Independent C010 Verification for E22 (Selection Policy vs. Target Source)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

E22_DIR = Path(r"D:\Research\results\icml_v2\E22_selection_vs_target\e22_s0")
BASE_GSM = Path(r"D:\Research\results\baselines\results\qwen3-0.6b.jsonl")
OUT_JSON = E22_DIR / "e22_verified_stats.json"
ARMS = ["aligned_teacher", "aligned_parent", "random_posmatched", "middle_nll_rank"]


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

    arms_out = {}
    gvecs, mvecs = {}, {}
    for arm in ARMS:
        name = f"e22_{arm}_s0"
        tlog = json.loads((E22_DIR / "adapters" / name / "train_log.json").read_text(encoding="utf-8"))
        assert int(tlog["n_supervised_tokens"]) == 128832 and int(tlog["shortages"]) == 0
        rows = [json.loads(l) for l in (E22_DIR / "students" / f"{name}.jsonl").open(encoding="utf-8")]
        gsm = {r["id"]: r for r in rows if r["ds"] == "gsm8k"}
        mth = {r["id"]: r for r in rows if r["ds"] != "gsm8k"}
        assert len(gsm) == 1319 and len(mth) == 238
        m_ids = sorted(mth.keys())
        gv = np.array([int(gsm[i]["correct"]) for i in ref_ids])
        mv = np.array([int(mth[i]["correct"]) for i in m_ids])
        gvecs[arm] = gv; mvecs[arm] = mv

        rep = int(((base_vec == 0) & (gv == 1)).sum())
        reg = int(((base_vec == 1) & (gv == 0)).sum())
        arms_out[arm] = {
            "pos_mask_sha256": tlog["pos_mask_sha256"],
            "target_source_sha256": tlog["target_source_sha256"],
            "parent_replaced_tokens": tlog["parent_replaced_tokens"],
            "steps": tlog["steps"],
            "gsm8k_acc": round(float(gv.mean()), 4),
            "math_acc": round(float(mv.mean()), 4),
            "repairs": rep, "regressions": reg, "net_gain": rep - reg,
            "gsm_truncated": sum(1 for r in gsm.values() if r.get("finish") == "length"),
            "gsm_loops": sum(1 for r in gsm.values() if has_loop(r.get("output", ""))),
            "gsm_mean_tokens": round(float(np.mean([r["n_tokens"] for r in gsm.values()])), 1),
        }

    # Verify exact pos_mask identity & target separation for aligned_teacher vs aligned_parent
    assert arms_out["aligned_teacher"]["pos_mask_sha256"] == arms_out["aligned_parent"]["pos_mask_sha256"]
    assert arms_out["aligned_teacher"]["target_source_sha256"] != arms_out["aligned_parent"]["target_source_sha256"]

    pairs = [
        ("aligned_teacher", "random_posmatched"),
        ("aligned_teacher", "middle_nll_rank"),
        ("aligned_parent", "aligned_teacher"),
        ("random_posmatched", "middle_nll_rank"),
    ]
    c_gsm, c_math = {}, {}
    pg, pm, ks = [], [], []
    for a, b in pairs:
        k = f"{a}__vs__{b}"
        rg = mcnemar_boot(gvecs[a], gvecs[b])
        rm = mcnemar_boot(mvecs[a], mvecs[b])
        c_gsm[k] = rg; c_math[k] = rm
        pg.append(rg["mcnemar_p"]); pm.append(rm["mcnemar_p"]); ks.append(k)
    for k, hg, hm in zip(ks, holm_adjust(pg), holm_adjust(pm)):
        c_gsm[k]["holm_p"] = hg; c_math[k]["holm_p"] = hm

    out = {"arms": arms_out, "contrasts_gsm": c_gsm, "contrasts_math": c_math}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== E22 VERIFIED RESULTS (Seed 0, exact 32-tok core + 32 extra, 0 shortages) ===")
    for arm in ARMS:
        a = arms_out[arm]
        print(f"  {arm:18s}: GSM={a['gsm8k_acc']*100:5.2f}% MATH={a['math_acc']*100:5.2f}% | rep={a['repairs']:3d} reg={a['regressions']:3d} net={a['net_gain']:+4d} | trunc={a['gsm_truncated']:2d} loops={a['gsm_loops']:2d} | pos={a['pos_mask_sha256']} tgt={a['target_source_sha256']}")
    print("\n=== PAIRED CONTRASTS (GSM8K & MATH, Holm-adjusted) ===")
    for k in ks:
        rg, rm = c_gsm[k], c_math[k]
        print(f"  {k:38s} | GSM {rg['diff_pp']:+5.2f} pp {rg['ci95_pp']} p={rg['mcnemar_p']} (h={rg['holm_p']}) | MATH {rm['diff_pp']:+5.2f} pp {rm['ci95_pp']} p={rm['mcnemar_p']} (h={rm['holm_p']})")


if __name__ == "__main__":
    main()
