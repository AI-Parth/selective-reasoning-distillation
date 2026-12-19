"""Independent C011 (E24) & C012 Part 2 (E25 Llama-3.2) Verification."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

E24_DIR = Path(r"D:\Research\results\icml_v2\E24_gradient_conflict\e24_s0")
E25L_DIR = Path(r"D:\Research\results\icml_v2\E25_generalization\e25_llama32_s0")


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


def verify_e24():
    print("=== E24 GRADIENT CONFLICT (C011 + C015 audit) ===")
    out = {}
    for arm in ["cov_0pct", "cov_50pct"]:
        j = json.loads((E24_DIR / f"e24_{arm}_s0.json").read_text(encoding="utf-8"))
        pm = j["probe_meta"]
        assert pm["fail_corr_intersection_count"] == 0 and pm["train_probe_overlap_count"] == 0
        print(f"\n  [{arm}] steps={j['total_steps']} wall={j['wall_s']}s probe_sha={pm['probe_sha256']} inter=0 tr_ovlp=0")
        rows = []
        for rec in j["records"]:
            assert rec["param_sha256_unchanged"] is True
            p = rec["pairs"]; l = rec["losses"]; ag = rec["top1_agree"]
            # Summarize layerwise negative fraction for corr_vs_pres_corr_parent
            bl_cp = p["corr_vs_pres_corr_parent"]["by_layer"]
            valid_l = [v["cos"] for v in bl_cp.values() if v["cos"] is not None]
            neg_l = round(float(np.mean([c < 0 for c in valid_l])), 3) if valid_l else None
            r = {
                "step": rec["step"],
                "cos_corr_pres_fa": p["corr_vs_pres_fail_aligned"]["primary_global_cos"],
                "neg_mb_fa": p["corr_vs_pres_fail_aligned"]["mb_neg_cos_frac"],
                "cos_corr_pres_ct": p["corr_vs_pres_corr_teacher"]["primary_global_cos"],
                "neg_perm_ct": p["corr_vs_pres_corr_teacher"]["mb_neg_cos_frac"],
                "cos_corr_pres_cp": p["corr_vs_pres_corr_parent"]["primary_global_cos"],
                "neg_perm_cp": p["corr_vs_pres_corr_parent"]["mb_neg_cos_frac"],
                "neg_layers_cp": neg_l,
                "norm_corr": p["corr_vs_pres_corr_parent"]["norm_a"],
                "norm_pres_cp": p["corr_vs_pres_corr_parent"]["norm_b"],
                "loss_corr": l["corr_fail"],
                "loss_pres_cp": l["pres_corr_parent"],
                "loss_pres_ct": l["pres_corr_teacher"],
                "agree_pres_cp": ag["pres_corr_parent"],
            }
            rows.append(r)
            print(
                f"    step={r['step']:3d} | cos(c,fa)={str(r['cos_corr_pres_fa']):>8s} (neg={r['neg_mb_fa']}) | "
                f"cos(c,ct)={str(r['cos_corr_pres_ct']):>8s} (perm_neg={r['neg_perm_ct']}) | "
                f"cos(c,cp)={str(r['cos_corr_pres_cp']):>8s} (perm_neg={r['neg_perm_cp']}, neg_lyr={r['neg_layers_cp']}) | "
                f"L_cp={r['loss_pres_cp']:.4f} ag_cp={r['agree_pres_cp']:.4f}"
            )
        out[arm] = {"probe_sha256": pm["probe_sha256"], "total_steps": j["total_steps"], "wall_s": j["wall_s"], "trajectory": rows}
    (E24_DIR / "e24_verified_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def verify_e25_llama32():
    print("\n=== E25 LLAMA-3.2-1B -> 3B CROSS-FAMILY GENERALIZATION (C012 Part 2) ===")
    sd = E25L_DIR / "students"
    base_rows = [json.loads(l) for l in (sd / "llama32_1b_base.jsonl").open(encoding="utf-8")]
    c0_rows = [json.loads(l) for l in (sd / "e25_llama32_cov_0pct_s0.jsonl").open(encoding="utf-8")]
    c50_rows = [json.loads(l) for l in (sd / "e25_llama32_cov_50pct_s0.jsonl").open(encoding="utf-8")]

    out = {"by_ds": {}}
    for ds in ["gsm8k", "svamp"]:
        bm = {r["id"]: int(r["correct"]) for r in base_rows if r["ds"] == ds}
        m0 = {r["id"]: int(r["correct"]) for r in c0_rows if r["ds"] == ds}
        m50 = {r["id"]: int(r["correct"]) for r in c50_rows if r["ds"] == ds}
        ids = sorted(bm.keys())
        assert set(m0.keys()) == set(ids) and set(m50.keys()) == set(ids)
        vb = np.array([bm[i] for i in ids])
        v0 = np.array([m0[i] for i in ids])
        v50 = np.array([m50[i] for i in ids])

        rep0, reg0 = int(((vb == 0) & (v0 == 1)).sum()), int(((vb == 1) & (v0 == 0)).sum())
        rep50, reg50 = int(((vb == 0) & (v50 == 1)).sum()), int(((vb == 1) & (v50 == 0)).sum())
        c_50_vs_0 = mcnemar_boot(v50, v0)
        c_50_vs_b = mcnemar_boot(v50, vb)
        c_0_vs_b = mcnemar_boot(v0, vb)
        out["by_ds"][ds] = {
            "n": len(ids),
            "base_acc": round(float(vb.mean()), 4),
            "cov_0pct": {"acc": round(float(v0.mean()), 4), "repairs": rep0, "regressions": reg0, "net": rep0 - reg0,
                         "base_rel_reg_rate": round(reg0 / max(int(vb.sum()), 1), 4)},
            "cov_50pct": {"acc": round(float(v50.mean()), 4), "repairs": rep50, "regressions": reg50, "net": rep50 - reg50,
                          "base_rel_reg_rate": round(reg50 / max(int(vb.sum()), 1), 4)},
            "cov_50pct_vs_0pct": c_50_vs_0,
            "cov_50pct_vs_base": c_50_vs_b,
            "cov_0pct_vs_base": c_0_vs_b,
        }
        print(f"  [{ds} (n={len(ids)})] base={vb.mean()*100:.2f}%")
        print(f"    cov_0pct : {v0.mean()*100:.2f}% | rep={rep0:3d} reg={reg0:3d} (rel={reg0/vb.sum()*100:.1f}%) net={rep0-reg0:+4d}")
        print(f"    cov_50pct: {v50.mean()*100:.2f}% | rep={rep50:3d} reg={reg50:3d} (rel={reg50/vb.sum()*100:.1f}%) net={rep50-reg50:+4d}")
        print(f"    50% vs 0%: {c_50_vs_0['diff_pp']:+5.2f} pp {c_50_vs_0['ci95_pp']} | p={c_50_vs_0['mcnemar_p']} (n10={c_50_vs_0['n10']}, n01={c_50_vs_0['n01']})")

    (E25L_DIR / "e25_llama32_verified_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    verify_e24()
    verify_e25_llama32()
