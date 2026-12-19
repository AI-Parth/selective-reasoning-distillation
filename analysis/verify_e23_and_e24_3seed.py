"""Independent Verification for C016 (E23) and C020 (3-Seed E24 Gradient Conflict)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest


def verify_e23():
    print("=== C016 E23 TARGETED DISCORDANT-PAIR VERIFICATION ===")
    d = Path(r"D:\Research\results\icml_v2\accuracy_training\e23_discordant_s0\students")
    def load_ds(fn, ds):
        return {r["id"]: int(r["correct"]) for r in map(json.loads, (d / fn).open(encoding="utf-8")) if r["ds"] == ds}

    par_g = load_ds("e23_unchanged_parent.jsonl", "gsm8k")
    ids = sorted(par_g.keys())
    vp = np.array([par_g[i] for i in ids])
    arms = ["uniform_cont", "error_focused", "targeted_discordant_paired", "same_mask_teacher_only"]
    out = {"parent_gsm8k": round(float(vp.mean()), 4), "arms": {}, "contrasts": {}}
    vecs = {}
    for a in arms:
        m = load_ds(f"e23_{a}_s0.jsonl", "gsm8k")
        v = np.array([m[i] for i in ids]); vecs[a] = v
        rep = int(((vp == 0) & (v == 1)).sum())
        reg = int(((vp == 1) & (v == 0)).sum())
        p = float(binomtest(rep, rep + reg, 0.5).pvalue) if (rep + reg) > 0 else 1.0
        rng = np.random.default_rng(20261216)
        idx = rng.integers(0, len(ids), size=(5000, len(ids)))
        bd = (v[idx] - vp[idx]).mean(axis=1) * 100.0
        out["arms"][a] = {
            "gsm8k_acc": round(float(v.mean()), 4), "diff_vs_parent_pp": round(100.0 * float((v - vp).mean()), 2),
            "ci95_pp": [round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)],
            "repairs_vs_parent": rep, "regressions_vs_parent": reg, "net_vs_parent": rep - reg,
            "mcnemar_p_vs_parent": float(f"{p:.6g}"),
        }
        r = out["arms"][a]
        print(f"  {a:28s}: GSM={r['gsm8k_acc']*100:5.2f}% ({r['diff_vs_parent_pp']:+5.2f} pp {r['ci95_pp']}, rep={rep:2d}, reg={reg:2d}, net={rep-reg:+3d}, p={r['mcnemar_p_vs_parent']})")

    va, vb = vecs["targeted_discordant_paired"], vecs["same_mask_teacher_only"]
    n10 = int(((va == 1) & (vb == 0)).sum()); n01 = int(((va == 0) & (vb == 1)).sum())
    p = float(binomtest(n10, n10 + n01, 0.5).pvalue)
    out["contrasts"]["targeted_vs_same_mask_teacher"] = {
        "diff_pp": round(100.0 * float((va - vb).mean()), 2), "n10": n10, "n01": n01, "mcnemar_p": float(f"{p:.6g}"),
    }
    print(f"  targeted vs same_mask_teacher: {(va.mean()-vb.mean())*100:+.2f} pp | n10={n10} n01={n01} p={p:.5f}")
    (d.parent / "e23_verified_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def verify_e24_3seed():
    print("\n=== C020 E24 3-SEED GRADIENT CONFLICT VERIFICATION ===")
    out = {}
    for s, folder in [
        (0, Path(r"D:\Research\results\icml_v2\E24_gradient_conflict\e24_s0")),
        (1, Path(r"D:\Research\results\icml_v2\E24_gradient_conflict\e24_s1s2")),
        (2, Path(r"D:\Research\results\icml_v2\E24_gradient_conflict\e24_s1s2")),
    ]:
        out[f"s{s}"] = {}
        for arm in ["cov_0pct", "cov_50pct"]:
            j = json.loads((folder / f"e24_{arm}_s{s}.json").read_text(encoding="utf-8"))
            pm = j["probe_meta"]
            assert pm["fail_corr_intersection_count"] == 0 and pm["train_probe_overlap_count"] == 0
            assert all(r["param_sha256_unchanged"] for r in j["records"])
            r0, r10, rf = j["records"][0], j["records"][1], j["records"][-1]
            c0 = r0["pairs"]["corr_vs_pres_corr_teacher"]["primary_global_cos"]
            c10 = r10["pairs"]["corr_vs_pres_corr_parent"]["primary_global_cos"]
            cf_cp = rf["pairs"]["corr_vs_pres_corr_parent"]["primary_global_cos"]
            cf_ct = rf["pairs"]["corr_vs_pres_corr_teacher"]["primary_global_cos"]
            cf_fa = rf["pairs"]["corr_vs_pres_fail_aligned"]["primary_global_cos"]
            pneg = rf["pairs"]["corr_vs_pres_corr_parent"]["mb_neg_cos_frac"]
            lcp = rf["losses"]["pres_corr_parent"]
            ncp = rf["pairs"]["corr_vs_pres_corr_parent"]["norm_b"]
            out[f"s{s}"][arm] = {
                "step0_cos_ct": c0, "step10_cos_cp": c10,
                "final_cos_fa": cf_fa, "final_cos_ct": cf_ct, "final_cos_cp": cf_cp,
                "final_perm_neg_cp": pneg, "final_loss_cp": lcp, "final_norm_cp": ncp,
            }
            print(f"  s{s} {arm:9s}: step0(ct)={c0:+.3f} | step10(cp)={c10:+.3f} | final(fa/ct/cp)={cf_fa:+.3f}/{cf_ct:+.3f}/{cf_cp:+.3f} (perm_neg={pneg}, norm={ncp:.3f}, L_cp={lcp:.4f})")
    Path(r"D:\Research\results\icml_v2\E24_gradient_conflict\e24_3seed_verified_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    verify_e23()
    verify_e24_3seed()
