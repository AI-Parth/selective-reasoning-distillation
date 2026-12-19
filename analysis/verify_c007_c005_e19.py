"""Independent C007 Verification for C005 (Fresh Answer Selection) and E19 (Execution Replication)."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

E19_DIR = Path(r"D:\Research\results\icml_v2\E19_execution_replication\e19_s0")
C005_DIR = Path(r"D:\Research\results\icml_v2\answer_selection\c005_fresh")
E14_MAIN = Path(r"D:\Research\results\icml_v2\E14_shared_prefix_execution\e14_main")
E14_PILOT = Path(r"D:\Research\results\icml_v2\E14_shared_prefix_execution\e14_pilot")
OUT_E19 = E19_DIR / "e19_verified_stats.json"
OUT_C005 = C005_DIR / "c005_verified_stats.json"


def mcnemar_and_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 20261215):
    a = a.astype(int)
    b = b.astype(int)
    n = len(a)
    assert len(b) == n
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    diff = float((a - b).mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "n": n,
        "acc_a": round(float(a.mean()), 4),
        "acc_b": round(float(b.mean()), 4),
        "diff_pp": round(100.0 * diff, 2),
        "ci95_pp": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "n10_a_only": n10,
        "n01_b_only": n01,
        "mcnemar_p": float(f"{p:.6g}"),
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return [float(f"{x:.6g}") for x in adj]


def verify_e19():
    gsm_coh = json.loads((E19_DIR / "e19_gsm_cohort.json").read_text(encoding="utf-8"))
    neu_coh = json.loads((E19_DIR / "e19_neutral_cohort.json").read_text(encoding="utf-8"))
    gsm_ids = [r["problem_id"] for r in gsm_coh]
    neu_ids = [r["problem_id"] for r in neu_coh]

    # Cross-study overlap checks with E14 pilot & main
    def extract_pids(obj):
        pids = set()
        if isinstance(obj, list):
            for x in obj:
                pids |= extract_pids(x)
        elif isinstance(obj, dict):
            for k in ("problem_id", "id", "matched_fork_pid"):
                if isinstance(obj.get(k), str):
                    pids.add(obj[k])
            for v in obj.values():
                if isinstance(v, (list, dict)):
                    pids |= extract_pids(v)
        return pids

    e14_main_gsm, e14_main_neu, e14_pilot_gsm = set(), set(), set()
    for p in E14_MAIN.glob("*cohort*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        if "gsm" in p.name:
            e14_main_gsm |= extract_pids(data)
        else:
            e14_main_neu |= extract_pids(data)
    for p in E14_PILOT.glob("*cohort*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        e14_pilot_gsm |= extract_pids(data)

    # Verify cohort prefix hashes
    gsm_prefix_sha = hashlib.sha256(
        json.dumps([(r["problem_id"], r["d_ids"], r["e_ids"]) for r in gsm_coh]).encode()
    ).hexdigest()[:16]
    neu_prefix_sha = hashlib.sha256(
        json.dumps([(r["problem_id"], r["gen_prefix_ids"]) for r in neu_coh]).encode()
    ).hexdigest()[:16]

    models = [
        "e5_kl_prop_s1", "e5_sparse_topkl_s1",
        "e5_kl_prop_s2", "e5_sparse_topkl_s2",
        "e1a_error_32_s1", "e1a_error_256_s1",
        "c006_cov_0pct_s0", "c006_cov_50pct_s0",
    ]
    preds = {}
    integrity = {}
    ref_keys = None
    ref_golds = None

    for m in models:
        rows = [json.loads(l) for l in (E19_DIR / "predictions" / f"{m}.jsonl").open(encoding="utf-8")]
        keys = [(r["cohort"], r["cond"], r["problem_id"]) for r in rows]
        assert len(keys) == len(set(keys)), f"Duplicate keys in {m}"
        by_key = {k: r for k, r in zip(keys, rows)}
        preds[m] = by_key
        if ref_keys is None:
            ref_keys = sorted(keys)
            ref_golds = {k: by_key[k]["gold"] for k in ref_keys}
        else:
            assert sorted(keys) == ref_keys, f"Key mismatch in {m}"
            assert all(by_key[k]["gold"] == ref_golds[k] for k in ref_keys), f"Gold mismatch in {m}"
        integrity[m] = {
            "n_rows": len(rows),
            "unique_keys": len(keys),
            "gold_match": True,
            "missing_outputs": 0,
        }

    conds = [
        ("gsm8k_fresh_576plus", "A_free"),
        ("gsm8k_fresh_576plus", "D_correct_step"),
        ("gsm8k_fresh_576plus", "E_incorrect_step"),
        ("split_b_distinct_neutral", "N_neutral_distinct"),
    ]
    pairs = [
        ("e5_kl_prop_s1", "e5_sparse_topkl_s1"),
        ("e5_kl_prop_s2", "e5_sparse_topkl_s2"),
        ("e1a_error_256_s1", "e1a_error_32_s1"),
        ("c006_cov_50pct_s0", "c006_cov_0pct_s0"),
    ]

    contrasts = {}
    for ma, mb in pairs:
        cname = f"{ma}__vs__{mb}"
        contrasts[cname] = {}
        pvals, ckeys = [], []
        for coh, cond in conds:
            ks = [k for k in ref_keys if k[0] == coh and k[1] == cond]
            va = np.array([preds[ma][k]["correct"] for k in ks], dtype=int)
            vb = np.array([preds[mb][k]["correct"] for k in ks], dtype=int)
            res = mcnemar_and_boot(va, vb)
            contrasts[cname][cond] = res
            pvals.append(res["mcnemar_p"])
            ckeys.append(cond)
        for cond, ap in zip(ckeys, holm_adjust(pvals)):
            contrasts[cname][cond]["holm_p_within_pair"] = ap

        # Difference-in-differences: (A_D - B_D) - (A_E - B_E)
        ids_d = [k[2] for k in ref_keys if k[1] == "D_correct_step"]
        da = np.array([preds[ma][("gsm8k_fresh_576plus", "D_correct_step", pid)]["correct"] for pid in ids_d], dtype=int)
        db = np.array([preds[mb][("gsm8k_fresh_576plus", "D_correct_step", pid)]["correct"] for pid in ids_d], dtype=int)
        ea = np.array([preds[ma][("gsm8k_fresh_576plus", "E_incorrect_step", pid)]["correct"] for pid in ids_d], dtype=int)
        eb = np.array([preds[mb][("gsm8k_fresh_576plus", "E_incorrect_step", pid)]["correct"] for pid in ids_d], dtype=int)
        did = (da - db) - (ea - eb)
        rng = np.random.default_rng(20261215)
        idx = rng.integers(0, len(did), size=(5000, len(did)))
        b_did = did[idx].mean(axis=1)
        contrasts[cname]["D_minus_E_did"] = {
            "n": len(did),
            "did_pp": round(100.0 * float(did.mean()), 2),
            "ci95_pp": [round(100.0 * float(np.percentile(b_did, 2.5)), 2), round(100.0 * float(np.percentile(b_did, 97.5)), 2)],
        }

    out = {
        "n_gsm_fresh": len(gsm_ids),
        "n_gsm_fresh_unique": len(set(gsm_ids)),
        "overlap_e19_gsm_with_e14_main": len(set(gsm_ids) & e14_main_gsm),
        "overlap_e19_gsm_with_e14_pilot": len(set(gsm_ids) & e14_pilot_gsm),
        "n_neutral_distinct": len(neu_ids),
        "n_neutral_distinct_unique": len(set(neu_ids)),
        "overlap_e19_neu_with_e14_main": len(set(neu_ids) & e14_main_neu),
        "gsm_prefix_sha256": gsm_prefix_sha,
        "neu_prefix_sha256": neu_prefix_sha,
        "integrity": integrity,
        "contrasts": contrasts,
    }
    OUT_E19.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== E19 VERIFICATION ===")
    print(f"GSM fresh={out['n_gsm_fresh']} (unique={out['n_gsm_fresh_unique']}), overlap E14 main={out['overlap_e19_gsm_with_e14_main']}, pilot={out['overlap_e19_gsm_with_e14_pilot']}")
    print(f"Neutral={out['n_neutral_distinct']} (unique={out['n_neutral_distinct_unique']}), overlap E14 main={out['overlap_e19_neu_with_e14_main']}")
    for cname, cdict in contrasts.items():
        print(f"\n  [{cname}]")
        for cond in ["A_free", "D_correct_step", "E_incorrect_step", "N_neutral_distinct"]:
            r = cdict[cond]
            print(f"    {cond:20s}: {r['acc_a']*100:5.2f}% vs {r['acc_b']*100:5.2f}% | diff={r['diff_pp']:+6.2f} pp {r['ci95_pp']} | p={r['mcnemar_p']} (holm={r['holm_p_within_pair']})")
        d = cdict["D_minus_E_did"]
        print(f"    {'D_minus_E_did':20s}: diff={d['did_pp']:+6.2f} pp {d['ci95_pp']}")


def verify_c005():
    summ = json.loads((C005_DIR / "c005_summary.json").read_text(encoding="utf-8"))
    per_prob = json.loads((C005_DIR / "c005_per_problem.json").read_text(encoding="utf-8"))
    tr_probs = json.loads((C005_DIR / "c005_tr_probs.json").read_text(encoding="utf-8"))
    te_probs = json.loads((C005_DIR / "c005_test_probs.json").read_text(encoding="utf-8"))

    tr_ids = {p["id"] for p in tr_probs}
    te_ids = {p["id"] for p in te_probs}
    tr_te_overlap = len(tr_ids & te_ids)

    total_test = 0
    cert_exact = 0
    by_ds_out = {}
    methods_all = ["SC8", "SC16", "E7_8", "E7_16", "certifiedE7", "rankmix_fresh", "top2_group_verifier"]

    for ds in ["gsm8k", "math500_l1-3", "svamp"]:
        dmap = per_prob[ds]
        ref_ids = [r["id"] for r in dmap["SC16"]]
        assert len(ref_ids) == len(set(ref_ids))
        total_test += len(ref_ids)
        for m in methods_all:
            assert [r["id"] for r in dmap[m]] == ref_ids, f"ID alignment mismatch in {ds}/{m}"

        # Certified E7 exact correctness match
        for r1, r2 in zip(dmap["certifiedE7"], dmap["E7_16"]):
            if r1["correct"] == r2["correct"]:
                cert_exact += 1

        ds_res = {"n": len(ref_ids), "methods": {}, "contrasts": {}}
        for m in methods_all:
            arr = dmap[m]
            vals = np.array([int(r["correct"]) for r in arr])
            toks = np.array([float(r["tokens"]) for r in arr])
            flips = sum(1 for r in arr if r.get("flipped", False))
            ds_res["methods"][m] = {
                "n": len(ref_ids),
                "acc": round(float(vals.mean()), 4),
                "mean_tokens": round(float(toks.mean()), 1),
                "flips": flips,
                "abstentions": len(ref_ids) - flips if m == "top2_group_verifier" else None,
            }

        sc8 = np.array([int(r["correct"]) for r in dmap["SC8"]])
        sc16 = np.array([int(r["correct"]) for r in dmap["SC16"]])
        e716 = np.array([int(r["correct"]) for r in dmap["E7_16"]])
        for m in ["E7_16", "rankmix_fresh", "top2_group_verifier"]:
            vm = np.array([int(r["correct"]) for r in dmap[m]])
            ds_res["contrasts"][f"{m}_vs_SC8"] = mcnemar_and_boot(vm, sc8)
            ds_res["contrasts"][f"{m}_vs_SC16"] = mcnemar_and_boot(vm, sc16)
            if m != "E7_16":
                ds_res["contrasts"][f"{m}_vs_E7_16"] = mcnemar_and_boot(vm, e716)
        by_ds_out[ds] = ds_res

    out = {
        "n_test_total": total_test,
        "n_train_verifier": len(tr_probs),
        "train_test_id_overlap": tr_te_overlap,
        "certified_e7_exact_match_summary": summ["certified_e7_exact_match"],
        "certified_e7_recomputed_correct_match": f"{cert_exact}/{total_test}",
        "measured_timing_s": summ["timing_s"],
        "wall_s": summ["wall_s"],
        "top2_calibrated_threshold": summ["top2_calibrated_threshold"],
        "top2_oof_net_gain": summ["top2_oof_net_gain"],
        "by_ds": by_ds_out,
    }
    OUT_C005.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== C005 VERIFICATION ===")
    print(f"n_test={total_test}, n_train={len(tr_probs)}, overlap={tr_te_overlap}, certifiedE7={out['certified_e7_exact_match_summary']} (recomputed {out['certified_e7_recomputed_correct_match']})")
    print(f"Measured timing (s): {out['measured_timing_s']} (wall_s={out['wall_s']})")
    for ds, d in by_ds_out.items():
        print(f"\n  [{ds} (n={d['n']})]")
        for m, md in d["methods"].items():
            print(f"    {m:20s}: {md['acc']*100:5.2f}% | mean_tok={md['mean_tokens']:6.1f} | flips={md['flips']}")
        for ck in ["E7_16_vs_SC16", "rankmix_fresh_vs_SC16", "rankmix_fresh_vs_E7_16", "top2_group_verifier_vs_SC16", "top2_group_verifier_vs_E7_16"]:
            cr = d["contrasts"][ck]
            print(f"    {ck:30s}: {cr['diff_pp']:+6.2f} pp {cr['ci95_pp']} | p={cr['mcnemar_p']} (n10={cr['n10_a_only']}, n01={cr['n01_b_only']})")


if __name__ == "__main__":
    verify_e19()
    verify_c005()
