"""C046 Fresh Official-Test-Only Verification (Equal-Weight Macro Primary, Pooled Secondary, Prospective I)."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v5" / "C046_fresh_external"


def load_preds(pdir: Path, name: str) -> dict:
    return {r["id"]: r for l in (pdir / f"{name}.jsonl").open(encoding="utf-8") if (r := json.loads(l))}


def macro_pooled_boot(mA, mB, bench_items, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    benches = sorted(bench_items.keys())
    per_b, b_diffs, all_diffs = {}, {}, []
    for b in benches:
        ids = bench_items[b]
        a_q = np.array([np.mean([1.0 if m[i]["correct"] else 0.0 for m in mA]) for i in ids])
        b_q = np.array([np.mean([1.0 if m[i]["correct"] else 0.0 for m in mB]) for i in ids])
        d_q = (a_q - b_q) * 100.0
        b_diffs[b] = d_q
        all_diffs.append(d_q)
        bs = d_q[rng.integers(0, len(ids), size=(n_boot, len(ids)))].mean(axis=1)
        per_b[b] = {
            "n": len(ids), "acc_A": round(float(a_q.mean() * 100), 2), "acc_B": round(float(b_q.mean() * 100), 2),
            "delta_pp": round(float(d_q.mean()), 2),
            "ci95_pp": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
        }
    macro_bs = sum(b_diffs[b][rng.integers(0, len(b_diffs[b]), size=(n_boot, len(b_diffs[b])))].mean(axis=1) / len(benches) for b in benches)
    all_d = np.concatenate(all_diffs)
    pooled_bs = all_d[rng.integers(0, len(all_d), size=(n_boot, len(all_d)))].mean(axis=1)
    return {
        "n_total": int(len(all_d)),
        "macro_equal_weight_primary": {
            "delta_pp": round(float(np.mean([per_b[b]["delta_pp"] for b in benches])), 2),
            "ci95_pp": [round(float(np.percentile(macro_bs, 2.5)), 2), round(float(np.percentile(macro_bs, 97.5)), 2)],
        },
        "pooled_secondary": {
            "delta_pp": round(float(all_d.mean()), 2),
            "ci95_pp": [round(float(np.percentile(pooled_bs, 2.5)), 2), round(float(np.percentile(pooled_bs, 97.5)), 2)],
        },
        "per_benchmark": per_b,
    }


def prospective_interaction_I(base, s8, s0, pr, sp, ids, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    b = np.array([1.0 if base[i]["correct"] else 0.0 for i in ids])
    e_idx, k_idx = np.flatnonzero(b == 0), np.flatnonzero(b == 1)
    ma = lambda ml: np.array([np.mean([1.0 if m[i]["correct"] else 0.0 for m in ml]) for i in ids])
    dc = (ma(s8) - ma(s0)) * 100.0
    de = (ma(pr) - ma(sp)) * 100.0
    Dc = float(dc[e_idx].mean() - dc[k_idx].mean())
    De = float(de[e_idx].mean() - de[k_idx].mean())
    be = rng.integers(0, len(e_idx), size=(n_boot, len(e_idx)))
    bk = rng.integers(0, len(k_idx), size=(n_boot, len(k_idx)))
    I_bs = (dc[e_idx][be].mean(axis=1) - dc[k_idx][bk].mean(axis=1)) - (de[e_idx][be].mean(axis=1) - de[k_idx][bk].mean(axis=1))
    return {
        "n": len(ids), "D_c026_pp": round(Dc, 2), "D_e5_pp": round(De, 2),
        "I_pp": round(Dc - De, 2),
        "I_ci95_pp": [round(float(np.percentile(I_bs, 2.5)), 2), round(float(np.percentile(I_bs, 97.5)), 2)],
    }


def main():
    rdir = OUT_DIR / "fresh_official_test"
    pdir = rdir / "predictions"
    bench = json.loads((rdir / "c046_benchmarks.json").read_text(encoding="utf-8"))
    indep_ds = sorted({r["ds"] for r in bench if r["category"] == "independent_official_test"})
    rel_ds = sorted({r["ds"] for r in bench if r["category"] == "related_gsm_shift"})
    by_indep = {ds: [r["id"] for r in bench if r["ds"] == ds] for ds in indep_ds}
    by_rel = {ds: [r["id"] for r in bench if r["ds"] == ds] for ds in rel_ds}

    base = load_preds(pdir, "base_qwen3_06b")
    s0 = [load_preds(pdir, f"c026_strong_0_s{s}") for s in (0, 1, 2)]
    s8 = [load_preds(pdir, f"c026_strong_8_s{s}") for s in (0, 1, 2)]
    rt = [load_preds(pdir, f"wave58_retain_s{s}") for s in (0, 1, 2)]
    nt = [load_preds(pdir, f"wave58_notch_s{s}") for s in (0, 1, 2)]
    pr = [load_preds(pdir, f"e5_kl_prop_s{s}") for s in (0, 1, 2)]
    sp = [load_preds(pdir, f"e5_sparse_topkl_s{s}") for s in (0, 1, 2)]

    out = {
        "independent_official_test": {
            "P1_strong8_vs_strong0": macro_pooled_boot(s8, s0, by_indep),
            "P2_notch_vs_retain": macro_pooled_boot(nt, rt, by_indep),
            "E5_klprop_vs_sparse": macro_pooled_boot(pr, sp, by_indep),
        },
        "related_gsm_hard_shift": {
            "P1_strong8_vs_strong0": macro_pooled_boot(s8, s0, by_rel),
            "P2_notch_vs_retain": macro_pooled_boot(nt, rt, by_rel),
            "E5_klprop_vs_sparse": macro_pooled_boot(pr, sp, by_rel),
        },
        "prospective_interaction_I": {
            "independent_official_test_pooled": prospective_interaction_I(base, s8, s0, pr, sp, [i for v in by_indep.values() for i in v]),
            "gsm_hard_400": prospective_interaction_I(base, s8, s0, pr, sp, [i for v in by_rel.values() for i in v]),
        },
    }
    out_p = OUT_DIR / "c046_fresh_official_verified_stats.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")
    for k, v in out["independent_official_test"].items():
        print(f"  INDEP {k:22s}: MACRO={v['macro_equal_weight_primary']['delta_pp']:+.2f} {v['macro_equal_weight_primary']['ci95_pp']} | POOLED={v['pooled_secondary']['delta_pp']:+.2f}")
    print("  Prospective I:", out["prospective_interaction_I"])


if __name__ == "__main__":
    main()
