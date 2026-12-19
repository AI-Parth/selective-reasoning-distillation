"""C046 CPU Reanalysis of C036:
- Equal-weight independent benchmark macro-average (PRIMARY) vs Pooled (SECONDARY)
- Deduplication of orca-1927 / orca-4952
- ASDiv overlap check (omitted in C036 original overlap index)
- AQuA-RAT split sensitivity (train/validation/test)
- Leave-one-benchmark-out sensitivity
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Research")
C036_DIR = ROOT / "results" / "icml_v4" / "C036_external_gen"
OUT_DIR = ROOT / "results" / "icml_v5" / "C046_fresh_external"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def load_preds(name: str) -> dict:
    for sub in ("primary", "secondary"):
        p = C036_DIR / sub / "predictions" / f"{name}.jsonl"
        if p.exists():
            rows = [json.loads(l) for l in p.open(encoding="utf-8")]
            return {r["id"]: r for r in rows}
    raise FileNotFoundError(name)


def macro_and_pooled_boot(mA_list, mB_list, bench_items, n_boot=10000, seed=42):
    """Joint problem-clustered bootstrap returning equal-weight macro (primary) & pooled (secondary)."""
    rng = np.random.default_rng(seed)
    benches = sorted(bench_items.keys())
    per_b = {}
    b_diffs = {}
    all_diffs = []
    for b in benches:
        ids = bench_items[b]
        n = len(ids)
        # mean across seeds per question
        a_q = np.array([np.mean([1.0 if m[i]["correct"] else 0.0 for m in mA_list]) for i in ids])
        b_q = np.array([np.mean([1.0 if m[i]["correct"] else 0.0 for m in mB_list]) for i in ids])
        d_q = (a_q - b_q) * 100.0
        b_diffs[b] = d_q
        all_diffs.append(d_q)
        idx = rng.integers(0, n, size=(n_boot, n))
        bs = d_q[idx].mean(axis=1)
        per_b[b] = {
            "n": n,
            "acc_A": round(float(a_q.mean() * 100.0), 2),
            "acc_B": round(float(b_q.mean() * 100.0), 2),
            "delta_pp": round(float(d_q.mean()), 2),
            "ci95_pp": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
        }

    # Equal-weight macro bootstrap (independent stratified resample within each benchmark)
    macro_bs = np.zeros(n_boot)
    for b in benches:
        d_q = b_diffs[b]
        idx = rng.integers(0, len(d_q), size=(n_boot, len(d_q)))
        macro_bs += d_q[idx].mean(axis=1) / len(benches)
    macro_pt = float(np.mean([per_b[b]["delta_pp"] for b in benches]))

    # Pooled question bootstrap
    all_d = np.concatenate(all_diffs)
    p_idx = rng.integers(0, len(all_d), size=(n_boot, len(all_d)))
    pooled_bs = all_d[p_idx].mean(axis=1)
    pooled_pt = float(all_d.mean())

    return {
        "n_total": int(len(all_d)),
        "n_benchmarks": len(benches),
        "macro_equal_weight_primary": {
            "delta_pp": round(macro_pt, 2),
            "ci95_pp": [round(float(np.percentile(macro_bs, 2.5)), 2), round(float(np.percentile(macro_bs, 97.5)), 2)],
        },
        "pooled_secondary": {
            "delta_pp": round(pooled_pt, 2),
            "ci95_pp": [round(float(np.percentile(pooled_bs, 2.5)), 2), round(float(np.percentile(pooled_bs, 97.5)), 2)],
        },
        "per_benchmark": per_b,
    }


def main():
    bench_rows = json.loads((C036_DIR / "primary" / "c036_benchmarks.json").read_text(encoding="utf-8"))
    print(f"Loaded {len(bench_rows)} C036 benchmark rows.")

    # 1. Duplicate audit
    norm_map = defaultdict(list)
    for r in bench_rows:
        norm_map[norm_text(r["question"])].append(r["id"])
    dups = {k: v for k, v in norm_map.items() if len(v) > 1}
    dup_drop = set()
    for ids in dups.values():
        dup_drop.update(ids[1:])  # keep first, drop subsequent duplicates
    print(f"Exact normalized duplicates: {len(dups)} groups, dropping {sorted(dup_drop)}")

    # 2. ASDiv overlap audit (from E8 predictions)
    asdiv_norms = set()
    e8_dir = ROOT / "results" / "icml_v2" / "E8_robustness" / "e8_9models"
    for p in e8_dir.rglob("*.jsonl"):
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            if r.get("ds") == "asdiv" and "question" in r:
                asdiv_norms.add(norm_text(r["question"]))
        if asdiv_norms:
            break
    asdiv_hits = [r["id"] for r in bench_rows if norm_text(r["question"]) in asdiv_norms]
    print(f"ASDiv reference prompts indexed: {len(asdiv_norms)}; exact overlaps with C036: {len(asdiv_hits)}")

    # 3. AQuA split audit (encoded in id: aqua-test-..., aqua-validation-..., aqua-train-...)
    aqua_splits = defaultdict(list)
    for r in bench_rows:
        if r["ds"] == "aqua_num_500":
            parts = r["id"].split("-")
            sp = parts[1] if len(parts) >= 3 else "unknown"
            aqua_splits[sp].append(r["id"])
    print("AQuA split distribution in C036:", {k: len(v) for k, v in aqua_splits.items()})

    # Load primary and secondary model sets
    models = {
        "base": [load_preds("base_qwen3_06b")],
        "strong_0": [load_preds(f"c026_strong_0_s{s}") for s in (0, 1, 2)],
        "strong_8": [load_preds(f"c026_strong_8_s{s}") for s in (0, 1, 2)],
        "strong_16": [load_preds(f"c026_strong_16_s{s}") for s in (0, 1, 2)],
        "retain": [load_preds(f"wave58_retain_s{s}") for s in (0, 1, 2)],
        "notch": [load_preds(f"wave58_notch_s{s}") for s in (0, 1, 2)],
        "swap": [load_preds(f"wave58_swap_s{s}") for s in (0, 1, 2)],
        "kl_prop": [load_preds(f"e5_kl_prop_s{s}") for s in (0, 1, 2)],
        "sparse": [load_preds(f"e5_sparse_topkl_s{s}") for s in (0, 1, 2)],
        "rand_8_s0": [load_preds("c026_rand_8_s0")],
        "mod_8_s0": [load_preds("c026_mod_8_s0")],
        "cov75_s0": [load_preds("c006_cov_75pct_s0")],
    }

    indep_ds = ("orca_math_500", "aqua_num_500", "aimo_amc")
    by_ds_orig = {ds: [r["id"] for r in bench_rows if r["ds"] == ds] for ds in indep_ds}
    by_ds_dedup = {ds: [r["id"] for r in bench_rows if r["ds"] == ds and r["id"] not in dup_drop] for ds in indep_ds}
    by_ds_no_aqua_train = {
        "orca_math_500": [r["id"] for r in bench_rows if r["ds"] == "orca_math_500" and r["id"] not in dup_drop],
        "aqua_num_nontrain": aqua_splits["test"] + aqua_splits["validation"],
        "aimo_amc": [r["id"] for r in bench_rows if r["ds"] == "aimo_amc"],
    }
    gsm_plus_ids = {"gsm_plus_600": [r["id"] for r in bench_rows if r["ds"] == "gsm_plus_600"]}

    contrasts = [
        ("P1_strong8_vs_strong0", "strong_8", "strong_0"),
        ("P2_notch_vs_retain", "notch", "retain"),
        ("E5_klprop_vs_sparse", "kl_prop", "sparse"),
        ("S_notch_vs_swap", "notch", "swap"),
        ("S_notch_vs_strong16", "notch", "strong_16"),
        ("S_strong8_vs_rand8_s0", "strong_8", "rand_8_s0"),
        ("S_strong8_vs_mod8_s0", "strong_8", "mod_8_s0"),
    ]

    results = {
        "provenance_audit": {
            "total_rows": len(bench_rows),
            "unique_normalized_prompts": len(norm_map),
            "duplicate_groups": list(dups.values()),
            "dropped_duplicate_ids": sorted(dup_drop),
            "asdiv_prompts_indexed": len(asdiv_norms),
            "asdiv_exact_overlap_ids": asdiv_hits,
            "aqua_split_counts": {k: len(v) for k, v in aqua_splits.items()},
        },
        "independent_original_1043": {},
        "independent_dedup_1042": {},
        "independent_dedup_excl_aqua_train": {},
        "gsm_plus_600": {},
        "leave_one_benchmark_out": {},
        "aqua_split_sensitivity": {},
    }

    for cname, a, b in contrasts:
        mA = models[a][:1] if cname.endswith("_s0") else models[a]
        mB = models[b]
        results["independent_original_1043"][cname] = macro_and_pooled_boot(mA, mB, by_ds_orig)
        results["independent_dedup_1042"][cname] = macro_and_pooled_boot(mA, mB, by_ds_dedup)
        if by_ds_no_aqua_train["aqua_num_nontrain"]:
            results["independent_dedup_excl_aqua_train"][cname] = macro_and_pooled_boot(mA, mB, by_ds_no_aqua_train)
        results["gsm_plus_600"][cname] = macro_and_pooled_boot(mA, mB, gsm_plus_ids)

    # Leave-one-benchmark-out for primary 3 contrasts
    for cname, a, b in contrasts[:3]:
        lofo = {}
        for drop_b in indep_ds:
            sub = {k: v for k, v in by_ds_dedup.items() if k != drop_b}
            lofo[f"drop_{drop_b}"] = macro_and_pooled_boot(models[a], models[b], sub)
        results["leave_one_benchmark_out"][cname] = lofo

    # AQuA split sensitivity for primary 3 contrasts
    for cname, a, b in contrasts[:3]:
        sdict = {}
        for sp, ids in aqua_splits.items():
            if ids:
                sdict[sp] = macro_and_pooled_boot(models[a], models[b], {f"aqua_{sp}": ids})["per_benchmark"][f"aqua_{sp}"]
        results["aqua_split_sensitivity"][cname] = sdict

    out_path = OUT_DIR / "c046_c036_reanalysis.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved C046 C036 reanalysis to {out_path}")
    for cname in ("P1_strong8_vs_strong0", "P2_notch_vs_retain", "E5_klprop_vs_sparse"):
        r = results["independent_original_1043"][cname]
        print(f"  {cname:24s} | MACRO={r['macro_equal_weight_primary']['delta_pp']:+.2f} {r['macro_equal_weight_primary']['ci95_pp']} | POOLED={r['pooled_secondary']['delta_pp']:+.2f} {r['pooled_secondary']['ci95_pp']}")


if __name__ == "__main__":
    main()
