"""C056 Independent Verification — Prospective External Transfer (970 Zero-Overlap Official-Test Items).

Computes from raw .jsonl predictions:
- Frozen base accuracy across minervamath_test (270), mmlu_pro_math_test (400), mmlu_pro_physics_test (300)
- Independent MC letter re-grade audit from raw text (verifies 100% agreement with saved mc_letter grades)
- PRIMARY endpoint: Equal-benchmark macro accuracy delta (Strong8 - Random8) across all available C052 archives
  (averaging seeds within archive, then archives equally, then benchmarks equally) with 10,000-draw stratified
  paired bootstrap 95% CI and 100,000-draw paired sign randomization p-value
- Secondary endpoints: Strong8 - Aligned8, Pooled accuracy, per-benchmark accuracy/R/K/D/churn, base-right/wrong
  counts, leave-one-archive-out, and C051 arms (B-A, C-B, C-D) if present.
"""
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v6" / "C056_external_eval"
BENCHMARKS = ["minervamath_test", "mmlu_pro_math_test", "mmlu_pro_physics_test"]


def extract_last_boxed(text: str):
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1; out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def regrade_mc(text: str, gold: str) -> bool:
    boxed = extract_last_boxed(text)
    pred = None
    if boxed is not None:
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|operatorname)\{([^}]*)\}", r"\1", boxed).strip().strip("$").strip()
        m = re.match(r"^\(?([A-Ja-j])\)?(?:[\.\)\:\s]|$)", s)
        if m:
            pred = m.group(1).upper()
        else:
            m2 = re.search(r"\b(?:option|choice|answer)\s*\(?([A-Ja-j])\)?\b", s, flags=re.IGNORECASE)
            if m2:
                pred = m2.group(1).upper()
    if pred is None:
        matches = list(re.finditer(
            r"(?:final\s+answer|the\s+answer|correct\s+answer|correct\s+option|answer)\s*(?:is|:)\s*(?:\*\*)?\(?([A-Ja-j])\)?(?:\*\*)?(?:[\.\)\s,]|$)",
            text[-300:], flags=re.IGNORECASE,
        ))
        if matches:
            pred = matches[-1].group(1).upper()
    return pred == gold.strip().upper()


def load_preds(path: Path):
    by_id = {}
    mc_mismatch = 0
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        by_id[r["id"]] = r
        if r.get("answer_type") == "mc_letter":
            if regrade_mc(r["output"], r["answer"]) != bool(r["correct"]):
                mc_mismatch += 1
    return by_id, mc_mismatch


def sign_rand_p(diffs: np.ndarray, weights: np.ndarray = None, n_draws: int = 100000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    w = np.ones_like(diffs) / len(diffs) if weights is None else weights / np.sum(weights)
    obs = abs(float(np.sum(w * diffs)))
    nz = np.flatnonzero(diffs != 0.0)
    if len(nz) == 0:
        return 1.0
    wd = w[nz] * diffs[nz]
    ge = 0
    for _ in range(0, n_draws, 10000):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(10000, len(nz)))
        vals = np.abs(signs @ wd)
        ge += int((vals >= obs - 1e-12).sum())
    return float((ge + 1) / (n_draws + 1))


def eval_per_ds(base_map, arch_pairs, ids, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    b = np.array([1.0 if base_map[i]["correct"] else 0.0 for i in ids])
    e_idx, k_idx = np.flatnonzero(b == 0), np.flatnonzero(b == 1)
    arch_ids = sorted(arch_pairs.keys())
    vecs, a_vecs, b_vecs = [], [], []
    per_arch = {}
    for aid in arch_ids:
        mA, mB = arch_pairs[aid]
        a_q = np.array([np.mean([1.0 if m[i]["correct"] else 0.0 for m in mA]) for i in ids])
        b_q = np.array([np.mean([1.0 if m[i]["correct"] else 0.0 for m in mB]) for i in ids])
        d_q = (a_q - b_q) * 100.0
        vecs.append(d_q); a_vecs.append(a_q * 100.0); b_vecs.append(b_q * 100.0)
        per_arch[f"arch{aid}"] = {
            "acc_A": round(float(a_q.mean() * 100), 2), "acc_B": round(float(b_q.mean() * 100), 2),
            "delta_pp": round(float(d_q.mean()), 2),
        }
    d_eq = np.mean(vecs, axis=0)
    accA = float(np.mean(a_vecs))
    accB = float(np.mean(b_vecs))
    a_bs = d_eq[rng.integers(0, len(d_eq), size=(n_boot, len(d_eq)))].mean(axis=1)
    dR = float(d_eq[e_idx].mean()) if len(e_idx) else None
    dK = float(d_eq[k_idx].mean()) if len(k_idx) else None
    D = (dR - dK) if (dR is not None and dK is not None) else None
    if len(e_idx) and len(k_idx):
        e_bs = d_eq[e_idx][rng.integers(0, len(e_idx), size=(n_boot, len(e_idx)))].mean(axis=1)
        k_bs = d_eq[k_idx][rng.integers(0, len(k_idx), size=(n_boot, len(k_idx)))].mean(axis=1)
        D_ci = [round(float(np.percentile(e_bs - k_bs, 2.5)), 2), round(float(np.percentile(e_bs - k_bs, 97.5)), 2)]
        dR_ci = [round(float(np.percentile(e_bs, 2.5)), 2), round(float(np.percentile(e_bs, 97.5)), 2)]
        dK_ci = [round(float(np.percentile(k_bs, 2.5)), 2), round(float(np.percentile(k_bs, 97.5)), 2)]
    else:
        D_ci = dR_ci = dK_ci = None

    # Decomposition check: delta = (1-a)*dR + a*dK
    a_base = float(b.mean())
    decomp_err = abs(float(d_eq.mean()) - ((1.0 - a_base) * dR + a_base * dK)) if D is not None else 0.0

    # Cross-policy vs same-policy churn
    cross_ch, same_ch = [], []
    for aid in arch_ids:
        mA, mB = arch_pairs[aid]
        for s in range(min(len(mA), len(mB))):
            cross_ch.append(float(np.mean([mA[s][i]["correct"] != mB[s][i]["correct"] for i in ids]) * 100.0))
        for mlist in (mA, mB):
            for i1 in range(len(mlist)):
                for i2 in range(i1 + 1, len(mlist)):
                    same_ch.append(float(np.mean([mlist[i1][q]["correct"] != mlist[i2][q]["correct"] for q in ids]) * 100.0))

    return {
        "n": len(ids), "n_base_wrong": int(len(e_idx)), "n_base_right": int(len(k_idx)),
        "base_acc": round(a_base * 100.0, 2),
        "acc_A": round(accA, 2), "acc_B": round(accB, 2),
        "delta_pp": round(float(d_eq.mean()), 2),
        "delta_ci95": [round(float(np.percentile(a_bs, 2.5)), 2), round(float(np.percentile(a_bs, 97.5)), 2)],
        "sign_rand_p": round(sign_rand_p(d_eq, seed=seed + 1), 6),
        "dR_pp": round(dR, 2) if dR is not None else None, "dR_ci95": dR_ci,
        "dK_pp": round(dK, 2) if dK is not None else None, "dK_ci95": dK_ci,
        "D_pp": round(D, 2) if D is not None else None, "D_ci95": D_ci,
        "decomp_max_abs_err": round(decomp_err, 6),
        "cross_policy_churn_pct": round(float(np.mean(cross_ch)), 2) if cross_ch else None,
        "same_policy_seed_churn_pct": round(float(np.mean(same_ch)), 2) if same_ch else None,
        "per_archive": per_arch,
        "_d_eq": d_eq,
    }


def eval_macro_and_pooled(base_map, arch_pairs, all_ids, ids_by_ds, n_boot=10000, seed=42):
    per_ds = {}
    d_by_ds = {}
    for k, ds in enumerate(BENCHMARKS):
        res = eval_per_ds(base_map, arch_pairs, ids_by_ds[ds], n_boot=n_boot, seed=seed + k * 10)
        d_by_ds[ds] = res.pop("_d_eq")
        per_ds[ds] = res

    pooled = eval_per_ds(base_map, arch_pairs, all_ids, n_boot=n_boot, seed=seed + 100)
    pooled.pop("_d_eq")

    # Equal-benchmark macro-average (stratified bootstrap within each benchmark, averaged equally)
    rng = np.random.default_rng(seed + 200)
    boot_macro = np.zeros(n_boot)
    all_d, all_w = [], []
    for ds in BENCHMARKS:
        dv = d_by_ds[ds]
        boot_macro += dv[rng.integers(0, len(dv), size=(n_boot, len(dv)))].mean(axis=1) / len(BENCHMARKS)
        all_d.append(dv)
        all_w.append(np.full(len(dv), 1.0 / (len(BENCHMARKS) * len(dv))))
    all_d = np.concatenate(all_d)
    all_w = np.concatenate(all_w)
    macro_delta = float(np.mean([per_ds[ds]["delta_pp"] for ds in BENCHMARKS]))
    macro_p = sign_rand_p(all_d, weights=all_w, seed=seed + 201)

    return {
        "macro_equal_benchmark": {
            "delta_pp": round(macro_delta, 2),
            "ci95": [round(float(np.percentile(boot_macro, 2.5)), 2), round(float(np.percentile(boot_macro, 97.5)), 2)],
            "sign_rand_p": round(macro_p, 6),
        },
        "pooled": pooled,
        "per_benchmark": per_ds,
    }


def main():
    sdir = OUT_DIR / "students"
    base_path = sdir / "c056_base.jsonl"
    if not base_path.exists():
        print(f"Missing {base_path} — waiting for C056 GPU output.")
        return

    base_map, base_mc_err = load_preds(base_path)
    all_ids = sorted(base_map.keys())
    ids_by_ds = {ds: sorted([i for i in all_ids if base_map[i]["ds"] == ds]) for ds in BENCHMARKS}
    total_mc_mismatch = base_mc_err

    # Discover C052 multi-archive files: c056_c052_arch{1,2,3}_{Strong8,Random8,Aligned8}_s{11,29}.jsonl
    c052_loaded = {}
    for p in sorted(sdir.glob("c056_c052_arch*.jsonl")):
        m = re.match(r"c056_c052_arch(\d+)_(Strong8|Random8|Aligned8)_s(\d+)\.jsonl$", p.name)
        if not m:
            continue
        aid, arm, sd = int(m.group(1)), m.group(2), int(m.group(3))
        mp, errs = load_preds(p)
        total_mc_mismatch += errs
        assert sorted(mp.keys()) == all_ids, f"ID mismatch in {p.name}"
        c052_loaded.setdefault(aid, {}).setdefault(arm, {})[sd] = mp

    report = {
        "n_items": len(all_ids),
        "counts_by_ds": {ds: len(ids_by_ds[ds]) for ds in BENCHMARKS},
        "mc_regrade_mismatches": total_mc_mismatch,
        "base_by_ds": {
            ds: round(float(np.mean([base_map[i]["correct"] for i in ids_by_ds[ds]]) * 100.0), 2)
            for ds in BENCHMARKS
        },
        "c052_archives_found": sorted(c052_loaded.keys()),
        "c052_contrasts": {},
        "c051_contrasts": {},
    }
    report["base_macro_acc"] = round(float(np.mean(list(report["base_by_ds"].values()))), 2)

    for cname, armA, armB in [
        ("Strong8_minus_Random8_PRIMARY", "Strong8", "Random8"),
        ("Strong8_minus_Aligned8", "Strong8", "Aligned8"),
        ("Random8_minus_Aligned8", "Random8", "Aligned8"),
    ]:
        arch_pairs = {}
        for aid, arms in sorted(c052_loaded.items()):
            if armA in arms and armB in arms:
                common_s = sorted(set(arms[armA]) & set(arms[armB]))
                if common_s:
                    arch_pairs[aid] = ([arms[armA][s] for s in common_s], [arms[armB][s] for s in common_s])
        if arch_pairs:
            report["c052_contrasts"][cname] = eval_macro_and_pooled(base_map, arch_pairs, all_ids, ids_by_ds)

    # Also check C051 adapters if present: c056_c051_{A_GlobalFull,...}_s{0,1,2}.jsonl
    c051_loaded = {}
    for p in sorted(sdir.glob("c056_c051_*.jsonl")):
        m = re.match(r"c056_c051_(.+)_s(\d+)\.jsonl$", p.name)
        if not m:
            continue
        arm, sd = m.group(1), int(m.group(2))
        mp, errs = load_preds(p)
        total_mc_mismatch += errs
        if sorted(mp.keys()) == all_ids:
            c051_loaded.setdefault(arm, {})[sd] = mp
    for cname, armA, armB in [
        ("B_minus_A", "B_GlobalWindow", "A_GlobalFull"),
        ("C_minus_B", "C_WindowTop64", "B_GlobalWindow"),
        ("C_minus_D", "C_WindowTop64", "D_Fixed64"),
    ]:
        if armA in c051_loaded and armB in c051_loaded:
            common_s = sorted(set(c051_loaded[armA]) & set(c051_loaded[armB]))
            if common_s:
                ap = {1: ([c051_loaded[armA][s] for s in common_s], [c051_loaded[armB][s] for s in common_s])}
                report["c051_contrasts"][cname] = eval_macro_and_pooled(base_map, ap, all_ids, ids_by_ds)

    report["mc_regrade_mismatches"] = total_mc_mismatch
    out_path = OUT_DIR / "c056_verified_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps({
        "base_macro": report["base_macro_acc"],
        "base_by_ds": report["base_by_ds"],
        "PRIMARY_Strong8_minus_Random8": report["c052_contrasts"].get("Strong8_minus_Random8_PRIMARY", {}).get("macro_equal_benchmark"),
        "mc_mismatches": report["mc_regrade_mismatches"],
    }, indent=2))


if __name__ == "__main__":
    main()
