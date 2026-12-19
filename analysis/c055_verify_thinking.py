"""C055 Independent Verification — Thinking-Mode Generalization (Qwen3-0.6B -> 8B, enable_thinking=True).

Computes from raw .jsonl predictions:
- Dev feasibility audit summary, thinking-mode base accuracy, </think> closure & truncation rates
- Matched Strong8 vs Random8 accuracy, R, K, D = dR - dK, 10,000-draw paired bootstrap 95% CIs,
  100,000-draw paired sign randomization p-values, cross-policy vs same-policy seed churn on GSM8K & MATH L1-3.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v6" / "C055_thinking_mode"


def load_rows(path: Path, ds: str) -> dict:
    return {r["id"]: r for l in path.open(encoding="utf-8") if (r := json.loads(l))["ds"] == ds}


def sign_rand_p(diffs: np.ndarray, n_draws: int = 100000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(diffs.mean()))
    nz = diffs[diffs != 0.0]
    if len(nz) == 0:
        return 1.0
    ge = 0
    n_tot = len(diffs)
    for _ in range(0, n_draws, 10000):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(10000, len(nz)))
        means = np.abs((signs * nz).sum(axis=1) / n_tot)
        ge += int((means >= obs - 1e-12).sum())
    return float((ge + 1) / (n_draws + 1))


def main():
    sdir = OUT_DIR / "students"
    base_p = sdir / "c055_think_base.jsonl"
    if not base_p.exists():
        print(f"Missing {base_p} — waiting for C055 GPU output.")
        return

    report = {"by_ds": {}}
    summ_p = OUT_DIR / "c055_thinking_summary.json"
    if summ_p.exists():
        raw = json.loads(summ_p.read_text(encoding="utf-8"))
        report["dev_audit"] = raw.get("dev_audit")
        report["gen_meta"] = raw.get("gen_meta")
        report["score_meta"] = raw.get("score_meta")
        report["wall_s"] = raw.get("wall_s")

    for ds in ("gsm8k", "math500_l1-3"):
        base_m = load_rows(base_p, ds)
        ids = sorted(base_m.keys())
        b = np.array([1.0 if base_m[i]["correct"] else 0.0 for i in ids])
        e_idx, k_idx = np.flatnonzero(b == 0), np.flatnonzero(b == 1)

        s_maps, r_maps = [], []
        for sd in (0, 1, 2):
            ps = sdir / f"c055_think_Strong8_s{sd}.jsonl"
            pr = sdir / f"c055_think_Random8_s{sd}.jsonl"
            if ps.exists() and pr.exists():
                s_maps.append(load_rows(ps, ds))
                r_maps.append(load_rows(pr, ds))
        if not s_maps:
            continue

        s_q = np.array([np.mean([1.0 if m[i]["correct"] else 0.0 for m in s_maps]) for i in ids])
        r_q = np.array([np.mean([1.0 if m[i]["correct"] else 0.0 for m in r_maps]) for i in ids])
        d_q = (s_q - r_q) * 100.0
        rng = np.random.default_rng(42)
        a_bs = d_q[rng.integers(0, len(d_q), size=(10000, len(d_q)))].mean(axis=1)
        e_bs = d_q[e_idx][rng.integers(0, len(e_idx), size=(10000, len(e_idx)))].mean(axis=1)
        k_bs = d_q[k_idx][rng.integers(0, len(k_idx), size=(10000, len(k_idx)))].mean(axis=1)
        D_bs = e_bs - k_bs

        def stats_list(ms):
            return {
                "mean_acc": round(float(np.mean([np.mean([m[i]["correct"] for i in ids]) * 100.0 for m in ms])), 2),
                "per_seed_acc": [round(float(np.mean([m[i]["correct"] for i in ids]) * 100.0), 2) for m in ms],
                "mean_trunc_pct": round(float(np.mean([np.mean([m[i]["finish"] == "length" for i in ids]) * 100.0 for m in ms])), 2),
                "mean_close_think_pct": round(float(np.mean([np.mean([bool(m[i].get("has_close_think")) for i in ids]) * 100.0 for m in ms])), 2),
                "mean_tokens": round(float(np.mean([np.mean([m[i]["n_tokens"] for i in ids]) for m in ms])), 1),
            }

        cross_ch = [float(np.mean([s_maps[k][i]["correct"] != r_maps[k][i]["correct"] for i in ids]) * 100.0) for k in range(len(s_maps))]
        same_ch = []
        for ml in (s_maps, r_maps):
            for i1 in range(len(ml)):
                for i2 in range(i1 + 1, len(ml)):
                    same_ch.append(float(np.mean([ml[i1][q]["correct"] != ml[i2][q]["correct"] for q in ids]) * 100.0))

        report["by_ds"][ds] = {
            "n": len(ids), "n_base_wrong": int(len(e_idx)), "n_base_right": int(len(k_idx)),
            "base": {
                "acc": round(float(b.mean() * 100.0), 2),
                "trunc_pct": round(float(np.mean([base_m[i]["finish"] == "length" for i in ids]) * 100.0), 2),
                "close_think_pct": round(float(np.mean([bool(base_m[i].get("has_close_think")) for i in ids]) * 100.0), 2),
                "mean_tokens": round(float(np.mean([base_m[i]["n_tokens"] for i in ids])), 1),
            },
            "Strong8": stats_list(s_maps),
            "Random8": stats_list(r_maps),
            "Strong8_minus_Random8": {
                "delta_pp": round(float(d_q.mean()), 2),
                "delta_ci95": [round(float(np.percentile(a_bs, 2.5)), 2), round(float(np.percentile(a_bs, 97.5)), 2)],
                "sign_rand_p": round(sign_rand_p(d_q, seed=43), 6),
                "dR_pp": round(float(d_q[e_idx].mean()), 2),
                "dK_pp": round(float(d_q[k_idx].mean()), 2),
                "D_pp": round(float(d_q[e_idx].mean() - d_q[k_idx].mean()), 2),
                "D_ci95": [round(float(np.percentile(D_bs, 2.5)), 2), round(float(np.percentile(D_bs, 97.5)), 2)],
                "per_seed_deltas": [round(float(np.mean([(1.0 if s_maps[k][i]["correct"] else 0.0) - (1.0 if r_maps[k][i]["correct"] else 0.0) for i in ids]) * 100.0), 2) for k in range(len(s_maps))],
                "cross_policy_churn_pct": round(float(np.mean(cross_ch)), 2),
                "same_policy_seed_churn_pct": round(float(np.mean(same_ch)), 2) if same_ch else None,
            },
        }

    out_path = OUT_DIR / "c055_verified_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
