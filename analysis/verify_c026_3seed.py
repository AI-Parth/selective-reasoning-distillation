"""
C026 — Full 3-Seed Verification (Seeds 0, 1, 2)
Computes 3-seed means, SDs, paired question-cluster bootstrap 95% CIs (5,000 draws),
repairs/regressions vs base Qwen3-0.6B, and per-seed exact McNemar p-values for
the 6 replicated primary arms: strong_0, strong_4, strong_8, mod_8, rand_8, strong_16.
"""
import json
import math
from pathlib import Path
import numpy as np


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def boot(arr, n_boot=5000, seed=42):
    a = np.asarray(arr, float)
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
    return round(float(a.mean() * 100.0), 2), [round(float(np.percentile(m, 2.5) * 100.0), 2), round(float(np.percentile(m, 97.5) * 100.0), 2)]


def main():
    root = Path(r"D:\Research\results\icml_v3\C026_min_corrective")
    base_rows = {r["id"]: bool(r["correct"]) for r in map(json.loads, open(r"D:\Research\results\baselines\results\qwen3-0.6b.jsonl", encoding="utf-8")) if r.get("ds") == "gsm8k"}
    arms = ["strong_0", "strong_4", "strong_8", "mod_8", "rand_8", "strong_16"]

    by_arm = {a: {"gsm": [], "math": [], "rep": [], "reg": [], "trunc": []} for a in arms}
    walls = {}
    for s in (0, 1, 2):
        d = root / f"c026_s{s}"
        walls[f"s{s}"] = json.loads((d / "c026_summary.json").read_text(encoding="utf-8"))["wall_s"]
        for a in arms:
            rows = [json.loads(l) for l in (d / "students" / f"c026_{a}_s{s}.jsonl").open(encoding="utf-8")]
            gsm = {r["id"]: int(r["correct"]) for r in rows if r["ds"] == "gsm8k"}
            mth = {r["id"]: int(r["correct"]) for r in rows if r["ds"] == "math500_l1-3"}
            assert len(gsm) == 1319 and len(mth) == 238
            by_arm[a]["gsm"].append(gsm)
            by_arm[a]["math"].append(mth)
            by_arm[a]["rep"].append(sum(1 for k, v in gsm.items() if (not base_rows[k]) and v))
            by_arm[a]["reg"].append(sum(1 for k, v in gsm.items() if base_rows[k] and (not v)))
            by_arm[a]["trunc"].append(sum(1 for r in rows if r["ds"] == "gsm8k" and r["finish"] == "length"))

    gsm_ids = sorted(by_arm["strong_0"]["gsm"][0].keys())
    math_ids = sorted(by_arm["strong_0"]["math"][0].keys())

    summary = {"walls_s": walls, "arms_3seed": {}, "contrasts_3seed": {}}
    print("=== C026 FULL 3-SEED MINIMUM CORRECTIVE SUPERVISION (n=1,950 traces, 56/64 fixed aligned) ===")
    for a in arms:
        g_accs = [sum(by_arm[a]["gsm"][s].values()) / len(gsm_ids) * 100.0 for s in range(3)]
        m_accs = [sum(by_arm[a]["math"][s].values()) / len(math_ids) * 100.0 for s in range(3)]
        summary["arms_3seed"][a] = {
            "gsm_mean": round(float(np.mean(g_accs)), 2), "gsm_sd": round(float(np.std(g_accs, ddof=1)), 2),
            "gsm_seeds": [round(x, 2) for x in g_accs],
            "math_mean": round(float(np.mean(m_accs)), 2), "math_sd": round(float(np.std(m_accs, ddof=1)), 2),
            "math_seeds": [round(x, 2) for x in m_accs],
            "rep_mean": round(float(np.mean(by_arm[a]["rep"])), 1), "rep_seeds": by_arm[a]["rep"],
            "reg_mean": round(float(np.mean(by_arm[a]["reg"])), 1), "reg_seeds": by_arm[a]["reg"],
            "trunc_mean": round(float(np.mean(by_arm[a]["trunc"])), 1),
        }
        st = summary["arms_3seed"][a]
        print(f"  {a:10s} GSM={st['gsm_mean']:5.2f}±{st['gsm_sd']:.2f}% {st['gsm_seeds']} | MATH={st['math_mean']:5.2f}±{st['math_sd']:.2f}% | rep={st['rep_mean']:5.1f} reg={st['reg_mean']:4.1f} trunc={st['trunc_mean']:4.1f}")

    print("\n=== 3-SEED PAIRED BOOTSTRAP CONTRASTS (GSM8K) ===")
    for a, b in [
        ("strong_4", "strong_0"), ("strong_8", "strong_0"), ("strong_16", "strong_0"),
        ("mod_8", "strong_0"), ("rand_8", "strong_0"),
        ("strong_8", "mod_8"), ("strong_8", "rand_8"), ("strong_16", "strong_8"),
    ]:
        per_q = [np.mean([by_arm[a]["gsm"][s][q] - by_arm[b]["gsm"][s][q] for s in range(3)]) for q in gsm_ids]
        dm, ci = boot(per_q)
        per_s = [round((sum(by_arm[a]["gsm"][s].values()) - sum(by_arm[b]["gsm"][s].values())) / len(gsm_ids) * 100.0, 2) for s in range(3)]
        ps = []
        for s in range(3):
            w = sum(1 for q in gsm_ids if by_arm[a]["gsm"][s][q] == 1 and by_arm[b]["gsm"][s][q] == 0)
            l = sum(1 for q in gsm_ids if by_arm[a]["gsm"][s][q] == 0 and by_arm[b]["gsm"][s][q] == 1)
            ps.append(round(mcnemar_exact(w, l), 5))
        summary["contrasts_3seed"][f"{a}_minus_{b}"] = {"delta_pp": dm, "ci95": ci, "per_seed": per_s, "mcnemar_p": ps}
        print(f"  {a:9s} - {b:9s}: {dm:+6.2f} pp {ci} seeds={per_s} p={ps}")

    (root / "c026_3seed_verified_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
