"""Cross-experiment meta-analysis (exploratory, post hoc), 16 Dec 2026.

All arms share: Qwen3-0.6B base, 2,013 eligible failed split-A rollouts, 128,832 labels/epoch,
2 epochs (167 optimizer steps), LoRA r8, AdamW 2e-4, clip 1.0, seed 0, greedy eval on GSM8K test.
Numbers are copied from the verified stats / mask audits cited in GEMINI_TO_CODEX.md and audit JSONs.
Arms differ in mask composition only. This is a descriptive dose-response across experiments,
NOT a randomized comparison; arms come from different kernels (E5, E15, E16, C006, E21, E22).
"""
import numpy as np

# name, family, gsm_acc(%), mean_nll, p50_nll, regressions(C->I) or nan, repairs(I->C) or nan
ARMS = [
    ("fixed_64",        "E5",   69.83, 0.7119, 0.0025,  99, 173),
    ("random_alloc",    "E5",   70.89, 0.6818, 0.0021,  99, 187),
    ("kl_prop",         "E5",   73.69, 0.8807, 0.0129,  84, 209),
    ("heur_persist",    "E5",   72.02, 0.8091, 0.0072,  89, 192),
    ("cgd_learned_cf",  "E5",   69.22, 0.6810, 0.0014, 120, 186),
    ("sparse_topkl",    "E5",   52.62, 2.8403, 1.8301, 291, 138),
    ("random_iso",      "E15",  73.39, 0.5715, 0.0007, np.nan, np.nan),
    ("random_contig",   "E15",  72.93, 0.5490, 0.0006, np.nan, np.nan),
    ("highnll_iso",     "E15",  74.30, 1.8661, 0.7188,  84, np.nan),
    ("highnll_contig",  "E15",  72.71, 1.2925, 0.0797, np.nan, np.nan),
    ("hybrid_full",     "E16",  73.84, 1.6928, np.nan,  85, 212),
    ("no_continuation", "E16",  74.07, 1.8344, np.nan,  83, 213),
    ("no_uniform",      "E16",  73.01, 1.6874, np.nan,  94, 210),
    ("cov_0",           "C006", 70.74, 2.2164, 1.2070, 121, 207),
    ("cov_8",           "C006", 72.86, 2.1807, 1.2012, 103, 217),
    ("cov_16",          "C006", 73.46, 2.1274, 1.1709,  89, 211),
    ("cov_32",          "C006", 74.37, 1.9303, 0.5127,  79, 213),
    ("cov_48",          "E21",  74.91, 1.4821, 0.0039,  83, 224),
    ("cov_56",          "E21",  73.46, 1.0402, 0.0004,  82, 204),
    ("cov_64",          "E21",  68.92, 0.0565, 0.0000,  85, 147),
    ("aligned_teacher", "E22",  72.63, 1.9294, np.nan,  91, 202),
    ("random_posmatch", "E22",  73.77, 1.9565, np.nan,  88, 214),
    ("middle_nll_rank", "E22",  71.65, 2.0937, np.nan,  95, 193),
]

names = [a[0] for a in ARMS]
acc = np.array([a[2] for a in ARMS]); nll = np.array([a[3] for a in ARMS])
reg = np.array([a[5] for a in ARMS], float); rep = np.array([a[6] for a in ARMS], float)

def r2(y, yh):
    return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)

def loo_quad(x, y, deg=2):
    errs = []
    for i in range(len(x)):
        m = np.ones(len(x), bool); m[i] = False
        c = np.polyfit(x[m], y[m], deg)
        errs.append(y[i] - np.polyval(c, x[i]))
    return np.array(errs)

print("=== 1. GSM8K accuracy vs mean teacher NLL of the label set (all 23 arms)")
for deg in (1, 2, 3):
    c = np.polyfit(nll, acc, deg)
    print(f"deg{deg}: R2={r2(acc, np.polyval(c, nll)):.3f}  LOO-RMSE={np.sqrt(np.mean(loo_quad(nll, acc, deg)**2)):.2f} pp")
c2 = np.polyfit(nll, acc, 2)
print(f"quadratic vertex at mean NLL = {-c2[1]/(2*c2[0]):.2f} nats")

print("\n=== 1b. Excluding sparse_topkl (global window, answer-tail labels)")
m = np.array([n != "sparse_topkl" for n in names])
for deg in (1, 2):
    c = np.polyfit(nll[m], acc[m], deg)
    print(f"deg{deg}: R2={r2(acc[m], np.polyval(c, nll[m])):.3f}  LOO-RMSE={np.sqrt(np.mean(loo_quad(nll[m], acc[m], deg)**2)):.2f} pp")
c2m = np.polyfit(nll[m], acc[m], 2)
print(f"vertex = {-c2m[1]/(2*c2m[0]):.2f} nats; predicted sparse_topkl at 2.84: {np.polyval(c2m, 2.8403):.1f} (observed 52.62)")

print("\n=== 2. Within the 256-window family only (E15/E16/C006/E21/E22), piecewise view")
win = np.array([a[1] in ("E15", "E16", "C006", "E21", "E22") for a in ARMS])
order = np.argsort(nll[win])
for i in np.flatnonzero(win)[order]:
    print(f"  {names[i]:16s} NLL={nll[i]:.3f}  GSM={acc[i]:.2f}  reg={reg[i]:.0f}  rep={rep[i]:.0f}")

print("\n=== 3. Regressions vs accuracy decomposition (arms with both counts)")
ok = ~np.isnan(reg) & ~np.isnan(rep)
net = rep[ok] - reg[ok]
print(f"corr(acc, -reg) = {np.corrcoef(acc[ok], -reg[ok])[0,1]:.3f}; corr(acc, rep) = {np.corrcoef(acc[ok], rep[ok])[0,1]:.3f}")
ok2 = ok & m
print(f"excluding sparse: corr(acc,-reg)={np.corrcoef(acc[ok2], -reg[ok2])[0,1]:.3f}  corr(acc,rep)={np.corrcoef(acc[ok2], rep[ok2])[0,1]:.3f}")
sd_reg = np.std(reg[ok2]); sd_rep = np.std(rep[ok2])
print(f"excluding sparse: SD(reg)={sd_reg:.1f}  SD(rep)={sd_rep:.1f}  (which transition carries more between-arm variance)")

print("\n=== 4. Coverage curve: regressions vs max unsupervised gap; repairs vs strong labels / rollout (seed 0, from coverage_reanalysis.txt)")
gap = np.array([30.763, 23.624, 13.578, 7.611, 6.867, 7.095, 7.717])
strong = np.array([19.627, 19.627, 19.627, 19.379, 14.695, 7.954, 0.0])
moderate = np.array([22.665, 21.684, 19.706, 11.151, 1.28, 0.046, 0.0])
aligned = np.array([0.339, 0.355, 0.385, 0.523, 0.75, 0.875, 1.0])
creg = np.array([121, 103, 89, 79, 83, 82, 85.]); crep = np.array([207, 217, 211, 213, 224, 204, 147.])
for lab, x in (("max_gap", gap), ("aligned_share", aligned), ("moderate_count", moderate)):
    print(f"  corr(reg, {lab}) = {np.corrcoef(creg, x)[0,1]:+.3f}   (first 4 arms only: {np.corrcoef(creg[:4], x[:4])[0,1]:+.3f})")
print(f"  corr(rep, strong) = {np.corrcoef(crep, strong)[0,1]:+.3f};  repairs at 8 strong/rollout = {crep[5]:.0f} vs {crep[3]:.0f} at 19.4 (saturation)")

print("\n=== 5. Capacity contrast (seed 0): composition change produced by 50% floor")
print("  Qwen3-0.6B: aligned 0.339->0.523, moderate 22.7->11.2, strong 19.6->19.4; GSM +3.64, reg 121->79")
print("  Qwen3-1.7B: aligned 0.486->0.569, moderate 22.0->16.7, strong 10.9->10.9; GSM -2.20, reg 60->77")
print("  => same intervention removes ~5-11 moderate labels/rollout in both; sign flips. Moderate tokens look harmful at 0.6B, useful at 1.7B.")
