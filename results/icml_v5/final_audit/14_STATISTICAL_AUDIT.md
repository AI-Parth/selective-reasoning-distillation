# 14 — Statistical Rigor & Multiple-Comparison Audit (2026-12-18 03:40 IST)

- **Bootstrap Protocol:** All CIs use `10,000`-draw joint problem-clustered paired bootstrap (resampling problem IDs identically across arms and seeds; never treating repeated seeds as independent questions).
- **Binary Tests:** Exact two-sided paired McNemar tests reported per seed alongside 3-seed paired bootstrap CIs.
- **Estimand Integrity:** Equal-weight benchmark macro-average is ALWAYS reported as primary on multi-benchmark external suites (`C036`, `C046`), with pooled accuracy clearly marked secondary.
- **No Equivalence-from-Null Fallacy:** All non-significant contrasts (`C025`, `C038`, `C043 notch`, `C045`, `C046 P1/P2`) are reported with exact 95% CIs rather than claiming equivalence.
