# Research snapshot, 17 December 2026

Use paper.md as the editable master. Run python build.py on Windows with Georgia, Calibri and ReportLab to regenerate the seven-page review PDF and article-class LaTeX export. The PDF includes an additional forest plot. The LaTeX export has the numeric results in text and tables. It has not been compiled or converted to conference style. This archive is for internal use.

## Verification

Run python check_results.py with NumPy in the extracted folder. outcomes.npz contains binary correctness in sorted question-ID order, without questions, answers, model text or weights. The base vector covers GSM8K. The primary comparisons resample questions 10,000 times after averaging over the same three seeds. Intervals are unadjusted. The conditional selection of contrasts and shared test feedback preclude confirmatory interpretation.

For raw-file verification run python paper/dec17/recount.py from the research repository with results/baselines and results/icml_v3 present. This checks item identity, grades as stored, seed metadata, masks across seeds, and cap lengths. It does not regenerate text or independently judge free-form answers. The last rows for each dataset give 64 minus 48 at 1024, at 4096, their change, and pilot swaps for the small and large Qwen. The C022 scripts and summaries cover earlier runs. Full original outputs are external to this bundle.

## Evidence and closeout

- C023 preflight was recorded. C024 shows a 17.80 point prefix interaction, but omission indicates sensitivity to corruption. C025 gives little support for spacing in this regime. C026 provides the strongest controlled result. The 16-position extension is a different mask design.
- C027 covers older checkpoints. GSM-derived templates share structure. Independent transfer for C026 remains unmeasured. C029 establishes cap sensitivity for earlier masks only. C030 is retrospective. Five correct selections in 18 runs are close to the 4.06 expected under uniform per-run selection.
- C028 pilot swap minus retain on GSM8K is −0.76 [−2.58, 1.06] at 0.6B and +1.36 [−0.15, 2.88] at 1.7B. MATH gives +2.10 and +1.68. Both models have only seed zero in this snapshot. Cohorts differ. The latest handoff at 10:35 IST listed four replications running. No final C031–C034 deliverables were visible. Reconcile those decisions, run logs and cost records with the final handoff.
- Freeze C026 strong 8 versus 0 as the main existing contrast. Before inspecting fresh outputs specify independent problem families, disjointness and duplicate checks, grading rules, caps and a family-level bootstrap where templates repeat. Evaluate the same three seeds and compare against random and moderate as secondary controls. Report all signs and intervals. Preserve a bounded GSM8K claim if external results are null.
- Regrade paired answer changes blind to policy, especially parser failures and truncations. Complete the dataset provenance and overlap checks, compute and license disclosures, literature and citation audit, reproducibility appendix, anonymization and conference formatting before submission. Keep this internal archive separate from any anonymous supplement.
