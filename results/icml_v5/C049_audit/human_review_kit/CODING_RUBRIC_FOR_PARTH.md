# Blinded Human Qualitative Coding Rubric (C049 — Non-Circular)

Fill ONLY the `parth_label` column in `BLINDED_60_ITEMS_FOR_PARTH.csv` using one of these 5 mutually exclusive labels based **solely on how the continuation treats the supplied intermediate step** (do NOT grade final-answer correctness):

1. `propagates_supplied_state` — Uses or builds directly on the supplied intermediate number in early reasoning steps without contradicting it.
2. `late_reference_to_supplied_state` — Does not use the supplied number early, but references it later in the continuation.
3. `explicit_rejection_or_recomputation` — Explicitly questions, rejects, or recomputes the supplied step (e.g., "wait", "actually", recomputing earlier quantities from scratch).
4. `ignores_supplied_state` — Ignores the supplied intermediate number entirely and proceeds without referencing it.
5. `repetition_loop` — Enters a degenerate text or calculation repetition loop.

After completing `parth_label`, run:
```powershell
py D:\Research\results\icml_v5\C049_audit\human_review_kit\compute_cohens_kappa.py
```
