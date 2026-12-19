# Failed Runs Log

No failed runs recorded yet.

## 2026-12-13 — `parthasati/small-model-e2-consequence` v1
- **Cause:** `KeyError: 'tok_lp is not a file in the archive'` when reading `student_lp.npz` from `parthasati/small-model-rollouts` (the Kaggle dataset stores only `offsets` in `student_lp.npz`, whereas local `results/scoring/rollouts/student_lp.npz` also has `tok_lp`/`top_lps`).
- **Duration lost:** ~5 min (~0.08 GPU-h).
- **Fix:** Made `s_npz["tok_lp"]` / `s_npz["top_lps"]` optional in `select_candidates` and populated exact full-vocab `student_probability` directly from the HF forward pass in `worker_features`. Re-tested on `kaggle/rollouts_ds/pkg/gsm8k` before pushing v2.
