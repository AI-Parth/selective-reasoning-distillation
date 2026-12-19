# Reanalysis of selective reasoning distillation

Run python verify.py using Python 3 with NumPy installed. The script reads outcomes.npz alongside it. estimates.txt contains an example run. No external data, model weights, network or GPU are needed.

## Data layout

Each array named policy_sN__dataset is a binary vector of correctness for one fitted run. Rows are in common sorted question identifier order within a dataset. The base model arrays omit the seed. Policy comparisons use the same questions across all three seeds. Never pool the seeds as independent questions. An absent seed means that arm was not part of a full three-seed comparison. The script skips those arms in the overview.

- e5_kl_prop, e5_sparse_topkl and e5_fixed_64 are Span, Global and fixed spans.
- c006_cov gives the percentage of 64 slots reserved. The 12_5pct arm reserves eight.
- c026_strong_8 and c026_strong_0 are Strong8 and Aligned8 on Qwen3-0.6B. The mod and rand controls use the same 56 anchors. c043_llama32 is the Llama replication.
- wave57 is the spacing comparison. wave58_notch and wave58_retain denote TwoBand and Reserve32. wave59 is the Qwen3-1.7B comparison.
- c044, c045 and c048 denote ranking, factorial and position or target experiments. cap prefixes distinguish nested prefix evaluations from the main results.
- keep arrays remove exact prior matches, strict retains the more restrictive GSM-Hard subset, dedup removes one Orca-Math duplicate, and cluster identifies GSM-Plus template groups. The masks are precomputed, since prompt texts are omitted.

The script resamples question differences via multinomial counts. Intervals and Monte Carlo sign-test probabilities may differ slightly from the paper due to fresh random draws. Point estimates are computed before rounding.

## Scope

This is a reanalysis of stored grades. It cannot regenerate predictions, independently grade solutions, reproduce training, recompute overlap from raw prompts or recover the separate local substitution probe. It contains no raw solutions, model files, reviewer identities or credentials.
