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
## Expanded evidence tables

Use Python 3 and NumPy in the directory containing this README. Run

    python verify.py
    python tables.py

The first script reproduces the central comparisons. The second produces tables.tex for the expanded manuscript. It uses the functions defined in verify.py without running its command-line analysis. Run the scripts separately so their random number streams start from the specified seeds. The final table file contains 41 commands. Copy it to the LaTeX source directory to regenerate the appendix tables. The illustrative arithmetic example, narrative estimates, main tables and figures are separately typeset.

- extended.npz adds archived binary outcomes, stop flags, local evaluation rates and gradient reports. An array suffix of _stops denotes the generation length limit. Within a dataset, outcomes use the same sorted question keys as the primary file. The 18 overlapping policy vectors agree.
- error and random give 32-label span experiments, e4b uses common indices, dir and e11 vary position, e12 adds a regularizer and e13b partitions the predicted horizons. e15 and e16 vary grouping. c021 varies reservation counts. e22 varies the target source and e25 varies the model pair.
- Arrays ending __local are rates of agreement at successful substitutions, unsuccessful substitutions, previously agreeing positions and all probe tokens. They contain summary rates only. fork_redraw contains binary original and substituted grades for the separate two-branch experiment. horizon contains the preview length and two reported AUROCs. prospective contains archived rank correlations and coefficients of determination.
- e24 arrays ending in cos0 through cos3 are the four gradient comparisons in manuscript order. Rows are steps 0, 10, 50, 150 and 167. Columns give global cosine, first and second norm, negative microbatch fraction and 28 layer cosines. c020 logs give updates, training seconds, projection count and mean gradient cosine. The joint baseline lacks a separate cosine and stores NaN there.
- fork_ and prefix_ identify the first and edited continuation experiments. D and E denote correct and incorrect prompts. Final chain digits give depth. suffix_check records the count of rows and disagreements between grading paths. transfer_ identifies the early suite and cont_ the separate mixed-parent continuation. validation.csv contains anonymized run group, validation loss, agreement and accuracy for the exploratory validation analysis.

The two-branch experiment differs from the original archived-failure probe. Do not replace the number of original successful substitutions by the number of correct substituted branches in the second experiment. The supplied outputs permit recounting, not independent reconstruction of raw prompts, checkpoint weights or training jobs.

