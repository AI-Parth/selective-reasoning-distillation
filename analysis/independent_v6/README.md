# Reproducing the C051–C056 audit

Analysis date 19 December 2026. Python 3.12 and NumPy 2.5.4 were used. No network or GPU is required. The CSVs and report are immediately readable.

## Recount from the included arrays

Run `python effects.py` inside the extracted folder. This uses `grades.npz` and `references.npz` and writes effects.csv and churn.csv. The latter reference file contains the earlier cached greedy grades and 16-draw matrices. Question IDs are sorted within dataset, with the original greedy vectors checked against the earlier cache. Each entry of the grade file is keyed by run and dataset. Truncation masks start with trunc_. IDs start with ids__. No raw prompts or generated answers are included.

In effects.csv, pp is the item-pooled difference. For the external rows, use macro, macro_ci and macro_p for equal-stratum results. R and K are changes conditional on greedy base failure and success. D is R minus K. softD uses weights from the 16 reference draws. Intervals are paired 95% question bootstrap estimates. Tests use paired signs of the weighted item contributions. Paired results for C052 are in archive order, then seeds 11 and 29. Other runs use ascending seed. The archive sensitivity and seed results are descriptive.

## Full source checks in the original project

Run the scripts by path from the project root with the original results, kaggle and analysis folders available. Keep all audit scripts together. They write under their own directory.

1. inventory.py checks the supplied manifest, adapter ZIP CRCs and names, SVG syntax, all prediction cohorts, summary counts and all multiple-choice grades. It requires PyArrow and writes grades.npz, models.csv and sha256.csv.
2. masks.py reconstructs C051, checks C052 summary metadata and resamples C053. The saved output is masks.txt.
3. spot.py uses Math-Verify 0.9.0 with its dependencies installed. The sample contains 32 open outputs per available dataset per model. The original run used Windows-compatible parsing with timeouts disabled on these local outputs. Regrade only trusted local files. The resulting comparisons are in sample_regrade.csv.
4. effects.py recomputes the main effects. If references.npz is missing it extracts the needed arrays from analysis/review_response/review_inputs.npz.
5. external.py uses the benchmark and training manifests plus the grade arrays. Its output external.txt gives rows in order Strong8−Random8, Strong8−Aligned8, B−A, C−B, C−D. Columns give macro estimate, lower and upper clustered limits and unadjusted sign p. external_flags.csv lists all IDs, heuristic grouping and filter flags.
6. sensitivity.py checks C054, C055, kit and SVG labels and prints crossed bootstraps. Its output is sensitivity.txt. The first interval column gives accuracy and the second D.

The original local predictions, teacher scores, adapter binaries, rating key and remote account material are excluded from the ZIP. Full file hashes in sha256.csv refer to the source tree at audit time. The raw input checks cannot be reconstructed using the compact matrices alone.

