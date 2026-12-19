# Review revision

The manuscript is an anonymous review draft. In source/ use main.tex with pdfLaTeX, BibTeX and two more pdfLaTeX passes on a full TeX installation. The appendix now runs through V on page 31.

In reanalysis/ run python review.py with NumPy to recreate review_stats.txt. Inputs in review_inputs.npz include sorted question-aligned binary outcomes, 16 previously sampled Qwen base grade columns per question, archive lengths, start offsets and observed-token teacher log probabilities. The compressed data contain no decoded text. The mask check reconstructs selections from scores and rules. It does not authenticate exact arrays from past GPU jobs. Comparisons across the legacy allocation and reservation studies change the learning-rate schedule. The asterisk for Reserve56 indicates a different eligible cohort.

In the console output, group 0 indicates a greedy base failure and group 1 a success. Same-arm turnover averages the three unique seed pairs. All cross averages nine combinations. The column labeled sampled uses the empirical fraction of base successes and failures as weights. Only Qwen has sampled reference grades. Negative signs in changes are directional. These retrospective checks use the saved data and do not regenerate samples. The previous verification scripts remain available. See reanalysis/README.md.

The separate planning memo is for the authors. Review the files before any external submission.
