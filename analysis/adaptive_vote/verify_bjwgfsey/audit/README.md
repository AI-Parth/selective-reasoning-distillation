# When Can a Small Reasoning Model Stop Sampling?

## Reproduce the decision audit

Extract the archive into a new directory. Use Python 3.12 with NumPy and ReportLab. The tested versions are recorded in requirements.txt. No GPU, API, raw text, environment variables, or model downloads are required once dependencies are installed.

    python -m pip install -r requirements.txt
    python run_all.py

This regenerates all CSVs and the four PDF figures under paper/. It checks the results against SHA-256 values from the tested environment. Other software versions may change floating-point or PDF bytes. If a check fails, compare numerical values with a clean copy of this archive. Run validate.py for just the finite-sequence and per-record tests. The validation and analysis scripts use only observations.json.gz. Historical summaries are included separately for context.

## Data dictionary

observations.json.gz is gzipped JSON keyed by public benchmark question ID. G denotes all 1,319 GSM8K test questions, M the 238 MATH-500 questions at levels 1–3, and S the 300 SVAMP test questions. Each candidate is [answer group, archived correctness, generated token count]. Groups are integers local to a question, stream and grouping rule. A zero group means no vote. A zero grade means incorrect. Both consume the full recorded length. Never compare group integers across streams. Greedy entries use [correctness, generated tokens].

- mix is the original mixed 0.6B student, stream A. fresh is stream B with different generation and extraction. Only fresh is available for SVAMP.
- regroup and boxed use stream A's same generations and grades with alternative grouping. base and gsm are the unadapted and GSM8K-only students.
- mix0, base0 and gsm0 are the corresponding greedy outputs. The 1.7, 4 and 8 keys are larger greedy Qwen3 models.
- Candidate group IDs are anonymous. The records contain no prompts, solution text, model weights or credentials. Grading and training cannot be reproduced from these data alone.

## Paper map

| File | Content |
| --- | --- |
| policies.csv, paired.csv | All fixed prefixes and primary stopping rules, paired intervals, wins, losses and exact unadjusted tests |
| alternatives.csv, bounds.csv | Alternative rules and exact fixed-vote policies. In bounds, savings is exact versus full and saved is Lead-2 versus exact |
| transitions.csv, cost_split.csv, tails.csv, length.csv, strata.csv | Cap changes, group contributions, lengths and cost concentration |
| shuffle.csv, matched.csv, efficient.csv | Random budget assignment, full-prefix mixtures, exact-exit mixtures |
| quality.csv, parser.csv, sensitivity.csv, censor_tests.csv | Group diagnostics, extraction changes and length exclusions |
| batch.csv, permutations.csv, scale.csv | Batch charges, order sensitivity and larger-model contrasts |
| historical.json, inputs.json | Earlier recorded aggregates and source digests. These provenance files are preserved during replay |

M2 and M3 denote Lead-2 and Lead-3 at cap 16. M2-4 and M2-8 reduce the cap. V denotes a full vote. Safe is the sufficient strict margin condition, while bounds.py accounts for first-appearance ties. Repeat uses first-to-repeat with plurality fallback. W4 uses four-answer windows. Savings are percentages of reference tokens, positive when the policy uses less. Differences in correctness rates are percentage points. All inference costs assume ordered replay. No measured latency or end-to-end energy reduction is claimed.

The primary decisions are retrospective. The two streams reuse questions and a fitted checkpoint. Sampling-order permutations reuse all candidates. No confidence interval in this package reflects training-seed uncertainty.
