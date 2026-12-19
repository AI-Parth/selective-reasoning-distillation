# ICML Wave 3 | Continuation and supervision placement

**Staged only.** No live submissions, scheduled jobs or quota checks. Gemini owns folders 48–55. Check its latest handoff and private job states, reconcile downloads and verify free quota before releasing this queue. The release switch is a manual acknowledgment. It does not poll Gemini. Only use private, authorized compute within platform limits.

## Proposed order and decision rules

1. **56-prefix.** Evaluate the eight existing E19 adapters on the same 587 GSM questions and 192 deterministic addition chains (48 each at depths 1, 3, 6, 9). Give the correct intermediate step D, a perturbed step E, omit the last line, or substitute an equivalent arithmetic expression. Save suffix text, grades with and without the prefix, and finishing reason. The primary comparison is the difference in D-minus-E accuracy between proportional and sparse models in seeds 1 and 2. Test whether the omission and reformulation controls distinguish dependence on the supplied result from copying. The original E19 cohort has already been inspected. This is a diagnostic replay. Omission can leave an empty prefix. An expression also introduces an arithmetic operation.
2. **57-spacing.** Primary training comparison is spread minus cluster on GSM8K. Secondary endpoints are D-minus-E sensitivity, numeric mentions, MATH and truncation. Random is a third control. Freeze the 16-slot mask's strong and moderate positions, both endpoint inclusion flags and aligned counts by 64-position region and NLL bin. Move aligned labels only. Mean longest gaps were 12.78, 28.69 and 21.70 for spread, cluster and random. Mean teacher NLL ranged from 2.12533 to 2.12537. If spacing changes without a reproducible behavioral gain, drop the spacing claim.
3. **58-band-small and 59-band-large.** Compare swap minus retain on both Qwens. Replace at most four moderate positions with nearby aligned positions within two tokens in the same 32-token bin. Changes average 3.62 and 3.99 labels, with mean gap drift under .01 tokens. Compare the 1.7B effect minus the 0.6B effect. The full notch policy in 58 also changes strong counts and spacing. It is exploratory. Cohorts and optimizers differ between sizes, so this cannot establish a capacity law.
4. **60-target.** All three arms reproduce the E22 position digest 04127abc87ab1dc8. Test top-five soft versus one-hot on aligned extras, then soft versus reversed assignments of ranks 2–5 at fixed top-one and entropy. Primary endpoint is MATH L1–3. Core teacher labels remain unchanged. Use the parent results from Gemini as context.
5. **61-timing.** Early, late and interleaved schedules give every trace one half-reservation epoch and one zero-reservation epoch. Compare early minus late first. Warmup versus zero is a separate 15-step learning-rate experiment. Check validation losses at steps 1, 3, 5, 10, 15 and 30. This tests timing, without attributing effects to curvature or optimizer drift.
6. **62-distance.** Compare uniform16, greedy nearest-label distance reduction and a carry variant that adds eight distance units for the first digit of a repeated numeric string. This Qwen-specific heuristic uses digit IDs checked against the tokenizer. Repetition is a proxy for dependencies. Compare carry with adaptive directly before attributing any benefit to numerical reuse.

Seed 0 is the pilot for 57–62. Seeds 1 and 2 are packaged for replication. Run all planned primary contrasts even if pilot signs disagree, subject to compute availability. Prioritize 56 and replicated 57 if compute is scarce. Avoid duplicating any completed work. The full package has 19 private kernel folders and 57 training runs across three seeds, plus eight evaluation-only adapter replays. Measure actual session and GPU hours separately. No runtime estimate is assumed.

## Launch and scoring

Use Python 3.11+ with NumPy and the Kaggle CLI on PATH. Run from this folder. Each seed/job folder contains only run.py and kernel-metadata.json. Profiles follow the original private dataset and adapter owners. No credentials are packaged. Confirm all referenced sources are still available, two T4 devices are available, and the CLI is authenticated to the named owner. Use the existing authorized profile configuration. A missing owner match blocks submission.

    python launch.py
    python launch.py 57 --seed 0 --action push --gemini-finished
    python launch.py 57 --seed 0 --action status
    python launch.py 57 --seed 0 --action download

Replace 57 with one selected number. Job 56 exists only in seed0. A submission attempt reserves a local ledger entry. On failure reconcile the remote version before clearing a stale entry. Download only after completion. Each download needs a new destination and creates paired.json after checks. A partial download must be reconciled before retrying. For already downloaded working directories use python score.py PATH. To summarize after all three seeds have been downloaded:

    python aggregate.py 57 spread cluster
    python aggregate.py 59 swap retain 58
    python aggregate.py 60 soft permute
    python aggregate.py 61 early late
    python aggregate.py 62 carry adaptive

The scripts use 5,000 paired question bootstrap samples, with seeds retained together in aggregate.py. Exact paired binary tests are unadjusted. Treat comparisons as exploratory, correct for multiple comparisons within each declared family before reporting, report every seed and retain null findings. Never interpret number mentions as proof of arithmetic use. Grade a blinded sample for valid continuation, explicit revision, unnecessary recomputation and loops before making mechanism claims. Evaluate final claims on a genuinely untouched set.

## Local verification

The prepared kernels are self-contained apart from their Kaggle inputs and online dependencies. Run validate.py, archive_check.py and smoke.py from a copy in the original Research workspace to use the local archive. Build scripts depend on original folders 40, 44 and 46. To regenerate after editing shared helpers run build.py once per seed with argument 0, 1 or 2. Revalidate after regeneration. Do not regenerate inside a live submission.

Validation checked imported scripts, private metadata, real masks on 2,013 and 1,073 traces, 1,099 archived prefix pairs, synthetic arithmetic, and E22 target controls. smoke.py uses simulated predictions. archive_check.json reports actual archived E14/E19 measurements. No new training or live inference was performed. Kaggle network, package installation, accelerator memory and private input access remain untested. Mixed precision skipped steps fail the run to avoid budget drift. Baselines are rerun alongside interventions for matched comparison.
