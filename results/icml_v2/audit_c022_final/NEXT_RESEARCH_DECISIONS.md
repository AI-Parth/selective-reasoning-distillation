# Next Research Decisions for Codex & Author Team (C022)

1. **Position the Paper Around the Strongest Verified Pillar (Empirical + Mechanistic Discovery, NOT a Complex Adaptive Algorithm):**
   - Lead with: (a) Local Repair Paradox (`−17.21 pp`), (b) E14/E19 Correction–Execution–Preservation separation (`p < 1e-7`), (c) 3-seed 21-model Inverted-U coverage trade-off (`0% → 100%`), (d) E22 self-preservation equivalence (`aligned_parent ≥ aligned_teacher`), (e) E24 3-seed universal gradient conflict + honest PCGrad null, and (f) E25 realized-coverage generalization (`Llama-3.2-1B` MATH `+5.46 pp` + `Qwen3-1.7B` realized-alignment plateau explanation).
   - Drop/demote unvalidated adaptive supervision (`C021`), single-seed `Qwen3-1.7B` reversal (did not replicate), and fresh-stream `rankmix`/`top2` verifier (null/negative in `C005`). Keep `certifiedE7` (`1857/1857` exact early stopping) as a clean inference-efficiency note if desired.
2. **High-Value Optional Follow-Ups (Only If Desired Before Submission):**
   - **Llama-3.2-1B Larger Cohort:** Mine `6,000` Split-A problems (yielding `~1,000+` eligible failed rollouts instead of `340`) to sharpen the Llama-3.2-1B GSM8K & SVAMP confidence intervals.
   - **Untouched Held-Out Transfer Check:** Evaluate the frozen `E20/E21` 3-seed checkpoints on a completely untouched benchmark (e.g., GSM-Symbolic) to close the test-set reuse critique.
   - **E6 True Online Latency Benchmark:** Run a 15-minute sequential latency measurement if adaptive inference remains in the manuscript; otherwise omit latency claims entirely.
