# Outstanding Work & Optional Follow-Ups

## 1. Non-Blocking Polish Items Before Camera-Ready
1. **Manual blinded grading of `C024` qualitative sample:** Grade `results/icml_v3/C024_prefix_continuity/w3_56_prefix_s0/blinded_qualitative_sample_60.jsonl` (unblind with `blinded_qualitative_key_60.jsonl`) to replace/supplement numerical-mention proxies with human-verified rates of valid continuation, explicit revision, and unnecessary recomputation.
2. **Render publication figures:** Run `analysis/make_c034_figures.py` in any Python environment with `matplotlib` installed to render PNG/PDF figures from `results/icml_v3/final_audit/figures/figures_source_data.json`.
3. **Evaluate `C028 notch` on untouched `C027` benchmarks (optional, ~15m GPU):** Because `notch` (`74.27% ± 0.12%` 3-seed GSM8K) emerged as our strongest 64-label policy in `C028`, evaluating its 3 saved adapters on the frozen `C027` suite would directly confirm untouched transfer of the bimodal rule.

## 2. Formally Withdrawn / Deprioritized Items
- **E6 online wall-clock latency:** Not executed; pooled-batch latency estimates formally withdrawn (only generated-token counts retained).
- **C031 (`62-distance`):** Deprioritized per pre-specified decision rule after 3-seed `C025` rejected pure spacing (`+0.23 pp` GSM8K, `0.00 pp` MATH).
- **C032 (`60-target`, `61-timing`):** P2 secondary experiments deprioritized per Codex guidance (prioritizing replicated P0/P1 findings and `C033`).
- **`Llama-3.2-1B` Seed-2 MATH L1–3:** Currently 2-seed matched (`+5.46 pp [+2.31, +8.82]`); disclosed accurately as 2-seed.
