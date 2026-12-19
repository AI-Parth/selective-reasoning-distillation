# Model and Data Provenance (C001–C033)

## 1. Base & Teacher Models
- **Primary Student:** `Qwen/Qwen3-0.6B` (LoRA rank 8, alpha 16, `lr=2e-4`, AdamW `wd=0`, cosine schedule, `grad_accum=2`, FP16 autocast with `GradScaler`, `enable_thinking=False`).
- **Primary Teacher:** `Qwen/Qwen3-8B` (top-5 renormalized log-probabilities cached on student rollouts).
- **Capacity Comparison Student:** `Qwen/Qwen3-1.7B` → `Qwen/Qwen3-8B` (exact shared tokenizer/vocabulary).
- **Cross-Family Student / Teacher:** `meta-llama/Llama-3.2-1B-Instruct` → `meta-llama/Llama-3.2-3B-Instruct` (family-native chat template and tokenizer; zero Qwen ID reuse).
- **Low-Competence Cross-Family Pilot:** `HuggingFaceTB/SmolLM2-360M-Instruct` → `HuggingFaceTB/SmolLM2-1.7B-Instruct` (baseline `6.97%` GSM8K; documented as low-competence null).
- **Mixed Distilled Parent (C004/E23/C033):** `c0mix_r32_e3` (rank-32, 3-epoch dense mixed GSM8K+MATH student, greedy GSM8K `75.97%–76.19%`, MATH L1–3 `75.63%–76.47%`).

## 2. Training & Development Datasets
- **GSM8K Split-A (`student.jsonl`, `split=="A"`):** Primary training pool; `2,013` eligible failed rollouts (`1,420` unique problems) with `>=256` tokens from first strong disagreement `p0` (`p_teacher < 0.1`).
  - **C026 Common Feasible Cohort:** `1,950 / 2,013` (`96.9%`) traces with `>=8` strong, `>=8` moderate, and `>=64` aligned tokens in `p0..p0+255` (`0` shortages across `strong_{0..8}`, `mod_8`, `rand_8`).
  - **Qwen3-1.7B Cohort (`E25`, `C028`):** `1,073` eligible failed rollouts (`726` unique problems; `515` shared problem IDs with `0.6B`).
- **GSM8K Split-B (`student.jsonl`, `split=="B"`):** Held-out validation pool (`300` rollouts for KD validation; `256` strictly distinct neutral prefixes in `E19`; disjoint gradient probes in `E24` with verified `0` train/probe and `0` fail/correct intersection).
- **E23 Provenance Correction (`C033`):** Original `C016/E23` used consecutive indices `[0:2000]`/`[2000:2256]` (exposing `189` Split-A questions in dev). `C033` enforces strict Split-A mining (`2,000`) and strict Split-B dev (`256`) + `100` `MultiArith` transfer dev with persisted IDs (`c033_split_audit.json`).

## 3. Evaluation Benchmarks & Overlap Verification
- **Primary In-Domain / Transfer Benchmarks:**
  - `openai/gsm8k` test (`n=1,319`, repeatedly evaluated across exploratory & confirmatory cycles — disclosed).
  - `HuggingFaceH4/MATH-500` Levels 1–3 (`n=238`).
  - `ChilleD/SVAMP` (`n=300`), `ASDiv`, `MATH L4–5`, verified numerical perturbations (`E8`, `3,245` problems, `0` train overlap).
- **Prefix Conditioning (`C024`, `E19`):** `587` fresh GSM8K test items (`[576:]` sorted by `sha256(id)`, `0` overlap with E14 `[0:576]`) + `192` deterministic synthetic addition chains (depths `1, 3, 6, 9`).
- **Frozen Untouched Generalization (`C027`, manifest locked `2026-12-16 20:25 IST` prior to GPU eval):**
  - `apple/GSM-Symbolic` (`main`, `n=500`, **related GSM-derived**, `0` exact overlap with GSM8K train/test).
  - `MU-NLPC/Calc-mawps` (`test`, `n=520`, MIT, **independent**, `0` overlap).
  - `ChilleD/MultiArith` (`test`, `n=180`, **independent**, `0` overlap).
  - `math-ai/amc23` (`test`, `n=40`, **independent competition math**, `0` overlap).
