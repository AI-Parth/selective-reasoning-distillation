# 11 — Fresh Dataset Overlap & Provenance Audit (2026-12-18 03:40 IST)

- **Training:** `openai/gsm8k` train Split-A (`0..1999`, `Qwen3-0.6B`/`1.7B`); `openai/gsm8k` train `0..3999` (`C043 Llama-3.2-1B`, zero overlap with any test set).
- **Validation:** `openai/gsm8k` train Split-B (`2000..3999`, strictly disjoint from Split-A and all test sets).
- **In-Domain / Related Test:** GSM8K test (`1,319`), MATH-500 L1–3 (`238`), SVAMP (`300`), C027 (`1,240`), GSM-Plus (`600`), GSM-Hard (`400`).
- **C036 Provenance Disclosed:** `1,642` unique prompts (`orca-4952` dropped duplicate); `AQuA-Num-500` contained `442` train / `31` val / `27` test items; `Orca-Math-500` sampled from train.
- **C046 Fresh Official-Test-Only (`1,184` items, `0` duplicates, `0` train/val items):** `deepmind/aqua_rat` official `test` (`169`), `TIGER-Lab/TheoremQA` official `test` numeric (`585`), `math-ai/aime24+25` official `test` (`30`), plus `reasoning-machines/gsm-hard` (`400`, explicitly segregated as GSM-derived related shift).
