# Selective Reasoning Distillation, Decision Horizons & Adaptive Stopping

Research codebase, experimental pipelines, statistical audits, and LaTeX manuscripts studying token-level supervision, repair–retention dynamics, decision horizons, and adaptive test-time stopping in small mathematical reasoning models.

**Author:** Parth Asati ([AI-Parth](https://github.com/AI-Parth)) — `parthasati.24@kgpian.iitkgp.ac.in`

---

## Research Overview

This repository consolidates three closely related empirical investigations on small language models (`Qwen3-0.6B`, `Qwen3-1.7B`, `Llama-3.2-1B-Instruct`, `SmolLM2-360M`) distilled from larger same-family teachers (`Qwen3-8B`, `Llama-3.2-3B-Instruct`, `SmolLM2-1.7B`) across GSM8K, MATH-500 (Levels 1–3), SVAMP, and extended mathematical reasoning suites:

1. **Which Tokens Should a Student Revisit? Repair and Retention in Selective Reasoning Distillation**
   - **Manuscripts:** [`paper/submission27/main.tex`](paper/submission27/main.tex) ([PDF](paper/submission27/ICML2027_Manuscript.pdf)) and the revised manuscript in [`analysis/icml_v7/paper/main.tex`](analysis/icml_v7/paper/main.tex) ([PDF](analysis/icml_v7/ICML2027_Revised.pdf)).
   - **Core Findings:**
     - Decomposes accuracy changes into **Repair** ($R$: fixing initially missed questions) and **Retention** ($K$: preserving initially solved questions), alongside pairwise correctness churn.
     - On a fixed archive of 2,013 failed `Qwen3-0.6B` trajectories, globally selecting high-surprise tokens improves local fork imitation yet degrades GSM8K accuracy (`57.44%` vs `64.22%` base). Restricting candidate positions to 256-token windows anchored at the first disagreement recovers `+9.46 pp`, and equalizing per-window quotas (`Rank 64`) adds another `+3.90 pp` (`70.80%`).
     - At a fixed 64-token quota, replacing 8 of 64 aligned targets with strong teacher disagreements (`Strong8`) outperforms position-matched random selection (`Random8`) by `+3.13 pp` across three fresh rollout archives on GSM8K and replicates in `Llama-3.2-1B` (`+2.35 pp` vs `Aligned8`), with gains concentrated on previously missed problems.

2. **When Can a Small Reasoning Model Stop Sampling?**
   - **Reproducible Audit Package:** [`analysis/adaptive_vote/`](analysis/adaptive_vote/) (see [`analysis/adaptive_vote/README.md`](analysis/adaptive_vote/README.md)).
   - **Core Findings:**
     - Retrospective audit of adaptive stopping rules (`Lead-2`, `Lead-3`, exact fixed-vote bounds, `Repeat`, `W4`) across all 1,319 GSM8K, 238 MATH-500 L1–3, and 300 SVAMP test problems, comparing token savings against full self-consistency and larger greedy Qwen3 models (`1.7B`, `4B`, `8B`).

3. **Easy to Find, Late to Matter: Where a 0.6B Reasoner Departs from Its 8B Sibling, and When It Counts**
   - **Manuscripts:** [`paper/main.tex`](paper/main.tex) ([PDF](paper/main.pdf)), [`paper/study.tex`](paper/study.tex) ([`paper/ForkStudy.pdf`](paper/ForkStudy.pdf)).
   - **Core Findings:**
     - Quantifies token-level divergence between `Qwen3-0.6B` and `Qwen3-8B` across 3.8M tokens, establishing that locating forks is easy (AUROC 0.93) while judging whether a fork flips the final answer is near-chance locally (AUROC $\approx 0.5$) and only becomes predictable over a ~256-token decision horizon.
     - Demonstrates that error windows sized to the decision horizon match dense on-policy distillation with 29% of supervised tokens, and evaluates a full Gate × Fix test-time compute grid.

---

## Repository Structure

| Path | Description |
| --- | --- |
| `paper/` | LaTeX sources, TikZ/vector figures, tables, bibliographies, and compiled PDFs (`main.tex`, `study.tex`, `dec17/`, `submission27/`). |
| `analysis/` | Statistical verification scripts, bootstrap & sign-randomization tests, figure generators, and standalone reproducibility audits: |
| `analysis/icml_v7/` | Revised manuscript source (`paper/`), build scripts, figures, and execution audit bundles (`C057–C060`). |
| `analysis/independent_v6/` | Standalone audit for `C051–C056` (`effects.py`, `inventory.py`, `masks.py`, `external.py`, `sensitivity.py`, compact `grades.npz` & `references.npz`). |
| `analysis/adaptive_vote/` | Self-contained decision audit for adaptive test-time stopping (`run_all.py`, `validate.py`, `observations.json.gz`, generated CSVs and PDF figures). |
| `analysis/review_response/` | Revision source and compact reanalysis package (`reanalysis/review.py`, `review_inputs.npz`). |
| `kaggle/` | Numbered experiment training, scoring, rollout, and evaluation pipelines (`01_baselines/` through `88_c052_rand_lora_ctrl/`). |
| `results/` | Structured experimental summaries, preregistrations, evaluation manifests, JSON metrics, and figures across campaign waves (`icml_v2`–`icml_v7`, `baselines/`, `students_eval*`, etc.). |
| `local_runs/` | Local training and baseline quantization scripts (`train_lora.py`, `train_critic.py`, `quant_baselines.py`, `rft_select.py`). |
| `wave3/` | Staged multi-seed experiment builders, mask validators, and aggregation scripts. |
| `verify_study/` | Packaged replay bundle for verifying fork-study metrics and plots. |

---

## Quick Reproduction

### 1. Adaptive Stopping Audit (`analysis/adaptive_vote`)
No GPU, network access, or model weights are required (uses compact `observations.json.gz`):

```bash
cd analysis/adaptive_vote
python -m pip install -r requirements.txt
python run_all.py
```

### 2. Selective Distillation Audit (`analysis/independent_v6`)
Recomputes main paired accuracy, repair ($R$), retention ($K$), $D = \Delta R - \Delta K$, and churn tables from `grades.npz` and `references.npz`:

```bash
cd analysis/independent_v6
python effects.py
```

### 3. Revision Reanalysis (`analysis/review_response`)
Reproduces paired statistics from `review_inputs.npz`:

```bash
cd analysis/review_response/reanalysis
python review.py
```

### 4. Building the LaTeX Manuscripts
Requires a full TeX Live or MiKTeX distribution (`pdflatex`, `bibtex`, `tikz`, `natbib`, `booktabs`, `microtype`, `hyperref`):

```bash
cd paper/submission27
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

---

## Note on Excluded Large Artifacts

To comply with GitHub file-size limits, multi-gigabyte binary checkpoints and raw generation dumps are excluded via [`.gitignore`](.gitignore):
- LoRA adapter weights (`*.pt`) and zipped adapter archives (`>100 MB`)
- Raw per-question rollout logs (`*.jsonl`) and full hidden-state / log-probability dumps (`*.npy`, large `*.npz`)
- Duplicated Kaggle dataset staging folders (`kaggle/*_ds/`), local caches (`texcache/`, `.kaggle-deps/`, `local_test/`), and raw execution logs (`*.log`)

All experiment code, analysis & statistical audit scripts, summary JSON/CSV tables, compact reproducibility bundles (`observations.json.gz`, `grades.npz`, `references.npz`, `review_inputs.npz`), figures, and full LaTeX manuscripts are included in this repository.

---

## Contact

For questions, data access, or collaboration inquiries, contact **Parth Asati** (`AI-Parth`) at `parthasati.24@kgpian.iitkgp.ac.in`.
