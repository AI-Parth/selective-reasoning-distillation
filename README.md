<div align="center">

# Selective Reasoning Distillation, Decision Horizons & Adaptive Stopping

**Can a 0.6B model surpass a full-precision 1.7B model on mathematical reasoning — and which tokens should a teacher actually supervise?**

[![Author](https://img.shields.io/badge/Author-AI--Parth-1D4ED8?style=flat-square&logo=github)](https://github.com/AI-Parth)
[![GSM8K Peak (0.6B)](https://img.shields.io/badge/GSM8K%20(0.6B)-84.31%25%20(%2B20.1%20pp)-059669?style=flat-square)](#1-pushing-a-06b-reasoner-past-full-precision-17b)
[![MATH-500 L1-3 Peak (0.6B)](https://img.shields.io/badge/MATH--500%20L1--3%20(0.6B)-86.13%25%20(%2B16.8%20pp)-7C3AED?style=flat-square)](#1-pushing-a-06b-reasoner-past-full-precision-17b)
[![Models](https://img.shields.io/badge/Models-Qwen3%20%7C%20Llama--3.2%20%7C%20SmolLM2-0F766E?style=flat-square)](#repository-structure)
[![Reproducibility](https://img.shields.io/badge/Audits-Self--Contained%20CPU%20Replay-D97706?style=flat-square)](#quick-reproduction)

*Complete research codebase, training & evaluation pipelines, statistical audits, interactive figures, and LaTeX manuscripts by **Parth Asati** ([AI-Parth](https://github.com/AI-Parth)).*

[Accuracy Progression](#1-pushing-a-06b-reasoner-past-full-precision-17b) ·
[Decision Horizon](#2-the-256-token-decision-horizon) ·
[Selective Distillation](#3-selective-reasoning-distillation-allocation-vs-ranking) ·
[Adaptive Stopping](#4-adaptive-test-time-stopping) ·
[Manuscripts & Code](#repository-structure) ·
[Reproduce](#quick-reproduction)

</div>

---

## Executive Summary

| Research Question | Headline Finding | Key Numbers |
| :--- | :--- | :--- |
| **How far can a 0.6B reasoner go?** | Horizon-matched distillation + adaptive stopping + verifier/pairwise ranking pushes `Qwen3-0.6B` past **full-precision `Qwen3-1.7B` greedy** (`82.3% / 81.9%`). | **GSM8K:** `64.2% → 84.31%` (`+20.1 pp`)<br>**MATH L1–3:** `69.3% → 86.13%` (`+16.8 pp`) |
| **When is a reasoning fork decided?** | Finding teacher disagreements is easy (**AUROC 0.93**), but judging whether a fork flips the final answer is near-chance locally (**AUROC ≈ 0.50**) until a **~256-token horizon**. | **256-tok window:** `74.9%` GSM8K using **29%** of dense KD tokens (vs `68.4%` at 32 tok) |
| **Why does global surprise ranking fail?** | Global top-surprise pooling concentrates labels on long failing traces and destroys previously solved problems (**57.44%**). Windowing + equal per-trace quotas recover **`+13.36 pp`**. | **Windowing:** `+9.46 pp`<br>**Equal Quota:** `+3.90 pp`<br>**Strong8 vs Random8:** `+3.13 pp` (3 fresh archives) |
| **When can voting stop early?** | A simple two-vote lead (`Lead-2`) matches `Qwen3-1.7B` greedy in **3.4–4.5 samples**; `certifiedE7` gives exact zero-loss early exit for weighted voting. | **Token Savings:** `~48–49%` vs fixed `V8` on GSM8K; `certifiedE7` cuts tokens `23.4%` with **0** answer changes |

---

## 1. Pushing a 0.6B Reasoner Past Full-Precision 1.7B

A central thrust of this project was systematically closing the **29-point gap** between `Qwen3-0.6B` (`64.2%` GSM8K) and its `Qwen3-8B` sibling (`93.5%` GSM8K) — combining **targeted distillation**, **test-time sampling**, **adaptive stopping**, **verifier-weighted voting**, **model cascades**, and **pairwise discordant ranking**.

<p align="center">
  <img src="assets/accuracy_progression.svg" alt="0.6B Accuracy Progression on GSM8K and MATH-500 L1-3" width="100%"/>
</p>

### Full Accuracy-Improvement Ladder (`Qwen3-0.6B` vs. Larger Baselines)

All GSM8K results are evaluated on all **1,319** test problems; MATH-500 results cover all **238** Level 1–3 problems.

| Stage | Method / Policy | Training / Inference Strategy | GSM8K (%) | MATH L1–3 (%) | Avg Tokens (GSM8K) | Notes |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **0** | **Base `Qwen3-0.6B`** | Frozen greedy baseline | `64.22` | `69.33` | `268` | Starting checkpoint |
| **1** | **Fork-Token LoRA (`N1`)** | 1,805 verified answer-flipping tokens only | `64.80` | `67.20` | `~270` | 95% of dense local fork repair, almost zero accuracy gain |
| **2** | **32-Token Error Window (`C1`)** | 116k tokens anchored at first disagreement | `68.40` | `68.10` | `~280` | Loses to random 32-tok windows (`72.5%`) |
| **3** | **256-Token Horizon Window (`C1-256`)** | 833k tokens (**29%** of dense budget) | `74.90` | `69.30` | `~310` | Matches dense GSM8K KD (`75.1%`) with 3.4× fewer labels |
| **4** | **Dense Multi-Task KD (`c0mix_r32_e3`)** | Rank-32 LoRA, 3 epochs, GSM8K + MATH | **`75.97`** | **`75.63`** | `334` | Matches **4-bit `Qwen3-1.7B-NF4`** (`76.0% / 78.1%`) greedy |
| **5** | **Adaptive Stopping (`Lead-2`)** | Stop when leading answer is 2 votes ahead | **`81.88`** | **`81.51`** | `1,376` | Only **3.4 / 4.5** avg samples; level with `1.7B` fp16 |
| **6** | **Adaptive Stopping (`Lead-3`)** | Stop when leading answer is 3 votes ahead | **`82.79`** | **`82.35`** | `2,062` | Matches `SC-16` at **~38%** of its token cost |
| **7** | **Self-Consistency (`SC-16`)** | 16 stochastic samples (`T=0.7, p=0.95`) | **`83.17`** | **`81.93`** | `5,436` | Surpasses `Qwen3-1.7B` fp16 greedy on GSM8K |
| **8** | **Verifier Weighted Vote (`E7` / `certifiedE7`)** | Confidence/verifier-weighted 16-sample vote | **`83.55`** | **`84.87`** | `4,164`* | `certifiedE7` guarantees **identical** answers (`-23.4%` tokens) |
| **9** | **0.6B → 1.7B Cascade** | Escalate only uncertain items to `1.7B` greedy | **`84.08`** | **`83.61`** | `2,753` + `39` | Calls `1.7B` on just **9.6%** (GSM8K) / **16.4%** (MATH) |
| **10** | **Dual-Checkpoint Vote (`mix16_16`)** | 16 samples × 2 distilled 0.6B checkpoints | **`84.15`** | **`84.45`** | `10,890` | Exploits cross-checkpoint diversity (`1110/1319`) |
| **11** | **Pairwise Ranker Ensemble (`rankmix`)** | Interleaved `8+8` samples + discordant ranker | **`84.31`** | **`86.13`** | `5,432` | **Peak 0.6B:** `+2.05 pp` (GSM8K) & `+4.20 pp` (MATH) over `1.7B` fp16 |
| — | *Oracle Selection (`Pass@16` on `c0mix`)* | *Correct answer exists among 16 samples* | *`93.50`* | *`94.10`* | *`5,436`* | *Matches `Qwen3-8B` greedy — bottleneck is selection, not generation* |
| — | *Reference: `Qwen3-1.7B` (fp16 greedy)* | *2.8× larger parameter count* | *`82.26`* | *`81.93`* | *`299`* | *Surpassed by `SC-16`, `Lead-3`, `E7`, `Cascade`, and `RankMix`* |
| — | *Reference: `Qwen3-4B` (fp16 greedy)* | *6.7× larger parameter count* | *`91.81`* | *`91.18`* | *`295`* | *Upper mid-scale reference* |
| — | *Reference: `Qwen3-8B` (fp16 greedy)* | *13.3× larger teacher model* | *`93.48`* | *`89.08`* | *`305`* | *Teacher upper bound* |

*\*`certifiedE7` stops once the weighted leader's margin strictly exceeds the remaining sample count, provably preserving 100% of `E7` decisions (`1102/1319` GSM8K, `202/238` MATH) while saving 23.4% tokens on GSM8K and 13.3% on MATH.*

### Gate × Fix & Self-Consistency Tradeoff (`Base` vs. `Distilled`)

Across a full **Gate × Fix** test-time grid (random, entropy, disagreement probe, consequential probe, entropy × position, and oracle teacher gates paired with top-3 micro-branching `F2`, kNN exception memory `F3`, latent steering `F4`, full-length gated voting `F1`, and full-length top-3 branching `F6`):
- **Short look-ahead (`F2`, 16 tokens) stays flat at greedy accuracy under every gate — even the oracle 8B teacher gate (`63.6%`)** — because fork consequences are not yet decodable within 16 tokens.
- **Decoding the exact same top-3 alternatives to completion (`F6`) lifts accuracy above the self-consistency curve** at low budgets (`67.2%` at `~500` extra tokens).
- **Training and test-time compute stack additively:** the distilled `0.6B` self-consistency curve sits **6–8 points higher** across the entire token range.

<p align="center">
  <img src="paper/figs/tradeoff.png" alt="Accuracy vs Extra Generated Tokens across Gate x Fix Grid and Self-Consistency" width="96%"/>
</p>

---

## 2. The ~256-Token Decision Horizon

Scoring **3.8 million** student tokens with the 8B teacher reveals why naive token-level interventions stall:
1. **Strong disagreements are rare (`5.7%` of tokens), rarely low-entropy (`2.5%`), and usually inside the student's top-3 (`82%`).**
2. **Finding forks is easy:** a 2-feature logistic regression on entropy + token position locates answer-flipping forks at **AUROC 0.929** (outperforming hidden-state probes).
3. **Judging forks locally is impossible:** among tested candidate forks, entropy, hidden-state probes (`AUROC 0.515–0.520`), and a line-bidirectional critic (`AUROC 0.566`) are all near chance.
4. **The consequence emerges over ~256 tokens** via **lexical re-convergence** between branches (`AUROC 0.51` at `k ≤ 4` → `0.58` at `k = 32` → `0.67` at `k = 128` → **`0.80` at `k = 256`**).

<table>
  <tr>
    <td width="46%" align="center">
      <img src="results/horizon/horizon.png" alt="Decision Horizon AUROC Curve" width="100%"/>
      <br/><sub><b>Decision Horizon:</b> Flip-prediction AUROC vs. tokens <i>k</i> after fork (9,442 forks; dashed: 800-fork full continuations).</sub>
    </td>
    <td width="54%" align="center">
      <img src="paper/figs/selection.png" alt="Fork Selection and Window Width Effects" width="100%"/>
      <br/><sub><b>Horizon in Training:</b> 32-token error windows underperform random windows, whereas 256-token error windows beat random windows and match dense KD.</sub>
    </td>
  </tr>
</table>

### Local Fork Repair vs. End-to-End Accuracy Paradox (`Qwen3-0.6B`)

| Student Variant | Supervised KD Tokens | Fix Flip Fork (%) | Keep Aligned (%) | Val Teacher Agree | GSM8K Greedy (%) | MATH L1–3 Greedy (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen3-0.6B` | `—` | `1.6 ± 1.0` | `100.0` | `0.891` | `64.2` | `69.3` |
| `N1` Flip Forks Only | `1,805` | `43.2 ± 4.1` | `94.7` | `0.881` | `64.8` | `67.2` |
| `N1` Non-Flip Forks Only | `1,806` | `40.2 ± 4.0` | `94.7` | `0.882` | `62.2` | `68.5` |
| `C1` Error Windows (32 tok) | `116,332` | `42.8 ± 4.1` | `97.2` | `0.903` | `68.4` | `68.1` |
| `C1` Random Windows (32 tok) | `116,352` | `37.2 ± 4.0` | `97.7` | `0.909` | `72.5` | `71.4` |
| **`C1` Error Windows (256 tok)** | **`832,575` (29%)** | **`42.1 ± 4.1`** | **`97.7`** | **`0.911`** | **`74.9`** | **`69.3`** |
| `C1` Random Windows (256 tok) | `832,768` (29%) | `37.4 ± 4.0` | `97.8` | `0.910` | `71.9` | `68.5` |
| `C0` Dense On-Policy (r8, 1 ep) | `2,873,048` | `45.4 ± 4.1` | `97.9` | `0.915` | `75.1` | `73.5` |
| `C0` Dense (r32, 3 ep, GSM8K) | `2,873,048` | `55.1 ± 4.1` | `97.6` | `0.922` | `75.7` | `68.9` |
| **`C0` Dense (r32, 3 ep, +MATH)** | **`5,041,397`** | **`54.4 ± 4.1`** | **`97.6`** | **`0.923`** | **`76.0`** | **`75.6`** |

---

## 3. Selective Reasoning Distillation: Allocation vs. Ranking

To explain *why* selective token distillation succeeds or collapses under a fixed label budget (`128,832` labels/epoch across `2,013` archived failed traces), we separate three confounded design axes — **candidate pool support**, **per-trace label quotas**, and **within-window token ranking** — and decompose accuracy into **Repair ($R$)** (fixing base errors) and **Retention ($K$)** (preserving base successes):

$$\Delta A = (1 - a)\,\Delta R + a\,\Delta K, \qquad D = \Delta R - \Delta K$$

<p align="center">
  <img src="assets/selective_distillation_summary.svg" alt="Selective Distillation Allocation Deconfounding and Multi-Archive Replication" width="100%"/>
</p>

### 3A. Controlled Allocation Deconfounding (`Qwen3-0.6B`, 5 Paired Seeds, 128,832 Labels/Epoch)

| Policy | Candidate Pool | Per-Trace Quota | Within-Window Rule | GSM8K (%) | Repair $R$ (%) | Retention $K$ (%) | MATH L1–3 (%) | Step Gain ($\Delta$ GSM8K) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen Base | — | — | — | `64.22` | — | — | `69.33` | — |
| **A: Full Pool** | Entire trace | Variable (`15–235`) | Global top surprise | `57.44 ± 1.95` | `30.81` | `72.28` | `62.61` | `-6.78 pp` vs base |
| **B: Window Pool** | 256-tok window | Variable (`17–132`) | Global top surprise | `66.90 ± 1.18` | `40.38` | `81.68` | `65.55` | **`+9.46 pp`** `[7.96, 11.01]` |
| **C: Rank 64** | 256-tok window | Equal (`64 / trace`) | Top-64 surprise | **`70.80 ± 0.64`** | **`41.69`** | `87.01` | `67.98` | **`+3.90 pp`** `[2.78, 5.02]` |
| **D: First 64** | 256-tok window | Equal (`64 / trace`) | First 64 contiguous | `70.48 ± 0.45` | `38.14` | **`88.50`** | **`69.50`** | `C − D = +0.32 pp` (18.1% churn!) |
| **E: Variable Span** | 256-tok window | Surprise-weighted | Contiguous prefix | `70.89 ± 1.29` | `39.48` | `88.39` | `69.19` | `+0.08 pp` vs `C` (3 seeds) |

> **Key Takeaway:** Nearly the entire loss of global surprise ranking comes from **unbounded candidate pools (`-9.46 pp`)** and **unequal per-trace allocation (`-3.90 pp`)**. Once quotas are equalized, `Rank 64` and `First 64` reach nearly identical accuracy yet disagree on **18.12%** of paired answers — `Rank 64` trades `-1.49 pp` retention for `+3.56 pp` extra repairs.

### 3B. Matched 8-of-64 Intervention (`Strong8` vs. `Random8` / `Aligned8`) & Boundary Conditions

Holding 56 aligned targets fixed in every 64-token mask and choosing only the remaining 8 slots:

| Study / Control | Scope & Model | Primary Contrast | Estimate (95% CI) | Interpretation |
| :--- | :--- | :--- | :---: | :--- |
| **Fresh 3-Archive Replication (`C052`)** | `Qwen3-0.6B` (3 fresh archives × 2 seeds) | `Strong8 − Random8` (GSM8K) | **`+3.13 pp`** `[2.05, 4.26]` | Replicates in all 6 fits (`+1.67` to `+5.23`); $\Delta R = +6.36$, $\Delta K = +1.34$, Holm $p < 0.001$ |
| **Cross-Family Replication (`C043`)** | `Llama-3.2-1B-Instruct` (3B teacher) | `Strong8 − Random8` (GSM8K) | **`+2.75 pp`** `[1.16, 4.37]` | Planned replication; Holm $p = 0.0022$ (`Strong8 − Aligned8 = +2.35 pp`) |
| **Sampled-Reference Diagnostic** | Random norm-matched LoRA vs. `Strong8` | Sampled-weight $D_p$ (16 draws) | Noise: **`-0.04`** vs `Strong8`: **`+4.50`** | Eliminates greedy regression-to-mean artifact (`D = +20.86 → -0.04` on noise) |
| **External Transfer Suite (`C056`)** | 970 items (MinervaMath + MMLU-Pro Math/Phys) | `Window − Full` vs `Strong8 − Random8` | **`+3.08 pp`** vs `+0.79 pp` (ns) | Candidate-pool restriction transfers robustly; 8-token gain does not clearly generalize |
| **Two-Round Refresh (`C054`)** | Online regenerated vs. static replay | Refresh interaction (GSM8K) | `-1.42 pp` `[-3.08, 0.20]` | Static `+2.15 pp`, refreshed `+0.73 pp` (confounded by longer-trace LR schedule) |
| **Thinking Mode Pilot (`C055`)** | `enable_thinking=True` (2,048 cap, s0) | Base vs `Strong8` / `Random8` | `65.6% → 31.4% / 35.9%` | Severe non-termination collapse (`<think>` closure drops `76.6% → 35.0%`) |

---

## 4. Adaptive Test-Time Stopping

Replaying all 16 saved samples in order across **GSM8K (1,319)**, **MATH-500 L1–3 (238)**, and **SVAMP (300)** demonstrates that simple margin-based early stopping (`Lead-2`, `Lead-3`, `Repeat`) dominates fixed-prefix self-consistency (`V1–V16`) across the cost–accuracy frontier.

<table>
  <tr>
    <td width="62%" align="center">
      <img src="analysis/adaptive_vote/paper/costs.pdf.png" alt="Adaptive Stopping Cost-Accuracy Frontier" width="100%"/>
      <br/><sub><b>Cost–Accuracy Frontier (`c0mix` 0.6B):</b> <code>Lead-2</code> and <code>Lead-3</code> sit strictly above fixed voting (<code>V1–V16</code>) on both GSM8K and MATH-500 L1–3.</sub>
    </td>
    <td width="38%" align="center">
      <img src="analysis/adaptive_vote/paper/savings.pdf.png" alt="Token Savings of Lead-2 Rule" width="100%"/>
      <br/><sub><b>Token Savings (%):</b> <code>Lead-2</code> cuts tokens by ~48–49% vs. full <code>V8</code> on GSM8K and ~24–36% on MATH across independent streams A &amp; B.</sub>
    </td>
  </tr>
</table>

| Policy (`c0mix` 0.6B) | GSM8K Acc (%) | GSM8K Draws | GSM8K Tokens | MATH L1–3 Acc (%) | MATH Draws | MATH Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Greedy (`mix0`) | `75.97` | `1.00` | `334` | `75.63` | `1.00` | `514` |
| `Repeat` (first repeat) | `81.50` | `2.54` | `948` | `80.67` | `3.23` | `2,120` |
| **`Lead-2` (`M2`, cap 16)** | **`81.88`** | **`3.39`** | **`1,376`** | **`81.51`** | **`4.53`** | **`3,189`** |
| `Fixed V8` | `81.80` | `8.00` | `2,708` | `81.51` | `8.00` | `4,200` |
| **`Lead-3` (`M3`, cap 16)** | **`82.79`** | **`5.19`** | **`2,062`** | **`82.35`** | **`6.13`** | **`4,050`** |
| `Safe` (exact exit at 16) | `83.17` | `10.69` | `3,810` | `81.93` | `11.00` | `6,202` |
| `Fixed V16` | `83.17` | `16.00` | `5,436` | `81.93` | `16.00` | `8,382` |

---

## Repository Structure

| Path | Contents |
| :--- | :--- |
| [`assets/`](assets/) | Publication-grade README summary SVGs and generator script ([`generate_readme_plots.py`](assets/generate_readme_plots.py)). |
| [`paper/`](paper/) | Manuscripts, TikZ/matplotlib figures, tables, and compiled PDFs:<br>• [`paper/submission27/ICML2027_Manuscript.pdf`](paper/submission27/ICML2027_Manuscript.pdf) — *Which Tokens Should a Student Revisit?*<br>• [`paper/main.pdf`](paper/main.pdf) & [`paper/ForkStudy.pdf`](paper/ForkStudy.pdf) — *Easy to Find, Late to Matter* |
| [`analysis/icml_v7/`](analysis/icml_v7/) | Revised selective distillation manuscript ([`ICML2027_Revised.pdf`](analysis/icml_v7/ICML2027_Revised.pdf)), LaTeX source (`paper/`), figures, and execution audits (`C057–C060`). |
| [`analysis/adaptive_vote/`](analysis/adaptive_vote/) | Self-contained decision audit for *When Can a Small Reasoning Model Stop Sampling?* ([`Adaptive_Self_Consistency_ICML.pdf`](analysis/adaptive_vote/deliverables/Adaptive_Self_Consistency_ICML.pdf), `run_all.py`, `observations.json.gz`). |
| [`analysis/independent_v6/`](analysis/independent_v6/) | Standalone recount & verification audit for `C051–C056` (`effects.py`, `grades.npz`, `references.npz`, `external.py`, `sensitivity.py`). |
| [`analysis/review_response/`](analysis/review_response/) | Compact reanalysis bundle (`reanalysis/review.py`, `review_inputs.npz`) and revision source. |
| [`kaggle/`](kaggle/) | Complete numbered experiment pipelines (`01_baselines/` through `88_c052_rand_lora_ctrl/`) covering baselines, rollouts, teacher scoring, probes, LoRA training, multi-archive replication, Llama-3.2, SmolLM2, thinking mode, and external transfer. |
| [`results/`](results/) | Structured summaries, CSV/JSON metrics, accuracy replay audits ([`results/icml_v2/accuracy_replay_dec14/`](results/icml_v2/accuracy_replay_dec14/)), preregistrations, and SVG figure archives across waves `icml_v2`–`icml_v7`. |
| [`local_runs/`](local_runs/) | Local training & baseline scripts (`train_lora.py`, `train_critic.py`, `quant_baselines.py`, `rft_select.py`). |
| [`wave3/`](wave3/) & [`verify_study/`](verify_study/) | Multi-seed experiment builders, mask digest validators, and packaged fork-study replay bundles. |

---

## Quick Reproduction

Every statistical audit below runs **offline on CPU** (Python 3.12 + NumPy) with no GPU, API key, or model download required:

```bash
# 1. Adaptive Stopping Audit (regenerates all CSVs + 4 PDF figures + SHA-256 verification)
cd analysis/adaptive_vote
python -m pip install -r requirements.txt
python run_all.py

# 2. Selective Distillation Audit (recomputes C051-C056 paired effects, R, K, D, D_p, churn)
cd analysis/independent_v6
python effects.py

# 3. Revision Reanalysis (recomputes paired review statistics from review_inputs.npz)
cd analysis/review_response/reanalysis
python review.py

# 4. Regenerate README SVG Summary Figures
python assets/generate_readme_plots.py
```

To compile the main LaTeX manuscript locally (requires a full TeX Live or MiKTeX installation):

```bash
cd paper/submission27
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

### Note on Excluded Large Artifacts
To stay cleanly within GitHub's file-size limits (`<100 MB/file`), multi-gigabyte binary artifacts are excluded via [`.gitignore`](.gitignore): LoRA adapter weights (`*.pt`), zipped adapter archives (`>100 MB`), raw per-question rollout dumps (`*.jsonl`), large feature tensors (`*.npy`, `>10 MB` `.npz`), duplicated `kaggle/*_ds/` staging copies, and build caches. All source code, summary CSV/JSON metrics, compact reproducibility arrays, figures, and manuscripts are tracked.

---

## Citation & Contact

```bibtex
@misc{asati2026selectivedistillation,
  author       = {Parth Asati},
  title        = {Selective Reasoning Distillation, Decision Horizons, and Adaptive Stopping},
  year         = {2026},
  howpublished = {\url{https://github.com/AI-Parth/selective-reasoning-distillation}}
}
```

**Parth Asati** ([AI-Parth](https://github.com/AI-Parth)) · `parthasati.24@kgpian.iitkgp.ac.in`
