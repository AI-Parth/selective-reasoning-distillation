# 08 — C047 Mathematical Decomposition & Double-Dissociation Theory

- **Exact Identity:** $A = (1 - A_{\text{base}})R + A_{\text{base}}K$ verified to max error `1.11e-16` across all datasets/models/seeds (`results/icml_v5/C047_theory/c047_verified_theory.json`).
- **Competence Crossover:** For opposing shifts ($\Delta R$ and $\Delta K$ opposite signs), $\Delta A = (1 - A_{\text{base}})\Delta R + A_{\text{base}}\Delta K$ crosses zero at $A_{\text{threshold}} = \Delta R / (\Delta R - \Delta K)$, explaining why stronger base models suffer disproportionately from any retention loss $\Delta K < 0$.
- **Double-Dissociation Interaction $I = D(\text{strong\_8} - \text{strong\_0}) - D(\text{kl\_prop} - \text{sparse})$ Across ALL 6 Suites:**
  - GSM8K (`1,319`, retro): **`+18.34 pp [+12.99, +23.83]`** (3/3 seeds +)
  - MATH L1–3 (`238`, retro): **`+16.26 pp [+3.38, +29.15]`** (3/3 seeds +)
  - C036 Indep Dedup (`1,042`, retro): **`+14.45 pp [+9.40, +19.70]`** (3/3 seeds +)
  - C036 GSM-Plus (`600`, retro): **`+17.09 pp [+8.95, +25.10]`** (3/3 seeds +)
  - **C046 Official-Test Indep (`784`, PROSPECTIVE):** **`+12.14 pp [+5.17, +19.09]`**
  - **C046 GSM-Hard (`400`, PROSPECTIVE):** **`+25.86 pp [+17.71, +34.16]`**
- **Four Policy Regimes:** (1) Preservation Collapse / Local Repair Paradox (`sparse_topkl`), (2) Repair Collapse / Over-Preservation (`strong_0`, `64/64`), (3) Repair-Driven Gain (`strong_8`, `strong_16`), (4) Balanced Plateau / Bimodal (`notch`, `48/64`, `kl_prop`).
