# 07 — C046 External Generalization: C036 Reanalysis + Fresh Official-Test-Only Suite

## Part A — Corrected Reanalysis of C036 (`results/icml_v5/C046_fresh_external/c046_c036_reanalysis.json`)
- **Provenance fixes:** `1,643` rows contain `1,642` unique prompts (`orca-4952` duplicates `orca-1927` and is dropped); `AQuA-Num-500` split breakdown = `27` test / `31` validation / `442` train.
- **Estimand Reconciliation (Independent `n=1,043` / dedup `1,042`):**
  - `P1 (strong_8 − strong_0)`: **Equal-weight Macro (PRIMARY) = `+1.51 pp [−1.18, +4.15]`** | Pooled (secondary) = `+2.17 pp [+0.58, +3.77]`.
  - `P2 (notch − retain)`: **Equal-weight Macro (PRIMARY) = `+1.73 pp [−0.59, +3.98]`** | Pooled (secondary) = `+1.47 pp [+0.16, +2.75]`.
  - `E5 (kl_prop − sparse)`: **Equal-weight Macro (PRIMARY) = `+7.04 pp [+4.67, +9.41]`** | Pooled (secondary) = `+9.11 pp [+7.16, +11.09]`.

## Part B — Fresh Strictly Official-Test-Only Suite (`results/icml_v5/C046_fresh_external/c046_fresh_official_verified_stats.json`)
- **Suite (`1,184` items, `0` duplicates, `suite_sha = cde410ad23fdf9f0`, ZERO train/val items):**
  - Independent Official Tests (`n=784`): `deepmind/aqua_rat` test (`169`) + `TIGER-Lab/TheoremQA` numeric test (`585`) + `math-ai/aime24+25` test (`30`).
  - Related Distribution Shift (`n=400`, reported separately): `reasoning-machines/gsm-hard` (`400`).
- **Equal-Weight Independent Official-Test Macro-Average (PRIMARY):**
  - `E5 (kl_prop − sparse)`: **`+5.44 pp [+3.31, +7.82]`** (`AQuA +12.23`, `TheoremQA +1.88`, `AIME +2.22`) — universal preservation transfer.
  - `P1 (strong_8 − strong_0)`: `−0.79 pp [−2.45, +0.76]` (honest null on low-competence far-OOD STEM; `+1.50 pp [−1.08, +4.08]` on `GSM-Hard-400`).
  - `P2 (notch − retain)`: `−0.32 pp [−1.97, +1.24]` (honest null).
- **Prospective Replication of Repair–Retention Interaction $I = D_{\text{C026}} - D_{\text{E5}}$:**
  - Independent Official-Test (`784`): **`I = +12.14 pp [+5.17, +19.09]`** (`D_C026 = −0.62`, `D_E5 = −12.76`).
  - `GSM-Hard-400` (`400`): **`I = +25.86 pp [+17.71, +34.16]`** (`D_C026 = +10.29`, `D_E5 = −15.57`).
