# 07 — Exact Single-Trajectory Decoding-Budget Analysis (`C029` & `C037`)

- **Zero Prefix Drift Certified:** Across all `6` models in `C029` and all `12` primary 3-seed models in `C037`, exact nested prefix slicing (`512, 1024, 2048, 4096`) produced **0** outcome changes on already-completed outputs.
- **C037 Primary 3-Seed Results (`10,000`-draw paired CIs):**
  - `C026 strong_8 − strong_0`:
    - **GSM8K:** `512: +1.74` → `1024: +3.01` → `2048: +2.96` → **`4096: +3.08 pp [+1.52, +4.62]`** (`DiD_4096−1024 = +0.08 [−0.18, +0.33]`).
    - **MATH L1–3:** `512: −3.36 [−6.58, −0.14]` → `1024: −1.12` → `2048: −0.98` → **`4096: −1.12 pp [−4.48, +2.24]`** (`DiD = 0.00 [−2.24, +2.24]`).
  - `C028 notch − retain`:
    - **GSM8K:** `512: +1.52` → `1024: +1.59` → `2048: +1.34` → **`4096: +1.26 pp [+0.05, +2.43]`** (`74.73%` vs `73.46%`; `DiD = −0.33 [−0.66, −0.03]`).
    - **MATH L1–3:** `−0.70 pp [−3.50, +2.24]` at `4096` (`DiD = −0.42 [−2.66, +1.82]`).
- **C029 Context:** On `E21`, `64/64 − 48/64` MATH flips from `+0.84` (`1024`) to `−3.36 pp` (`4096`, `DiD = −4.20 pp`), demonstrating strong decoding-budget sensitivity without claiming truncation explains every dataset difference.
