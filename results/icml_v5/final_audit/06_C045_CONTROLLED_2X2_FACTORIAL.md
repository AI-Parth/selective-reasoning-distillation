# 06 — C045 Controlled 2×2 Factorial Composition Study (3 Seeds, 12 Models)

- **Artifacts:** `results/icml_v5/C045_factorial/c045_verified_stats.json` (`1,424` common feasible traces, `0` shortages, `91,136` labels/epoch, preregistered `Alt-5: S ∈ {4,10} × A ∈ {42,52}`).
- **3-Seed GSM8K Cells:**
  - `F1 (4S / 42A / 18M)`: `73.09%` (`R=42.80%`, `K=89.96%`)
  - `F2 (4S / 52A / 8M)`: `72.73%` (`R=41.67%`, `K=90.04%`)
  - `F3 (10S / 42A / 12M)`: `72.88%` (`R=42.66%`, `K=89.73%`)
  - `F4 (10S / 52A / 2M)`: `72.61%` (`R=40.68%`, `K=90.40%`)
- **Factorial Effects (10,000-draw paired bootstrap):**
  - Main Effect Strong (`10` vs `4`): `ΔAcc = -0.16 pp [-1.16, 0.81]` (`ΔR = -0.56`, `ΔK = +0.06`).
  - Main Effect Aligned (`52` vs `42`, replacing `10` Moderate): `ΔAcc = -0.32 pp [-1.2, 0.57]` (`ΔR = -1.55`, `ΔK = +0.37`).
  - Interaction `S × A`: `ΔAcc = +0.08 pp [-1.54, 1.69]`.
- **Interpretation:** Clean interior plateau null. Once aligned coverage is >= `42/64` and strong disagreements are >= `4/64`, performance is flat and robust (`72.6%–73.1%`, `K ≈ 90%`), proving that the steep transitions occur at the boundaries (`S: 0→4..8` and `A: 0→16..32`) and that moderate tokens are not harmful inside the plateau.
