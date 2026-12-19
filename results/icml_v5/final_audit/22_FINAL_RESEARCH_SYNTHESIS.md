# 22 — Final Research Synthesis (2026-12-18 03:40 IST)

Across **5 experimental cycles (`C001–C050`)**, **3 model architectures/scales (`Qwen3-0.6B`, `Qwen3-1.7B`, `Llama-3.2-1B`)**, **10+ mathematical reasoning benchmarks**, and **>200 trained & evaluated checkpoints**, we establish a rigorous, falsification-tested mechanistic account of supervision placement in reasoning distillation:

1. **Correction ($R$) and Execution Preservation ($K$) are behaviorally dissociable capabilities** governed by the exact identity $A = (1 - A_{\text{base}})R + A_{\text{base}}K$, confirmed by a `+12.14` to `+25.86 pp` double-dissociation interaction $I$ across **all 6 benchmark suites** (4 retrospective + 2 strictly prospective official-test suites).
2. **Core corrective acquisition & $R/K$ dissociation transfer across model families** (`C043 Llama-3.2-1B`: `+2.35 pp` s8-s0, `+2.75 pp` s8-r8, `D = +5.73 pp`, `SVAMP +3.33 pp`).
3. **Timing & target softness act causally on top of composition** (`C048`: `late_strong8` beats `early_strong8` by `+2.78 pp` and `strong_0` by `+3.97 pp`; soft top-5 beats one-hot by `+1.26 pp`).
4. **Boundary transitions vs flat interior plateau** (`E20/E21` + `C026` + `C045`): performance changes sharply at the boundaries (`S: 0→4..8`, `A: 0→16..32`) and is flat across `S ∈ [4,10] × A ∈ [42,52]`.
5. **Preservation collapse transfers universally even to far-OOD university STEM** (`C046` Official-Test macro `+5.44 pp`), whereas GSM8K-trained corrective gains remain concentrated in in-domain and related arithmetic reasoning.
