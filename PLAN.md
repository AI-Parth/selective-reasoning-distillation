# Teacher-Distilled Branch Gates for Small LMs: research plan

Working title (old, premise failed 12-08): "Entropy Is Blind to Confident Mistakes". New working title, pending 04:
**"Capacity Where It Is Missing: Teacher-Located Errors Guide Test-Time Compute, Memory and LoRA Capacity in a 0.6B Model"**
Deadline: experiments and paper by ~2026-12-15. Compute: Kaggle, 2×T4 (16 GB each, fp16 only), 30 GPU-h/week (resets 2026-12-12).

## Thesis
A ~0.6B model's reasoning errors cluster at a few "fork" tokens, and it is often *confident* there, so entropy cannot find them.
A larger model (8B) can label those forks during training. We distil that into gates and fixes that run with
**no teacher in memory at test time**, so memory stays at ~0.6B and extra compute goes only where it's needed.

Models: student Qwen3-0.6B (second student Qwen3-1.7B), teacher Qwen3-8B (same tokenizer family).
Tasks: GSM8K (train for labels, test for eval), MATH-500 levels 1-3 (transfer, never trained on).

## The design: Gate × Fix
**Gates (where to act)**
| Gate | Source |
|---|---|
| G0 random (same budget) | control |
| G1 entropy threshold | EGB, 2503.21961 |
| G2 outcome probe (hidden states → final correct?) | 2504.05419-style |
| G3 disagreement probe, labels = teacher top-1 ≠ student token / KL | ours |
| G4 consequential probe, labels = swapping in the teacher token flips the outcome | ours (counterfactual labels, R2R-style labelling, from paste idea #1) |
| G* oracle: real teacher disagreement | upper bound |

**Fixes (what to do at a gated token)**
| Fix | Idea source |
|---|---|
| F1 sample K continuations to the end, majority vote | Critical Tokens Matter (2411.19943) style, at test time |
| F2 top-3 micro-branching: try student's top-3 tokens, extend ~16 tokens, keep branch the probe scores best | paste idea #3 ("teacherless R2R"), probe as scorer |
| F2b same, scored by a causal step critic (fault head trained on counterfactual labels) | cheap version of paste idea #2 |
| F3 exception memory: kNN over hidden states of disagreement states only → add stored teacher-logit residual | paste idea #1; prior art PP-KD 2022, kNN long-tail 2503.22426 |
| F* oracle: teacher picks among student top-3 | upper bound for F2 |

Implementation: round-based. Greedy decoding is deterministic, so generate → score gate → fork at first flagged token → regenerate (≤4 rounds) gives the same result as in-loop branching while using vLLM.

## Premise checks (free, from scoring data)
- P1 share of teacher disagreements where student entropy is near zero → "entropy is blind"
- P2 teacher top-1 inside student top-3 when they disagree → if low, F2 is dropped
- P3 disagreement rate per token (the paste claimed ~8%)

**Outcome 12-08 (full scoring, 3.8M tokens, `analysis/premise_p1.py`):**
- P1 FAILED as stated: 2.7% of disagreements / 2.5% of strong ones are at entropy < 0.1 (60.6% of all tokens are);
  first strong disagreement of a wrong rollout is low-entropy 0.6% of the time. Entropy AUROC for strong dis ≈ 0.90,
  but a 10% entropy budget recalls only ~50%. → Reframe: "where vs which" (consequential vs incidental
  disagreements) and budgeted recall; decide after 04 (G4/G3 vs G1 at 2–5% budgets). If probes don't beat entropy
  there, the paper becomes a careful negative/analysis paper plus F2/F3 fixes under entropy gating.
- P2 PASSED: teacher top-1 in student top-3 82.1% (top-5 91.7%) → F2 stays.
- P3: 11.8% disagreement, 5.7% strong; student greedy acc on GSM8K train 68.4%.

**R1 outcome 12-08 23:10 (04 probes, split B; `analysis/cf_position_control.py`, `cf_probe_within.py`):**
- Disagreement labels: entropy wins (strong: AUROC G1 0.902 vs G3 0.878; recall@5% 0.34 vs 0.29). Outcome probe G2 ≈ chance.
- Answer-flipping (cf) tokens in wrong rollouts: G4 probe beats entropy (AUROC 0.900 vs 0.866; recall@5% 0.43 vs 0.25),
  BUT a logistic regression on entropy+maxprob+position beats G4 (0.929; recall@5% 0.57). Position alone ≈ entropy.
- Within the tested candidates (first ≤4 strong disagreements), entropy/position/rank all give AUROC ≈ 0.50 and each
  candidate flips ~25% → *which* disagreement matters is not predictable from cheap signals; G4's apparent edge is
  mostly "find the first uncertain token". Hidden-state probes on candidates: see cf_probe_within.json.
- Consequences: (1) add gate **G5 = entropy×position LR** (teacher-free, no hidden states) to 05b; (2) the paper's
  honest story is "teacher labels show entropy + earliness is the right trigger; learned hidden-state gates add little",
  with the fixes (F2/F3/F4) and the C-family carrying the positive results; (3) label caveat: cf only tested first 4.

## Results the paper needs
- R1 gate quality: AUROC/precision@budget for finding disagreements, overall and on low-entropy tokens (G3/G4 vs G1/G2). **Go/no-go.**
- R2 accuracy vs generated tokens (and peak memory) for each Gate × Fix, vs self-consistency, 8B greedy (ceiling), Qwen3-1.7B 4-bit (same-memory rival).
- R3 transfer to MATH-500 L1-3; second student (1.7B).
- R4 ablations: probe layer, label threshold, probe size, branch K, micro-horizon length.

## Expanded scope (12-08, night): every idea gets a runnable "lite" version
All ideas from both pasted lists now run this week in reduced form. They share ONE dataset we already have:
15k on-policy 0.6B rollouts on GSM8K train with the 8B's top-5 logprobs at every token (3.8M tokens), the
counterfactual "this token flips the answer" labels from 04, and hidden states. Unifying thesis:
**"Spend capacity only where the small model lacks it."** The teacher tells us *where* (labels); we test three ways to
add capacity *there*: test-time compute (fixes), a tiny non-parametric memory, and tiny trained modules (≤2% params).

### Family A — Where to act (gates). Status: core, running (04/05)
G0 random, G1 entropy, G2 outcome probe, G3 disagreement probe, G4 consequential probe, G* oracle, plus
- **A5 BiCritic** (paste-2 #2, lite): LoRA r=16 + per-token fault head on the same 0.6B, attention **bidirectional
  inside the current step (line)**, causal to history; trained on strong/cf labels. Killer ablation: identical
  LoRA+head with a causal mask. Metric: token AUROC / budgeted recall on split B (R1); then used as F2 selector.

### Family B — What to do there (test-time fixes, teacher-free). Status: F1–F3 core (05), F4–F5 in 05b
- F1 gated resample + vote · F2 top-3 micro-branching (teacherless R2R, paste-2 #3) · F3 exception-kNN memory
  (paste-2 #1; 05 uses teacher top-1 vote, **05b upgrades to sparse top-8 logit-residual patch + OOD radius r**)
- **F4 latent steering** (paste-1 #6, lite): at a gated token, nudge the layer-20 residual one step along
  −∇(G3 probe score) (and, variant, along a mean "teacher-agrees − disagrees" steering vector), re-decode that token.
  Compared with F2 and Best-of-N at equal extra tokens and identical VRAM.
- **F5 extra loop passes at gated tokens** (paste-1 #1+#2 combined): re-decode the gated token with the looped
  model from C2 (extra depth only where the gate fires).

### Family C — Tiny trained capacity (weights change; all trained on the same on-policy sparse-KD data)
Trainer: `local_runs/train_lora.py` (own LoRA, no peft), RTX 5070 bf16; eval with vLLM on Kaggle (merged weights)
or HF locally. All variants matched on trainable params (~5–10M) and teacher-token budget.
- **C0 full-sequence sparse KD** (top-5 renormalised KL to the 8B on the student's own rollouts) — the baseline
  for every C-variant (= on-policy distillation / GKD-lite).
- **C1 error-localised on-policy distillation** (paste-1 #5): KD only inside [t_err, t_err+w] of wrong rollouts
  (t_err = first strong disagreement / first cf flip), vs full-sequence C0 and **random-span** KD with the same
  token count. (GRPO outside the window: Tier 2, only if time.)
- **C2 LoRA-recurrent loops** (paste-1 #1): loop layers 10–17 K=2, each pass with its own rank-8 LoRA, trained by
  sparse KD; ablations: weight-tied loop without LoRA, and C0 LoRA with the same params and no loop. Exported as a
  deeper standard Qwen3 (merged) so vLLM can evaluate it.
- **C3 role LoRA-MoE** (paste-1 #3, lite): two LoRA experts on one backbone — *Executor* (lines containing a
  computation "=") and *Planner* (all other lines) — routed per line (rule labels, then a linear router on the
  line-start hidden state); vs one LoRA with the summed rank.
- **C4 conflict-gradient cartridges** (paste-2 #4, lite): after C0 plateaus, sketch per-problem KD gradients of
  still-failing problems (random projection), k-means K=8, train one rank-8 LoRA per cluster; a prefill router picks
  one cartridge per problem (swapped from CPU; we report the PCIe swap time). Ablations: random-split cartridges,
  one LoRA with rank 64. *Tier 2.*
- **C5 student-sized trace dialects** (paste-1 #4 = old E4): SFT on 8B traces in prose vs terse/ledger styles
  (02_teacher_traces, 2 styles).
- **C6 state shaping** (paste-2 #5 = old E5): during C5's SFT, a linear head on layers 12–16 decodes the GSM8K
  calculator-annotation result at each "=" token; head deleted at inference (0 extra bytes). Number-renamed
  problem pairs + invariance loss: *Tier 2.*

### Family D — Combination and generalisation
- D1 best C-student + best gate/fix: do gates still help after training? (the "post-plateau" question)
- D2 second student Qwen3-1.7B (old E3) · D3 MATH-500 L1–3 transfer for everything

### Tiers (what must finish)
- **Tier 0 (core, running):** baselines, scoring, P1–P3, 04 probes (A1–A4), 05 branching (F1–F3), R1–R2.
- **Tier 1 (12-09 → 12-12):** C0, C1, C2, A5 BiCritic, F4 steering, C3, C5 (+C6 head), 05b (F3-upgrade, F4, F5, BiCritic selector).
- **Tier 2 (after 12-12 quota reset, if time):** C4 cartridges, GRPO half of C1, D2 1.7B student, isomorphic-pair invariance for C6.
- Anything not finished is reported as a pilot or left to future work, never claimed.

## Schedule
| Day | Work | GPU-h |
|---|---|---|
| 1 (12-08) | smoke test → full baselines; student rollouts + teacher scoring | ~5 |
| 2 (12-09) | P1-P3; hidden states; probes G2-G4 (incl. counterfactual labels); R1 go/no-go | ~3 |
| 3 (12-10) | round-based decoder; F1, F2 on GSM8K test + MATH; self-consistency curves | ~6 |
| night 12-08 | 04 probes, 05 branching (Kaggle); write train_lora.py + C0/C1 data builder; local GPU frees ~02:00 → C0, C1 | ~6 |
| 12-09 | C2 loops, A5 BiCritic (local); 06_eval_students on Kaggle (vLLM, merged weights); 05b (F3+, F4, F5) | ~6 |
| 12-10 | C3 role-MoE, C5/C6 dialect SFT (needs 02 traces, 8B on Kaggle ~2h); D1 combination | ~6 |
| 12-11 | buffer / reruns; paper results | ~4 |
| 12-12 (reset) | Tier 2: C4 cartridges, 1.7B student, GRPO | ~15 |
| 12-13/14 | writing, figures, proofread | - |
| 12-15 | buffer | - |

## Notebooks
| Folder | Purpose | Status |
|---|---|---|
| kaggle/01_baselines | 5 baselines on GSM8K test + MATH-500 L1-3 | DONE (4-bit runs local) |
| kaggle/02_teacher_traces | 8B traces in 4 styles (used by E4, cut to 2 styles) | written, on hold |
| kaggle/03_rollouts_scoring | student rollouts + teacher token scoring + P1-P3 | DONE 12-08 (results/scoring) |
| kaggle/04_probes | cf labels, hidden states, probes G2-G4, memory | running (v2, web-saved) |
| kaggle/05_branching | F1-F3 × gates, SC, rounds | waits for 04 |
| kaggle/05b_fixes (new) | F3 logit-residual+radius, F4 steering, F5 loop pass, BiCritic selector | to write |
| kaggle/06_eval_students (new) | vLLM eval of merged C-students on GSM8K test + MATH | to write |
| local_runs/train_lora.py (new) | own LoRA; C0-C3, C5/C6, A5 trainer on RTX 5070 | to write |

## Honest limits
One week supports a workshop paper or arXiv preprint, not a main-conference submission. The paste's other citations (Group Think, ParaThinker, LACE, StepJEPA, GradientSpace, ...) are unverified; check before citing.

## Status Dec 9, 04:30 IST (overnight)
- **Thesis (new title "Easy to Find, Late to Matter")**: forks are easy to locate (entropy+position AUROC 0.93) but
  whether one matters is decided ~256 tokens later (decision horizon, analysis/horizon*.py; labels 98.8% reproducible).
- **Students (local, all trained)**: C0, C1 errwin/randwin, N1 cfflip/cfnoflip, C2 loop/loop_r0; A5 critics bidir/causal.
  Fork repair: C1 errwin 43.0% vs randwin 36.8% (z=4.2); N1 flip vs noflip n.s.; C2 = C0. Table: paper/tables/fork_repair.tex
- **Kaggle**: 05 branching running (started 23:02, main stage since ~01:20; 12h cap ~11:00).
  06 eval-students pushed 04:16 (dataset parthasati/small-model-students, private). 05b ready (F2/F3/F4/F6, FIXES_ONLY env) —
  push after 05 completes (needs its outputs).
- **Local**: 4B NF4 baseline rerun (slow, ~8h left).
- **Next**: 06 results -> paper R3 accuracy; 05 -> R2 + make_results; push 05b; D1 (best student x best fix) only if quota allows.
- **Quota risk**: 05 may use up to 12 GPU-h on its own; check the weekly quota (resets Sat 05:30 IST) before pushing 05b.

## Status Dec 9, 05:30 IST — 06 eval done
- 06 eval (Kaggle, pushed 04:16, COMPLETE 05:21, ~1.0 GPU-h). Base reproduces 01 exactly (64.2/69.3).
- GSM8K / MATH-L1-3 greedy: C0 75.1/73.5 (best; 37%/21% of 0.6B->8B gap), C2 loop 73.2/68.1, C1 randwin 72.5/71.4,
  C1 errwin 68.4/68.1, N1 cfflip 64.8/67.2, N1 cfnoflip 62.2/68.5, tied loop r0 47.5/47.1. (1.7B: 82.3/81.9.)
- **Reversal**: errwin beats randwin locally (fork repair z=4.2) but loses end to end (z~2.3 GSM8K). Fork repair
  vs accuracy Spearman 0.60 (GSM8K) / -0.03 (MATH); val agree 0.94 / 0.77 (analysis/e2e_corr.py).
  => paper R3 rewritten: "horizon also governs training; local proxies mislead; dense KD best".
- Students are more verbose (336-402 vs 268 tokens; 31-51 truncations vs 8).
- Paper: table has GSM8K/MATH columns, abstract+contributions rewritten, capacity method corrected (rank 8, N1 described). 11 pages.
- **Next idea (N12)**: horizon-aware KD = dense KD + extra weight on post-fork windows up to +256 tokens (not 32),
  and length-penalised / truncation-aware KD. D1 = C0 student x best fix.
- 05:30 local: 4B NF4 rerun had died with CUDA OOM (AcceleratorError, uncaught) at 04:13 while sharing GPU with
  horizon_long; zombie PIDs 47660/42248 hold no GPU memory. Patched OOM catch; new chain
  local_runs/run_horizon_students.sh (c1_errwin256, c1_randwin256, fork_eval, then 4B NF4 bs8) -> horizon_students.log.

## Status Dec 9, ~10:40 IST
- 05 branching COMPLETE (8.3 h). F2 short look-ahead = greedy under all gates incl. oracle; F1 K4 from first fire
  69.9% GSM8K @965 tok (~SC n8 at half tokens); gate irrelevant (random 69.6, oracle 69.5). Paper R2 written,
  grid table in appendix. Abstract updated. 13 pages.
- 256-window students trained: fork repair errwin256 42.1 vs randwin256 37.4 (val agree 0.911 vs 0.910).
- Kaggle quota checked in Chrome (settings page): 13:19 / 30 h used.
- Pushed: 05b fixes v1 (QUEUED at push), 06 eval v2 (ONLY=256$, no base) RUNNING. Dataset small-model-students new version.
- Local: 4B NF4 rerun restarted (killed at 712/1557 when previous session ended).

## Novelty check, Dec 9 ~11:30 IST (2026 related work)
- Closest on "which tokens to distil": TIP (Xu 2604.14084), BinaryOPD (Lin 2609.33791: <1.5% high-disagreement tokens = full OPD),
  TA-OPD (Wang 2605.26844: 10% teachable tokens > full OPD). All report subset >= full END TO END (students >=1.5B).
  Ours at 0.6B: subsets (N1 1.8k tok, errwin 4%) LOSE to full end to end -> contradicts them; Unmasking OPD (Armandpour
  2605.10889, Qwen3-0.6B/1.7B) says 0.6B cannot absorb external teacher -> possible capacity explanation.
- Horizon: Bigelow forking paths (ICLR25), Thought Branches (ICLR26) resample; none measures when the consequence of a
  fork becomes decodable vs fork-local signals. Our horizon result looks novel.
- MUST-DO for defensibility: TIP / BinaryOPD / TA-OPD selection at matched 1.5-10% budgets, end-to-end, at 0.6B and 1.7B.

## D1 (best C0 x test-time compute) — ready, waiting for best C0
- kaggle/07_d1/d1.py (+kernel-metadata.json, id parthasati/small-model-d1): merge ADAPTER on Kaggle, branch.stage_s0 with
  the merged student, then greedy, SC n2-16, F1 G1 K2/K4/K8 + G0 K4; per-item correctness saved. Smoke-tested merge locally.
- Launch: pick best of c0_all / c0_r32_e3 / c0_r8_e3 by final val top1_agree -> sed ADAPTER in d1.py ->
  bash kaggle/students_ds/package.sh version (now ships branch.py) -> wait ready -> cd kaggle/07_d1 && kaggle kernels push -p .
- Est. 3.5-4 GPU-h. Needs a free Kaggle slot (05b + 06 v2 running/queued now).

## Dec 9 ~11:00 IST — 256-window students (06 v2, COMPLETE 10:38, ~0.4 h)
- errwin256 74.9/69.3, randwin256 71.9/68.5 (GSM8K/MATH). Paired: errwin256 > randwin256 +3.0 p=0.008; = C0 (p=0.94)
  with 29% of tokens; > errwin32 +6.5 p<1e-4. MATH flat. => "where to distil matters at the horizon scale" (N12 confirmed
  on GSM8K). Paper R3 + abstract + contributions updated. Spearman (8 students): val agree 0.93 / fix repair 0.36.
- Chrome check 10:55: 05b small-model-fixes RUNNING (left queue when 06 v2 finished). No stop/rerun.
- Candidate idea: D1 could also try errwin256 (val 0.911 < C0 0.915, so rule picks C0-family).

## Dec 9 ~11:35 IST — free Kaggle slot -> MATH-train scoring (03m)
- kaggle/03m_math_scoring/score.py (id parthasati/small-model-math-scoring): 0.6B rollouts (greedy+1 sample) on MATH train
  L1-3 (3,502 problems; MATH-500 removed; gold = last \boxed of solution; MAX_NEW 1024) + 8B top-5 scoring. Same output
  format as 03 -> later C0 on GSM8K+MATH (train_lora needs multi-dir rollouts). Pushed v1 11:33, QUEUED.
- D1 will queue behind 05b / 03m (~2 h) -> starts ~14:00 instead of 12:15.
- 11:4x Chrome: 03m v1 stuck QUEUED 13 min -> STOPPED via Active Events, rerun via editor Save Version (Save & Run All) ->
  v2 RUNNING immediately. Editor interactive session auto-cancelled. 05b shows Version #2 running (user re-saved earlier).

## Dec 9 12:15 IST — larger C0 done
- val agree: c0_r32_e3 0.9222 > c0_r8_e3 0.9193 > c0_all 0.9149. Fork repair 55.1 / 53.2 / 45.4. -> D1 ADAPTER = c0_r32_e3.
- Dataset small-model-students versioned (adds branch.py, c0_r32_e3, c0_r8_e3). D1 push refused ("Maximum batch GPU
  session count of 2") -> background loop retries push every 3 min until a slot frees.
- Local chain now on 4B NF4 rerun (~2.5 h).

## 2026-12-09 13:40 IST
- 03m MATH-train scoring v2 COMPLETE -> results/math_scoring/rollouts: 3,502 problems (L1-3, MATH-500 removed) x {greedy, sample} = 7,004 rollouts, 2.86M tokens; student greedy 69.0%, sample 67.1%; teacher/student disagree 9.3%, teacher top-1 in student top-5 92.3% of disagreements.
- D1 (c0_r32_e3 x sampling) pushed 13:29 (v1), QUEUED; watcher flags if still queued after ~10 min -> Chrome stop/rerun.
- train_lora.py: --rollouts accepts comma-separated dirs (rows tagged src; val from src 0 = GSM8K split B only, so val agree stays comparable).
- Queued locally after 4B NF4: c0mix_r32_e3 (GSM8K+MATH, 16,538 items, 5.04M tokens, ~1.5 h) + fork_eval. Then eval on Kaggle 06 (ONLY="c0mix").
- 13:39 D1 v1 stuck QUEUED 10 min -> stopped via Chrome (Active Events -> Stop Session), rerun via editor Save Version (Save & Run All) as v2. v2 still QUEUED at 13:42 (05b holds the other slot); watching, flag at 30 min.
- 13:45 USER: do not use the local GPU after the 4B NF4 baseline finishes. Cancelled queued local c0mix_r32_e3 (script renamed run_c0_mix.sh.disabled). c0mix must run on Kaggle instead (needs a training notebook + rollouts dataset).
- 14:12 c0mix moved to Kaggle (user: no local GPU). New: kaggle/rollouts_ds (dataset parthasati/small-model-rollouts, 177 MB: gsm8k/ + math/ rollouts, cf.jsonl, code/), kaggle/08_c0mix/c0mix.py (kernel small-model-c0mix): GPU0 trains c0mix_r32_e3 (--precision fp16amp: fp32 weights + fp16 autocast + GradScaler; --max_hours 10 guard), GPU1 runs fork_eval fp16 on base + c0_r32_e3 in parallel, then fork_eval on c0mix -> all three fork numbers in one precision. CPU smoke passed (data, train, save); fp16amp + fp16 fork_eval paths are GPU-only, first exercised on Kaggle. Push loop retries every 3 min until a slot frees.
- 14:20 4B NF4 local rerun CRASHED again at 1496/1557 (CUDA OOM inside empty_cache -> sticky error; results only written at end, so nothing saved). Hung PID 5588 survives Stop-Process and still holds ~7.5 GB VRAM (needs reboot to clear). No further local GPU use per user. D1 v2 RUNNING since 14:15. c0mix push loop waiting for a slot.
- 14:3x 05b fixes v2 COMPLETE (13,044 s) -> results/fixes/branch/results.json (aggregates only, no per-item). F6 top-3 full-length: G5 67.2/71.0 at +517/+783 tok, G1 66.0/72.3, G0 65.5/71.4, G* 66.6/71.4 (greedy 64.2/69.3; SC n4 67.5/74.0 at +800/+1193). F4 steering and F3 kNN ~ greedy. F2 short look-ahead ~ greedy (as before).
- 05b written into paper: G5 gate def, F2 merge + F3 radius variants, R2 F3/F4 flat + new F6 paragraph (65.5-67.2 GSM8K at +473-517 tok; gate irrelevant; no paired tests: 05b saved aggregates only), abstract + contribution 4 updated, figure F6 half-filled markers, appendix grid merged (63 rows, scriptsize). make_results.py merges results/fixes into 05. Remaining \res: best student x F1 (D1), Ablations.

## Dec 9 ~18:10 IST — c0mix COMPLETE (Kaggle, 3.5 h)
- c0mix_r32_e3 (GSM8K+MATH rollouts, LoRA r32 e3, fp16amp on T4): all 1653 steps, no early stop -> fp16amp path works.
  GSM8K val agree 0.9228 (= c0_r32_e3 0.9222). Fork repair (fp16 fork_eval, same run): base 0.35%, c0_r32_e3 55.1%,
  c0mix 54.4%; keep_agree 0.976 both. => adding MATH costs nothing on GSM8K forks; fp16 c0_r32_e3 55.1 matches bf16 55.1.
- Saved to results/students/c0mix_r32_e3 (+fork_eval_fp16.json, logs). students dataset versioned.
- 06 eval_students v3 pushed (ONLY="^c0mix", no base) -> RUNNING alongside D1; gives GSM8K/MATH greedy accuracy.

## Dec 9 18:25-18:45 IST — c0mix e2e (06 v3, Kaggle) + paper
- c0mix_r32_e3 greedy: GSM8K 76.0 (331.7 tok, 31 trunc), MATH L1-3 75.6 (35 trunc). Paired McNemar:
  vs base +11.8 p<1e-4 / +6.3 p=0.044 (first significant MATH gain); vs C0 +0.9 p=0.45 / +2.1 p=0.55;
  vs 1.7B NF4 76.0=76.0 (142/143 discordant, p=1.0) / 75.6 vs 78.2 p=0.47. => ties memory-matched 1.7B, not beats.
- Files: results/students_eval3 (copied jsonl into students_eval/students; paired.json regenerated).
- Paper: new Ablations section (probe layer/head, label type, budget q, rounds, selector) from existing 04/05 data;
  R3 paragraph "More capacity and both tasks close the memory-matched gap"; abstract sentence; fork_repair table
  gains C0 r8e3, r32e3, c0mix rows (fork_table.py reads students_eval3 + results/d1/analysis.json for D1 greedy). 14 pages.
- analysis/d1_analyze.py ready (paired tests D1 greedy vs C0/base/NF4/c0mix, F1 vs SC). TODO after D1: rerun e2e_corr
  Spearman with the new students (paper says "eight trained students").

## Dec 9 ~20:20-21:00 IST — D1 COMPLETE (6.0 h wall: s0 2.8 h, main 3.1 h) + paper
- c0_r32_e3 greedy 75.7 GSM8K / 68.9 MATH (vs C0 +0.6 p=0.61 / -4.6 p=0.09; vs 1.7B NF4 -0.4 p=0.80 / -9.2 p=0.003).
  c0mix vs c0_r32_e3: GSM8K +0.3 p=0.82, MATH +6.7 p=0.026 -> MATH data is what lifts MATH.
- Student SC: n2/4/8/16 GSM8K 74.3/79.5/81.7/83.1 (+tok 351/1033/2390/5120); MATH 68.9/76.5/80.2/81.9.
  SC16 = 1.7B fp16 greedy (82.3/81.9).
- Student F1 (entropy) K2/4/8 GSM8K 78.8/79.5/81.2 at 605/1209/2407; G0 K4 80.0. K4 = SC4 (p=1.0) at +17% tokens;
  K8 ~ SC8 (p=0.53); K4 < SC8 (p=0.007). => F1's base-model token saving disappears after training; gate irrelevant.
- Spearman over 10 trained students: fix repair 0.66 GSM8K / 0.17 MATH; val agree 0.96 / 0.67 (paper updated).
- Paper: D1 \res filled (R2 "Training beats test-time compute ... and the two add up"), abstract + contributions 3-4,
  fork_repair table (+c0_r32_e3 e2e), tradeoff figure adds distilled SC curve + F1 K2/4/8 + 1.7B fp16 line.
  No \res placeholders left. 15 pages, clean build.
- analysis/d1_analyze.py -> results/d1/analysis.json (all paired tests).

## Dec 9 20:19 IST — follow-ups pushed (quota 29.0/45 GPU-h used; ~16 h left to Sat 05:30)
- kaggle/09_d1mix (parthasati/small-model-d1mix): c0mix_r32_e3 x SC n2..16 only (F1 + scorer removed). ~3 h.
  -> headline "best student + SC" on GSM8K and MATH; paired vs 1.7B fp16 needs its per-item (baselines summary only?).
- kaggle/10_c0mix_s1 (parthasati/small-model-c0mix-s1): seed-1 replicate of c0mix (train + fp16 fork_eval). ~3.6 h,
  then 06 eval (ONLY="^c0mix_r32_e3_s1") ~0.4 h. -> seed variance for the headline student.
- Watcher: scratchpad watch3.sh (exits on finish/error or QUEUED >15 min -> Chrome stop/rerun, tell user).
- 20:48 user manually started both queued kernels (d1mix, c0mix-s1); RUNNING.

## Dec 9 ~21:30 IST — new ideas tested offline (CPU only, saved 16 samples/problem): analysis/offline_vote.py
- (Run with MV_NO_TIMEOUT=1 on Windows, else math_verify timeouts break -> all None.)
- Adaptive early-stop voting (stop when leader leads by m votes): distilled student m2 = 82.5% GSM8K at 3.55 samples,
  1,470 tok (vs 1.7B fp16 82.3, p=0.89) -> ~1.7x 1.7B compute (vs 3.2x for fixed SC8); m3 = 83.2% at 2,157 tok
  (= SC16 at 40% of tokens); MATH m3 81.9% at 4,584 (= 1.7B). Base: m2 71.8% at 4.6 samples. In paper (R2) + bib.
- NEGATIVE: lexical re-convergence pruning across independent samples. Shared derived numbers in first H tokens
  -> answer agreement 77% vs 70% random pairs at H64, <=64% at H>=256; pruning loses accuracy. In paper.
- Length analysis (analysis/offline_lencap.py): distilled student MATH: 17.6% of samples truncate (34% of tokens,
  6% acc); GSM8K 2.1% (6% of tokens). Wrong answers longer (GSM8K 419 vs 298 tok). NEGATIVE at inference: capping
  at L=768/640 saves 2-12% tokens but costs 0.5-3 pts on MATH; 1/len vote weighting = no gain. => waste must be fixed
  in training (N16 concise distillation), not by inference caps.
- N15 errwinmix256_r32_e3 (kaggle/11_errwinmix) push loop running; pushes when a slot frees.

### 2026-12-09 night — paused (user: "only let the runs already running complete, rest tomorrow")
- Running on Kaggle, left to finish: d1mix (c0mix_r32_e3 greedy + SC n2..16), c0mix-s1 (seed-1 retrain).
- errwinmix (N15) was NOT pushed; push loop and watcher stopped. kaggle/11_errwinmix is ready to push.
- Tomorrow: (1) download d1mix -> results/d1mix; run d1_analyze + `MV_NO_TIMEOUT=1 python -X utf8 analysis/offline_vote.py results/d1mix/d1mix:c0mix_r32_e3`; add c0mix+SC/adaptive headline to paper.
  (2) download c0mix-s1 -> results/students/c0mix_r32_e3_s1; `bash kaggle/students_ds/package.sh version`; run 06 eval with ONLY="^c0mix_r32_e3_s1"; report seed variance.
  (3) decide on pushing errwinmix (N15); N16 concise distillation / N17 vote distillation still candidates.

### 2026-12-10
- d1mix DONE (3.1 h): c0mix greedy 76.0/75.6; SC n4/8/16 GSM8K 80.6/81.8/83.2, MATH 78.2/81.5/81.9. Same N=16 ceiling as c0_r32_e3 (83.1/81.9):
  MATH data buys fewer samples (n4 78.2 vs 76.5; adaptive m2 81.5 @3189 tok vs 80.3 @3517), not a higher ceiling.
  c0mix adaptive m2 ties 1.7B fp16 on BOTH tasks: 81.9 (p=.77) @1376 tok, 81.5 (p=1.0) @3189 tok => ~1.6x / 2.4x the 1.7B's compute. m3: 82.8/82.4.
  -> paper paragraph "Training on MATH buys fewer samples, not a higher voting ceiling". results/d1mix/analysis.json, results/offline_vote/results.json.
- c0mix-s1 DONE (3.5 h): fork repair 54.9/52.9 (seed 0: 54.4/52.5), val agree 0.923. Saved results/students/c0mix_r32_e3_s1; students dataset versioned.
- Pushed: 06 eval (ONLY=^c0mix_r32_e3_s1$, v4) and errwinmix (N15, v2). Quota est. ~35.6/45 h before these (resets Sat 05:30).
- Seed-1 e2e eval DONE (results/students_eval4): c0mix_r32_e3_s1 75.7/76.1 (seed 0 76.0/75.6, p=.82/1.0); vs base +6.7 MATH p=.029; seed agreement 87%/81%. In paper (R3).
- N18 confidence-aware voting (DeepConf-style), from pass@16 finding: c0mix pass@16 93.5/94.1 vs vote 83.2/81.9 => selection, not generation, is the bottleneck.
  kaggle/12_conf_score (pushed 12:50): teacher-forced pass of each student over its 16 saved samples -> per-token lp / top-20 conf / entropy
  (results/conf/<adapter>.npz). Retokenization exact (diff = EOS only). Offline: analysis/offline_conf.py (weighted vote, top-eta filter,
  online early abort with per-problem threshold + adaptive stop). Smoke-tested on CPU.
  NOTE: first smoke test ran 2 s on local GPU by mistake (CUDA_VISIBLE_DEVICES="" not honoured in Git Bash); script now takes CS_DEVICE=cpu.
- N18 RESULT (NEGATIVE): self-confidence can't pick the right sample. Pooled AUROC 0.81-0.83 GSM8K / 0.77-0.79 MATH (ranks problems by difficulty),
  truncation detection 0.97/0.84, but WITHIN-problem AUROC only 0.60-0.69. Weighted vote: <=+0.4; top-10% filter: -2..-4 (p<=.012);
  online abort + 2-vote stop: same accuracy as plain 2-vote stop at more tokens. Both students. results/offline_vote/conf.json. In paper (cites DeepConf arXiv 2508.15260).
  => the 82->94 (vote -> pass@16) gap needs an EXTERNAL verifier (option 2: verifier-data job), not self-confidence.
- errwinmix256_r32_e3 DONE training (1.3 h): 1.25M supervised tokens (25% of c0mix's 5.0M), val agree 0.914 (c0mix 0.923), fork repair 48.6/48.6 (c0mix 54.4/52.5).
  e2e eval pushed (06 v5, ONLY=^errwinmix256_r32_e3$).
- errwinmix e2e DONE (results/students_eval5): 75.4/73.5 vs c0mix 76.0/75.6 (p=.63/.53), vs NF4 76.0/78.2 (p=.63/.13), vs base +11.2 (p<1e-4) / +4.2 (p=.17).
  25% of tokens, 1.3 vs 3.5 GPU-h: keeps 95% of GSM8K gain, ~2/3 of MATH gain. In paper (R3).
- N19 shortest-correct self-training (RFT + teacher anchor), kaggle/13_rft, pushed ~14:30 Dec 10, one kernel (~5-6 h):
  merge c0mix -> sample 4/problem on split-A train problems (GSM8K 5.6k + MATH 2.7k, both GPUs) -> select (local_runs/rft_select.py:
  shortest correct, non-truncated; all correct (max 2) if <=2/4 correct) -> train from c0mix adapter (train_lora.py --init, 1 epoch,
  lr 1e-4, --src_frac 0.5,0.5,1 = 50% of original 8B-KD data as anchor + all RFT data) -> eval greedy + 16 samples on test (both GPUs).
  Overfit/collapse guards: val agreement (GSM8K split B), pass@16 and vote acc vs c0mix (paired). Name rft_c0mix_r32.
  CPU smoke OK (select + 2 steps with --init). train_lora.py backup in scratchpad train_lora.bak.py.
