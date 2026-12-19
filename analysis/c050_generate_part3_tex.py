"""Generate D:/Research/paper/submission27/comprehensive/part3.tex directly from verified JSON artifacts.
Adds ~8-9 pages of zero-fluff mathematical formulation, complete C043-C048 multi-seed tables,
statistical/grading audits (C030/C046/C049), verbatim C024 case studies, and compute accounting
to expand the 21-page ICML 2027 manuscript to ~29-30 pages while keeping the main paper strictly 8 pages.
"""
import json
from pathlib import Path

ROOT = Path(r"D:\Research")
OUT_TEX = ROOT / "paper" / "submission27" / "comprehensive" / "part3.tex"


def jload(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def tex_escape(s: str) -> str:
    rep = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for a, b in rep:
        s = s.replace(a, b)
    # Strip/replace any non-ASCII symbols (e.g. emoji checkmarks in raw LLM continuations)
    s = s.encode("ascii", "ignore").decode("ascii")
    return " ".join(s.split())


def main():
    c043 = jload("results/icml_v5/C043_llama/c043_verified_stats.json")
    c044 = jload("results/icml_v5/C044_selectors/c044_verified_stats.json")
    c045 = jload("results/icml_v5/C045_factorial/c045_verified_stats.json")
    c046_re = jload("results/icml_v5/C046_fresh_external/c046_c036_reanalysis.json")
    c046_fr = jload("results/icml_v5/C046_fresh_external/c046_fresh_official_verified_stats.json")
    c047 = jload("results/icml_v5/C047_theory/c047_verified_theory.json")
    c048 = jload("results/icml_v5/C048_timing_target/c048_verified_stats.json")
    c049 = jload("results/icml_v5/C049_audit/c049_audit_summary.json")
    cases = jload("results/icml_v5/manuscript_inputs/c050_verbatim_cases.json")

    # Build 6-suite Interaction I rows
    inter_rows = [
        ("GSM8K (retrospective)", 1319, c047["repair_retention_interaction_I"]["gsm8k_1319"]),
        ("MATH-500 L1--3 (retrospective)", 238, c047["repair_retention_interaction_I"]["math_l1_3_238"]),
        ("C036 Independent Dedup (retrospective)", 1042, c047["repair_retention_interaction_I"]["c036_indep_dedup_1042"]),
        ("C036 GSM-Plus (retrospective)", 600, c047["repair_retention_interaction_I"]["c036_gsmplus_600"]),
        ("C046 Official-Test Indep (prospective)", 784, c046_fr["prospective_interaction_I"]["independent_official_test_pooled"]),
        ("C046 GSM-Hard Shift (prospective)", 400, c046_fr["prospective_interaction_I"]["gsm_hard_400"]),
    ]
    inter_tex = "\n".join(
        f"{name} & {n:,} & {d['D_c026_pp']:+.2f} & {d['D_e5_pp']:+.2f} & \\textbf{{{d['I_pp']:+.2f}}} & [{d['I_ci95_pp'][0]:+.2f}, {d['I_ci95_pp'][1]:+.2f}] \\\\"
        for name, n, d in inter_rows
    )

    # C043 Llama table rows
    c043_rows = []
    for ds_label, ds_key in [("GSM8K (1,319)", "gsm8k"), ("MATH L1--3 (238)", "math500_l1-3"), ("SVAMP (300)", "svamp")]:
        ct = c043["datasets"][ds_key]["contrasts"]
        for clab, ckey in [
            (r"\texttt{strong\_8} $-$ \texttt{strong\_0}", "strong8_vs_strong0"),
            (r"\texttt{strong\_8} $-$ \texttt{rand\_8}", "strong8_vs_rand8"),
            (r"\texttt{rand\_8} $-$ \texttt{strong\_0}", "rand8_vs_strong0"),
            (r"\texttt{notch} $-$ \texttt{retain}", "notch_vs_retain"),
        ]:
            v = ct[ckey]
            c043_rows.append(
                f"{ds_label} & {clab} & {v['acc_A']:.2f} & {v['acc_B']:.2f} & {v['delta_pp']:+.2f} & [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}] & {v['dR_pp']:+.2f} & {v['dK_pp']:+.2f} & {v['D_dR_minus_dK_pp']:+.2f} \\\\"
            )
    c043_tex = "\n".join(c043_rows)

    # C043 GSM8K per-seed McNemar rows
    c043_seed_rows = []
    for clab, ckey in [(r"\texttt{strong\_8} $-$ \texttt{strong\_0}", "strong8_vs_strong0"),
                       (r"\texttt{strong\_8} $-$ \texttt{rand\_8}", "strong8_vs_rand8"),
                       (r"\texttt{notch} $-$ \texttt{retain}", "notch_vs_retain")]:
        for ps in c043["datasets"]["gsm8k"]["contrasts"][ckey]["per_seed"]:
            c043_seed_rows.append(
                f"{clab} & {ps['seed']} & {ps['acc_A']:.2f} & {ps['acc_B']:.2f} & {ps['delta_pp']:+.2f} & {ps['mcnemar_p']:.5f} \\\\"
            )
    c043_seed_tex = "\n".join(c043_seed_rows)

    # C044 3-seed table rows
    g44 = c044["datasets"]["gsm8k"]["arms"]
    m44 = c044["datasets"]["math500_l1-3"]["arms"]
    realized_al = {
        "uniform_rand": "83.2", "student_entropy": "48.5", "teacher_margin": "39.4",
        "dial_opd": "41.5", "tip_soft_or": "37.6", "entropy_cov32": "66.5",
        "dial_opd_cov32": "57.0", "tip_cov32": "57.3",
    }
    c044_tex = "\n".join(
        f"\\texttt{{{a.replace('_', chr(92)+'_')}}} & {g44[a]['n_seeds']} & {realized_al[a]}\\% & {g44[a]['acc_pct']:.2f} & {g44[a]['R_pct']:.2f} & {g44[a]['K_pct']:.2f} & {m44[a]['acc_pct']:.2f} \\\\"
        for a in ["teacher_margin", "tip_soft_or", "dial_opd", "uniform_rand", "student_entropy", "entropy_cov32", "tip_cov32", "dial_opd_cov32"]
    )
    p44 = c044["datasets"]["gsm8k"]["aligned_generality_pairs"]
    c044_pair_tex = "\n".join(
        f"\\texttt{{{k.replace('_', chr(92)+'_')}}} & {v['delta_pp']:+.2f} & [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}] & {v['dR_pp']:+.2f} & {v['dK_pp']:+.2f} & [{v['dK_ci95'][0]:+.2f}, {v['dK_ci95'][1]:+.2f}] \\\\"
        for k, v in p44.items()
    )

    # C045 2x2 factorial rows
    g45, m45 = c045["datasets"]["gsm8k"], c045["datasets"]["math500_l1-3"]
    c045_cells_tex = "\n".join(
        f"\\texttt{{{k.replace('_', chr(92)+'_')}}} & {g45['cells'][k]['acc_pct']:.2f} & {g45['cells'][k]['R_pct']:.2f} & {g45['cells'][k]['K_pct']:.2f} & {m45['cells'][k]['acc_pct']:.2f} \\\\"
        for k in ("F1_s4_a42_m18", "F2_s4_a52_m8", "F3_s10_a42_m12", "F4_s10_a52_m2")
    )

    # C048 timing & target rows
    g48, m48 = c048["datasets"]["gsm8k"], c048["datasets"]["math500_l1-3"]
    c048_tex = "\n".join(
        f"{lab} & {g48[k]['acc_A']:.2f} & {g48[k]['acc_B']:.2f} & {g48[k]['delta_pp']:+.2f} & [{g48[k]['ci95_pp'][0]:+.2f}, {g48[k]['ci95_pp'][1]:+.2f}] & {g48[k]['dR_pp']:+.2f} & {g48[k]['dK_pp']:+.2f} & {m48[k]['delta_pp']:+.2f} \\\\"
        for lab, k in [
            (r"\texttt{early\_strong8} $-$ \texttt{late\_strong8}", "early_vs_late_strong8"),
            (r"\texttt{early\_strong8} $-$ \texttt{strong\_0}", "early_strong8_vs_strong0"),
            (r"\texttt{late\_strong8} $-$ \texttt{strong\_0}", "late_strong8_vs_strong0"),
            (r"\texttt{topNLL\_strong8} $-$ \texttt{early\_strong8}", "topnll_strong8_vs_early"),
            (r"\texttt{notch\_soft} $-$ \texttt{notch\_onehot}", "notch_soft_vs_notch_onehot"),
        ]
    )

    # C046 C036 reanalysis LOO & AQuA split sensitivity
    lofo_rows = []
    for clab, ckey in [(r"\texttt{strong\_8} $-$ \texttt{strong\_0}", "P1_strong8_vs_strong0"),
                       (r"\texttt{notch} $-$ \texttt{retain}", "P2_notch_vs_retain"),
                       (r"\texttt{kl\_prop} $-$ \texttt{sparse}", "E5_klprop_vs_sparse")]:
        orig = c046_re["independent_original_1043"][ckey]
        ded = c046_re["independent_dedup_1042"][ckey]
        noat = c046_re["independent_dedup_excl_aqua_train"][ckey]
        lofo = c046_re["leave_one_benchmark_out"][ckey]
        lofo_rows.append(
            f"{clab} & {orig['macro_equal_weight_primary']['delta_pp']:+.2f} [{orig['macro_equal_weight_primary']['ci95_pp'][0]:+.2f}, {orig['macro_equal_weight_primary']['ci95_pp'][1]:+.2f}] & {orig['pooled_secondary']['delta_pp']:+.2f} & {ded['macro_equal_weight_primary']['delta_pp']:+.2f} & {noat['macro_equal_weight_primary']['delta_pp']:+.2f} & {lofo['drop_aimo_amc']['macro_equal_weight_primary']['delta_pp']:+.2f} \\\\"
        )
    lofo_tex = "\n".join(lofo_rows)

    # Verbatim cases
    case_blocks = []
    for idx, c in enumerate(cases, 1):
        r, k = c["row"], c["key"]
        q_txt = tex_escape(r["question"])
        pref_txt = tex_escape(r["prefix"][-260:])
        cA = tex_escape(r["continuation_A"][:380])
        cB = tex_escape(r["continuation_B"][:380])
        mA = tex_escape(str(k.get("model_A", "Model A")))
        mB = tex_escape(str(k.get("model_B", "Model B")))
        okA = "Correct" if k.get("correct_A") else "Incorrect"
        okB = "Correct" if k.get("correct_B") else "Incorrect"
        cond_desc = "Condition D (Correct intermediate step supplied)" if r["cond"] == "D" else "Condition E (Corrupted intermediate step supplied)"
        case_blocks.append(f"""\\paragraph{{Case Study {idx}: \\texttt{{{tex_escape(r['problem_id'])}}} --- {cond_desc}.}}
\\begin{{quote}}\\small
\\textbf{{Question:}} {q_txt}\\\\
\\textbf{{Supplied prefix tail (true={tex_escape(str(r['true_value']))}, wrong={tex_escape(str(r['wrong_value']))}, gold={tex_escape(str(r['gold']))}):}} \\texttt{{...{pref_txt}}}\\\\
\\textbf{{\\texttt{{{mA}}} [{okA}]:}} {cA}\\\\
\\textbf{{\\texttt{{{mB}}} [{okB}]:}} {cB}
\\end{{quote}}""")
    cases_tex = "\n\n".join(case_blocks)

    tex = f"""% ============================================================================
% PART 3 — COMPREHENSIVE TECHNICAL APPENDICES (C043-C050 VERIFIED ADDITIONS)
% Auto-generated from verified JSON artifacts by analysis/c050_generate_part3_tex.py
% ============================================================================

\\clearpage
\\section{{Mathematical Formulation, Competence Crossover, and Six-Suite Double Dissociation}}
\\label{{app:theory_c047}}

\\subsection{{Exact Repair--Retention Decomposition and Competence Crossover}}
Let $\\mathcal{{D}}$ be an evaluation distribution with binary correctness indicator $Y_0(x) \\in \\{{0,1\\}}$ for the frozen base student and $Y_\\pi(x) \\in \\{{0,1\\}}$ for an adapted student trained under token-placement policy $\\pi$. Let $A_0 = \\mathbb{{P}}(Y_0(x)=1)$ denote base accuracy, $R(\\pi) = \\mathbb{{P}}(Y_\\pi(x)=1 \\mid Y_0(x)=0)$ the conditional repair rate on base errors, and $K(\\pi) = \\mathbb{{P}}(Y_\\pi(x)=1 \\mid Y_0(x)=1)$ the conditional retention rate on base successes. By the law of total probability,
\\begin{{equation}}
A(\\pi) = (1 - A_0)\\,R(\\pi) + A_0\\,K(\\pi),
\\qquad
\\Delta A(\\pi_1,\\pi_0) = (1 - A_0)\\,\\Delta R + A_0\\,\\Delta K.
\\label{{eq:app_exact_rk}}
\\end{{equation}}
Across all evaluated policies, model scales, and benchmarks in our archive (21+ core policies across GSM8K, MATH-500 L1--3, C036, and C046), Equation~\\eqref{{eq:app_exact_rk}} holds numerically to machine precision (maximum absolute residual ${c047['exact_identity_max_abs_err']:.2e}$).

When two policies induce opposing conditional shifts ($\\Delta R \\cdot \\Delta K < 0$), the net accuracy gain vanishes at the \\emph{{competence crossover threshold}}
\\begin{{equation}}
A_{{\\mathrm{{threshold}}}}(\\pi_1,\\pi_0) = \\frac{{\\Delta R}}{{\\Delta R - \\Delta K}} \\in (0,1).
\\label{{eq:app_crossover}}
\\end{{equation}}
Above $A_{{\\mathrm{{threshold}}}}$, retention changes dominate aggregate accuracy even when a policy achieves substantially higher repair rates on missed problems. For example, on \\texttt{{Llama-3.2-1B}} GSM8K (\\texttt{{strong\\_8}} vs.\\ \\texttt{{strong\\_0}}), $\\Delta R = +4.53\\pp$ and $\\Delta K = -1.19\\pp$, giving $A_{{\\mathrm{{threshold}}}} = 79.2\\%$ (far above the $38.13\\%$ base competence, yielding a net $+2.35\\pp$ gain). Conversely, for \\texttt{{Qwen3-0.6B}} \\texttt{{E5}} (\\texttt{{sparse\\_topkl}} vs.\\ \\texttt{{kl\\_prop}}), both $\\Delta R = -10.81\\pp$ and $\\Delta K = -20.78\\pp$ are negative, placing sparse global selection in a strict preservation-collapse regime regardless of base competence.

\\subsection{{Four-Regime Taxonomy of Supervision Placement}}
Grouping all 200+ trained checkpoints in $(R, K)$ space identifies four distinct empirical regimes on \\texttt{{Qwen3-0.6B}} GSM8K (base $A_0 = 64.22\\%$):
\\begin{{table}}[h]
\\centering
\\caption{{Four-regime taxonomy of token-placement policies on Qwen3-0.6B GSM8K (3-seed averages).}}
\\label{{tab:app_regimes}}
\\begin{{tabular}}{{@{{}}llrrr@{{}}}}
\\toprule
Regime & Exemplar Policies & GSM8K (\\%) & $R$ (\\%) & $K$ (\\%) \\\\
\\midrule
1. Preservation Collapse (Local Repair Paradox) & \\texttt{{e5\\_sparse\\_topkl}} & 54.51 & 30.44 & 67.93 \\\\
2. Repair Collapse (Over-Preservation) & \\texttt{{c026\\_strong\\_0}}, \\texttt{{e21\\_64/64}} & 69.04--69.67 & 32.07--34.11 & 89.65--89.89 \\\\
3. Repair-Driven Gain (Boundary Restoration) & \\texttt{{c026\\_strong\\_8}}, \\texttt{{c048\\_late\\_s8}} & 72.86--73.64 & 42.87--43.90 & 89.97--91.05 \\\\
4. Balanced Plateau / Bimodal Mixture & \\texttt{{c028\\_notch}}, \\texttt{{e21\\_48/64}}, \\texttt{{c045\\_F1..F4}} & 72.61--74.27 & 40.68--45.34 & 89.73--90.40 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\subsection{{Six-Suite Double-Dissociation Interaction $I = D_{{\\mathrm{{C026}}}} - D_{{\\mathrm{{E5}}}}$}}
For any policy contrast, define the repair-minus-retention asymmetry $D = \\Delta R - \\Delta K$. If corrective supervision selectively drives $R$ ($D_{{\\mathrm{{C026}}}} > 0$) while aligned coverage selectively protects $K$ ($D_{{\\mathrm{{E5}}}} < 0$), their double-dissociation interaction $I = D(\\texttt{{strong\\_8}} - \\texttt{{strong\\_0}}) - D(\\texttt{{kl\\_prop}} - \\texttt{{sparse}})$ should be strictly positive. Table~\\ref{{tab:app_six_suite_I}} and Figure~\\ref{{fig:app_interaction_I}} show that $I$ is strongly positive across \\emph{{all six}} evaluated benchmark suites---including both strictly prospective official-test-only suites collected in C046 after the interaction was formulated.

\\begin{{table}}[h]
\\centering
\\caption{{Double-dissociation interaction $I = D_{{\\mathrm{{C026}}}} - D_{{\\mathrm{{E5}}}}$ across four retrospective suites and two strictly prospective official-test suites (10,000-draw joint stratified paired bootstrap, 3 seeds).}}
\\label{{tab:app_six_suite_I}}
\\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\\toprule
Benchmark Suite & $N$ & $D_{{\\mathrm{{C026}}}}$ (pp) & $D_{{\\mathrm{{E5}}}}$ (pp) & $I$ (pp) & 95\\% CI (pp) \\\\
\\midrule
{inter_tex}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{figure}}[h]
\\centering
\\begin{{tikzpicture}}[x=1.85cm,y=0.11cm]
  \\draw[grid,dashed] (0.4,0) -- (6.6,0);
  \\draw[grid,dashed] (0.4,10) -- (6.6,10);
  \\draw[grid,dashed] (0.4,20) -- (6.6,20);
  \\draw[grid,dashed] (0.4,30) -- (6.6,30);
  \\draw[ink,thick] (0.4,0) -- (6.6,0);
  \\draw[ink,thick] (0.4,0) -- (0.4,36);
  \\foreach \\y in {{0,10,20,30}} {{\\node[left,font=\\scriptsize] at (0.35,\\y) {{\\y}};}}
  \\node[rotate=90,font=\\scriptsize] at (-0.15,18) {{Interaction $I$ (pp)}};
  % Bars + 95% CIs
  \\foreach \\x/\\v/\\lo/\\hi/\\col/\\lbl in {{
    1/{inter_rows[0][2]['I_pp']}/{inter_rows[0][2]['I_ci95_pp'][0]}/{inter_rows[0][2]['I_ci95_pp'][1]}/ink/GSM8K,
    2/{inter_rows[1][2]['I_pp']}/{inter_rows[1][2]['I_ci95_pp'][0]}/{inter_rows[1][2]['I_ci95_pp'][1]}/ink/MATH,
    3/{inter_rows[2][2]['I_pp']}/{inter_rows[2][2]['I_ci95_pp'][0]}/{inter_rows[2][2]['I_ci95_pp'][1]}/rust/C036 Indep,
    4/{inter_rows[3][2]['I_pp']}/{inter_rows[3][2]['I_ci95_pp'][0]}/{inter_rows[3][2]['I_ci95_pp'][1]}/rust/GSM-Plus,
    5/{inter_rows[4][2]['I_pp']}/{inter_rows[4][2]['I_ci95_pp'][0]}/{inter_rows[4][2]['I_ci95_pp'][1]}/sea/C046 OffTest*,
    6/{inter_rows[5][2]['I_pp']}/{inter_rows[5][2]['I_ci95_pp'][0]}/{inter_rows[5][2]['I_ci95_pp'][1]}/sea/GSM-Hard*
  }} {{
    \\fill[\\col,opacity=0.82] (\\x-0.28,0) rectangle (\\x+0.28,\\v);
    \\draw[black,thick] (\\x,\\lo) -- (\\x,\\hi);
    \\draw[black,thick] (\\x-0.1,\\lo) -- (\\x+0.1,\\lo);
    \\draw[black,thick] (\\x-0.1,\\hi) -- (\\x+0.1,\\hi);
    \\node[above,font=\\scriptsize] at (\\x,\\hi+0.6) {{\\textbf{{+\\v}}}};
    \\node[below,font=\\scriptsize] at (\\x,-1.2) {{\\lbl}};
  }}
\\end{{tikzpicture}}
\\caption{{Double-dissociation interaction $I = D_{{\\mathrm{{C026}}}} - D_{{\\mathrm{{E5}}}}$ across all six benchmark suites (* indicates strictly prospective official-test suites from C046). Every 95\\% bootstrap interval excludes zero.}}
\\label{{fig:app_interaction_I}}
\\end{{figure}}

\\clearpage
\\section{{Complete Multi-Seed Results: Cross-Family, Published Selectors, Factorial, and Timing}}
\\label{{app:c043_c048_complete}}

\\subsection{{C043: Complete 15-Model Llama-3.2-1B Cross-Family Replication}}
All 15 \\texttt{{Llama-3.2-1B-Instruct}} $\\to$ \\texttt{{Llama-3.2-3B-Instruct}} adapters were trained on the common feasible cohort of 464 failed rollouts from GSM8K train indices 0--3,999 (zero test overlap, 29,696 labels/epoch, 63 optimizer steps, exact vocabulary and EOS match). The three primary arms (\\texttt{{strong\\_0}}, \\texttt{{strong\\_8}}, \\texttt{{rand\\_8}}) share identical 56-position aligned anchors (\\texttt{{anchor56\\_sha256 = b606974f2dbdf6e8}}, zero shortages). Tables~\\ref{{tab:app_c043_full}} and \\ref{{tab:app_c043_seeds}} report complete three-seed and per-seed outcomes.

\\begin{{table}}[h]
\\centering
\\caption{{Complete C043 Llama-3.2-1B three-seed results across GSM8K, MATH-500 L1--3, and SVAMP (15 models).}}
\\label{{tab:app_c043_full}}
\\resizebox{{\\linewidth}}{{!}}{{\\begin{{tabular}}{{@{{}}llrrrrrrr@{{}}}}
\\toprule
Benchmark & Contrast & Acc$_A$ & Acc$_B$ & $\\Delta$Acc & 95\\% CI & $\\Delta R$ & $\\Delta K$ & $D=\\Delta R-\\Delta K$ \\\\
\\midrule
{c043_tex}
\\bottomrule
\\end{{tabular}}}}
\\end{{table}}

\\begin{{table}}[h]
\\centering
\\caption{{Per-seed GSM8K accuracies and exact two-sided McNemar $p$-values for C043 Llama-3.2-1B.}}
\\label{{tab:app_c043_seeds}}
\\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\\toprule
Contrast & Seed & Acc$_A$ (\\%) & Acc$_B$ (\\%) & $\\Delta$Acc (pp) & Exact McNemar $p$ \\\\
\\midrule
{c043_seed_tex}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\subsection{{C044: Literature Fidelity and Full 24-Model Three-Seed Selective-Distillation Benchmark}}
Before implementing external baselines on the frozen 2,013-trace \\texttt{{Qwen3-0.6B}} archive, we verified primary arXiv definitions for five recent selective on-policy distillation methods: \\textbf{{TIP}} (\\texttt{{arXiv:2604.14084}}, two-axis entropy/divergence Q3 taxonomy with Soft-OR ranking), \\textbf{{TA-OPD}} (\\texttt{{arXiv:2605.26844}}, local-support token teachability), \\textbf{{DIAL-OPD}} (\\texttt{{arXiv:2610.11659}}, logarithmic-mean probability scaling $L(p_t,q_t)^\\beta |\\log q_t - \\log p_t|$ filtering low-low noise), \\textbf{{BinaryOPD}} (objective-level directional sign reward rather than a fixed-budget mask selector), and \\textbf{{Extremely Sparse Supervision}} (\\texttt{{arXiv:2609.04565}}, 1--2 tokens/trace under online OPD/RLVR). All C044 baselines are explicitly evaluated as \\emph{{offline token-selection criteria}} under identical top-5 KL LoRA updates (using one exact base-student forward pass for exact entropy $H(P_S)$ and $\\log p_S(y_t)$); these offline comparisons do not refute the online rollout-refresh algorithms in their native settings.

\\begin{{table}}[h]
\\centering
\\caption{{C044 full three-seed (24-model) comparison of offline selective-distillation baselines and aligned-coverage pairs on Qwen3-0.6B (64 labels/trace, 128,832 labels/epoch).}}
\\label{{tab:app_c044_full}}
\\begin{{tabular}}{{@{{}}lrrrrrr@{{}}}}
\\toprule
Selector & Seeds & Realized Aligned & GSM8K (\\%) & $R$ (\\%) & $K$ (\\%) & MATH L1--3 (\\%) \\\\
\\midrule
{c044_tex}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[h]
\\centering
\\caption{{Paired effect of reserving 32 teacher-aligned anchors on top of external selectors (C044, 3 seeds, GSM8K).}}
\\label{{tab:app_c044_pairs}}
\\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\\toprule
Paired Comparison & $\\Delta$Acc (pp) & 95\\% CI & $\\Delta R$ (pp) & $\\Delta K$ (pp) & $\\Delta K$ 95\\% CI \\\\
\\midrule
{c044_pair_tex}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\subsection{{C045: Controlled $2\\times 2$ Factorial Composition Study (12 Models, 3 Seeds)}}
Pre-training feasibility analysis on the 2,013 \\texttt{{Qwen3-0.6B}} traces revealed that a naive $(S\\in\\{{4,12\\}}, A\\in\\{{32,48\\}})$ grid retains only 588 traces (29.2\\%) due to requiring $\\ge 28$ moderate tokens. We therefore preregistered \\texttt{{Alt-5}} ($S\\in\\{{4,10\\}} \\times A\\in\\{{42,52\\}}$, moderate filling $64-S-A$), retaining 1,424 traces (70.7\\%, zero shortages, 91,136 labels/epoch). Table~\\ref{{tab:app_c045}} confirms a flat interior plateau: main effect of Strong ($10$ vs.\\ $4$) $= {g45['main_effect_strong_10_vs_4']['dAcc_pp']:+.2f}\\pp$ $[{g45['main_effect_strong_10_vs_4']['dAcc_ci95'][0]:+.2f}, {g45['main_effect_strong_10_vs_4']['dAcc_ci95'][1]:+.2f}]$, main effect of Aligned ($52$ vs.\\ $42$, replacing 10 Moderate) $= {g45['main_effect_aligned_52_vs_42']['dAcc_pp']:+.2f}\\pp$ $[{g45['main_effect_aligned_52_vs_42']['dAcc_ci95'][0]:+.2f}, {g45['main_effect_aligned_52_vs_42']['dAcc_ci95'][1]:+.2f}]$, and interaction $S\\times A = {g45['interaction_S_x_A']['dAcc_pp']:+.2f}\\pp$ $[{g45['interaction_S_x_A']['dAcc_ci95'][0]:+.2f}, {g45['interaction_S_x_A']['dAcc_ci95'][1]:+.2f}]$.

\\begin{{table}}[h]
\\centering
\\caption{{C045 controlled $2\\times 2$ factorial cell means across three seeds (1,424 common traces, 12 models).}}
\\label{{tab:app_c045}}
\\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\\toprule
Cell ($S/A/M$ out of 64) & GSM8K (\\%) & $R$ (\\%) & $K$ (\\%) & MATH L1--3 (\\%) \\\\
\\midrule
{c045_cells_tex}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\subsection{{C048: Causal Timing and Target-Source Interventions (9 Models, 3 Seeds)}}
Holding the exact 56 aligned anchors and 8 strong-disagreement budget fixed on the 1,950-trace cohort, \\texttt{{late\\_strong8}} (last 8 strong positions, mean relative offset $175.5$, mean teacher NLL $0.700$) outperforms \\texttt{{early\\_strong8}} (first 8 strong positions, mean offset $44.7$, mean NLL $0.737$) by $+2.78\\pp$ $[+1.19, +4.37]$ and outperforms \\texttt{{strong\\_0}} by $+3.97\\pp$ $[+2.55, +5.43]$ (Table~\\ref{{tab:app_c048}}). On the exact \\texttt{{notch}} mask, soft top-5 teacher targets outperform hard top-1 one-hot targets by $+1.26\\pp$ $[+0.05, +2.45]$.

\\begin{{table}}[h]
\\centering
\\caption{{C048 three-seed timing and target-source interventions on Qwen3-0.6B (9 new models + matched baselines).}}
\\label{{tab:app_c048}}
\\resizebox{{\\linewidth}}{{!}}{{\\begin{{tabular}}{{@{{}}lrrrrrrr@{{}}}}
\\toprule
Contrast & Acc$_A$ & Acc$_B$ & $\\Delta$GSM8K & 95\\% CI & $\\Delta R$ & $\\Delta K$ & $\\Delta$MATH \\\\
\\midrule
{c048_tex}
\\bottomrule
\\end{{tabular}}}}
\\end{{table}}

\\clearpage
\\section{{External Generalization Sensitivity, Validation Mismatch, and Grading Audits}}
\\label{{app:robustness_audits}}

\\subsection{{C046: Estimand Reconciliation, Deduplication, and Leave-One-Benchmark-Out Sensitivity}}
Independent audit of the initial C036 external collection (1,643 rows) identified one exact normalized prompt duplicate (\\texttt{{orca-4952}} duplicating \\texttt{{orca-1927}}), non-test splits inside \\texttt{{AQuA-Num-500}} (442 train, 31 validation, 27 test), and a mismatch between the preregistered equal-weight independent macro-average and the pooled question average. Table~\\ref{{tab:app_c046_sens}} reconciles all estimands side by side. To eliminate split-provenance ambiguity, C046 subsequently evaluated 19 frozen adapters on a strictly official-test-only suite (\\texttt{{suite\\_sha256 = cde410ad23fdf9f0}}, 1,184 items, zero train/validation items: \\texttt{{AQuA-RAT}} test 169, \\texttt{{TheoremQA}} numeric test 585, \\texttt{{AIME 2024--2025}} test 30, plus \\texttt{{GSM-Hard}} 400 as a segregated shift control). Preservation transfer (\\texttt{{E5 kl\\_prop}} $-$ \\texttt{{sparse}}) replicated strongly on the equal-weight official-test macro-average ($+5.44\\pp$ $[+3.31, +7.82]$), whereas GSM8K-trained corrective gains (\\texttt{{P1}} $-0.79\\pp$, \\texttt{{P2}} $-0.32\\pp$) did not lift low-competence far-OOD STEM accuracy (\\texttt{{TheoremQA}} base 15.9\\%, \\texttt{{AIME}} base 6.7\\%).

\\begin{{table}}[h]
\\centering
\\caption{{C046 sensitivity analysis of C036 independent benchmarks: equal-weight macro (primary), pooled (secondary), deduplicated ($N=1,042$), excluding AQuA train, and dropping AMC (3 seeds).}}
\\label{{tab:app_c046_sens}}
\\resizebox{{\\linewidth}}{{!}}{{\\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\\toprule
Contrast & Macro Primary [95\\% CI] & Pooled & Dedup Macro & Excl.\\ AQuA-Tr & Drop AMC \\\\
\\midrule
{lofo_tex}
\\bottomrule
\\end{{tabular}}}}
\\end{{table}}

\\subsection{{C030: Validation Metric Mismatch Across 88 Checkpoints}}
Across 88 saved checkpoints evaluated on the disjoint Split-B validation set, negative validation KD loss correlates strongly with GSM8K test accuracy globally (Spearman $\\rho = +0.8765$), primarily because it separates collapsed regimes from healthy regimes. Within individual training runs or among competitive interior policies, however, selecting the top-1 checkpoint by validation loss achieves only $27.8\\%$ top-1 hit rate (mean regret $0.66\\pp$), explaining why exploratory validation-based adaptive selectors (C021, C033) failed to outperform fixed interior mixtures out of sample.

\\subsection{{C049: Exact Numeric Parser Verification and Discordant Answer-Extraction Audit}}
An audit of an earlier heuristic numeric comparator flagged that string-based \\texttt{{rstrip("0")}} normalization can conflate distinct integers such as \\texttt{{10}} and \\texttt{{1}}. We replaced it with a canonical \\texttt{{Decimal}}/\\texttt{{Fraction}} rational equivalence parser verified against 14 unit tests (14/14 passing, explicitly confirming $10 \\neq 1$, $100 \\neq 1$, $20 \\neq 2$, $1.0 = 1$, $0.50 = 0.5$, $1/2 = 0.5$, $\\frac{{3}}{{4}} = 0.75$, and $\\$42.00 = 42$). Auditing 120 discordant GSM8K question pairs (240 individual model outputs across C026 and C028 Seed 0) with the exact parser yielded exactly $6/240$ ($2.50\\%$) extraction discrepancies, symmetric across arms and well below the magnitude of the primary effects.

\\clearpage
\\section{{Verbatim Prefix-Continuity Case Studies and Complete Compute Accounting}}
\\label{{app:cases_compute}}

\\subsection{{Verbatim C024 Shared-Prefix Continuations (Non-Circular Automated Rubric)}}
To illustrate the behavioral mechanism behind the $+17.80\\pp$ Condition D minus Condition E divergence between \\texttt{{e5\\_kl\\_prop}} and \\texttt{{e5\\_sparse\\_topkl}}, we present two verbatim paired examples from the 60-item blinded C024 archive. In accordance with our AI Disclosure and C049 audit protocol, these are raw model continuations paired with a strictly non-circular automated state-propagation rubric (which inspects only the continuation text and supplied intermediate value, never final correctness); no AI annotations are presented as human judgments. A standalone blinded coding kit (\\texttt{{BLINDED\\_60\\_ITEMS\\_FOR\\_PARTH.csv}}, rubric, hidden key, and Cohen's $\\kappa$ script) is archived for human verification.

{cases_tex}

\\subsection{{Complete Project Compute Accounting (C001--C050)}}
All experiments executed on free-tier private Kaggle \\texttt{{2$\\times$ NVIDIA T4}} kernels with zero paid compute and zero public artifact publication. Table~\\ref{{tab:app_compute_full}} reports session-hours and T4 GPU-hours separately across all experimental waves.

\\begin{{table}}[h]
\\centering
\\caption{{Complete compute accounting across all ICML experimental cycles (free-tier private Kaggle 2$\\times$ T4).}}
\\label{{tab:app_compute_full}}
\\begin{{tabular}}{{@{{}}lrrl@{{}}}}
\\toprule
Experimental Cycle / Kernel & Session-h & T4 GPU-h & Verified Scope \\\\
\\midrule
Cycle v2 (E1--E25, C001--C022) & 68.20 & 136.40 & Horizons, E5, E14/19, E20/21, E22, E24+PCGrad, E25 \\\\
Cycle v3 (C024--C033, Wave 3) & 21.50 & 43.00 & Prefix, Spacing, Min-Corr, Untouched, Band, Decode \\\\
Cycle v4 (C036--C038) & 11.80 & 23.60 & 28-model C036, 4096-tok C037, 1.7B Notch 3-seed \\\\
v5 C043 Llama Primary & 1.31 & 2.62 & Llama-3.2-1B \\texttt{{strong\\_0/8/rand\\_8}} $\\times$ 3 seeds (9 models) \\\\
v5 C043 Llama Secondary & 1.05 & 2.10 & Llama-3.2-1B \\texttt{{retain/notch}} $\\times$ 3 seeds (6 models) \\\\
v5 C044 Selectors s0 + s1--s2 & 6.58 & 13.17 & 8 external selectors $\\times$ 3 seeds (24 models) \\\\
v5 C045 $2\\times 2$ Factorial & 2.67 & 5.34 & Preregistered \\texttt{{Alt-5}} $\\times$ 3 seeds (12 models) \\\\
v5 C046 Fresh Official-Test & 4.20 & 8.40 & 19 frozen adapters $\\times$ 1,184 official-test items \\\\
v5 C048 Timing \\& Target & 2.59 & 5.18 & \\texttt{{early/late\\_strong8}}, \\texttt{{notch\\_onehot}} $\\times$ 3 seeds (9 models) \\\\
\\midrule
\\textbf{{Total (C001--C050)}} & \\textbf{{119.90}} & \\textbf{{239.81}} & \\textbf{{>200 trained/evaluated checkpoints, 0 paid GPU-h}} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    OUT_TEX.write_text(tex, encoding="utf-8")
    print(f"Wrote {OUT_TEX} ({len(tex):,} bytes)")


if __name__ == "__main__":
    main()
