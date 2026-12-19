# C053 Blinded Semantic Annotation Instructions (Two Independent Human Raters)

Open `C053_BLINDED_ANNOTATOR.html` in any browser (works completely offline, saves progress in localStorage, exports CSV/JSON).

For each blinded item (`C053-001` .. `C053-NNN`), inspect the **Question**, **Local Prefix**, marked **[STUDENT TOKEN]**, **[TEACHER ALTERNATIVE]**, and **Local Suffix**. Policy names, probabilities, and final answer correctness are strictly hidden.

Rate **Student Choice** and **Teacher Alternative** INDEPENDENTLY using one of 5 mutually exclusive categories:
1. `new_math_error` — Introduces a new mathematical, logical, or arithmetic error relative to the prefix.
2. `valid_alt_or_wording` — Mathematically valid wording, equivalent reformulation, or valid alternative step.
3. `notation_or_formatting` — Purely formatting, LaTeX, whitespace, punctuation, or stylistic notation change.
4. `propagated_earlier_error` — Continues or propagates a mistake already committed earlier in the prefix.
5. `insufficient_context_or_ambiguous` — Partial subword token or insufficient local context to judge validity.

Additionally mark:
- `replacement_indeterminate_suffix` (`yes`/`no`): Set `yes` if substituting the teacher token invalidates or breaks grammatical/mathematical continuity with the displayed existing suffix.
- `ambiguous_or_partial_token` (`yes`/`no`): Set `yes` if the marked token is a partial multi-digit number or subword fragment requiring wider interpretation.

After two independent raters export `rater1.csv` and `rater2.csv`, run:
```powershell
py D:\Research\results\icml_v6\C053_semantic_audit\C053_AGREEMENT_SCRIPT.py rater1.csv rater2.csv
```
