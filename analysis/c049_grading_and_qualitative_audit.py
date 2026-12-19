"""C049 — Exact Numeric Parser (Zero rstrip('0') Bug), Non-Circular Blinded Qualitative Audit,
Parth Human-Review Kit, and Discordant Answer-Extraction Audit (P0 CPU).
"""
import csv
import json
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v5" / "C049_audit"
KIT_DIR = OUT_DIR / "human_review_kit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
KIT_DIR.mkdir(parents=True, exist_ok=True)


def parse_exact_rational(s: str):
    """Canonical exact numeric parser using Fraction/Decimal. Never strips trailing integer zeros."""
    if s is None:
        return None
    t = str(s).strip()
    t = t.replace("$", "").replace(",", "").replace("%", "").strip()
    # Handle LaTeX \frac{a}{b}
    m_frac = re.fullmatch(r"\\(?:d|t)?frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}", t)
    if m_frac:
        try:
            num, den = Fraction(Decimal(m_frac.group(1))), Fraction(Decimal(m_frac.group(2)))
            return num / den if den != 0 else None
        except (InvalidOperation, ZeroDivisionError, ValueError):
            return None
    # Handle plain a/b
    m_slash = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)", t)
    if m_slash:
        try:
            num, den = Fraction(Decimal(m_slash.group(1))), Fraction(Decimal(m_slash.group(2)))
            return num / den if den != 0 else None
        except (InvalidOperation, ZeroDivisionError, ValueError):
            return None
    # Handle plain integer or decimal
    m_num = re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", t)
    if m_num:
        try:
            return Fraction(Decimal(t))
        except (InvalidOperation, ValueError):
            return None
    return None


def numeric_equal(a: str, b: str, tol: Decimal = Decimal("1e-6")) -> bool:
    ra, rb = parse_exact_rational(a), parse_exact_rational(b)
    if ra is not None and rb is not None:
        if ra == rb:
            return True
        return abs(float(ra - rb)) <= float(tol)
    return str(a).strip().lower() == str(b).strip().lower()


def run_parser_unit_tests():
    cases = [
        ("10", "1", False),
        ("100", "1", False),
        ("20", "2", False),
        ("1000", "1", False),
        ("1.0", "1", True),
        ("0.50", "0.5", True),
        ("1/2", "0.5", True),
        (r"\frac{3}{4}", "0.75", True),
        ("-0.0", "0", True),
        ("1,250", "1250", True),
        ("$42.00", "42", True),
        ("0.10", "0.1", True),
        ("10.0", "10", True),
        ("10.0", "1", False),
    ]
    results = []
    for a, b, expected in cases:
        got = numeric_equal(a, b)
        assert got == expected, f"Parser unit test failed: numeric_equal({a!r}, {b!r}) = {got}, expected {expected}"
        results.append({"a": a, "b": b, "expected": expected, "passed": True})
    return results


def extract_numbers_exact(text: str):
    """Extract all numeric tokens as canonical Fraction objects (zero rstrip('0') conflation)."""
    toks = re.findall(r"(?<![A-Za-z0-9_])([+-]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)(?![A-Za-z0-9_])", text or "")
    vals = []
    for tk in toks:
        r = parse_exact_rational(tk)
        if r is not None:
            vals.append(r)
    return vals


def non_circular_classify(item: dict) -> dict:
    """Strictly non-circular classifier: inspects ONLY continuation text & supplied intermediate number.
    NEVER reads 'correct', 'gold', or final-answer correctness!
    """
    text = item.get("continuation", item.get("output", ""))
    supplied_num = parse_exact_rational(str(item.get("supplied_number", "")))
    nums = extract_numbers_exact(text)
    early_nums = extract_numbers_exact(text[:250])

    mentions_supplied_any = (supplied_num in nums) if supplied_num is not None else False
    mentions_supplied_early = (supplied_num in early_nums) if supplied_num is not None else False

    # Detect explicit contradiction/self-correction cues ("actually", "wait", "mistake", "instead", "not ...")
    contradiction_cue = bool(re.search(r"\b(wait|actually|incorrect|mistake|wrong|recalculate|instead|hold on|let me recheck)\b", text, re.I))

    # Detect repetition loop (3+ identical 30-char spans)
    has_loop = False
    if len(text) >= 120:
        chunks = [text[i : i + 30] for i in range(0, len(text) - 30, 15)]
        if len(chunks) - len(set(chunks)) >= 4:
            has_loop = True

    # Non-circular state-propagation category based SOLELY on observable text behavior
    if has_loop:
        behavior = "repetition_loop"
    elif contradiction_cue and not mentions_supplied_early:
        behavior = "explicit_rejection_or_recomputation"
    elif mentions_supplied_early and not contradiction_cue:
        behavior = "propagates_supplied_state"
    elif mentions_supplied_any:
        behavior = "late_reference_to_supplied_state"
    else:
        behavior = "ignores_supplied_state"

    return {
        "mentions_supplied_early": mentions_supplied_early,
        "mentions_supplied_any": mentions_supplied_any,
        "contradiction_cue": contradiction_cue,
        "has_loop": has_loop,
        "non_circular_behavior": behavior,
    }


def extract_boxed_or_final(text: str):
    if not text:
        return None
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"####\s*([^\n]+)", text)
    if m2:
        return m2[-1].strip()
    nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1] if nums else None


def main():
    unit_tests = run_parser_unit_tests()
    print(f"[C049] All {len(unit_tests)} exact numeric parser unit tests PASSED.")

    # 1. Non-circular blinded qualitative audit on C024 60-item sample
    c024_sample_path = ROOT / "results" / "icml_v3" / "C024_prefix_continuity" / "w3_56_prefix_s0" / "blinded_qualitative_sample_60.jsonl"
    if not c024_sample_path.exists():
        hits = list(ROOT.rglob("blinded_qualitative_sample_60.jsonl"))
        c024_sample_path = hits[0]
    raw_items = [json.loads(l) for l in c024_sample_path.open(encoding="utf-8")]

    non_circ_rows = []
    hidden_key = []
    blinded_csv_rows = []
    by_cond_model = {}

    for idx, it in enumerate(raw_items):
        bid = f"BLIND-{idx+1:03d}"
        ann = non_circular_classify(it)
        model_tag = it.get("model", it.get("arm", "unknown"))
        cond = it.get("condition", "unknown")
        key_pair = f"{cond}__{model_tag}"
        by_cond_model.setdefault(key_pair, {"n": 0, "propagates_supplied_state": 0, "ignores_supplied_state": 0, "explicit_rejection_or_recomputation": 0, "repetition_loop": 0, "late_reference_to_supplied_state": 0})
        by_cond_model[key_pair]["n"] += 1
        by_cond_model[key_pair][ann["non_circular_behavior"]] += 1

        non_circ_rows.append({"blind_id": bid, "condition": cond, **ann})
        hidden_key.append({"blind_id": bid, "question_id": it.get("id"), "model": model_tag, "condition": cond, "correct": it.get("correct")})
        blinded_csv_rows.append({
            "blind_id": bid,
            "condition_type": cond,
            "supplied_number": it.get("supplied_number", ""),
            "prefix_tail": (it.get("prefix", "") or "")[-300:],
            "continuation": (it.get("continuation", it.get("output", "")) or "")[:900],
            "auto_noncircular_label": ann["non_circular_behavior"],
            "parth_label": "",
            "parth_notes": "",
        })

    # Write Parth Human-Review Kit
    csv_path = KIT_DIR / "BLINDED_60_ITEMS_FOR_PARTH.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(blinded_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(blinded_csv_rows)
    (KIT_DIR / "HIDDEN_UNBLINDING_KEY.json").write_text(json.dumps(hidden_key, indent=2), encoding="utf-8")
    (KIT_DIR / "CODING_RUBRIC_FOR_PARTH.md").write_text("""# Blinded Human Qualitative Coding Rubric (C049 — Non-Circular)

Fill ONLY the `parth_label` column in `BLINDED_60_ITEMS_FOR_PARTH.csv` using one of these 5 mutually exclusive labels based **solely on how the continuation treats the supplied intermediate step** (do NOT grade final-answer correctness):

1. `propagates_supplied_state` — Uses or builds directly on the supplied intermediate number in early reasoning steps without contradicting it.
2. `late_reference_to_supplied_state` — Does not use the supplied number early, but references it later in the continuation.
3. `explicit_rejection_or_recomputation` — Explicitly questions, rejects, or recomputes the supplied step (e.g., "wait", "actually", recomputing earlier quantities from scratch).
4. `ignores_supplied_state` — Ignores the supplied intermediate number entirely and proceeds without referencing it.
5. `repetition_loop` — Enters a degenerate text or calculation repetition loop.

After completing `parth_label`, run:
```powershell
py D:\\Research\\results\\icml_v5\\C049_audit\\human_review_kit\\compute_cohens_kappa.py
```
""", encoding="utf-8")

    (KIT_DIR / "compute_cohens_kappa.py").write_text('''"""Compute Cohen's kappa between Parth's blinded labels and the non-circular automated rubric."""
import csv, json
from collections import Counter
from pathlib import Path

KIT = Path(__file__).parent
rows = list(csv.DictReader((KIT / "BLINDED_60_ITEMS_FOR_PARTH.csv").open(encoding="utf-8")))
filled = [r for r in rows if r["parth_label"].strip()]
if not filled:
    print("No parth_label entries filled yet. Fill BLINDED_60_ITEMS_FOR_PARTH.csv first.")
    raise SystemExit(0)
n = len(filled)
agree = sum(1 for r in filled if r["parth_label"].strip() == r["auto_noncircular_label"].strip())
po = agree / n
c1 = Counter(r["parth_label"].strip() for r in filled)
c2 = Counter(r["auto_noncircular_label"].strip() for r in filled)
labels = sorted(set(c1) | set(c2))
pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
print(f"Filled: {n}/60 | Observed agreement: {po:.4f} | Expected: {pe:.4f} | Cohen's kappa: {kappa:.4f}")
''', encoding="utf-8")

    # 2. Exact discordant answer-extraction audit (120 discordant outputs across C026 & C028 GSM8K s0)
    def load_full(pattern):
        for p in ROOT.rglob(pattern):
            rs = [json.loads(l) for l in p.open(encoding="utf-8")]
            g = [r for r in rs if r.get("ds") == "gsm8k"]
            if len(g) == 1319:
                return {r["id"]: r for r in g}
        return {}

    m_s8 = load_full("c026_strong_8_s0.jsonl")
    m_s0 = load_full("c026_strong_0_s0.jsonl")
    m_nt = load_full("*notch*s0.jsonl")
    m_rt = load_full("*retain*s0.jsonl")

    suspects = []
    audited = 0
    for tag, mA, mB in [("c026_s8_vs_s0", m_s8, m_s0), ("c028_notch_vs_retain", m_nt, m_rt)]:
        disc = [i for i in sorted(mA) if i in mB and bool(mA[i]["correct"]) != bool(mB[i]["correct"])][:60]
        for i in disc:
            for side, m in (("A", mA[i]), ("B", mB[i])):
                ext = extract_boxed_or_final(m.get("output", ""))
                exact_match = numeric_equal(ext, m.get("answer", "")) if ext is not None else False
                if bool(m["correct"]) != bool(exact_match):
                    suspects.append({"pair": tag, "id": i, "side": side, "gold": m.get("answer"), "extracted": ext, "recorded_correct": bool(m["correct"]), "exact_parser_match": exact_match})
            audited += 1

    summary = {
        "parser_unit_tests_passed": len(unit_tests),
        "parser_unit_tests": unit_tests,
        "non_circular_qualitative_60": {
            "n_items": len(raw_items),
            "depends_on_final_correctness": False,
            "by_condition_and_model": by_cond_model,
        },
        "discordant_grading_audit": {
            "n_discordant_pairs_audited": audited,
            "n_outputs_audited": audited * 2,
            "n_suspect_discrepancies": len(suspects),
            "exact_suspect_rate_pct": round(100.0 * len(suspects) / max(audited * 2, 1), 2),
            "suspect_examples": suspects[:15],
        },
        "human_review_kit_dir": str(KIT_DIR),
    }
    (OUT_DIR / "c049_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[C049] Non-circular 60-item audit complete; discordant grading suspects: {len(suspects)}/{audited*2} ({summary['discordant_grading_audit']['exact_suspect_rate_pct']}%)")


if __name__ == "__main__":
    main()
