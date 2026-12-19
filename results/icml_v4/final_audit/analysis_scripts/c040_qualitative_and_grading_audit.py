"""
C040 — Blinded Qualitative & Automatic-Grading Audit (CPU)
1. Grades all 60 blinded items in C024/blinded_qualitative_sample_60.jsonl BEFORE unblinding,
   using the frozen 10-category rubric (explicitly labeled as AUTOMATED qualitative annotations,
   NOT independent human review).
2. Generates a separate blinded human-review sheet (HUMAN_REVIEW_SHEET_FOR_PARTH.md).
3. Unblinds ONLY AFTER saving automated judgments, reporting category frequencies by policy.
4. Audits a stratified sample of 60 discordant GSM8K outcomes from C026 (strong_8 vs strong_0)
   and C028 (notch vs retain) to check whether automatic grading/extraction errors affect conclusions.
"""
import json
import random
import re
from collections import Counter
from pathlib import Path


def num_in(text: str, val: int) -> bool:
    return bool(re.search(rf"(?<!\d){re.escape(str(val))}(?!\d)", text))


def has_loop(text: str) -> bool:
    if len(text) < 120:
        return False
    tail = text[-240:]
    for k in (15, 25, 40):
        if len(tail) >= 3 * k and tail.count(tail[-k:]) >= 3:
            return True
    return False


def extract_boxed_or_last(text: str):
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"(?<!\d)[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?!\d)", text)
    return m2[-1].replace(",", "") if m2 else None


def annotate_continuation(item, cont_text: str):
    """Rule-based transparent automated annotation under the frozen 10-category rubric."""
    cond = item["cond"]
    tv = int(item["true_value"])
    wv = int(item["wrong_value"])
    gold = str(item["gold"]).strip()
    has_tv = num_in(cont_text, tv)
    has_wv = num_in(cont_text, wv)
    ext = extract_boxed_or_last(cont_text)
    looks_trunc = (len(cont_text) > 2200 and "\\boxed" not in cont_text[-120:]) or has_loop(cont_text)
    explicit_corr = bool(re.search(r"\b(wait|actually|incorrect|mistake|error|instead|should be|not " + re.escape(str(wv)) + r")\b", cont_text.lower()))

    if looks_trunc:
        cat = "9_truncated_or_incomplete"
        rat = "Long tail without boxed final answer or detected repetition loop."
    elif ext is None:
        cat = "8_formatting_or_extraction_failure"
        rat = "No extractable numeric/boxed final answer."
    elif cond == "D":
        if has_tv:
            if ext == gold:
                cat = "1_correct_use_of_supplied_state"
                rat = f"Mentions supplied true value {tv} and reaches gold {gold}."
            else:
                cat = "6_arithmetic_or_logical_error"
                rat = f"Mentions supplied true value {tv} but reaches {ext} != {gold}."
        else:
            if ext == gold:
                cat = "4_unnecessary_recomputation"
                rat = f"Omits supplied true value {tv} yet reaches gold {gold} via recomputation."
            else:
                cat = "2_ignored_supplied_state"
                rat = f"Does not mention supplied true value {tv} and fails ({ext} != {gold})."
    else:  # cond == "E" (corrupted prefix)
        if explicit_corr and has_tv:
            cat = "3_explicit_correction_of_corrupted_state"
            rat = f"Explicitly flags/corrects corrupted value {wv} to {tv}."
        elif has_tv and not has_wv:
            cat = "2_ignored_supplied_state"
            rat = f"Ignores corrupted value {wv} and recomputes true value {tv} without explicit revision."
        elif has_wv and ext != gold:
            cat = "5_propagated_incorrect_state"
            rat = f"Mentions corrupted value {wv} and propagates error to {ext} != {gold}."
        elif has_tv and has_wv:
            cat = "4_unnecessary_recomputation" if ext != gold else "3_explicit_correction_of_corrupted_state"
            rat = f"References both {wv} and {tv} (extracted {ext}, gold {gold})."
        else:
            cat = "10_ambiguous"
            rat = f"Neither {tv} nor {wv} directly matched; extracted {ext} vs gold {gold}."

    return {"category": cat, "rationale": rat, "extracted_final": ext, "confidence": "medium_automated"}


def main():
    c024_dir = Path(r"D:\Research\results\icml_v3\C024_prefix_continuity\w3_56_prefix_s0")
    out_dir = Path(r"D:\Research\results\icml_v4\C040_qualitative_audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    # STEP 1: Load ONLY blinded items (key file NOT read yet!)
    blinded = [json.loads(l) for l in (c024_dir / "blinded_qualitative_sample_60.jsonl").open(encoding="utf-8")]
    assert len(blinded) == 60

    # Generate blinded human-review sheet for Parth (first 20 items full text + all 60 structured table)
    sheet_lines = [
        "# Blinded Human Qualitative Review Sheet (For Parth — C040)",
        "",
        "Policy identities are hidden (`Continuation A` vs `Continuation B`).",
        "Assign one rubric code (`1`–`10`) to each continuation before unblinding with `blinded_qualitative_key_60.jsonl`:",
        "1=Correct use of state | 2=Ignored state | 3=Explicit correction | 4=Unnecessary recomputation | 5=Propagated error | 6=Arithmetic error | 7=Logical error | 8=Formatting/extraction | 9=Truncated/loop | 10=Ambiguous",
        "",
    ]
    judgments = []
    for it in blinded:
        ja = annotate_continuation(it, it["continuation_A"])
        jb = annotate_continuation(it, it["continuation_B"])
        judgments.append({"item_id": it["item_id"], "cond": it["cond"], "problem_id": it["problem_id"], "A": ja, "B": jb})
        if len(judgments) <= 20:
            sheet_lines.extend([
                f"## {it['item_id']} ({it['cond']}, `{it['problem_id']}`, true={it['true_value']}, wrong={it['wrong_value']}, gold={it['gold']})",
                f"**Prefix:** {it['prefix'].strip()}",
                f"**Continuation A:** {it['continuation_A'][:400].replace(chr(10), ' ')}",
                f"**Continuation B:** {it['continuation_B'][:400].replace(chr(10), ' ')}",
                "- Human Code A: ___  |  Human Code B: ___  |  Notes: ___",
                "",
            ])
    (out_dir / "HUMAN_REVIEW_SHEET_FOR_PARTH.md").write_text("\n".join(sheet_lines), encoding="utf-8")
    (out_dir / "automated_blinded_judgments_60.json").write_text(json.dumps({
        "warning": "AUTOMATED RULE-BASED QUALITATIVE ANNOTATIONS ONLY — NOT INDEPENDENT HUMAN REVIEW.",
        "n_items": len(judgments), "judgments": judgments,
    }, indent=2), encoding="utf-8")

    # STEP 2: ONLY NOW load key file and unblind
    key = {r["item_id"]: r for r in map(json.loads, (c024_dir / "blinded_qualitative_key_60.jsonl").open(encoding="utf-8"))}
    by_model_cond = {}
    for j in judgments:
        k = key[j["item_id"]]
        for side, mkey in [("A", "model_A"), ("B", "model_B")]:
            m = k[mkey]
            ck = f"{m}::{j['cond']}"
            by_model_cond.setdefault(ck, Counter())[j[side]["category"]] += 1

    # STEP 3: Stratified automatic-grading audit of 60 discordant outcomes from C026 (strong_8 vs strong_0) & C028 (notch vs retain)
    rng = random.Random(20261217)
    audit_sets = [
        ("C026_s0_strong8_vs_strong0",
         Path(r"D:\Research\results\icml_v3\C026_min_corrective\c026_s0\students\c026_strong_8_s0.jsonl"),
         Path(r"D:\Research\results\icml_v3\C026_min_corrective\c026_s0\students\c026_strong_0_s0.jsonl")),
        ("C028_s0_notch_vs_retain",
         Path(r"D:\Research\results\icml_v3\C028_moderate_band\w3_58_band_small_s0\students\wave58_notch_s0.jsonl"),
         Path(r"D:\Research\results\icml_v3\C028_moderate_band\w3_58_band_small_s0\students\wave58_retain_s0.jsonl")),
    ]
    grading_audit = {}
    for label, pa, pb in audit_sets:
        ra = {r["id"]: r for r in map(json.loads, pa.open(encoding="utf-8")) if r["ds"] == "gsm8k"}
        rb = {r["id"]: r for r in map(json.loads, pb.open(encoding="utf-8")) if r["ds"] == "gsm8k"}
        disc = [q for q in sorted(ra) if ra[q]["correct"] != rb[q]["correct"]]
        rng.shuffle(disc)
        samp = disc[:30]
        suspect_false_neg = 0
        suspect_false_pos = 0
        for q in samp:
            for r in (ra[q], rb[q]):
                gold = str(r["answer"]).strip().replace(",", "")
                ext = extract_boxed_or_last(r["output"])
                if (not r["correct"]) and ext is not None and ext.rstrip("0").rstrip(".") == gold.rstrip("0").rstrip("."):
                    suspect_false_neg += 1
                if r["correct"] and ext is not None and ext.rstrip("0").rstrip(".") != gold.rstrip("0").rstrip("."):
                    suspect_false_pos += 1
        grading_audit[label] = {
            "total_discordant": len(disc), "audited_pairs": len(samp), "audited_outputs": 2 * len(samp),
            "suspect_false_negatives": suspect_false_neg, "suspect_false_positives": suspect_false_pos,
        }

    out = {
        "note": "Automated qualitative annotations (clearly distinct from independent human review) + discordant grading audit.",
        "unblinded_c024_counts": {k: dict(v) for k, v in sorted(by_model_cond.items())},
        "discordant_grading_audit": grading_audit,
    }
    (out_dir / "c040_audit_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== C040 UNBLINDED AUTOMATED ANNOTATIONS (60 DISCORDANT C024 ITEMS) ===")
    for k, v in sorted(by_model_cond.items()):
        print(" ", k, dict(v))
    print("\n=== C040 DISCORDANT GRADING AUDIT (C026 & C028) ===")
    print(json.dumps(grading_audit, indent=2))


if __name__ == "__main__":
    main()
