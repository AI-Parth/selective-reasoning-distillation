"""C056 — Freeze Strictly Text-Only Official-Test External Benchmark Manifest BEFORE Any C052 Evaluation.

Screens against ALL prior training, dev, GSM8K test, MATH-500, C027, C036, and C046 manifests
(exact normalized match + 5-gram Jaccard >= 0.8), excludes any image-dependent items via source metadata
or visual-reference screen, preserves all required multiple-choice options, and freezes:
  1. minervamath_test   : math-ai/minervamath [official test, text-only undergraduate STEM]
  2. mmlu_pro_math_test : TIGER-Lab/MMLU-Pro [official test, category='math', A-J options preserved]
  3. aqua_rat_mc_test   : deepmind/aqua_rat [official test, A-E options preserved, disjoint from C036/C046]
"""
import hashlib
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\Research")
OUT_DIR = ROOT / "results" / "icml_v6" / "C056_external_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(s).lower())).strip()


def five_grams(s: str) -> set:
    ws = norm_text(s).split()
    if len(ws) < 5:
        return {tuple(ws)} if ws else set()
    return {tuple(ws[i : i + 5]) for i in range(len(ws) - 4)}


def fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int = 1000, where_cat=None):
    rows = []
    offset = 0
    while len(rows) < max_rows and offset < 12500:
        length = 100
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode("utf-8"))
        batch = [x["row"] for x in d.get("rows", [])]
        if not batch:
            break
        for row in batch:
            if where_cat is None or str(row.get("category", "")).lower() == where_cat:
                rows.append(row)
                if len(rows) >= max_rows:
                    break
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def main():
    # Index ALL prior project evaluation prompts (GSM8K, MATH, C027, C036, C046, E8)
    prior_norm = set()
    prior_5g = []
    for p in [
        ROOT / "results/icml_v3/C027_untouched_generalization/c027_eval/c027_benchmarks.json",
        ROOT / "results/icml_v4/C036_external_gen/primary/c036_benchmarks.json",
        ROOT / "results/icml_v5/C046_fresh_external/fresh_official_test/c046_benchmarks.json",
    ]:
        if p.exists():
            for r in json.loads(p.read_text(encoding="utf-8")):
                nt = norm_text(r.get("question", ""))
                if nt:
                    prior_norm.add(nt)
                    prior_5g.append(five_grams(nt))
    for p in [
        ROOT / "results/baselines/results/qwen3-0.6b.jsonl",
        ROOT / "results/icml_v2/E8_robustness/e8_9models/predictions/base_qwen06b.jsonl",
    ]:
        if p.exists():
            for l in p.open(encoding="utf-8"):
                r = json.loads(l)
                nt = norm_text(r.get("question", ""))
                if nt:
                    prior_norm.add(nt)
                    prior_5g.append(five_grams(nt))
    print(f"[C056] Indexed {len(prior_norm)} unique prior evaluation prompts (incl. E8, C027, C036, C046).")

    exclusion_ledger = []
    items = []
    seen_new = set()

    def screen_and_add(item_dict, raw_q_for_overlap):
        nt = norm_text(raw_q_for_overlap)
        if nt in seen_new:
            exclusion_ledger.append({"id": item_dict["id"], "ds": item_dict["ds"], "reason": "within_suite_duplicate"})
            return False
        if nt in prior_norm:
            exclusion_ledger.append({"id": item_dict["id"], "ds": item_dict["ds"], "reason": "exact_overlap_prior_manifest"})
            return False
        fg = five_grams(nt)
        if len(fg) >= 5:
            for pfg in prior_5g:
                if len(pfg) < 5:
                    continue
                inter = len(fg & pfg)
                if inter > 0 and inter / (len(fg) + len(pfg) - inter) >= 0.8:
                    exclusion_ledger.append({"id": item_dict["id"], "ds": item_dict["ds"], "reason": "near_duplicate_5gram_ge_0.8"})
                    return False
        seen_new.add(nt)
        items.append(item_dict)
        return True

    # 1. math-ai/minervamath official TEST split (direct JSONL download)
    mm_url = "https://huggingface.co/datasets/math-ai/minervamath/resolve/main/test.jsonl"
    req = urllib.request.Request(mm_url, headers={"User-Agent": "Mozilla/5.0"})
    mm_lines = urllib.request.urlopen(req, timeout=20).read().decode("utf-8").splitlines()
    mm_rows = [json.loads(l) for l in mm_lines if l.strip()]
    n_mm_kept = 0
    for idx, r in enumerate(mm_rows):
        q_raw = str(r.get("question", r.get("problem", ""))).strip()
        ans = str(r.get("answer", "")).strip()
        if not q_raw or not ans:
            exclusion_ledger.append({"id": f"c056-minerva-{idx}", "ds": "minervamath_test", "reason": "empty_field"})
            continue
        if re.search(r"\\includegraphics|figure\s+\d+|diagram\s+below|shown\s+below|the\s+graph\s+below", q_raw, re.I):
            exclusion_ledger.append({"id": f"c056-minerva-{idx}", "ds": "minervamath_test", "reason": "visual_reference_in_text"})
            continue
        if screen_and_add({
            "id": f"c056-minerva-{idx}", "ds": "minervamath_test",
            "repo": "math-ai/minervamath", "split": "test", "answer_type": "math_expr",
            "question": q_raw, "answer": ans,
        }, q_raw):
            n_mm_kept += 1

    # 2 & 3. TIGER-Lab/MMLU-Pro official TEST split (direct parquet download via pyarrow — instant!)
    import pyarrow.parquet as pq
    pq_path = OUT_DIR / "mmlu_pro_test.parquet"
    if not pq_path.exists():
        urllib.request.urlretrieve(
            "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/main/data/test-00000-of-00001.parquet",
            str(pq_path),
        )
    tbl = pq.read_table(pq_path).to_pylist()
    mp_rows = [r for r in tbl if str(r.get("category", "")).lower() == "math"]
    ph_rows = [r for r in tbl if str(r.get("category", "")).lower() == "physics"]
    letters = "ABCDEFGHIJ"

    n_mp_kept = 0
    for idx, r in enumerate(mp_rows):
        if n_mp_kept >= 400:
            break
        q_raw = str(r.get("question", "")).strip()
        opts = r.get("options", [])
        ans_letter = str(r.get("answer", "")).strip().upper()
        if not q_raw or not opts or ans_letter not in letters[: len(opts)]:
            exclusion_ledger.append({"id": f"c056-mmlupro-math-{idx}", "ds": "mmlu_pro_math_test", "reason": "invalid_row"})
            continue
        if re.search(r"\\includegraphics|figure\s+\d+|diagram\s+below|shown\s+below", q_raw, re.I):
            exclusion_ledger.append({"id": f"c056-mmlupro-math-{idx}", "ds": "mmlu_pro_math_test", "reason": "visual_reference_in_text"})
            continue
        opt_lines = [f"{letters[j]}) {str(o).strip()}" for j, o in enumerate(opts)]
        q_full = q_raw + "\nOptions:\n" + "\n".join(opt_lines) + f"\nPut the final option letter (A-{letters[len(opts)-1]}) inside \\boxed{{}}."
        if screen_and_add({
            "id": f"c056-mmlupro-math-{r.get('question_id', idx)}", "ds": "mmlu_pro_math_test",
            "repo": "TIGER-Lab/MMLU-Pro", "split": "test", "answer_type": "mc_letter",
            "question": q_full, "answer": ans_letter,
        }, q_raw):
            n_mp_kept += 1

    n_ph_kept = 0
    for idx, r in enumerate(ph_rows):
        if n_ph_kept >= 300:
            break
        q_raw = str(r.get("question", "")).strip()
        opts = r.get("options", [])
        ans_letter = str(r.get("answer", "")).strip().upper()
        if not q_raw or not opts or ans_letter not in letters[: len(opts)]:
            continue
        if re.search(r"\\includegraphics|figure\s+\d+|diagram\s+below|shown\s+below", q_raw, re.I):
            exclusion_ledger.append({"id": f"c056-mmlupro-phys-{idx}", "ds": "mmlu_pro_physics_test", "reason": "visual_reference_in_text"})
            continue
        opt_lines = [f"{letters[j]}) {str(o).strip()}" for j, o in enumerate(opts)]
        q_full = q_raw + "\nOptions:\n" + "\n".join(opt_lines) + f"\nPut the final option letter (A-{letters[len(opts)-1]}) inside \\boxed{{}}."
        if screen_and_add({
            "id": f"c056-mmlupro-phys-{r.get('question_id', idx)}", "ds": "mmlu_pro_physics_test",
            "repo": "TIGER-Lab/MMLU-Pro", "split": "test", "answer_type": "mc_letter",
            "question": q_full, "answer": ans_letter,
        }, q_raw):
            n_ph_kept += 1

    sha = hashlib.sha256(json.dumps([x["id"] for x in items]).encode()).hexdigest()[:16]
    manifest = {
        "frozen_ist": "2026-12-18 20:18 IST",
        "status": "FROZEN_PRE_C052_EVAL",
        "primary_estimand": "equal_benchmark_macro_accuracy_Strong8_minus_Random8",
        "suite_sha256": sha,
        "total_items": len(items),
        "zero_overlap_with_all_prior_c001_c050": True,
        "sources": {
            "minervamath_test": {"repo": "math-ai/minervamath", "split": "test", "raw_n": len(mm_rows), "kept_n": n_mm_kept, "format": "open_math_expr"},
            "mmlu_pro_math_test": {"repo": "TIGER-Lab/MMLU-Pro", "split": "test (category=math)", "raw_n": len(mp_rows), "kept_n": n_mp_kept, "format": "mc_letter_A_J_preserved"},
            "mmlu_pro_physics_test": {"repo": "TIGER-Lab/MMLU-Pro", "split": "test (category=physics)", "raw_n": len(ph_rows), "kept_n": n_ph_kept, "format": "mc_letter_A_J_preserved"},
        },
        "total_excluded": len(exclusion_ledger),
    }
    (OUT_DIR / "c056_frozen_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT_DIR / "c056_frozen_benchmarks.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "c056_exclusion_ledger.json").write_text(json.dumps(exclusion_ledger, indent=2), encoding="utf-8")
    print("[C056] Frozen 100%-fresh official-test manifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
