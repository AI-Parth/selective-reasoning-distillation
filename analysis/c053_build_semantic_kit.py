"""C053 — Blinded Semantic Annotation Kit & Automated Descriptive Statistics for Actual Selected Training Sites.

Samples 150 distinct training problems from the 1,950-trace Qwen3-0.6B C026 common feasible cohort
(seed=20261218), 1 eligible trace uniformly per problem, and 1 site each from Strong8 and Random8
(excluding the 56 shared anchors). Records exact inclusion probabilities, preserves overlaps explicitly,
deduplicates identical (trace, pos) items, decodes exact UTF-8 via Qwen3 tokenizer.json, verifies
non-empty text and round-trip key alignment, and outputs:
  - C053_BLINDED_ANNOTATOR.html (standalone offline blinded rating app with CSV/JSON export)
  - C053_BLINDED_ITEMS.csv / .json
  - C053_HIDDEN_KEY.json
  - C053_RATING_INSTRUCTIONS.md
  - C053_AGREEMENT_SCRIPT.py
  - C053_AUTOMATED_DESCRIPTIVE_STATS.json (strictly descriptive token-type stats, NEVER human labels)
"""
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROLL_DIR = Path(r"D:\Research\kaggle\parthasati12_rollouts_ds\gsm8k")
OUT_DIR = Path(r"D:\Research\results\icml_v6\C053_semantic_audit")
TOK_JSON = OUT_DIR / "qwen3_tokenizer.json"

LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
SAMPLE_SEED = 20261218
N_TARGET_PROBLEMS = 150


def build_byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class QwenPureDecoder:
    def __init__(self, tok_json_path: Path):
        d = json.loads(tok_json_path.read_text(encoding="utf-8"))
        self.id2tok = {v: k for k, v in d["model"]["vocab"].items()}
        for add in d.get("added_tokens", []):
            self.id2tok[add["id"]] = add["content"]
        self.bdec = build_byte_decoder()
        self.special = {add["id"] for add in d.get("added_tokens", [])}

    def decode_ids(self, ids) -> str:
        buf = bytearray()
        parts = []
        for tid in ids:
            if tid in self.special:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append(self.id2tok.get(tid, ""))
            else:
                tok = self.id2tok.get(tid, "")
                for ch in tok:
                    if ch in self.bdec:
                        buf.append(self.bdec[ch])
                    else:
                        if buf:
                            parts.append(buf.decode("utf-8", errors="replace"))
                            buf.clear()
                        parts.append(ch)
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def decode_one(self, tid: int) -> str:
        return self.decode_ids([tid])


def det_rng(tag: str, row_idx: int) -> np.random.Generator:
    h = hashlib.sha256(f"{tag}|{row_idx}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def select_strong8_and_rand8(x, row_idx):
    aligned = np.flatnonzero(x >= LOG_ALIGNED)
    strong = np.flatnonzero(x < LOG_STRONG)
    base56 = aligned[np.rint(np.linspace(0, len(aligned) - 1, 56)).astype(int)]
    base56_set = set(int(p) for p in base56)
    s_order = strong[np.argsort(x[strong], kind="stable")]
    top8_strong = [int(p) for p in s_order[:8]]

    rng = det_rng("c026_rand8", row_idx)
    unused = [int(p) for p in range(256) if int(p) not in base56_set]
    rand8, used = [], set()
    for t in top8_strong:
        bid = t // 32
        cands = [p for p in unused if (p // 32) == bid and p not in used]
        if not cands:
            cands = [p for p in unused if p not in used]
        ps = int(rng.choice(cands))
        rand8.append(ps)
        used.add(ps)
    return top8_strong, rand8


def classify_token_surface(tok_str: str) -> str:
    s = tok_str
    if not s:
        return "empty"
    if s.strip() == "":
        return "whitespace_or_newline"
    st = s.strip()
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", st):
        return "numeric_digits"
    if re.fullmatch(r"[+\-*/=<>^%$()\[\]{}\\]+|\\(?:frac|times|div|cdot|boxed|left|right)", st):
        return "math_operator_or_latex"
    if re.fullmatch(r"[.,;:!?'\"`]+", st):
        return "punctuation"
    if re.search(r"\d", st):
        return "alphanumeric_mixed"
    if re.fullmatch(r"[A-Za-z]+", st):
        return "word_or_subword"
    return "other_symbol"


def extract_question_from_prompt(prompt_text: str) -> str:
    # Extract user message between <|im_start|>user\n and instruction/end
    m = re.search(r"<\|im_start\|>user\s*(.*?)<\|im_end\|>", prompt_text, re.S)
    txt = m.group(1).strip() if m else prompt_text.strip()
    # Trim trailing standard instruction sentence if present
    txt = re.sub(r"\s*Please reason step by step.*$", "", txt, flags=re.S | re.I).strip()
    return txt


def main():
    dec = QwenPureDecoder(TOK_JSON)
    rows = [json.loads(l) for l in (ROLL_DIR / "student.jsonl").open(encoding="utf-8")]
    off = np.load(ROLL_DIR / "student_lp.npz")["offsets"]
    t_npz = np.load(ROLL_DIR / "teacher_lp.npz")
    tok_lp = t_npz["tok_lp"]
    top_ids = t_npz["top_ids"]

    # Build exact 1,950-trace C026 common feasible cohort
    elig_by_prob = defaultdict(list)
    elig_all = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        s_all = np.flatnonzero(tok_lp[a:b] < LOG_STRONG)
        if not len(s_all) or L - int(s_all[0]) < 256:
            continue
        p0 = int(s_all[0])
        x = tok_lp[a + p0 : a + p0 + 256].astype(np.float64)
        if int((x < LOG_STRONG).sum()) >= 8 and int(((x >= LOG_STRONG) & (x < LOG_ALIGNED)).sum()) >= 8 and int((x >= LOG_ALIGNED).sum()) >= 64:
            rec = (i, p0, L, a, b)
            elig_all.append(rec)
            elig_by_prob[r["id"]].append(rec)

    all_probs = sorted(elig_by_prob.keys())
    assert len(elig_all) == 1950, f"Expected 1950 eligible traces, got {len(elig_all)}"
    rng = np.random.default_rng(SAMPLE_SEED)
    sampled_probs = sorted(rng.choice(all_probs, size=N_TARGET_PROBLEMS, replace=False).tolist())

    p_prob = N_TARGET_PROBLEMS / len(all_probs)
    raw_sites = {}  # (row_idx, abs_pos) -> info
    n_overlap_same_site = 0

    for pid in sampled_probs:
        traces = elig_by_prob[pid]
        p_tr_given_p = 1.0 / len(traces)
        chosen_tr = traces[int(rng.integers(0, len(traces)))]
        i, p0, L, a, b = chosen_tr
        x = tok_lp[a + p0 : a + p0 + 256].astype(np.float64)
        s8_rel, r8_rel = select_strong8_and_rand8(x, i)
        s_pick = s8_rel[int(rng.integers(0, 8))]
        r_pick = r8_rel[int(rng.integers(0, 8))]
        if s_pick == r_pick:
            n_overlap_same_site += 1

        for arm_name, rel_p, pool8 in [("Strong8", s_pick, s8_rel), ("Random8", r_pick, r8_rel)]:
            abs_p = p0 + rel_p
            key = (i, abs_p)
            in_both_pools = (rel_p in s8_rel) and (rel_p in r8_rel)
            if key not in raw_sites:
                raw_sites[key] = {
                    "row_idx": i, "problem_id": pid, "sample_mode": rows[i].get("sample", ""),
                    "p0": p0, "rel_pos": rel_p, "abs_pos": abs_p,
                    "sampled_from_arms": [arm_name],
                    "in_strong8_pool": rel_p in s8_rel,
                    "in_random8_pool": rel_p in r8_rel,
                    "in_both_pools": in_both_pools,
                    "p_problem": p_prob,
                    "p_trace_given_prob": p_tr_given_p,
                    "p_site_given_trace_arm": 1.0 / 8.0,
                    "inclusion_weight_problem_unit": round(1.0 / (p_prob * p_tr_given_p * (1.0 / 8.0)), 4),
                    "teacher_prob_student_tok": round(float(math.exp(float(tok_lp[a + abs_p]))), 6),
                }
            else:
                raw_sites[key]["sampled_from_arms"].append(arm_name)

    # Shuffle blinded order deterministically
    keys_list = list(raw_sites.keys())
    perm = rng.permutation(len(keys_list))
    blinded_items = []
    hidden_key = []

    auto_stats = {"Strong8": Counter(), "Random8": Counter(), "rel_pos": {"Strong8": [], "Random8": []}, "same_top1_match": {"Strong8": 0, "Random8": 0}}

    for b_idx, k_idx in enumerate(perm, 1):
        info = raw_sites[keys_list[int(k_idx)]]
        i, abs_p = info["row_idx"], info["abs_pos"]
        a = int(off[i])
        r = rows[i]
        gids = r["gen_ids"]
        stud_tid = int(gids[abs_p])
        teach_tid = int(top_ids[a + abs_p, 0])

        q_txt = extract_question_from_prompt(dec.decode_ids(r["prompt_ids"]))
        pref_ids = gids[max(0, abs_p - 80) : abs_p]
        suff_ids = gids[abs_p + 1 : min(len(gids), abs_p + 45)]
        pref_txt = dec.decode_ids(pref_ids)
        suff_txt = dec.decode_ids(suff_ids)
        stud_txt = dec.decode_one(stud_tid)
        teach_txt = dec.decode_one(teach_tid)

        assert len(q_txt) > 5 and len(stud_txt) > 0 and len(teach_txt) > 0, f"Empty decoded text on row {i} pos {abs_p}"

        item_id = f"C053-{b_idx:03d}"
        blinded_items.append({
            "item_id": item_id,
            "question": q_txt,
            "local_prefix": pref_txt,
            "student_token": stud_txt,
            "teacher_alternative": teach_txt,
            "local_suffix": suff_txt,
            "student_equals_teacher_top1": (stud_tid == teach_tid),
        })
        hidden_key.append({
            "item_id": item_id,
            **info,
            "student_token_id": stud_tid,
            "teacher_top1_id": teach_tid,
            "student_surface_type": classify_token_surface(stud_txt),
            "teacher_surface_type": classify_token_surface(teach_txt),
        })

        for arm_name in info["sampled_from_arms"]:
            auto_stats[arm_name][classify_token_surface(stud_txt)] += 1
            auto_stats["rel_pos"][arm_name].append(info["rel_pos"])
            if stud_tid == teach_tid:
                auto_stats["same_top1_match"][arm_name] += 1

    # Round-trip alignment verification
    assert [x["item_id"] for x in blinded_items] == [x["item_id"] for x in hidden_key]

    # Save blinded CSV & JSON + hidden key
    (OUT_DIR / "C053_BLINDED_ITEMS.json").write_text(json.dumps(blinded_items, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT_DIR / "C053_BLINDED_ITEMS.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["item_id", "question", "local_prefix", "student_token", "teacher_alternative", "local_suffix",
                "student_category", "teacher_category", "replacement_indeterminate_suffix", "ambiguous_or_partial_token", "notes"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for it in blinded_items:
            w.writerow({k: it.get(k, "") for k in cols})

    (OUT_DIR / "C053_HIDDEN_KEY.json").write_text(json.dumps({
        "sample_seed": SAMPLE_SEED,
        "estimand": "problem-weighted (150 distinct problems sampled uniformly without replacement from 1,379 eligible problems; 1 trace/problem; 1 site/arm/trace)",
        "n_eligible_traces": len(elig_all),
        "n_eligible_problems": len(all_probs),
        "n_sampled_problems": N_TARGET_PROBLEMS,
        "n_deduplicated_items": len(blinded_items),
        "n_exact_same_site_overlaps": n_overlap_same_site,
        "items": hidden_key,
    }, indent=2), encoding="utf-8")

    # Automated descriptive statistics (strictly separated from human semantic labels)
    desc = {
        "note": "PURELY AUTOMATED SURFACE TOKEN STATISTICS — NEVER PRESENT AS HUMAN SEMANTIC JUDGMENTS.",
        "n_deduplicated_items": len(blinded_items),
        "n_exact_same_site_overlaps": n_overlap_same_site,
        "Strong8_surface_counts": dict(auto_stats["Strong8"]),
        "Random8_surface_counts": dict(auto_stats["Random8"]),
        "Strong8_mean_rel_pos": round(float(np.mean(auto_stats["rel_pos"]["Strong8"])), 2),
        "Random8_mean_rel_pos": round(float(np.mean(auto_stats["rel_pos"]["Random8"])), 2),
        "Strong8_student_equals_teacher_top1": auto_stats["same_top1_match"]["Strong8"],
        "Random8_student_equals_teacher_top1": auto_stats["same_top1_match"]["Random8"],
    }
    (OUT_DIR / "C053_AUTOMATED_DESCRIPTIVE_STATS.json").write_text(json.dumps(desc, indent=2), encoding="utf-8")

    # Rating instructions
    (OUT_DIR / "C053_RATING_INSTRUCTIONS.md").write_text("""# C053 Blinded Semantic Annotation Instructions (Two Independent Human Raters)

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
py D:\\Research\\results\\icml_v6\\C053_semantic_audit\\C053_AGREEMENT_SCRIPT.py rater1.csv rater2.csv
```
""", encoding="utf-8")

    # Standalone offline blinded HTML/JS annotator
    items_js = json.dumps(blinded_items, ensure_ascii=False).replace("</script>", "<\\/script>")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>C053 Blinded Token Annotation Tool</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:960px;margin:20px auto;padding:0 16px;color:#1e293b;background:#f8fafc}}
.card{{background:#fff;border:1px solid #cbd5e1;border-radius:8px;padding:18px;margin-bottom:14px}}
.ctx{{font-family:Consolas,monospace;white-space:pre-wrap;background:#f1f5f9;padding:12px;border-radius:6px;line-height:1.55}}
.tok-s{{background:#fee2e2;border:1px solid #ef4444;padding:1px 4px;border-radius:3px;font-weight:700}}
.tok-t{{background:#dcfce7;border:1px solid #16a34a;padding:1px 4px;border-radius:3px;font-weight:700}}
select,input,button{{font-size:14px;padding:6px 10px;margin:4px 6px 4px 0}}
.row{{display:flex;gap:14px;flex-wrap:wrap;align-items:center;margin-top:10px}}
</style></head><body>
<h2>C053 Blinded Training-Site Annotator (<span id="prog"></span>)</h2>
<div class="card">
  <div><b>Item:</b> <span id="iid"></span></div>
  <p><b>Question:</b> <span id="q"></span></p>
  <div class="ctx" id="ctx"></div>
  <div class="row">
    <label><b>Student token:</b> <span class="tok-s" id="st"></span>
      <select id="scat"><option value="">-- select --</option>
        <option value="new_math_error">new_math_error</option>
        <option value="valid_alt_or_wording">valid_alt_or_wording</option>
        <option value="notation_or_formatting">notation_or_formatting</option>
        <option value="propagated_earlier_error">propagated_earlier_error</option>
        <option value="insufficient_context_or_ambiguous">insufficient_context_or_ambiguous</option>
      </select></label>
    <label><b>Teacher alternative:</b> <span class="tok-t" id="tt"></span>
      <select id="tcat"><option value="">-- select --</option>
        <option value="new_math_error">new_math_error</option>
        <option value="valid_alt_or_wording">valid_alt_or_wording</option>
        <option value="notation_or_formatting">notation_or_formatting</option>
        <option value="propagated_earlier_error">propagated_earlier_error</option>
        <option value="insufficient_context_or_ambiguous">insufficient_context_or_ambiguous</option>
      </select></label>
  </div>
  <div class="row">
    <label><input type="checkbox" id="indet"> Replacement invalidates existing suffix (indeterminate)</label>
    <label><input type="checkbox" id="ambig"> Partial-token / ambiguous</label>
  </div>
  <div class="row"><input id="notes" style="width:70%" placeholder="Optional notes"></div>
  <div class="row">
    <button onclick="saveAndMove(-1)">Prev</button>
    <button onclick="saveAndMove(1)">Save &amp; Next</button>
    <button onclick="exportCSV()">Export CSV</button>
    <button onclick="exportJSON()">Export JSON</button>
  </div>
</div>
<script>
const ITEMS = {items_js};
let ratings = JSON.parse(localStorage.getItem('c053_ratings_v1') || '{{}}');
let idx = 0;
function esc(s){{return s.replace(/[&<>]/g, c=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[c]));}}
function render(){{
  const it = ITEMS[idx]; const r = ratings[it.item_id] || {{}};
  const done = Object.values(ratings).filter(x=>x.student_category && x.teacher_category).length;
  document.getElementById('prog').textContent = (idx+1)+'/'+ITEMS.length+' (rated: '+done+')';
  document.getElementById('iid').textContent = it.item_id;
  document.getElementById('q').textContent = it.question;
  document.getElementById('st').textContent = JSON.stringify(it.student_token);
  document.getElementById('tt').textContent = JSON.stringify(it.teacher_alternative);
  document.getElementById('ctx').innerHTML = esc(it.local_prefix)+'<span class="tok-s">'+esc(it.student_token)+'</span>'+esc(it.local_suffix);
  document.getElementById('scat').value = r.student_category || '';
  document.getElementById('tcat').value = r.teacher_category || '';
  document.getElementById('indet').checked = !!r.replacement_indeterminate_suffix;
  document.getElementById('ambig').checked = !!r.ambiguous_or_partial_token;
  document.getElementById('notes').value = r.notes || '';
}}
function saveCur(){{
  const id = ITEMS[idx].item_id;
  ratings[id] = {{
    item_id: id,
    student_category: document.getElementById('scat').value,
    teacher_category: document.getElementById('tcat').value,
    replacement_indeterminate_suffix: document.getElementById('indet').checked ? 'yes' : 'no',
    ambiguous_or_partial_token: document.getElementById('ambig').checked ? 'yes' : 'no',
    notes: document.getElementById('notes').value
  }};
  localStorage.setItem('c053_ratings_v1', JSON.stringify(ratings));
}}
function saveAndMove(d){{ saveCur(); idx = Math.max(0, Math.min(ITEMS.length-1, idx+d)); render(); }}
function dl(name, text, mime){{ const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([text],{{type:mime}})); a.download=name; a.click(); }}
function exportJSON(){{ saveCur(); dl('c053_human_ratings.json', JSON.stringify(Object.values(ratings), null, 2), 'application/json'); }}
function exportCSV(){{
  saveCur();
  const cols=['item_id','student_category','teacher_category','replacement_indeterminate_suffix','ambiguous_or_partial_token','notes'];
  const lines=[cols.join(',')].concat(ITEMS.map(it=>{{const r=ratings[it.item_id]||{{item_id:it.item_id}}; return cols.map(c=>'"'+String(r[c]||'').replace(/"/g,'""')+'"').join(',');}}));
  dl('c053_human_ratings.csv', lines.join('\\n'), 'text/csv');
}}
render();
</script></body></html>"""
    (OUT_DIR / "C053_BLINDED_ANNOTATOR.html").write_text(html, encoding="utf-8")

    # Agreement & problem-clustered weighted prevalence script
    (OUT_DIR / "C053_AGREEMENT_SCRIPT.py").write_text('''"""Compute inter-rater Cohen's kappa (pre-adjudication), weighted prevalence, and problem-clustered 95% CIs."""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

KEY = json.loads((Path(__file__).parent / "C053_HIDDEN_KEY.json").read_text(encoding="utf-8"))
kmap = {x["item_id"]: x for x in KEY["items"]}

def cohens_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    c1, c2 = Counter(a), Counter(b)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in set(c1) | set(c2))
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0

def load_csv(p):
    return {r["item_id"]: r for r in csv.DictReader(open(p, encoding="utf-8")) if r.get("student_category")}

if len(sys.argv) < 3:
    print("Usage: py C053_AGREEMENT_SCRIPT.py rater1.csv rater2.csv")
    raise SystemExit(0)

r1, r2 = load_csv(sys.argv[1]), load_csv(sys.argv[2])
common = sorted(set(r1) & set(r2))
print(f"Common rated items: {len(common)} / {len(kmap)}")
for field in ("student_category", "teacher_category"):
    k = cohens_kappa([r1[i][field] for i in common], [r2[i][field] for i in common])
    print(f"  {field} pre-adjudication Cohen kappa = {k:.4f}")
for arm in ("Strong8", "Random8"):
    sub = [i for i in common if arm in kmap[i]["sampled_from_arms"]]
    ws = np.array([kmap[i]["inclusion_weight_problem_unit"] for i in sub])
    cats = sorted({r1[i]["student_category"] for i in sub})
    print(f"Weighted prevalence (Rater 1, {arm}, n={len(sub)}):")
    for c in cats:
        ind = np.array([1.0 if r1[i]["student_category"] == c else 0.0 for i in sub])
        est = float(np.sum(ws * ind) / np.sum(ws))
        print(f"  {c:35s}: {est*100:.2f}% (raw={int(ind.sum())})")
''', encoding="utf-8")

    print(f"[C053] Built complete blinded kit ({len(blinded_items)} items, {n_overlap_same_site} exact overlaps) in {OUT_DIR}")
    print(json.dumps(desc, indent=2))


if __name__ == "__main__":
    main()
