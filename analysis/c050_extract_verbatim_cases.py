"""Extract 3 paired side-by-side verbatim qualitative cases from C024 blinded_qualitative_sample_60.jsonl."""
import json
from pathlib import Path

ROOT = Path(r"D:\Research")
base = ROOT / "results/icml_v3/C024_prefix_continuity/w3_56_prefix_s0"
rows = [json.loads(l) for l in (base / "blinded_qualitative_sample_60.jsonl").open(encoding="utf-8")]
key_files = list(base.glob("*key*"))
print("Key files:", [f.name for f in key_files])
kmap = {}
if key_files:
    kd = [json.loads(l) for l in key_files[0].open(encoding="utf-8") if l.strip()]
    kmap = {x["item_id"]: x for x in kd}
print("Sample conds:", sorted(set(r["cond"] for r in rows)))
if kmap:
    first_k = next(iter(kmap.values()))
    print("Sample key entry:", first_k)

cases = []
for target_cond in sorted(set(r["cond"] for r in rows)):
    for r in rows:
        if r["cond"] != target_cond:
            continue
        k = kmap.get(r["item_id"], {})
        cA, cB = r.get("continuation_A", ""), r.get("continuation_B", "")
        if 80 < len(cA) < 500 and 80 < len(cB) < 500 and len(r.get("question", "")) < 300:
            cases.append({"row": r, "key": k})
            break

out = ROOT / "results/icml_v5/manuscript_inputs/c050_verbatim_cases.json"
out.write_text(json.dumps(cases, indent=2), encoding="utf-8")
print(f"Saved {len(cases)} paired verbatim cases to {out}")
for c in cases:
    r, k = c["row"], c["key"]
    print(f"  {r['item_id']} | cond={r['cond']} | prob={r['problem_id']} | true={r['true_value']} | wrong={r['wrong_value']} | gold={r['gold']} | key={k}")
