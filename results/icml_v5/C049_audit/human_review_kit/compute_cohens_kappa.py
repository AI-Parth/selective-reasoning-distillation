"""Compute Cohen's kappa between Parth's blinded labels and the non-circular automated rubric."""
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
