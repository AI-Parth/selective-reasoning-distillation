"""Check HuggingFace native-Parquet official test split candidates for C046."""
import json
import urllib.request

CANDIDATES = [
    "deepmind/aqua_rat",
    "reasoning-machines/gsm-hard",
    "juletxara/mgsm",
    "jbross-ibm-research/tabmwp",
    "daman1209arora/tabmwp",
    "TIGER-Lab/TheoremQA",
    "EleutherAI/hendrycks_math",
    "GAIR/olympiadbench",
    "HuggingFaceH4/MATH-500",
    "allenai/lila",
    "math-ai/aime24",
    "math-ai/aime25",
    "Qwen/ProcessBench",
]

for ds in CANDIDATES:
    try:
        req = urllib.request.Request(f"https://huggingface.co/api/datasets/{ds}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            d = json.loads(r.read().decode("utf-8"))
        sibs = [s["rfilename"] for s in d.get("siblings", [])]
        has_py = any(s.endswith(".py") for s in sibs)
        has_pq = any(s.endswith(".parquet") or "parquet" in s for s in sibs)
        gated = d.get("gated", False)
        print(f"OK   {ds:35s} gated={gated} has_py={has_py} has_pq={has_pq} n_files={len(sibs)}")
    except Exception as e:
        print(f"FAIL {ds:35s} {e}")
