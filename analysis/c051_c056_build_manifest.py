"""Build ARTIFACT_MANIFEST.json with exact file counts, byte sizes, and SHA256 hashes across results/icml_v6."""
import hashlib
import json
from pathlib import Path

ROOT = Path(r"D:\Research\results\icml_v6")

def sha16(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

c56_s = json.loads((ROOT / "C056_external_eval" / "c056_external_summary.json").read_text(encoding="utf-8"))
print("C056 v2 wall_s:", c56_s["wall_s"], "n_models:", c56_s["n_models"])

key_files = [
    "preregistration/PRE_ANALYSIS_PLAN_C051_C056_2026_12_18.md",
    "C051_global_vs_span/c051_cpu_mask_audit.json",
    "C051_global_vs_span/c051_verified_stats.json",
    "C051_global_vs_span/c051_sampled16_sensitivity.json",
    "C051_global_vs_span/s012/c051_s012_summary.json",
    "C051_global_vs_span/s012/c051_s012_adapters.zip",
    "C051_global_vs_span/s34_span/c051_s34_span_summary.json",
    "C051_global_vs_span/s34_span/c051_s34_span_adapters.zip",
    "C052_multi_archive/c052_verified_stats.json",
    "C052_multi_archive/c052_archive_provenance_summary.json",
    "C052_multi_archive/arch1/c052_arch1_summary.json",
    "C052_multi_archive/arch1/c052_arch1_adapters.zip",
    "C052_multi_archive/arch2/c052_arch2_summary.json",
    "C052_multi_archive/arch2/c052_arch2_adapters.zip",
    "C052_multi_archive/arch3/c052_arch3_summary.json",
    "C052_multi_archive/arch3/c052_arch3_adapters.zip",
    "C052_multi_archive/rand_lora_ctrl/rand_lora_ctrl_summary.json",
    "C052_multi_archive/rand_lora_ctrl/rand_lora_ctrl_verified.json",
    "C053_semantic_audit/C053_BLINDED_ANNOTATOR.html",
    "C053_semantic_audit/C053_BLINDED_ITEMS.json",
    "C053_semantic_audit/C053_BLINDED_ITEMS.csv",
    "C053_semantic_audit/C053_HIDDEN_KEY.json",
    "C053_semantic_audit/C053_RATING_INSTRUCTIONS.md",
    "C053_semantic_audit/C053_AGREEMENT_SCRIPT.py",
    "C053_semantic_audit/C053_AUTOMATED_DESCRIPTIVE_STATS.json",
    "C054_two_round_refresh/c054_two_round_summary.json",
    "C054_two_round_refresh/c054_verified_report.json",
    "C055_thinking_mode/c055_thinking_summary.json",
    "C055_thinking_mode/c055_verified_report.json",
    "C056_external_eval/c056_frozen_manifest.json",
    "C056_external_eval/c056_frozen_benchmarks.json",
    "C056_external_eval/c056_exclusion_ledger.json",
    "C056_external_eval/c056_external_summary.json",
    "C056_external_eval/c056_verified_report.json",
    "final_audit/figures/fig1_c051_deconfound.svg",
    "final_audit/figures/fig2_c052_multi_archive.svg",
    "final_audit/figures/fig3_c056_external_transfer.svg",
    "final_audit/figures/fig4_c054_two_round.svg",
    "final_audit/figures/fig5_c055_thinking_mode.svg",
]

jsonl_counts = {
    "C051_s012": len(list((ROOT / "C051_global_vs_span/s012/students").glob("*.jsonl"))),
    "C051_s34_span": len(list((ROOT / "C051_global_vs_span/s34_span/students").glob("*.jsonl"))),
    "C052_arch1": len(list((ROOT / "C052_multi_archive/arch1/students").glob("*.jsonl"))),
    "C052_arch2": len(list((ROOT / "C052_multi_archive/arch2/students").glob("*.jsonl"))),
    "C052_arch3": len(list((ROOT / "C052_multi_archive/arch3/students").glob("*.jsonl"))),
    "C052_rand_lora_ctrl": len(list((ROOT / "C052_multi_archive/rand_lora_ctrl/students").glob("*.jsonl"))),
    "C054_two_round": len(list((ROOT / "C054_two_round_refresh/students").glob("*.jsonl"))),
    "C055_thinking_pilot": len(list((ROOT / "C055_thinking_mode/students").glob("*.jsonl"))),
    "C056_external_eval": len(list((ROOT / "C056_external_eval/students").glob("*.jsonl"))),
}

entries = []
for rel in key_files:
    p = ROOT / rel
    entries.append({
        "rel_path": rel,
        "exists": p.exists(),
        "bytes": p.stat().st_size if p.exists() else 0,
        "sha256_16": sha16(p) if p.exists() else None,
    })

manifest = {
    "campaign": "ICML_v6_C051_C056",
    "generated_ist": "2026-12-19T13:55:00+05:30",
    "total_prediction_jsonl_files": sum(jsonl_counts.values()),
    "prediction_jsonl_counts": jsonl_counts,
    "all_key_files_present": all(e["exists"] for e in entries),
    "key_artifacts": entries,
}
out = ROOT / "final_audit" / "ARTIFACT_MANIFEST.json"
out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Wrote", out, "| total_jsonl:", manifest["total_prediction_jsonl_files"], "| all_present:", manifest["all_key_files_present"])
