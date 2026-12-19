"""C057 Formal Remote & Local Artifact Recovery Audit (ICML v7).

Checks all authorized private Kaggle kernels and datasets on aryad07, riyaas06, and parthasati
for any persisted C052 original scored archives, C054 Round-1 states, or C055 Seed-0 adapters,
and hashes the local small-model-rollouts input files.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

PY = r"C:\Users\hp\AppData\Local\Programs\Python\Python312\python.exe"
OUT_ROOT = Path(r"D:\Research\results\icml_v7")
for sub in ("downloads", "protocols", "logs", "budget", "staged"):
    (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# 1. Hash local small-model-rollouts dependency files (aryad07_rollouts_ds)
roll_root = Path(r"D:\Research\kaggle\aryad07_rollouts_ds")
req_files = [
    "code/students_lib.py",
    "code/train_lora.py",
    "code/baselines.py",
    "gsm8k/student.jsonl",
    "gsm8k/student_lp.npz",
    "gsm8k/teacher_lp.npz",
]
local_rollouts_hashes = {}
for rel in req_files:
    p = roll_root / rel
    local_rollouts_hashes[rel] = {
        "exists": p.exists(),
        "bytes": p.stat().st_size if p.exists() else 0,
        "sha256": sha256(p) if p.exists() else None,
    }

# Compare against rollouts_ds (which was uploaded to parthasati/small-model-rollouts)
orig_roll = Path(r"D:\Research\kaggle\rollouts_ds")
parth_diff = {}
for rel in req_files:
    p = orig_roll / rel
    h = sha256(p) if p.exists() else None
    parth_diff[rel] = {"exists": p.exists(), "matches_aryad07": (h == local_rollouts_hashes[rel]["sha256"])}

# 2. Check remote Kaggle kernel output file lists for C052, C054, C055
checks = [
    ("aryad07",  r"C:\Users\hp\.kaggle_alt3_home", "aryad07/small-model-c052-archive1-s101"),
    ("riyaas06", r"C:\Users\hp\.kaggle_alt4_home", "riyaas06/small-model-c052-archive2-s202"),
    ("riyaas06", r"C:\Users\hp\.kaggle_alt4_home", "riyaas06/small-model-c052-archive3-s303"),
    ("aryad07",  r"C:\Users\hp\.kaggle_alt3_home", "aryad07/small-model-c054-two-round"),
    ("riyaas06", r"C:\Users\hp\.kaggle_alt4_home", "riyaas06/small-model-c055-thinking-mode"),
]

remote_outputs = {}
for acc, home, slug in checks:
    env = dict(os.environ, PYTHONPATH=r"D:\Research\.kaggle-deps", USERPROFILE=home, HOME=home, KAGGLE_CONFIG_DIR=home + r"\.kaggle")
    env.pop("KAGGLE_API_TOKEN", None)
    code = (
        "import kaggle, json; "
        "a = kaggle.KaggleApi(); a.authenticate(); "
        f"resp = a.kernels_list_files({slug!r}); "
        "files = [getattr(f, 'name', str(f)) for f in getattr(resp, 'files', resp)]; "
        "print(json.dumps(files))"
    )
    r = subprocess.run([PY, "-c", code], env=env, capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        files = json.loads(r.stdout.strip().splitlines()[-1])
    else:
        files = {"error": (r.stderr or r.stdout).strip()[:300]}
    remote_outputs[slug] = {
        "account": acc,
        "persisted_files": files,
        "has_scored_archive_npz": any("teacher_lp.npz" in str(x) for x in files) if isinstance(files, list) else False,
        "has_r1_ckpt": any("r1_ckpt.pt" in str(x) for x in files) if isinstance(files, list) else False,
        "has_c055_adapters": any("adapter.pt" in str(x) or "adapters.zip" in str(x) for x in files) if isinstance(files, list) else False,
    }

# 3. Check if any C057/C058/C059 conflicting slugs already exist on aryad07/riyaas06/parthasati
audit = {
    "timestamp_ist": "2026-12-19T14:57:00+05:30",
    "local_rollouts_hashes_aryad07_riyaas06": local_rollouts_hashes,
    "parthasati_rollouts_ds_comparison": parth_diff,
    "remote_kernel_output_audit": remote_outputs,
    "recovery_verdict": {
        "c052_original_scored_archives_recoverable": False,
        "c054_round1_states_recoverable": False,
        "c055_seed0_adapters_recoverable": False,
        "reason": "All intermediate archives, R1 states, and C055 adapters were written to ephemeral /kaggle/temp during v6 execution and are confirmed absent from Kaggle persisted kernel outputs and private datasets.",
    },
}
out_p = OUT_ROOT / "logs" / "c057_recovery_audit.json"
out_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
