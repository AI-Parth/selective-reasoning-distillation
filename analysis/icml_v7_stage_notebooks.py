"""Stage all 9 ICML v7 notebooks into results/icml_v7/staged/ with pinned HF SHAs and verified private account metadata."""
import hashlib
import json
from pathlib import Path

SRC_ROOT = Path(r"D:\Research\analysis\icml_v7\execution")
DST_ROOT = Path(r"D:\Research\results\icml_v7\staged")
DST_ROOT.mkdir(parents=True, exist_ok=True)

STUDENT_SHA = "c1899de289a04d12100db370d81485cdf75e47ca"
TEACHER_SHA = "b968826d9c46dd6066d109eabc6255188de91218"

PLAN = {
    "C058_pair_0":    ("aryad07",    "aryad07/small-model-rollouts",    []),
    "C058_pair_1":    ("riyaas06",   "riyaas06/small-model-rollouts",   []),
    "C058_pair_2":    ("parthasati", "parthasati/icml-v7-rollouts",     []),
    "C059_archive":   ("parthasati", "parthasati/icml-v7-rollouts",     []),
    "C059_train":     ("parthasati", "parthasati/icml-v7-rollouts",     ["parthasati/icml-c059-archive"]),
    "C059_long":      ("parthasati", "parthasati/icml-v7-rollouts",     ["parthasati/icml-c059-train"]),
    "C057_rebuild_1": ("aryad07",    "aryad07/small-model-rollouts",    []),
    "C057_rebuild_2": ("aryad07",    "aryad07/small-model-rollouts",    []),
    "C057_rebuild_3": ("riyaas06",   "riyaas06/small-model-rollouts",   []),
}

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

hashes = {}
for stem, (acct, ds_slug, k_srcs) in PLAN.items():
    sdir = SRC_ROOT / stem
    ddir = DST_ROOT / stem
    ddir.mkdir(parents=True, exist_ok=True)

    # Load and patch settings dict in Cell 1 of the notebook
    nb = json.loads((sdir / f"{stem}.ipynb").read_text(encoding="utf-8"))
    patched = False
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        new_src = []
        for line in cell["source"]:
            if line.startswith("settings="):
                orig_dict = eval(line.split("=", 1)[1].strip())
                orig_dict["STUDENT_SHA"] = STUDENT_SHA
                orig_dict["TEACHER_SHA"] = TEACHER_SHA
                new_src.append(f"settings={orig_dict!r}\n")
                patched = True
            else:
                new_src.append(line)
        cell["source"] = new_src
    assert patched, f"Failed to patch settings= in {stem}.ipynb"

    nb_bytes = (json.dumps(nb, indent=1) + "\n").encode("utf-8")
    (ddir / f"{stem}.ipynb").write_bytes(nb_bytes)

    # Copy matching worker.py for inspection
    w_bytes = (sdir / "worker.py").read_bytes()
    (ddir / "worker.py").write_bytes(w_bytes)

    # Write private kernel-metadata.json
    slug_tail = stem.lower().replace("_", "-")
    meta = {
        "id": f"{acct}/icml-{slug_tail}",
        "title": f"icml-{slug_tail}",
        "code_file": f"{stem}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [ds_slug],
        "kernel_sources": k_srcs,
        "competition_sources": [],
        "model_sources": [],
    }
    meta_bytes = (json.dumps(meta, indent=2) + "\n").encode("utf-8")
    (ddir / "kernel-metadata.json").write_bytes(meta_bytes)

    hashes[stem] = {
        "account": acct,
        "kernel_slug": meta["id"],
        "dataset_sources": meta["dataset_sources"],
        "kernel_sources": meta["kernel_sources"],
        "ipynb_sha256": sha256_bytes(nb_bytes),
        "worker_sha256": sha256_bytes(w_bytes),
        "metadata_sha256": sha256_bytes(meta_bytes),
    }

out_p = Path(r"D:\Research\results\icml_v7\protocols\staged_notebook_hashes.json")
out_p.write_text(json.dumps({"student_sha": STUDENT_SHA, "teacher_sha": TEACHER_SHA, "notebooks": hashes}, indent=2), encoding="utf-8")
print(f"Staged all {len(hashes)} notebooks with pinned HF SHAs -> {out_p}")
for k, v in hashes.items():
    print(f"  {k:16s} -> {v['kernel_slug']:32s} ds={v['dataset_sources']} ks={v['kernel_sources']}")
