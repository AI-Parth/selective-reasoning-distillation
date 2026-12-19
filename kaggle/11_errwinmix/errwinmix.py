"""08: C0 on GSM8K + MATH-train(L1-3) rollouts (dense on-policy KD, LoRA rank 32 / alpha 64, 3 epochs), on Kaggle T4.

Same trainer as the local C0 runs (local_runs/train_lora.py), run with --precision fp16amp because the T4 has no bf16:
fp32 base weights, fp16 autocast, dynamic loss scaling. Validation agreement is on GSM8K split B only (src 0).
Inputs:
  parthasati/small-model-rollouts  gsm8k/, math/ (student.jsonl, student_lp.npz[offsets], teacher_lp.npz), cf.jsonl, code/
  parthasati/small-model-students  c0_r32_e3/adapter.pt (fp16 fork-eval reference)
GPU 0: train c0mix_r32_e3.  GPU 1 (in parallel): fork_eval in fp16 on base + c0_r32_e3; after training: + c0mix_r32_e3,
so all three fork-repair numbers share one precision.
Out: /kaggle/working/students/{c0mix_r32_e3/{adapter.pt,train_log.json}, fork_eval.json}, logs/*.log
"""
import glob
import os
import shutil
import subprocess
import sys

NAME = "errwinmix256_r32_e3"  # 256-token error windows (horizon-sized) on GSM8K+MATH, c0mix recipe
REF = "c0_r32_e3"
TRAIN_ARGS = "--mode errwin --win 256 --arch lora --rank 32 --alpha 64 --epochs 3 --precision fp16amp --max_hours 10"
SMOKE = os.environ.get("C0MIX_SMOKE") == "1"  # local CPU check: tiny limits, no GPU
IN = os.environ.get("C0MIX_IN", "/kaggle/input")
WORK = os.environ.get("C0MIX_WORK", "/kaggle/working")


def find(pattern):
    hits = glob.glob(f"{IN}/**/{pattern}", recursive=True)
    assert hits, f"{pattern} not found under {IN}"
    return hits[0]


def ensure_transformers():  # trainer uses from_pretrained(dtype=...), Qwen3: needs transformers >= 4.56
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    print(f"transformers {transformers.__version__}", flush=True)
    if (major, minor) < (4, 56):
        subprocess.run(f"{sys.executable} -m pip install -q -U 'transformers>=4.56' 2>&1 | tail -2", shell=True)


def main():
    os.environ.update(USE_HUB_KERNELS="0", TOKENIZERS_PARALLELISM="false")
    if not SMOKE:
        ensure_transformers()
    code = os.path.dirname(find("code/train_lora.py"))
    data = os.path.dirname(code)
    proj = f"{WORK}/proj"  # fork_eval imports students_lib from ../local_runs
    for sub, files in (("local_runs", ["train_lora.py", "students_lib.py"]), ("analysis", ["fork_eval.py"])):
        os.makedirs(f"{proj}/{sub}", exist_ok=True)
        for f in files:
            shutil.copy(f"{code}/{f}", f"{proj}/{sub}/{f}")
    stud, logs = f"{WORK}/students", f"{WORK}/logs"
    os.makedirs(f"{stud}/{REF}", exist_ok=True)
    os.makedirs(logs, exist_ok=True)
    ref = [p for p in glob.glob(f"{IN}/**/adapter.pt", recursive=True) if os.path.basename(os.path.dirname(p)) == REF]
    assert ref, f"{REF} adapter not found"
    shutil.copy(ref[0], f"{stud}/{REF}/adapter.pt")

    py = sys.executable
    rolls = f"{data}/gsm8k,{data}/math"
    dev = ("cpu", "cpu") if SMOKE else ("cuda:0", "cuda:1")
    extra = " --limit 8 --max_steps 2 --val_n 4" if SMOKE else ""
    train = (f"{py} {proj}/local_runs/train_lora.py --name {NAME} {TRAIN_ARGS} --rollouts {rolls} "
             f"--out {stud} --device {dev[0]}{extra}")
    if SMOKE:
        train = train.replace("--precision fp16amp", "--precision bf16")
    fe = f"{py} {proj}/analysis/fork_eval.py --rollouts {data}/gsm8k --cf {data}/cf.jsonl --students {stud} --dtype fp16"
    fe += " --n_correct 2" if SMOKE else ""
    print(train, flush=True)
    with open(f"{logs}/train.log", "w") as tl, open(f"{logs}/fork_ref.log", "w") as fl:
        pt = subprocess.Popen(train, shell=True, stdout=tl, stderr=subprocess.STDOUT)
        pf = None if SMOKE else subprocess.Popen(f"{fe} --names {REF} --device {dev[1]}", shell=True,
                                                 stdout=fl, stderr=subprocess.STDOUT)
        rt = pt.wait()
        rf = pf.wait() if pf else 0
    print(open(f"{logs}/train.log").read()[-3000:], flush=True)
    print(f"[train] rc {rt}  [fork_eval ref] rc {rf}", flush=True)
    if rt == 0 and not SMOKE:
        r = subprocess.run(f"{fe} --names {NAME} --device {dev[0]}", shell=True, capture_output=True, text=True)
        open(f"{logs}/fork_mix.log", "w").write(r.stdout + r.stderr)
        print(r.stdout[-2000:], r.stderr[-1500:], flush=True)
    if os.path.exists(f"{stud}/fork_eval.json"):
        print(open(f"{stud}/fork_eval.json").read(), flush=True)
    shutil.rmtree(proj, ignore_errors=True)
    os.remove(f"{stud}/{REF}/adapter.pt")  # input copy, not an output
    assert rt == 0, "training failed"


if __name__ == "__main__":
    main()
