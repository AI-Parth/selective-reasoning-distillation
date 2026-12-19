#!/bin/bash
# N12: horizon-length windows. errwin/randwin with --win 256 (vs 32 in C1), then 4B NF4 baseline rerun.
cd /d/Research
PY=/c/Users/hp/AppData/Local/Programs/Python/Python312/python.exe
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
run() { echo "== $1 $(date +%T)"; "$PY" local_runs/train_lora.py --name "$@" || echo "!! $1 failed"; }
run c1_errwin256  --mode errwin  --win 256 --arch lora --rank 8 --epochs 2
run c1_randwin256 --mode randwin --win 256 --arch lora --rank 8 --epochs 2
"$PY" analysis/fork_eval.py --names c1_errwin256 c1_randwin256 || echo "!! fork_eval failed"
echo "== 4B nf4 rerun $(date +%T)"; "$PY" local_runs/quant_baselines.py qwen3-4b-nf4 Qwen/Qwen3-4B 8 > local_runs/quant4b.log 2>&1 || echo "!! 4B failed"
echo "== done $(date +%T)"
