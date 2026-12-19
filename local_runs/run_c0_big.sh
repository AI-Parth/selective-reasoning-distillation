#!/bin/bash
# Larger C0: dense on-policy KD, more epochs / rank. Then fork_eval, then resume 4B NF4 baseline.
cd /d/Research
PY=/c/Users/hp/AppData/Local/Programs/Python/Python312/python.exe
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
run() { echo "== $1 $(date +%T)"; "$PY" local_runs/train_lora.py --name "$@" || echo "!! $1 failed"; }
run c0_r32_e3 --mode all --arch lora --rank 32 --alpha 64 --epochs 3
run c0_r8_e3  --mode all --arch lora --rank 8  --alpha 16 --epochs 3
"$PY" analysis/fork_eval.py --names c0_r32_e3 c0_r8_e3 || echo "!! fork_eval failed"
echo "== 4B nf4 rerun $(date +%T)"; "$PY" local_runs/quant_baselines.py qwen3-4b-nf4 Qwen/Qwen3-4B 8 > local_runs/quant4b.log 2>&1 || echo "!! 4B failed"
echo "== done $(date +%T)"
