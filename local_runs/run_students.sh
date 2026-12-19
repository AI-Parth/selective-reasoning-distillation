#!/bin/bash
# Waits for the local 4-bit baselines to release the GPU, then trains the first Family-C students in sequence.
# Log: local_runs/students.log ; outputs: results/students/<name>/
cd "$(dirname "$0")/.."
PY="/c/Users/hp/AppData/Local/Programs/Python/Python312/python.exe"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
for i in $(seq 1 400); do   # up to ~6.7 h
  if grep -qE "^== all done|Traceback" local_runs/quant.log; then break; fi
  sleep 60
done
echo "== GPU free $(date +%T)"
run() { echo "== $1 $(date +%T)"; "$PY" local_runs/train_lora.py --name "$@" || echo "!! $1 failed"; }
run n1_cfflip   --mode cfflip   --arch lora --rank 8 --epochs 20
run n1_cfnoflip --mode cfnoflip --arch lora --rank 8 --epochs 20
run c0_all      --mode all     --arch lora --rank 8 --epochs 1
run c1_errwin   --mode errwin  --arch lora --rank 8 --epochs 3
run c1_randwin  --mode randwin --arch lora --rank 8 --epochs 3
crit() { echo "== $1 $(date +%T)"; "$PY" local_runs/train_critic.py --name "$@" || echo "!! $1 failed"; }
crit a5_bidir  --mask bidir
crit a5_causal --mask causal
run c2_loop     --mode all     --arch loop --rank 8 --epochs 1
run c2_loop_r0  --mode all     --arch loop --rank 0
echo "== 4B nf4 rerun $(date +%T)"; "$PY" local_runs/quant_baselines.py qwen3-4b-nf4 Qwen/Qwen3-4B 12 >> local_runs/quant4b.log 2>&1 || echo "!! 4B failed"
echo "== students done $(date +%T)"
