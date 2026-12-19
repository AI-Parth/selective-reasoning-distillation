#!/bin/bash
# Download (resumable) then run both local 4-bit baselines. Log: local_runs/quant.log
PY="/c/Users/hp/AppData/Local/Programs/Python/Python312/python.exe"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 USE_HUB_KERNELS=0
for m in Qwen/Qwen3-1.7B Qwen/Qwen3-4B; do
  echo "== download $m $(date +%T)"
  "$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$m', allow_patterns=['*.json','*.safetensors','*.txt']))" || exit 1
done
echo "== run 1.7B $(date +%T)"; HF_HUB_OFFLINE=1 "$PY" local_runs/quant_baselines.py qwen3-1.7b-nf4 Qwen/Qwen3-1.7B 16 || exit 2
echo "== run 4B $(date +%T)";   HF_HUB_OFFLINE=1 "$PY" local_runs/quant_baselines.py qwen3-4b-nf4 Qwen/Qwen3-4B 12 || exit 3
echo "== all done $(date +%T)"
