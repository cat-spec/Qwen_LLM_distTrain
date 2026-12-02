
#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
# 只暴露两张指定的 GPU
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

# 分布式启动
torchrun \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=2 \
  dp.py \
  --mode "benchmark" \
  --samples 1000 \
  --batch-size "${BATCH_SIZE:-2}" \
  --lr 3e-4 \
  --output-dir output/dp/v0
