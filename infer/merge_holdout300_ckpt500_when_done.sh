#!/bin/bash
set -u
OUT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/qwen3_5vl-9b-lora-iou004-allclicks/holdout300-ckpt500-medsam2-nothink-hist
ROOT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
LOG=$OUT/run.log

source /share/home/huafuchen01/anaconda3/etc/profile.d/conda.sh
conda activate lf-qwen35

echo "$(date) waiting for shard jobs" >> "$LOG"
while kill -0 57017 2>/dev/null || kill -0 57019 2>/dev/null; do
  sleep 120
done
# generic wait if PIDs change on rerun
while pgrep -f "holdout300-ckpt500-medsam2-nothink-hist/gpu" >/dev/null 2>&1; do
  sleep 60
done

for sub in "$OUT/gpu1" "$OUT/gpu3"; do
  if [ ! -f "$sub/results.json" ]; then
    echo "$(date) missing $sub/results.json" >> "$LOG"
    exit 1
  fi
done

cd "$ROOT"
python merge_shard_results.py \
  --shard_dirs "$OUT/gpu1" "$OUT/gpu3" \
  --output "$OUT/results.json"
echo "$(date) merged -> $OUT/results.json" >> "$LOG"
