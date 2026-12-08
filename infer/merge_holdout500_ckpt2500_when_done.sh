#!/bin/bash
set -u
OUT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/qwen3_5vl-9b-lora-iou004-allclicks/holdout500-sftprop-ckpt2500
LOG=$OUT/merge.log
export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
cd /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
echo "$(date) waiting ckpt2500 shards" >> "$LOG"
while pgrep -af "batch_infer.py" | grep -q "holdout500-sftprop-ckpt2500"; do
  sleep 60
done
if [ ! -f "$OUT/gpu1/results.json" ] || [ ! -f "$OUT/gpu3/results.json" ]; then
  echo "$(date) missing shard results" >> "$LOG"
  exit 1
fi
python merge_shard_results.py --shard_dirs "$OUT/gpu1" "$OUT/gpu3" --output "$OUT/results.json"
echo "$(date) merged -> $OUT/results.json" >> "$LOG"
