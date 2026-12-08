#!/bin/bash
set -u
OUT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/vqa/ckpt1500
LOG=$OUT/merge.log
export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
cd /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
echo "$(date) waiting vqa ckpt1500 shards" >> "$LOG"
while pgrep -af "batch_vqa_infer.py" | grep -q "results/vqa/ckpt1500"; do
  sleep 60
done
if [ ! -f "$OUT/gpu1/predictions.jsonl" ] || [ ! -f "$OUT/gpu3/predictions.jsonl" ]; then
  echo "$(date) missing shard predictions" >> "$LOG"
  exit 1
fi
python merge_vqa_results.py --shard_dirs "$OUT/gpu1" "$OUT/gpu3" --output_dir "$OUT"
echo "$(date) merged -> $OUT/summary.json" >> "$LOG"
