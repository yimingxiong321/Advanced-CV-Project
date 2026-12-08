#!/bin/bash
# Wait for the MedSAM-Agent holdout job, then run IBISAgent on checkpoint-6600 with MedSAM2.
set -u
PARENT=115581
LEFTOVERS="115659 115660 115731 115732 115733 115734"
LOG=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/queue_sft_medsam2.log
OUT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/qwen3_5vl-9b-lora-dice097/holdout300-ckpt6600-medsam2-nothink-hist-4gpu

echo "$(date) waiting for MedSAM-Agent pid ${PARENT}" >> "$LOG"
while kill -0 "$PARENT" 2>/dev/null; do
  sleep 30
done
echo "$(date) MedSAM-Agent parent exited" >> "$LOG"

for pid in $LEFTOVERS; do
  if kill -0 "$pid" 2>/dev/null; then
    echo "$(date) killing leftover ${pid}" >> "$LOG"
    kill "$pid" 2>/dev/null || true
  fi
done
sleep 8
for pid in $LEFTOVERS; do
  if kill -0 "$pid" 2>/dev/null; then
    echo "$(date) force killing leftover ${pid}" >> "$LOG"
    kill -9 "$pid" 2>/dev/null || true
  fi
done

cd /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
export PYTHONPATH=/share/home/huafuchen01/huangwei/YuHuang/IBISAgent-main/infer/sam2
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"
for gpu in 0 1 2 3; do
  mkdir -p "$OUT/gpu$gpu/intermediate"
  CUDA_VISIBLE_DEVICES=$gpu setsid nohup python batch_infer.py \
    --data_root /share/home/huafuchen01/huangwei/XiongYiming/MCTS/sft-data-full-filtered-filterByLength25/eval-biomedparse-holdout-300 \
    --dataset_name flat --split test --flat_structure \
    --mllm_path /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/saves/qwen3_5vl-9b-lora-dice097/checkpoint-6600 \
    --sam2_path /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/models/medsam2/MedSAM2_latest.pt \
    --results_dir "$OUT/gpu$gpu" \
    --output_dir "$OUT/gpu$gpu/intermediate" \
    --max_turns 20 --use_history 1 --save_intermediate false \
    --gpu_ids 0 --processes_per_gpu 1 --num_shards 4 --shard_id $gpu \
    > "$OUT/gpu$gpu/inference.log" 2>&1 < /dev/null &
  echo "$(date) launched gpu${gpu} pid $!" >> "$LOG"
done
echo "$(date) queue done" >> "$LOG"
