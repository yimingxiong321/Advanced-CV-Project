#!/bin/bash
# SFT ckpt-500 IBISAgent on half (250) of holdout-500-sftprop, GPU1 only.
set -u
ROOT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
CKPT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/saves/qwen3_5vl-9b-lora-iou004-allclicks/checkpoint-500
OUT=$ROOT/results/qwen3_5vl-9b-lora-iou004-allclicks/holdout500-sftprop-ckpt500-half
DATA_ROOT=$OUT
DS=half-flat
SAM2=$ROOT/models/medsam2/MedSAM2_latest.pt
LOG=$OUT/run.log

export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
export PYTHONPATH=/share/home/huafuchen01/huangwei/YuHuang/IBISAgent-main/infer/sam2
export PYTHONUNBUFFERED=1
cd "$ROOT"
mkdir -p "$OUT/gpu1/intermediate"

echo "$(date) start holdout500-half ckpt500 gpu1 n=250 nothink hist save_intermediate" >> "$LOG"
CUDA_VISIBLE_DEVICES=1 setsid nohup python batch_infer.py \
  --data_root "$DATA_ROOT" \
  --dataset_name "$DS" \
  --split test \
  --flat_structure \
  --mllm_path "$CKPT" \
  --sam2_path "$SAM2" \
  --results_dir "$OUT/gpu1" \
  --output_dir "$OUT/gpu1/intermediate" \
  --max_turns 20 \
  --use_history 1 \
  --save_intermediate true \
  --gpu_ids 0 \
  --processes_per_gpu 1 \
  --num_shards 1 \
  --shard_id 0 \
  > "$OUT/gpu1/inference.log" 2>&1 < /dev/null &
echo $!
echo "$(date) gpu1 pid $!" >> "$LOG"
