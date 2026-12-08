#!/bin/bash
# Pure MLLM VQA on VQA-RAD / PathVQA / SLAKE(en) using ckpt-1500, 2x A100 (gpu 1/3).
set -u
ROOT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
CKPT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/saves/qwen3_5vl-9b-lora-iou004-allclicks/checkpoint-1500
OUT=$ROOT/results/vqa/ckpt1500
LOG=$OUT/run.log
NSHARD=${NUM_SHARDS:-2}

export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

cd "$ROOT"
mkdir -p "$OUT/gpu1" "$OUT/gpu3"
echo "$(date) start vqa ckpt1500 nshard=$NSHARD gpus=1,3" >> "$LOG"

run_shard() {
  local phys_gpu=$1
  local shard_id=$2
  local sub=$OUT/gpu${phys_gpu}
  CUDA_VISIBLE_DEVICES=$phys_gpu setsid nohup python batch_vqa_infer.py \
    --mllm_path "$CKPT" \
    --results_dir "$sub" \
    --datasets "VQA-RAD,PathVQA,SLAKE" \
    --split test \
    --slake_lang en \
    --device cuda:0 \
    --num_shards "$NSHARD" \
    --shard_id "$shard_id" \
    --max_new_tokens 1536 \
    > "$sub/inference.log" 2>&1 < /dev/null &
  echo $!
}

PID1=$(run_shard 1 0)
PID3=$(run_shard 3 1)
echo "$(date) gpu1 shard0 pid $PID1" >> "$LOG"
echo "$(date) gpu3 shard1 pid $PID3" >> "$LOG"
echo "launched pid1=$PID1 pid3=$PID3"
