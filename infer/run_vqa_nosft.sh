#!/bin/bash
# Pure MLLM VQA with pre-SFT base weights, max_new_tokens=512, 2x A100 (gpu 1/3).
set -u
ROOT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
CKPT=/share/home/huafuchen01/huangwei/XiongYiming/qwen3.5-vl-9b-bf16
OUT=$ROOT/results/vqa/nosft
LOG=$OUT/run.log
NSHARD=${NUM_SHARDS:-2}
MAXTOK=${MAX_NEW_TOKENS:-512}

export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

cd "$ROOT"
mkdir -p "$OUT/gpu1" "$OUT/gpu3"
echo "$(date) start vqa nosft nshard=$NSHARD maxtok=$MAXTOK gpus=1,3" >> "$LOG"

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
    --max_new_tokens "$MAXTOK" \
    > "$sub/inference.log" 2>&1 < /dev/null &
  echo $!
}

PID1=$(run_shard 1 0)
PID3=$(run_shard 3 1)
echo "$(date) gpu1 shard0 pid $PID1" >> "$LOG"
echo "$(date) gpu3 shard1 pid $PID3" >> "$LOG"
echo "launched pid1=$PID1 pid3=$PID3"
