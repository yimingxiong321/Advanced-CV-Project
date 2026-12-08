#!/bin/bash
# ckpt-1000 on full holdout-500. Max concurrent sequences = 2 (one per free 40GB GPU).
# Each sequence = one sample's multi-turn token stream; 40GB cannot hold 2x 9B+MedSAM2.
set -u
ROOT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
CKPT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/saves/qwen3_5vl-9b-lora-iou004-allclicks/checkpoint-1000
DATA=/share/home/huafuchen01/huangwei/XiongYiming/MCTS/sft-data-full-filtered-filterByLength25/eval-biomedparse-holdout-500-sftprop
SAM2=$ROOT/models/medsam2/MedSAM2_latest.pt
OUT=$ROOT/results/qwen3_5vl-9b-lora-iou004-allclicks/holdout500-sftprop-ckpt1000
LOG=$OUT/run.log
# override: PROCESSES_PER_GPU=2 will OOM on 40GB; keep 1 sequence/GPU
PPG=${PROCESSES_PER_GPU:-1}
NSHARD=${NUM_SHARDS:-2}

export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
export PYTHONPATH=/share/home/huafuchen01/huangwei/YuHuang/IBISAgent-main/infer/sam2
export PYTHONUNBUFFERED=1
# slightly friendlier allocator if someone tries PPG>1 later
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

cd "$ROOT"
mkdir -p "$OUT/gpu1/intermediate" "$OUT/gpu3/intermediate"
echo "$(date) start ckpt1000 holdout500 ppg=$PPG nshard=$NSHARD gpus=1,3" >> "$LOG"

run_shard() {
  local phys_gpu=$1
  local shard_id=$2
  local sub=$OUT/gpu${phys_gpu}
  CUDA_VISIBLE_DEVICES=$phys_gpu setsid nohup python batch_infer.py \
    --data_root "$DATA" \
    --dataset_name flat \
    --split test \
    --flat_structure \
    --mllm_path "$CKPT" \
    --sam2_path "$SAM2" \
    --results_dir "$sub" \
    --output_dir "$sub/intermediate" \
    --max_turns 20 \
    --use_history 1 \
    --save_intermediate false \
    --gpu_ids 0 \
    --processes_per_gpu "$PPG" \
    --num_shards "$NSHARD" \
    --shard_id "$shard_id" \
    > "$sub/inference.log" 2>&1 < /dev/null &
  echo $!
}

PID1=$(run_shard 1 0)
PID3=$(run_shard 3 1)
echo "$(date) gpu1 shard0 pid $PID1" >> "$LOG"
echo "$(date) gpu3 shard1 pid $PID3" >> "$LOG"
echo "launched pid1=$PID1 pid3=$PID3 concurrent_sequences=$((NSHARD * PPG))"
