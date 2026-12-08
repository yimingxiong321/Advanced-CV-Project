#!/bin/bash
# nosft qwen3.5-vl-9b + MedSAM2 on holdout-500-sftprop (GPU1/3).
set -u
ROOT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
MLLM=/share/home/huafuchen01/huangwei/XiongYiming/qwen3.5-vl-9b-bf16
DATA=/share/home/huafuchen01/huangwei/XiongYiming/MCTS/sft-data-full-filtered-filterByLength25/eval-biomedparse-holdout-500-sftprop
SAM2=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/models/medsam2/MedSAM2_latest.pt
OUT=$ROOT/results/qwen3.5-vl-9b-bf16-nosft-medsam2-nothink-hist/holdout500-sftprop
LOG=$OUT/run.log
PPG=${PROCESSES_PER_GPU:-1}

export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
export PYTHONPATH=/share/home/huafuchen01/huangwei/YuHuang/IBISAgent-main/infer/sam2
export PYTHONUNBUFFERED=1
cd "$ROOT"
mkdir -p "$OUT/gpu1/intermediate" "$OUT/gpu3/intermediate"

echo "$(date) start holdout500 nosft ppg=$PPG" >> "$LOG"

run_shard() {
  local phys_gpu=$1
  local shard_id=$2
  local sub=$OUT/gpu${phys_gpu}
  CUDA_VISIBLE_DEVICES=$phys_gpu setsid nohup python batch_infer.py \
    --data_root "$DATA" \
    --dataset_name flat \
    --split test \
    --flat_structure \
    --mllm_path "$MLLM" \
    --sam2_path "$SAM2" \
    --results_dir "$sub" \
    --output_dir "$sub/intermediate" \
    --max_turns 20 \
    --use_history 1 \
    --save_intermediate true \
    --gpu_ids 0 \
    --processes_per_gpu "$PPG" \
    --num_shards 2 \
    --shard_id "$shard_id" \
    > "$sub/inference.log" 2>&1 < /dev/null &
  echo $!
}

PID1=$(run_shard 1 0)
PID3=$(run_shard 3 1)
echo "$(date) gpu1 shard0 pid $PID1" >> "$LOG"
echo "$(date) gpu3 shard1 pid $PID3" >> "$LOG"
echo "launched pid1=$PID1 pid3=$PID3 out=$OUT"
