#!/bin/bash
set -u
ROOT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
CKPT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/saves/qwen3_5vl-9b-lora-iou004-allclicks/checkpoint-500
DATA=/share/home/huafuchen01/huangwei/XiongYiming/MCTS/sft-data-full-filtered-filterByLength25/eval-biomedparse-holdout-300
SAM2=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/models/medsam2/MedSAM2_latest.pt
OUT=$ROOT/results/qwen3_5vl-9b-lora-iou004-allclicks/holdout300-ckpt500-medsam2-nothink-hist
LOG=$OUT/run.log

source /share/home/huafuchen01/anaconda3/etc/profile.d/conda.sh
conda activate lf-qwen35
export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
export PYTHONPATH=/share/home/huafuchen01/huangwei/YuHuang/IBISAgent-main/infer/sam2
export PYTHONUNBUFFERED=1
cd "$ROOT"
mkdir -p "$OUT/gpu1/intermediate" "$OUT/gpu3/intermediate"

run_shard() {
  local phys_gpu=$1
  local shard_id=$2
  local sub=$OUT/gpu${phys_gpu}
  CUDA_VISIBLE_DEVICES=$phys_gpu nohup python batch_infer.py \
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
    --processes_per_gpu 1 \
    --num_shards 2 \
    --shard_id "$shard_id" \
    > "$sub/inference.log" 2>&1 < /dev/null &
  echo $!
}

echo "$(date) start holdout300 ckpt500" >> "$LOG"
PID1=$(run_shard 1 0)
PID3=$(run_shard 3 1)
echo "$(date) gpu1 shard0 pid $PID1" >> "$LOG"
echo "$(date) gpu3 shard1 pid $PID3" >> "$LOG"

wait "$PID1" || true
wait "$PID3" || true

if [ ! -f "$OUT/gpu1/results.json" ] || [ ! -f "$OUT/gpu3/results.json" ]; then
  echo "$(date) missing shard results; see gpu1/gpu3 inference.log" >> "$LOG"
  exit 1
fi

python merge_shard_results.py \
  --shard_dirs "$OUT/gpu1" "$OUT/gpu3" \
  --output "$OUT/results.json"
echo "$(date) merged -> $OUT/results.json" >> "$LOG"
