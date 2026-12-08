#!/bin/bash
# Resume holdout500 nosft on unfinished samples only (GPU1/3).
set -u
ROOT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
MLLM=/share/home/huafuchen01/huangwei/XiongYiming/qwen3.5-vl-9b-bf16
OUT=$ROOT/results/qwen3.5-vl-9b-bf16-nosft-medsam2-nothink-hist/holdout500-sftprop
DATA=$OUT/remain-flat
SAM2=$ROOT/models/medsam2/MedSAM2_latest.pt
LOG=$OUT/run.log
# data_root must be parent of flat-like dir named by --dataset_name
# remain-flat itself IS the flat folder; batch_infer joins data_root/dataset_name
# so put a wrapper: data_root=OUT dataset_name=remain-flat
DATA_ROOT=$OUT
DS=remain-flat

export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
export PYTHONPATH=/share/home/huafuchen01/huangwei/YuHuang/IBISAgent-main/infer/sam2
export PYTHONUNBUFFERED=1
cd "$ROOT"
mkdir -p "$OUT/resume/gpu1/intermediate" "$OUT/resume/gpu3/intermediate"

echo "$(date) resume remain=$(python3 -c "import json;print(len(json.load(open('$DATA/test.json'))['annotations']))") save_intermediate=true" >> "$LOG"

run_shard() {
  local phys_gpu=$1
  local shard_id=$2
  local sub=$OUT/resume/gpu${phys_gpu}
  CUDA_VISIBLE_DEVICES=$phys_gpu setsid nohup python batch_infer.py \
    --data_root "$DATA_ROOT" \
    --dataset_name "$DS" \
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
    --processes_per_gpu 1 \
    --num_shards 2 \
    --shard_id "$shard_id" \
    > "$sub/inference.log" 2>&1 < /dev/null &
  echo $!
}

PID1=$(run_shard 1 0)
PID3=$(run_shard 3 1)
echo "$(date) resume gpu1 shard0 pid $PID1" >> "$LOG"
echo "$(date) resume gpu3 shard1 pid $PID3" >> "$LOG"
echo "launched resume pid1=$PID1 pid3=$PID3"
