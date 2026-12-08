#!/bin/bash
# ckpt-3000 on full holdout-500, single A100 (physical GPU 1).
# Waits for a complete checkpoint-3000, then runs inference, then ensures results.json exists.
set -u
ROOT=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer
BASE=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/saves/qwen3_5vl-9b-lora-iou004-allclicks
CKPT=$BASE/checkpoint-3000
DATA=/share/home/huafuchen01/huangwei/XiongYiming/MCTS/sft-data-full-filtered-filterByLength25/eval-biomedparse-holdout-500-sftprop
SAM2=$ROOT/models/medsam2/MedSAM2_latest.pt
OUT=$ROOT/results/qwen3_5vl-9b-lora-iou004-allclicks/holdout500-sftprop-ckpt3000
GPU=${PHYS_GPU:-1}

export PATH=/share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin:$PATH
export PYTHONPATH=/share/home/huafuchen01/huangwei/YuHuang/IBISAgent-main/infer/sam2
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

cd "$ROOT"
mkdir -p "$OUT/intermediate"
RUNLOG=$OUT/run.log

echo "$(date) waiting for complete checkpoint-3000 ..." >> "$RUNLOG"

# Wait until adapter_model.safetensors exists, is >80MB, and its size is stable across two checks.
prev=-1
while true; do
  if [ -f "$CKPT/adapter_model.safetensors" ] && [ -f "$CKPT/trainer_state.json" ]; then
    cur=$(stat -c %s "$CKPT/adapter_model.safetensors" 2>/dev/null || echo 0)
    if [ "$cur" = "$prev" ] && [ "$cur" -gt 80000000 ]; then
      echo "$(date) checkpoint-3000 ready (adapter_size=$cur)" >> "$RUNLOG"
      break
    fi
    prev=$cur
  fi
  sleep 30
done

echo "$(date) launching single-GPU inference on physical GPU $GPU" >> "$RUNLOG"
CUDA_VISIBLE_DEVICES=$GPU python batch_infer.py \
  --data_root "$DATA" \
  --dataset_name flat \
  --split test \
  --flat_structure \
  --mllm_path "$CKPT" \
  --sam2_path "$SAM2" \
  --results_dir "$OUT" \
  --output_dir "$OUT/intermediate" \
  --max_turns 20 \
  --use_history 1 \
  --save_intermediate false \
  --gpu_ids 0 \
  --processes_per_gpu 1 \
  --num_shards 1 \
  --shard_id 0 \
  > "$OUT/inference.log" 2>&1
rc=$?
echo "$(date) inference finished rc=$rc" >> "$RUNLOG"

if [ ! -f "$OUT/results.json" ]; then
  echo "$(date) results.json missing, running merge on single shard" >> "$RUNLOG"
  python merge_shard_results.py --shard_dirs "$OUT" --output "$OUT/results.json" >> "$RUNLOG" 2>&1 || true
fi

if [ -f "$OUT/results.json" ]; then
  echo "$(date) DONE results.json present" >> "$RUNLOG"
else
  echo "$(date) FAILED no results.json" >> "$RUNLOG"
fi
