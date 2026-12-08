#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec bash /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/qwen3_5vl-9b-lora-iou004-allclicks/holdout2000-rest1500-ckpt1500-a100-c8/server_body.sh
