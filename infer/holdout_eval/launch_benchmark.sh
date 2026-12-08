#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/share/home/huafuchen01/huangwei/YuHuang/IBISAgent-main/infer/sam2
export PYTHONUNBUFFERED=1 IBIS_CONCURRENCY=8 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/qwen3_5vl-9b-lora-iou004-allclicks/holdout2000-rest1500-ckpt1500-a100-c8
exec /share/home/huafuchen01/anaconda3/envs/lf-qwen35/bin/python -u benchmark.py
