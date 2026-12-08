#!/usr/bin/env bash
set -euo pipefail
ROOT="/share/home/huafuchen01/huangwei/XiongYiming/qwen3.5-vl-9b-bf16"
source "$ROOT/env.sh"
export CUDA_VISIBLE_DEVICES=1
export NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0 NCCL_NET_GDR_LEVEL=0 NCCL_SHM_DISABLE=1
export NCCL_SOCKET_IFNAME=lo TORCH_NCCL_AVOID_RECORD_STREAMS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
CMD=(
  "$GLIBC_PYTHON_WRAPPER" -m vllm.entrypoints.openai.api_server
  --model "$ROOT"
  --served-model-name Qwen3.5-9B
  --host 127.0.0.1
  --port 8231
  --tensor-parallel-size 1
  --dtype bfloat16
  --max-model-len 8192
  --max-num-batched-tokens 8192
  --gpu-memory-utilization 0.75
  --max-num-seqs 8
  --limit-mm-per-prompt '{"image":20}'
  --mm-processor-kwargs '{"min_pixels":4096,"max_pixels":1048576}'
  --disable-custom-all-reduce
  --enforce-eager
  --enable-lora
  --max-lora-rank 8
  --lora-modules ckpt1500=/share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/saves/qwen3_5vl-9b-lora-iou004-allclicks/checkpoint-1500
  --enable-prefix-caching
  --mamba-cache-mode all
  --mm-processor-cache-gb 2
  --chat-template-content-format openai
  --chat-template /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results/qwen3_5vl-9b-lora-iou004-allclicks/holdout2000-rest1500-ckpt1500-a100-c8/chat_template.jinja
  --trust-remote-code
  --skip-mm-profiling
  --default-chat-template-kwargs '{"enable_thinking": false, "preserve_thinking": false}'
)
exec "${CMD[@]}"
