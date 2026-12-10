# MedSegAgent: Pixel-Level Reasoning for Interactive Medical Image Segmentation

This repository contains the inference codebase, the 1,600-image in-domain evaluation dataset, and the **pre-executed MedSegAgent inference records** so you can either inspect/verify all reported metrics immediately or reproduce the full multi-turn inference pipeline from scratch.

---

## 1. Datasets & Evaluation Split

- **Full Source Dataset (UniBiomed)**: [`https://huggingface.co/datasets/Luffy503/UniBiomed`](https://huggingface.co/datasets/Luffy503/UniBiomed) (multi-modality medical image segmentation benchmark across 9 imaging modalities; partial download helper available at [`infer/download_dataset.sh`](infer/download_dataset.sh)).
- **In-Domain Evaluation Dataset (Included)**: [`holdout1600/`](holdout1600/) — 1,600 evaluation image–mask pairs (1,565 unique images across 9 modalities) with all training pairs removed.

---

## 2. Quick Start: Inspect Pre-Computed Results (No GPU / Re-Run Required)

All raw inference outputs, per-turn click coordinates, chain-of-thought rationales (`<think>` + `<action>`), predicted masks, and per-sample Dice/IoU scores are **already included** in [`holdout1600/`](holdout1600/). You do **not** need to re-run inference to obtain or verify our raw results:

- `holdout1600/medsegagent_results_1600.json` — Complete inference records for all 1,600 test samples (including `dice`, `iou`, `clicks`, `rounds`, `terminated`, `modality`, `prompt`, and relative file paths).
- `holdout1600/images/` — 1,565 unique test images across 9 medical imaging modalities.
- `holdout1600/masks/` — 1,600 ground-truth binary masks.
- `holdout1600/predictions/` — Saved binary prediction masks produced by MedSegAgent.

Verify the aggregate metrics directly in Python:

```python
import json, statistics

with open("holdout1600/medsegagent_results_1600.json", encoding="utf-8") as f:
    data = json.load(f)

dices = [v["dice"] for v in data.values()]
ious  = [v["iou"]  for v in data.values()]

print(f"Samples:     {len(data)}")
print(f"Mean Dice:   {statistics.mean(dices) * 100:.2f}%")
print(f"Mean IoU:    {statistics.mean(ious) * 100:.2f}%")
print(f"Median Dice: {statistics.median(dices) * 100:.2f}%")
print(f"Median IoU:  {statistics.median(ious) * 100:.2f}%")
```

---

## 3. Repository Structure

- `infer/inference_core.py` — Core multi-turn point-and-stop inference loop and 40% green mask overlay renderer.
- `infer/mllm_engine.py` — Vision-language model client (vLLM OpenAI-compatible chat completions API).
- `infer/sam2_engine.py` — Frozen MedSAM2 mask predictor wrapper.
- `infer/multi_turn.py` — Multi-turn dialogue state manager.
- `infer/metrics.py` — Dice and IoU metric computation.
- `infer/batch_infer.py` — Batched inference runner for general datasets.
- `infer/holdout_eval/` — Evaluation runner used for the benchmark (`benchmark.py`, `chat_template.jinja`, `launch_server.sh`, `server_body.sh`, `launch_benchmark.sh`).
- `infer/audit_training_cot.py`, `infer/cot_rule_audit_full.py` — Trajectory and CoT quality audit scripts.

---

## 4. Reproducing Inference from Scratch

### Prerequisites
1. Install Python dependencies (`infer/requirements.txt`), plus `vllm`, `transformers`, `qwen-vl-utils`, and `sam2` / `MedSAM2`.
2. Obtain the required model weights:
   - **MedSegAgent LoRA Adapter (included)**: `weights/medsegagent_lora/` (`adapter_model.safetensors`, `adapter_config.json`, `tokenizer.json`, `chat_template.jinja`).
   - **Base VLM**: [`Qwen/Qwen3.5-VL-9B`](https://huggingface.co/Qwen/Qwen3.5-VL-9B) (download from Hugging Face / ModelScope).
   - **Segmenter**: [`wanglab/MedSAM2`](https://huggingface.co/wanglab/MedSAM2) (`MedSAM2_latest.pt`, download from Hugging Face).

### Step 1: Start the vLLM Server
Update the model and LoRA adapter paths in `infer/holdout_eval/server_body.sh` and `infer/holdout_eval/launch_server.sh`, then launch the OpenAI-compatible vLLM server (using `infer/holdout_eval/chat_template.jinja` with thinking disabled):

```bash
bash infer/holdout_eval/launch_server.sh
```

### Step 2: Run Multi-Turn Inference
Update the local paths (`P`, `SAM`, `processor`, and `URL` if using a different port) in `infer/holdout_eval/benchmark.py` and point the input items to `holdout1600/medsegagent_results_1600.json` (each entry provides the relative `image`, `mask`, and `prompt`), then run:

```bash
CUDA_VISIBLE_DEVICES=0 IBIS_CONCURRENCY=8 python -u infer/holdout_eval/benchmark.py
```

Alternatively, for standalone batch inference without editing `benchmark.py`, use `infer/batch_infer.py`.
