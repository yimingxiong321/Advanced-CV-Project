# MedSegAgent — Inference Code

Point-based interactive medical image segmentation agent combining **Qwen3.5-VL-9B** (LoRA fine-tuned) with frozen **MedSAM2**.

## Structure

- `infer/inference_core.py` — Core multi-turn point-and-stop inference loop.
- `infer/mllm_engine.py` — Vision-language model client (vLLM OpenAI-compatible API).
- `infer/sam2_engine.py` — Frozen MedSAM2 mask predictor wrapper.
- `infer/multi_turn.py` — Multi-turn dialogue & green mask overlay state management.
- `infer/metrics.py` — Dice and IoU evaluation metrics.
- `infer/batch_infer.py` — Batched holdout inference runner.
- `infer/holdout_eval/` — Holdout benchmark runner (`benchmark.py`, vLLM server launch scripts, and chat template).
- `infer/audit_training_cot.py`, `infer/cot_rule_audit_full.py` — Trajectory & CoT quality audit scripts.
